/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The unchanged ABI used by GGML: describe, compile, run. No caller extension.
#include "hipep_backend.h"
#include "ut_gpu_execution_scope.h"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

static void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}
static void check(hipError_t status) {
  if (status != hipSuccess)
    throw std::runtime_error(hipGetErrorString(status));
}
struct Buffer {
  void *data = nullptr;
  explicit Buffer(size_t bytes) { check(hipMalloc(&data, bytes)); }
  ~Buffer() { (void)hipFree(data); }
  Buffer(const Buffer &) = delete;
};
struct Backend {
  hipep_backend_ctx *ctx = nullptr;
  explicit Backend(const char *cache) : ctx(hipep_backend_open(0, cache)) {
    require(ctx, "cannot open HIP-EP");
  }
  ~Backend() { hipep_backend_close(ctx); }
};

static hipep_backend_tensor_desc tensor(const char *op, const char *name,
                                        int type, int64_t k, int64_t rows,
                                        uint8_t role) {
  hipep_backend_tensor_desc t{};
  t.op = op;
  t.name = name;
  t.type = type;
  t.ne[0] = k;
  t.ne[1] = rows;
  t.ne[2] = t.ne[3] = 1;
  t.nb[0] = type == 2 ? 18 : 4; // GGML_TYPE_Q4_0 / GGML_TYPE_F32.
  t.nb[1] = type == 2 ? uint64_t(k / 32 * 18) : uint64_t(k * 4);
  t.nb[2] = t.nb[3] = t.nb[1] * rows;
  std::fill(std::begin(t.src), std::end(t.src), -1);
  t.view_src = -1;
  t.role = role;
  return t;
}

// Binary-exact F16 scales and F32 activations isolate the format adapter.
struct Fixture {
  int k, n;
  std::vector<unsigned char> raw;
  std::vector<float> weight;
  Fixture(int kk, int nn)
      : k(kk), n(nn), raw(size_t(n) * k / 32 * 18), weight(size_t(n) * k) {
    for (int row = 0; row < n; ++row)
      for (int group = 0; group < k / 32; ++group) {
        auto *q = raw.data() + (size_t(row) * k / 32 + group) * 18;
        const bool negative = (row + group) & 1;
        const uint16_t d = negative ? 0xb000 : 0x3000; // +/-0.125.
        std::memcpy(q, &d, 2);
        for (int j = 0; j < 16; ++j)
          q[2 + j] = static_cast<unsigned char>(
              ((j * 3 + group + row) & 15) |
              (((j * 7 + group + row + 1) & 15) << 4));
        for (int j = 0; j < 32; ++j) {
          const int value = (q[2 + j % 16] >> (j < 16 ? 0 : 4)) & 15;
          weight[size_t(row) * k + group * 32 + j] =
              float(value - 8) * (negative ? -0.125f : 0.125f);
        }
      }
  }
  std::vector<float> activation(int m, int variant) const {
    std::vector<float> result(size_t(m) * k);
    for (size_t i = 0; i < result.size(); ++i)
      result[i] = float(int((i * 7 + variant * 3) % 17) - 8) * 0.125f;
    return result;
  }
  std::vector<float> reference(const std::vector<float> &a, int m) const {
    std::vector<float> out(size_t(m) * n);
    for (int row = 0; row < m; ++row)
      for (int col = 0; col < n; ++col) {
        double sum = 0;
        for (int j = 0; j < k; ++j)
          sum += double(a[size_t(row) * k + j]) * weight[size_t(col) * k + j];
        out[size_t(row) * n + col] = float(sum);
      }
    return out;
  }
};

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: test-hipep-q40 CACHE_DIRECTORY");
    require(hipep_backend_abi_version() == 7,
            "expected existing backend ABI 7");
    const std::array<Fixture, 2> fixtures{Fixture(256, 32), Fixture(96, 17)};
    std::vector<std::vector<float>> expected, actual;
    for (const auto &fixture : fixtures)
      for (int m : {4, 1, 16, 4})
        for (int variant : {0, 1})
          expected.push_back(
              fixture.reference(fixture.activation(m, variant), m));
    bool unchanged = true;
    {
      hipdnn_ep_test::GpuExecutionScope phase(
          [] { check(hipDeviceSynchronize()); });
      // Weights outlive the backend and every compiled state using them.
      std::array<Buffer, 2> weights{Buffer(fixtures[0].raw.size()),
                                    Buffer(fixtures[1].raw.size())};
      Backend backend(argv[1]);
      for (size_t f = 0; f < fixtures.size(); ++f) {
        const auto &fixture = fixtures[f];
        check(hipMemcpy(weights[f].data, fixture.raw.data(), fixture.raw.size(),
                        hipMemcpyHostToDevice));
        // One backend and weight, several compiled shapes and changing inputs.
        for (int m : {4, 1, 16, 4}) {
          std::array<hipep_backend_tensor_desc, 3> tensors{
              tensor("NONE", "test.weight", 2, fixture.k, fixture.n,
                     HIPEP_BACKEND_ROLE_WEIGHT),
              tensor("NONE", "test.activation", 0, fixture.k, m,
                     HIPEP_BACKEND_ROLE_INPUT),
              tensor("MUL_MAT", "test.output", 0, fixture.n, m,
                     HIPEP_BACKEND_ROLE_NODE)};
          tensors[1].flags = 1;
          tensors[2].src[0] = 0;
          tensors[2].src[1] = 1;
          tensors[2].flags = 2 | 16;
          tensors[2].in_split = tensors[2].exported = 1;
          const hipep_backend_split_desc split{
              7,
              sizeof(hipep_backend_tensor_desc),
              10000,
              0,
              tensors.data(),
              tensors.size()};
          require(hipep_backend_supports(backend.ctx, &split),
                  "Q4_0 description unsupported");
          int status = -1;
          auto *code = hipep_backend_compile(backend.ctx, &split, 1, &status);
          if (!code || status != HIPEP_BACKEND_STATUS_READY)
            throw std::runtime_error(hipep_backend_last_error(backend.ctx));
          Buffer a(size_t(m) * fixture.k * 4), y(size_t(m) * fixture.n * 4);
          void *data[] = {weights[f].data, a.data, y.data};
          for (int variant : {0, 1}) {
            auto input = fixture.activation(m, variant);
            check(hipMemcpy(a.data, input.data(), input.size() * 4,
                            hipMemcpyHostToDevice));
            if (hipep_backend_run(code, data, nullptr))
              throw std::runtime_error(hipep_backend_last_error(backend.ctx));
            actual.emplace_back(size_t(m) * fixture.n);
            check(hipMemcpy(actual.back().data(), y.data,
                            actual.back().size() * 4, hipMemcpyDeviceToHost));
            std::vector<unsigned char> raw(fixture.raw.size());
            check(hipMemcpy(raw.data(), weights[f].data, raw.size(),
                            hipMemcpyDeviceToHost));
            unchanged = unchanged && raw == fixture.raw;
          }
        }
      }
    }
    require(unchanged, "original Q4_0 allocation changed");
    for (size_t sample = 0; sample < actual.size(); ++sample) {
      double error2 = 0, norm2 = 0;
      for (size_t i = 0; i < actual[sample].size(); ++i) {
        const double ref = expected[sample][i];
        const double error = actual[sample][i] - ref;
        require(std::isfinite(actual[sample][i]) &&
                    std::abs(error) <= 0.02 + 0.02 * std::abs(ref),
                "output tolerance failed");
        error2 += error * error;
        norm2 += ref * ref;
      }
      require(std::sqrt(error2 / (norm2 + 1.e-30)) < 0.005,
              "relative L2 failed");
    }
    std::puts("Q40_BACKEND_ABI7_PASS first later changing_M changing_A "
              "two_weights raw_unchanged cleanup");
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "Q40_BACKEND_ABI7_FAIL %s\n", error.what());
    return 2;
  }
}

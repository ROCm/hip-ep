/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Native ABI 7 test of the prepared GGML Q8_0 and Q4_K products, with a Q5_1
// control that keeps its native kquant route: describe, compile and run
// through the unchanged backend ABI, changing M and activations, against a
// CPU reference of the GGML equations, and check the original weights stay
// unchanged. Run only under the normal GPU execution scope, through
// prepared_route_check.py so that the route log is checked too.
#include "hipep_backend.h"
#include "ut_gpu_execution_scope.h"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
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

// GGML type ids (ggml.h) and block geometry.
enum : int { kF32 = 0, kQ5_1 = 7, kQ8_0 = 8, kQ4_K = 12 };
static int64_t blockBytes(int type) {
  return type == kQ8_0 ? 34 : type == kQ4_K ? 144 : type == kQ5_1 ? 24 : 4;
}
static int64_t blockElems(int type) {
  return type == kQ4_K ? 256 : type == kF32 ? 1 : 32;
}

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
  t.nb[0] = uint64_t(blockBytes(type));
  t.nb[1] = uint64_t(k / blockElems(type) * blockBytes(type));
  t.nb[2] = t.nb[3] = t.nb[1] * rows;
  std::fill(std::begin(t.src), std::end(t.src), -1);
  t.view_src = -1;
  t.role = role;
  return t;
}

static float half(uint16_t h) { // exact for the normal values used here
  const int e = (h >> 10) & 31;
  const float v = std::ldexp(float(1024 + (h & 1023)), e - 25);
  return (h & 0x8000) ? -v : v;
}
static void put16(unsigned char *p, uint16_t v) { std::memcpy(p, &v, 2); }

// Weights whose scales are exact in FP16 (so S16 = d * sc is exact for Q4_K)
// and activations exact in FP16 isolate the adapters from rounding.
struct Fixture {
  int type, k, n;
  std::vector<unsigned char> raw;
  std::vector<float> weight;
  Fixture(int t, int kk, int nn)
      : type(t), k(kk), n(nn),
        raw(size_t(nn) * (kk / blockElems(t)) * blockBytes(t)),
        weight(size_t(nn) * kk) {
    const int blocks = k / int(blockElems(type));
    for (int row = 0; row < n; ++row)
      for (int b = 0; b < blocks; ++b) {
        auto *q = raw.data() + (size_t(row) * blocks + b) * blockBytes(type);
        float *w = weight.data() + size_t(row) * k + b * blockElems(type);
        const bool negative = (row + b) & 1;
        if (type == kQ8_0) { // w = d * q, every int8 code
          const uint16_t d = negative ? 0xA800 : 0x2800; // -/+ 2^-5
          put16(q, d);
          for (int j = 0; j < 32; ++j) {
            const int8_t v = int8_t((row * 37 + b * 32 + j * 5) & 255);
            q[2 + j] = uint8_t(v);
            w[j] = half(d) * float(v);
          }
        } else if (type == kQ4_K) {                      // w = d*sc*q - dmin*mn
          const uint16_t d = negative ? 0xA400 : 0x2400; // -/+ 2^-6
          const uint16_t dmin = 0x2800;                  // 2^-5
          put16(q, d);
          put16(q + 2, dmin);
          for (int j = 0; j < 12; ++j)
            q[4 + j] = uint8_t(row * 29 + b * 13 + j * 71);
          for (int j = 0; j < 128; ++j)
            q[16 + j] = uint8_t(row * 11 + b * 7 + j * 3);
          for (int g = 0; g < 8; ++g) {
            const uint8_t *s = q + 4;
            int sc, mn;
            if (g < 4) {
              sc = s[g] & 63;
              mn = s[g + 4] & 63;
            } else {
              sc = (s[g + 4] & 0xF) | ((s[g - 4] >> 6) << 4);
              mn = (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
            }
            for (int l = 0; l < 32; ++l) {
              const uint8_t byte = q[16 + 32 * (g / 2) + l];
              const int code = (g & 1) ? byte >> 4 : byte & 15;
              w[32 * g + l] =
                  half(d) * float(sc) * float(code) - half(dmin) * float(mn);
            }
          }
        } else { // Q5_1: w = d * q5 + m
          const uint16_t d = 0x2800, m = negative ? 0xB000 : 0x3000;
          put16(q, d);
          put16(q + 2, m);
          const uint32_t qh = uint32_t(row * 2654435761u + b * 40503u);
          std::memcpy(q + 4, &qh, 4);
          for (int j = 0; j < 16; ++j)
            q[8 + j] = uint8_t(row * 5 + b * 3 + j * 17);
          for (int j = 0; j < 16; ++j) {
            const int x0 = (q[8 + j] & 15) | (((qh >> j) << 4) & 0x10);
            const int x1 = (q[8 + j] >> 4) | ((qh >> (j + 12)) & 0x10);
            w[j] = float(x0) * half(d) + half(m);
            w[j + 16] = float(x1) * half(d) + half(m);
          }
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
    require(argc == 2, "usage: test-hipep-prepared-formats CACHE_DIRECTORY");
    require(hipep_backend_abi_version() == 7,
            "expected existing backend ABI 7");
    const std::vector<Fixture> fixtures{Fixture(kQ8_0, 256, 32),
                                        Fixture(kQ4_K, 512, 17),
                                        Fixture(kQ5_1, 256, 32)};
    const int ms[] = {4, 1, 16, 4};
    std::vector<std::vector<float>> expected, actual;
    for (const auto &fixture : fixtures)
      for (int m : ms)
        for (int variant : {0, 1})
          expected.push_back(
              fixture.reference(fixture.activation(m, variant), m));
    bool unchanged = true;
    {
      hipdnn_ep_test::GpuExecutionScope phase(
          [] { check(hipDeviceSynchronize()); });
      std::vector<std::unique_ptr<Buffer>> weights;
      for (const auto &fixture : fixtures)
        weights.push_back(std::make_unique<Buffer>(fixture.raw.size()));
      Backend backend(argv[1]);
      for (size_t f = 0; f < fixtures.size(); ++f) {
        const auto &fixture = fixtures[f];
        check(hipMemcpy(weights[f]->data, fixture.raw.data(),
                        fixture.raw.size(), hipMemcpyHostToDevice));
        for (int m : ms) {
          hipep_backend_tensor_desc tensors[3] = {
              tensor("NONE", "test.weight", fixture.type, fixture.k, fixture.n,
                     HIPEP_BACKEND_ROLE_WEIGHT),
              tensor("NONE", "test.activation", kF32, fixture.k, m,
                     HIPEP_BACKEND_ROLE_INPUT),
              tensor("MUL_MAT", "test.output", kF32, fixture.n, m,
                     HIPEP_BACKEND_ROLE_NODE)};
          tensors[1].flags = 1;
          tensors[2].src[0] = 0;
          tensors[2].src[1] = 1;
          tensors[2].flags = 2 | 16;
          tensors[2].in_split = tensors[2].exported = 1;
          const hipep_backend_split_desc split{
              7, sizeof(hipep_backend_tensor_desc), 10000, 0, tensors, 3};
          require(hipep_backend_supports(backend.ctx, &split),
                  "description unsupported");
          int status = -1;
          auto *code = hipep_backend_compile(backend.ctx, &split, 1, &status);
          if (!code || status != HIPEP_BACKEND_STATUS_READY)
            throw std::runtime_error(hipep_backend_last_error(backend.ctx));
          Buffer a(size_t(m) * fixture.k * 4), y(size_t(m) * fixture.n * 4);
          void *data[] = {weights[f]->data, a.data, y.data};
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
            check(hipMemcpy(raw.data(), weights[f]->data, raw.size(),
                            hipMemcpyDeviceToHost));
            unchanged = unchanged && raw == fixture.raw;
          }
        }
      }
    }
    require(unchanged, "original GGML allocation changed");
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
    std::puts("PREPARED_FORMATS_BACKEND_ABI7_PASS q8_0 q4_k q5_1_native "
              "changing_M changing_A raw_unchanged cleanup");
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "PREPARED_FORMATS_BACKEND_ABI7_FAIL %s\n",
                 error.what());
    return 2;
  }
}

/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml.h"
#include "hipep_backend.h"
#include "ut_gpu_execution_scope.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <hip/hip_runtime.h>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool ok, const char *what) {
  if (!ok)
    throw std::runtime_error(what);
}
static void hip_check(hipError_t rc) {
  if (rc != hipSuccess)
    throw std::runtime_error(hipGetErrorString(rc));
}
struct Context {
  ggml_context *ctx = nullptr;
  Context() {
    ctx = ggml_init({2 * 1024 * 1024, nullptr, true});
    require(ctx, "ggml context");
  }
  ~Context() { ggml_free(ctx); }
};
struct Graph {
  Context context;
  ggml_cgraph *graph;
  ggml_tensor *a[2], *y[2];
  ggml_backend_sched_t sched = nullptr;
  Graph(ggml_tensor *w, int m) {
    graph = ggml_new_graph_custom(context.ctx, 64, false);
    for (int i = 0; i < 2; ++i) {
      a[i] = ggml_new_tensor_2d(context.ctx, GGML_TYPE_F32, w->ne[0], m);
      ggml_set_input(a[i]);
      y[i] = ggml_mul_mat(context.ctx, w, a[i]);
      ggml_set_output(y[i]);
      ggml_build_forward_expand(graph, y[i]);
    }
  }
  void allocate(ggml_backend_t backend) {
    sched = ggml_backend_sched_new(&backend, nullptr, 1, 64, false, true);
    require(sched, "scheduler");
    require(ggml_backend_sched_alloc_graph(sched, graph),
            "scheduler allocation");
  }
  ~Graph() {
    if (sched)
      ggml_backend_sched_free(sched);
  }
};
struct Fixture {
  ggml_tensor *w;
  int k, n;
  std::vector<unsigned char> raw, prepared;
  std::vector<float> dequant;
  std::map<std::pair<int, int>, std::vector<float>> oracles;
  Fixture(Context &context, int kk, int nn) : k(kk), n(nn) {
    w = ggml_new_tensor_2d(context.ctx, GGML_TYPE_Q4_0, k, n);
    raw.resize(ggml_nbytes(w));
    prepared.resize(raw.size());
    std::vector<float> original(size_t(k) * n);
    for (size_t i = 0; i < original.size(); ++i)
      original[i] = float(int((i * 19 + 7) % 31) - 15) * 0.03125f;
    require(ggml_quantize_chunk(GGML_TYPE_Q4_0, original.data(), raw.data(), 0,
                                n, k, nullptr) == raw.size(),
            "GGML quantization");
    dequant.resize(original.size());
    ggml_get_type_traits(GGML_TYPE_Q4_0)
        ->to_float(raw.data(), dequant.data(), int64_t(k) * n);
    const size_t groups = size_t(n) * k / 32, b_bytes = groups * 16;
    for (size_t g = 0; g < groups; ++g) {
      const auto *q = raw.data() + g * 18;
      std::memcpy(prepared.data() + b_bytes + g * 2, q, 2);
      for (int j = 0; j < 32; ++j) {
        const unsigned value = (q[2 + j % 16] >> (j < 16 ? 0 : 4)) & 15;
        prepared[g * 16 + j / 2] |=
            static_cast<unsigned char>(value << ((j & 1) * 4));
      }
    }
  }
  std::vector<float> activation(int m, int variant) const {
    std::vector<float> a(size_t(m) * k);
    for (size_t i = 0; i < a.size(); ++i)
      a[i] = float(int((i * 7 + variant * 3) % 17) - 8) * 0.125f;
    return a;
  }
  std::vector<float> reference(int m, int variant) const {
    auto a = activation(m, variant);
    std::vector<float> y(size_t(m) * n, 0);
    for (int row = 0; row < m; ++row)
      for (int col = 0; col < n; ++col)
        for (int x = 0; x < k; ++x)
          y[size_t(row) * n + col] +=
              a[size_t(row) * k + x] * dequant[size_t(col) * k + x];
    return y;
  }
};
struct Observation {
  std::string name;
  std::vector<float> actual, expected;
};
static void compare(const Observation &o) {
  require(o.actual.size() == o.expected.size(), "output size");
  double squared = 0, norm = 0;
  for (size_t i = 0; i < o.actual.size(); ++i) {
    const double ref = o.expected[i], error = double(o.actual[i]) - ref;
    require(std::isfinite(o.actual[i]), "non-finite output");
    if (std::abs(error) > 0.1 + 0.05 * std::abs(ref))
      throw std::runtime_error(o.name + ": element tolerance");
    squared += error * error;
    norm += ref * ref;
  }
  require(std::sqrt(squared / (norm + 1.e-30)) < 0.02, "relative L2");
}
static std::vector<unsigned char> device_bytes(const Fixture &f) {
  std::vector<unsigned char> bytes(f.raw.size());
  hip_check(
      hipMemcpy(bytes.data(), f.w->data, bytes.size(), hipMemcpyDeviceToHost));
  return bytes;
}
static void collect(Graph &g, const Fixture &f, int m, int variant,
                    std::vector<Observation> &observed, const char *label) {
  auto a = f.activation(m, variant);
  auto negative = a;
  for (auto &x : negative)
    x = -x;
  ggml_backend_tensor_set(g.a[0], a.data(), 0, a.size() * 4);
  ggml_backend_tensor_set(g.a[1], negative.data(), 0, negative.size() * 4);
  require(ggml_backend_sched_graph_compute(g.sched, g.graph) ==
              GGML_STATUS_SUCCESS,
          "real GGML graph execution");
  for (int i = 0; i < 2; ++i) {
    Observation row;
    row.name = std::string(label) + " M" + std::to_string(m) + " K" +
               std::to_string(f.k) + " N" + std::to_string(f.n);
    row.expected = f.oracles.at({m, variant});
    if (i)
      for (auto &v : row.expected)
        v = -v;
    row.actual.resize(size_t(m) * f.n);
    ggml_backend_tensor_get(g.y[i], row.actual.data(), 0,
                            row.actual.size() * 4);
    observed.push_back(std::move(row));
  }
}

int main() {
  try {
    require(hipep_backend_abi_version() == 7, "actual SDK ABI 7");
    require(hipep_backend_q40_abi_version() == HIPEP_Q40_ABI_VERSION,
            "Q4_0 extension ABI");
    Context weight_context;
    Fixture square(weight_context, 64, 32), tail(weight_context, 96, 17);
    // Generate every CPU oracle before requesting a GPU phase.
    for (auto *f : {&square, &tail})
      for (int m : {1, 4, 16})
        for (int v : {0, 1})
          f->oracles[{m, v}] = f->reference(m, v);
    std::vector<Observation> observed;
    bool untouched = true, prepared_exact = true, late_unsafe_rejected = true;
    {
      hipdnn_ep_test::GpuExecutionScope phase(
          []() { hip_check(hipDeviceSynchronize()); });
      struct Backend {
        ggml_backend_t value;
        ~Backend() {
          if (value)
            ggml_backend_free(value);
        }
      } backend_owner{ggml_backend_cuda_init(0)};
      ggml_backend_t backend = backend_owner.value;
      require(backend, "real GGML HIP backend");
      auto dev = ggml_backend_get_device(backend);
      using Certify =
          bool (*)(ggml_backend_t, ggml_cgraph *, ggml_backend_t const *);
      auto certify = reinterpret_cast<Certify>(
          ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev),
                                            "ggml_backend_q40_certify_graph"));
      require(certify, "Q4_0 optional component is active");
      struct WeightBuffer {
        ggml_backend_buffer_t value;
        ggml_tensor *a, *b;
        ~WeightBuffer() {
          if (value)
            ggml_backend_buffer_free(value);
          a->data = b->data = nullptr;
          a->buffer = b->buffer = nullptr;
        }
      } weight_buffer{
          ggml_backend_alloc_ctx_tensors(weight_context.ctx, backend), square.w,
          tail.w};
      require(weight_buffer.value, "real GGML weight allocation");
      ggml_backend_buffer_set_usage(weight_buffer.value,
                                    GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
      for (auto *f : {&square, &tail})
        ggml_backend_tensor_set(f->w, f->raw.data(), 0, f->raw.size());
      for (auto *f : {&square, &tail}) {
        Context unsupported;
        auto *index = ggml_new_tensor_1d(unsupported.ctx, GGML_TYPE_I32, 1);
        auto *rows = ggml_get_rows(unsupported.ctx, f->w, index);
        auto *unsafe = ggml_new_graph_custom(unsupported.ctx, 64, false);
        ggml_build_forward_expand(unsafe, rows);
        std::vector<ggml_backend_t> assignment(size_t(unsafe->n_nodes),
                                               backend);
        require(certify(backend, unsafe, assignment.data()),
                "unsafe RAW graph remains available");
        untouched = untouched && device_bytes(*f) == f->raw;
        for (int m : {4, 1, 16}) {
          Graph g(f->w, m);
          g.allocate(backend);
          collect(g, *f, m, 0, observed, "first-or-reused-shape");
          prepared_exact = prepared_exact && device_bytes(*f) == f->prepared;
          collect(g, *f, m, 1, observed, "changed-A");
          prepared_exact = prepared_exact && device_bytes(*f) == f->prepared;
        }
        late_unsafe_rejected = late_unsafe_rejected &&
                               !certify(backend, unsafe, assignment.data());
        ggml_backend_tensor_set(f->w, f->raw.data(), 0, f->raw.size());
        {
          Graph g(f->w, 4);
          g.allocate(backend);
          collect(g, *f, 4, 0, observed, "full-reload-new-generation");
          prepared_exact = prepared_exact && device_bytes(*f) == f->prepared;
        }
      }
      for (auto *f : {&square, &tail}) {
        Graph g(f->w, 16);
        g.allocate(backend);
        collect(g, *f, 16, 1, observed, "shared-workspace-revisit");
        prepared_exact = prepared_exact && device_bytes(*f) == f->prepared;
      }
      hip_check(hipDeviceSynchronize());
    }
    require(untouched, "unsafe raw weight changed");
    require(prepared_exact, "original allocation B/S is not bit exact");
    require(late_unsafe_rejected, "prepared weight accepted an unsafe reader");
    for (const auto &o : observed)
      compare(o);
    std::printf("Q40_REAL_GGML_PASS outputs=%zu ABI7 first later changed_A "
                "two_users maxM_growth RAW_unsafe prepared_rejection reload "
                "original_BS buffer_release\n",
                observed.size());
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "Q40_REAL_GGML_FAIL %s\n", e.what());
    return 2;
  }
}

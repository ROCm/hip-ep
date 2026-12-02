/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

/* GPU-free tests for whole-graph backend selection
 * (morphizen/ort-bridge/src/backend-routing.hpp): the gpu_backend option
 * values, every MIGraphX eligibility rule and the policy v2 backend order. A
 * rule change that is not reflected here must also bump kRoutingPolicyVersion.
 */
#include "backend-routing.hpp"

#include <cstdio>
#include <map>
#include <string>

using namespace morphizen;

static int failures = 0;

#define CHECK(cond, msg)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__);   \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

// A static graph read from a file with the given op counts.
static GraphSummary graph(std::map<std::string, size_t> ops) {
  GraphSummary g;
  g.op_counts = std::move(ops);
  g.input_names = {"input"};
  g.has_model_path = true;
  return g;
}

// ResNet-50 v1.5 op mix (Conv 53, Gemm 1): MIGraphX 3.6x HIP on Strix Halo.
static GraphSummary cnn() {
  return graph({{"Conv", 53}, {"Relu", 49}, {"Add", 16}, {"Gemm", 1}});
}

static void testParseGpuBackend() {
  CHECK(parse_gpu_backend("hip") == GpuBackend::Hip, "hip");
  CHECK(parse_gpu_backend("migraphx") == GpuBackend::MIGraphX, "migraphx");
  CHECK(parse_gpu_backend("auto") == GpuBackend::Auto, "auto");
  // Values are exact: a typo must fail session creation, not pick a default.
  CHECK(!parse_gpu_backend(""), "empty is invalid");
  CHECK(!parse_gpu_backend("MIGraphX"), "case-sensitive");
  CHECK(!parse_gpu_backend("mgx"), "unknown value");
  for (auto b : {GpuBackend::Hip, GpuBackend::MIGraphX, GpuBackend::Auto})
    CHECK(parse_gpu_backend(to_string(b)) == b, "to_string round-trips");
}

static void testStaticCnnIsEligible() {
  const auto e = migraphx_eligibility(cnn());
  CHECK(e.eligible, "static CNN from a file is eligible");
  CHECK(e.reason.empty(), "no reason when eligible");
}

static void testRejections() {
  auto g = cnn();
  g.has_model_path = false;
  auto e = migraphx_eligibility(g);
  CHECK(!e.eligible && e.reason.find("model file path") != std::string::npos,
        "in-memory model is rejected: the plugin parses the file");

  g = cnn();
  g.static_inputs = false;
  CHECK(!migraphx_eligibility(g).eligible, "symbolic input dim is rejected");

  g = cnn();
  g.static_outputs = false;
  CHECK(!migraphx_eligibility(g).eligible, "run-time output shape is rejected");

  for (const char *op : {"GroupQueryAttention", "PagedAttention",
                         "SparseAttention", "LSTM", "GRU", "RNN"}) {
    g = cnn();
    g.op_counts[op] = 1;
    e = migraphx_eligibility(g);
    CHECK(!e.eligible && e.reason.find(op) != std::string::npos,
          "stateful op is rejected and named");
  }

  g = cnn();
  g.input_names.push_back("past_key_values.0.key");
  e = migraphx_eligibility(g);
  CHECK(!e.eligible &&
            e.reason.find("past_key_values.0.key") != std::string::npos,
        "KV-cache input is rejected and named");

  // Only the "past_" prefix marks a KV cache.
  g = cnn();
  g.input_names.push_back("input_past_frame");
  CHECK(migraphx_eligibility(g).eligible, "'past_' elsewhere is allowed");
}

static bool order_is(const BackendPlan &p, std::vector<GpuBackend> want) {
  return p.order == want;
}

// Policy v3 on the op mixes of models measured on Strix Halo.
static void testPolicyV3() {
  const auto H = GpuBackend::Hip, M = GpuBackend::MIGraphX;
  const auto A = GpuBackend::Auto;

  auto p = plan_backends(A, cnn(), false);
  CHECK(order_is(p, {M, H}) && p.rule == "default",
        "CNN (ResNet-50 mix): MIGraphX first, HIP fallback");

  // Swin-tiny (Conv 1, MatMul 27, Gemm 49): MIGraphX measured 1.36x faster.
  p = plan_backends(A,
                    graph({{"Conv", 1},
                           {"MatMul", 27},
                           {"Gemm", 49},
                           {"LayerNormalization", 25}}),
                    false);
  CHECK(order_is(p, {M, H}) && p.rule == "default",
        "vision transformer: MIGraphX first");

  // CenterPoint has GridSample and runs 3.3x faster on MIGraphX; v2's
  // GridSample rule is gone.
  p = plan_backends(A, graph({{"Conv", 124}, {"MatMul", 4}, {"GridSample", 3}}),
                    false);
  CHECK(order_is(p, {M, H}) && p.rule == "default",
        "GridSample graph: MIGraphX first");

  // Quantized graphs stay HIP first, also when convolutions dominate.
  p = plan_backends(
      A,
      graph({{"Conv", 26}, {"QuantizeLinear", 30}, {"DequantizeLinear", 30}}),
      false);
  CHECK(order_is(p, {H, M}) && p.rule == "quantized",
        "quantized graph: HIP first, MIGraphX fallback");
  p = plan_backends(A, graph({{"MatMulNBits", 32}}), false);
  CHECK(order_is(p, {H, M}) && p.rule == "quantized",
        "MatMulNBits counts as quantized");

  // Weights above 1 GiB: HIP only, no MIGraphX fallback
  // (swinv2-base-8x2048x3072, 2254 MiB, was killed by MIGraphX's
  // save-on-failure). HRNetV2-W64 (488 MiB) stays MIGraphX first. The size
  // rule wins over the quantized rule, whose fallback would try MIGraphX.
  auto big = graph({{"MatMul", 200}, {"Softmax", 24}});
  big.weight_bytes = uint64_t{2254} << 20;
  p = plan_backends(A, big, false);
  CHECK(order_is(p, {H}) && p.rule == "large-weights",
        "2254 MiB of weights: HIP only");
  auto mid = cnn();
  mid.weight_bytes = uint64_t{488} << 20;
  CHECK(plan_backends(A, mid, false).rule == "default",
        "488 MiB of weights: MIGraphX first");
  mid.weight_bytes = uint64_t{1} << 30;
  CHECK(plan_backends(A, mid, false).rule == "default",
        "exactly 1 GiB of weights: MIGraphX first");
  mid.weight_bytes = (uint64_t{1} << 30) + 1;
  CHECK(plan_backends(A, mid, false).rule == "large-weights",
        "1 GiB + 1 byte of weights: HIP only");
  big.op_counts["DequantizeLinear"] = 1;
  p = plan_backends(A, big, false);
  CHECK(order_is(p, {H}) && p.rule == "large-weights",
        "size rule is checked before the quantized rule");

  // No convolution at all (Elu/Add graph): MIGraphX first.
  p = plan_backends(A, graph({{"Add", 1}, {"Elu", 2}}), false);
  CHECK(order_is(p, {M, H}) && p.rule == "default", "no conv: MIGraphX first");

  // Ineligible graphs never try MIGraphX.
  auto g = cnn();
  g.static_inputs = false;
  p = plan_backends(A, g, false);
  CHECK(order_is(p, {H}) && p.rule == "migraphx-ineligible" &&
            p.reason.find("dynamic") != std::string::npos,
        "ineligible CNN: HIP only, reason kept");

  // EPContext export needs HIP.
  p = plan_backends(A, cnn(), true);
  CHECK(order_is(p, {H}) && p.rule == "ep-context", "EPContext: HIP only");

  // Explicit requests bypass the rules (and eligibility).
  CHECK(order_is(plan_backends(H, cnn(), false), {H}), "hip forced");
  CHECK(order_is(plan_backends(M, g, false), {M}),
        "migraphx forced even when ineligible (EP reports why)");
}

int main() {
  testParseGpuBackend();
  testStaticCnnIsEligible();
  testRejections();
  testPolicyV3();
  if (failures) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  std::printf("backend routing: all tests passed\n");
  return 0;
}

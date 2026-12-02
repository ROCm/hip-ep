/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "./backend-routing.hpp"

#include <algorithm>
#include <array>

namespace morphizen {

std::optional<GpuBackend> parse_gpu_backend(const std::string &value) {
  if (value == "hip")
    return GpuBackend::Hip;
  if (value == "migraphx")
    return GpuBackend::MIGraphX;
  if (value == "auto")
    return GpuBackend::Auto;
  return std::nullopt;
}

const char *to_string(GpuBackend backend) {
  switch (backend) {
  case GpuBackend::Hip:
    return "hip";
  case GpuBackend::MIGraphX:
    return "migraphx";
  case GpuBackend::Auto:
    return "auto";
  }
  return "unknown";
}

Eligibility migraphx_eligibility(const GraphSummary &graph) {
  if (!graph.has_model_path)
    return {false, "the session was created from memory; the MIGraphX "
                   "backend needs the model file path"};
  if (!graph.static_inputs)
    return {false, "a graph input has a dynamic or symbolic dimension"};
  if (!graph.static_outputs)
    return {false, "a graph output shape is only known at run time"};

  // State that must persist across runs stays with one backend (the HIP
  // runtime owns KV caches today).
  static constexpr std::array<const char *, 6> kStatefulOps = {
      "GroupQueryAttention",
      "PagedAttention",
      "SparseAttention",
      "LSTM",
      "GRU",
      "RNN"};
  for (const char *op : kStatefulOps) {
    if (graph.count(op) > 0)
      return {false, std::string("graph contains stateful op ") + op};
  }
  for (const auto &name : graph.input_names) {
    if (name.rfind("past_", 0) == 0)
      return {false, "graph input '" + name + "' looks like a KV cache"};
  }
  return {};
}

namespace {

size_t count_any(const GraphSummary &g,
                 std::initializer_list<const char *> ops) {
  size_t n = 0;
  for (const char *op : ops)
    n += g.count(op);
  return n;
}

// Quantized graphs: MIGraphX INT8 accuracy against ORT CPU is not validated
// (SqueezeNet INT8 cosine 0.955, 13/16 top-1 on gfx1151), HIP matched CPU.
bool is_quantized(const GraphSummary &g) {
  return count_any(g, {"QuantizeLinear", "DequantizeLinear",
                       "DynamicQuantizeLinear", "QLinearConv", "QLinearMatMul",
                       "MatMulInteger", "ConvInteger", "MatMulNBits"}) > 0;
}

bool has_large_weights(const GraphSummary &g) {
  return g.weight_bytes > kLargeWeightBytes;
}

bool always(const GraphSummary &) { return true; }

struct Rule {
  const char *name;
  bool (*applies)(const GraphSummary &);
  GpuBackend first;
  bool fallback; // try the other backend when the first one fails
  const char *reason;
};

// Policy v3, first match wins. Add a rule by adding a row; bump
// kRoutingPolicyVersion and cover it in test_backend_routing.cpp.
//
// Evidence (Strix Halo gfx1151, Windows and Linux, equal accuracy against ORT
// CPU): MIGraphX was faster on every CNN (2x-5x), every transformer-style
// graph (CLIP 1.15x, SAM2 1.3x-2.5x, DETR/Swin 1.4x-2.7x) and CenterPoint
// (3.3x); HIP was faster only on simplebev (MIGraphX 0.6x). Cost: MIGraphX
// session creation takes longer (10-95 s against 2-22 s), and a graph
// MIGraphX cannot compile can spend 30-40 min failing before HIP takes it.
constexpr Rule kAutoRules[] = {
    {"large-weights", has_large_weights, GpuBackend::Hip, false,
     "weights above 1 GiB; a failed MIGraphX compile can exhaust host memory"},
    {"quantized", is_quantized, GpuBackend::Hip, true,
     "quantized ops; MIGraphX INT8 accuracy not validated"},
    {"default", always, GpuBackend::MIGraphX, true,
     "MIGraphX measured faster on non-quantized graphs"},
};

} // namespace

BackendPlan plan_backends(GpuBackend requested, const GraphSummary &graph,
                          bool ep_context) {
  if (requested == GpuBackend::Hip)
    return {{GpuBackend::Hip}, "requested", "gpu_backend=hip"};
  if (requested == GpuBackend::MIGraphX)
    return {{GpuBackend::MIGraphX}, "requested", "gpu_backend=migraphx"};

  const auto eligibility = migraphx_eligibility(graph);
  if (!eligibility.eligible)
    return {{GpuBackend::Hip},
            "migraphx-ineligible",
            "MIGraphX ineligible: " + eligibility.reason};
  if (ep_context)
    return {{GpuBackend::Hip},
            "ep-context",
            "ep.context_enable=1 needs the HIP backend"};
  for (const Rule &rule : kAutoRules) {
    if (!rule.applies(graph))
      continue;
    BackendPlan plan{{rule.first}, rule.name, rule.reason};
    if (rule.fallback)
      plan.order.push_back(rule.first == GpuBackend::Hip ? GpuBackend::MIGraphX
                                                         : GpuBackend::Hip);
    return plan;
  }
  return {{GpuBackend::Hip}, "none", "no rule matched"}; // unreachable
}

} // namespace morphizen

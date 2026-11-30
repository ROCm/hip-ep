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

// Ops whose graphs measured slower on MIGraphX than on HIP (simplebev with
// GridSample: 0.52x on Strix Halo).
bool has_hip_preferred_op(const GraphSummary &g) {
  return count_any(g, {"GridSample"}) > 0;
}

// Convolutions at least as frequent as matrix multiplies: ResNet, MobileNet,
// EfficientNet, SqueezeNet, SSD, YOLO, BEVFormer backbone, DeepLab (MIGraphX
// 1.0x-5.2x faster, cosine 1.000000 fp32 / >= 0.9999 fp16 on Strix Halo).
// Transformer-style graphs (Swin, DETR) stay HIP-first: three of them failed
// to compile in MIGraphX, one only after ~30 minutes.
bool is_convolution_dominated(const GraphSummary &g) {
  const size_t conv = count_any(g, {"Conv", "ConvTranspose"});
  const size_t matmul = count_any(g, {"MatMul", "Gemm", "Einsum"});
  return conv > 0 && conv >= matmul;
}

bool always(const GraphSummary &) { return true; }

struct Rule {
  const char *name;
  bool (*applies)(const GraphSummary &);
  GpuBackend first;
  GpuBackend second;
  const char *reason;
};

// Policy v2, first match wins. Add a rule by adding a row; bump
// kRoutingPolicyVersion and cover it in test_backend_routing.cpp.
constexpr Rule kAutoRules[] = {
    {"quantized", is_quantized, GpuBackend::Hip, GpuBackend::MIGraphX,
     "quantized ops; MIGraphX INT8 accuracy not validated"},
    {"hip-preferred-op", has_hip_preferred_op, GpuBackend::Hip,
     GpuBackend::MIGraphX, "contains an op measured slower on MIGraphX"},
    {"convolution-dominated", is_convolution_dominated, GpuBackend::MIGraphX,
     GpuBackend::Hip, "convolution-dominated graph"},
    {"default", always, GpuBackend::Hip, GpuBackend::MIGraphX,
     "no rule prefers MIGraphX"},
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
    if (rule.applies(graph))
      return {{rule.first, rule.second}, rule.name, rule.reason};
  }
  return {{GpuBackend::Hip}, "none", "no rule matched"}; // unreachable
}

} // namespace morphizen

/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once
// Whole-graph backend selection between the HIP compiler and the MIGraphX
// library (docs/design/migraphx-backend.md). Pure logic with no ORT or HIP
// dependency, so it is unit-tested without a GPU.
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace morphizen {

// Provider option "gpu_backend".
enum class GpuBackend { Hip, MIGraphX, Auto };

inline constexpr const char *kGpuBackendOption = "gpu_backend";

// Bumped whenever the automatic choice changes, so a logged decision can be
// reproduced. A rule table (backend-routing.cpp) orders the eligible
// backends per graph class; the first backend that compiles the whole graph
// wins. v3: quantized graphs try HIP first, every other eligible graph
// MIGraphX first (v2 sent only convolution-dominated graphs to MIGraphX), and
// graphs with more than kLargeWeightBytes of weights HIP only.
inline constexpr int kRoutingPolicyVersion = 3;

// Weights above this size go to HIP only: when a MIGraphX compile pass fails,
// MIGraphX saves the whole program, weights included, before throwing, and on
// swinv2-base-8x2048x3072 (2.2 GiB of weights) that save exhausted 30 GB and
// 62 GB Linux hosts (process killed, no fallback). The largest model measured
// faster on MIGraphX had 0.5 GiB of weights.
inline constexpr uint64_t kLargeWeightBytes = uint64_t{1} << 30;

// Accepts "hip", "migraphx" and "auto"; anything else is nullopt.
std::optional<GpuBackend> parse_gpu_backend(const std::string &value);
const char *to_string(GpuBackend backend);

// What routing needs to know about the ORT graph.
struct GraphSummary {
  // Node count per ONNX op type (top-level graph).
  std::map<std::string, size_t> op_counts;
  std::vector<std::string> input_names;
  bool has_model_path = false;
  // Every graph input/output is a tensor whose dims are all known.
  bool static_inputs = true;
  bool static_outputs = true;
  // Total size of the constant initializers (weights), from their shapes and
  // element types; external data is not read.
  uint64_t weight_bytes = 0;

  size_t count(const char *op) const {
    auto it = op_counts.find(op);
    return it == op_counts.end() ? 0 : it->second;
  }
};

struct Eligibility {
  bool eligible = true;
  std::string reason; // why not, when !eligible
};

// MIGraphX eligibility: the model file must be on disk (the plugin parses
// it), every input and output shape must be static (no in-graph output
// allocation), and the graph must not carry KV-cache or recurrent state.
Eligibility migraphx_eligibility(const GraphSummary &graph);

// Ordered backends to try for one session; the EP takes the first that
// compiles the whole graph.
struct BackendPlan {
  std::vector<GpuBackend> order; // Hip / MIGraphX only
  std::string rule;              // rule that produced the order
  std::string reason;            // why, including ineligibility
};

// `requested` is the gpu_backend option. hip/migraphx force one backend;
// auto applies the policy rules. `ep_context` (ep.context_enable=1) removes
// MIGraphX, which cannot export an EPContext model.
BackendPlan plan_backends(GpuBackend requested, const GraphSummary &graph,
                          bool ep_context);

} // namespace morphizen

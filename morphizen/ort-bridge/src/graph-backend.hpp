/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once
// Whole-graph execution backends inside hip-ep and the contract GetCapability
// and Compile use to drive them (docs/design/migraphx-backend.md section 4).
#include "./api-ptrs.hpp"
#include "./backend-routing.hpp"
#include "./migraphx-backend.hpp"
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace morphizen {

struct OrtGraphWrapper;

// Graph facts gathered once per GetCapability call and shared by routing and
// every backend.
struct RoutingGraph {
  GraphSummary summary;
  std::string model_path;
  std::vector<std::string> input_names;
  std::vector<std::vector<int64_t>> input_dims; // static inputs only
  std::vector<std::string> output_names;
  std::vector<std::vector<int64_t>> output_dims; // static outputs only
};

RoutingGraph summarize_graph(const OrtGraphWrapper &graph);

// Logs once per compiled graph, at ORT INFO level, which backend ran and
// where the input tensors live, e.g.
//   hip-ep run backend=migraphx node=<fused node> inputs=1 memory=[GPU:0 ...]
// so a run can be proven to execute on the GPU rather than inferred from
// accuracy (an unclaimed graph would run on ORT's CPU EP instead).
void log_first_run(std::atomic<bool> &logged, OrtKernelContext *context,
                   const char *backend, const std::string &node_name);

// One backend that compiles and runs a whole graph. GetCapability tries the
// backends in plan order (plan_backends); the first whose claim() succeeds
// owns the session's graph and receives the matching Compile call. A backend
// keeps its compiled state between claim() and compile(), and across repeated
// GetCapability calls; the EP calls reset() on every backend that did not
// claim the graph.
//
// Adding a backend: a GpuBackend value, an implementation of this interface,
// and its registration in MorphiZenEP's constructor.
class GraphBackend {
public:
  virtual ~GraphBackend() = default;
  virtual GpuBackend id() const = 0;

  // Why this backend cannot run the graph; empty when it may try. Cheap: no
  // compilation.
  virtual std::string analyze(const RoutingGraph &graph) const = 0;

  // Compiles the whole graph and adds its nodes to `support`. Returns a status
  // only for hard errors (ORT API failures); a graph the backend cannot
  // compile sets `why_not` and leaves `claimed` false, so the next backend in
  // the plan can try.
  virtual OrtStatus *claim(OrtGraphWrapper &graph, const RoutingGraph &facts,
                           OrtEpGraphSupportInfo &support, bool &claimed,
                           std::string &why_not) = 0;

  // ORT Compile for the nodes claimed above.
  virtual OrtStatus *compile(const OrtGraph **graphs,
                             const OrtNode **fused_nodes, size_t count,
                             OrtNodeComputeInfo **node_compute_infos,
                             OrtNode **ep_context_nodes) = 0;

  virtual void reset() = 0;
};

// MIGraphX library backend: parses the model file through the hipep_migraphx
// plugin (MigraphxProgram) and runs it as one fused node.
class MigraphxGraphBackend : public GraphBackend, ApiPtrs {
public:
  MigraphxGraphBackend(ApiPtrs apis, bool ep_context)
      : ApiPtrs(apis), ep_context_(ep_context) {}

  GpuBackend id() const override { return GpuBackend::MIGraphX; }
  std::string analyze(const RoutingGraph &graph) const override;
  OrtStatus *claim(OrtGraphWrapper &graph, const RoutingGraph &facts,
                   OrtEpGraphSupportInfo &support, bool &claimed,
                   std::string &why_not) override;
  OrtStatus *compile(const OrtGraph **graphs, const OrtNode **fused_nodes,
                     size_t count, OrtNodeComputeInfo **node_compute_infos,
                     OrtNode **ep_context_nodes) override;
  void reset() override { program_.reset(); }

private:
  bool ep_context_;
  std::shared_ptr<MigraphxProgram> program_;
  // Graph output names in graph order, matching the program outputs.
  std::vector<std::string> output_names_;
};

} // namespace morphizen

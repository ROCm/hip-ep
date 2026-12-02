/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "./graph-backend.hpp"
#include "./morphizen-ep.hpp"
#include "./ort-api-version.hpp"
#include "./ort-graph-wrapper.hpp"
#include <algorithm>
#include <filesystem>
#include <functional>
#include <optional>
#include <stdexcept>

namespace morphizen {

namespace {
// Bits per element, for sizing weights without reading them.
uint64_t element_bits(ONNXTensorElementDataType type) {
  switch (type) {
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4:
    return 4;
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ:
    return 8;
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
    return 16;
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX64:
    return 64;
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX128:
    return 128;
  default: // float, int32, uint32, string pointers
    return 32;
  }
}
} // namespace

RoutingGraph summarize_graph(const OrtGraphWrapper &graph_viewer) {
  Ort::ConstGraph graph{&graph_viewer.get()};
  RoutingGraph out;
  const std::filesystem::path model_path{graph.GetModelPath()};
  out.model_path = model_path.u8string();
  out.summary.has_model_path = !model_path.empty();
  // Count ops inside Loop/If/Scan bodies too: an LSTM in a Loop body must
  // still make the graph ineligible for MIGraphX.
  std::function<void(const Ort::ConstGraph &)> count_ops =
      [&](const Ort::ConstGraph &g) {
        for (const auto &node : g.GetNodes()) {
          ++out.summary.op_counts[node.GetOperatorType()];
          for (const auto &sub : node.GetSubgraphs())
            count_ops(sub.sub_graph);
        }
      };
  count_ops(graph);
  // Static shape of each tensor; nullopt when not a tensor or a dim is unknown.
  auto static_shape =
      [](const Ort::ConstValueInfo &vi) -> std::optional<std::vector<int64_t>> {
    auto type_info = vi.TypeInfo();
    if (type_info.GetONNXType() != ONNX_TYPE_TENSOR)
      return std::nullopt;
    auto shape = type_info.GetTensorTypeAndShapeInfo().GetShape();
    if (std::any_of(shape.begin(), shape.end(),
                    [](int64_t d) { return d < 0; }))
      return std::nullopt;
    return shape;
  };
  for (const auto &vi : graph.GetInputs()) {
    if (vi.IsConstantInitializer())
      continue;
    out.input_names.push_back(vi.GetName());
    if (auto shape = static_shape(vi))
      out.input_dims.push_back(*shape);
    else
      out.summary.static_inputs = false;
  }
  out.summary.input_names = out.input_names;
  for (const auto &vi : graph.GetInitializers()) {
    auto type_info = vi.TypeInfo();
    if (type_info.GetONNXType() != ONNX_TYPE_TENSOR)
      continue;
    auto info = type_info.GetTensorTypeAndShapeInfo();
    out.summary.weight_bytes +=
        element_bits(info.GetElementType()) * info.GetElementCount() / 8;
  }
  for (const auto &vi : graph.GetOutputs()) {
    out.output_names.push_back(vi.GetName());
    if (auto shape = static_shape(vi))
      out.output_dims.push_back(*shape);
    else
      out.summary.static_outputs = false;
  }
  return out;
}

void log_first_run(std::atomic<bool> &logged, OrtKernelContext *context,
                   const char *backend, const std::string &node_name) {
  if (logged.exchange(true))
    return;
  Ort::KernelContext ctx{context};
  std::string memory;
  for (size_t i = 0; i < ctx.GetInputCount(); ++i) {
    auto info = ctx.GetInput(i).GetTensorMemoryInfo();
    const auto type = info.GetDeviceType();
    memory += std::string(i ? " " : "") +
              (type == OrtMemoryInfoDeviceType_GPU   ? "GPU"
               : type == OrtMemoryInfoDeviceType_CPU ? "CPU"
                                                     : "OTHER") +
              ":" + std::to_string(info.GetDeviceId()) + "(" +
              info.GetAllocatorName() + ")";
  }
  const std::string msg = std::string("hip-ep run backend=") + backend +
                          " node=" + node_name +
                          " inputs=" + std::to_string(ctx.GetInputCount()) +
                          " memory=[" + memory + "]";
  const OrtApi &api = Ort::GetApi();
  const OrtLogger *logger = nullptr;
  if (OrtStatus *st = api.KernelContext_GetLogger(context, &logger)) {
    api.ReleaseStatus(st);
    return;
  }
  if (OrtStatus *st =
          api.Logger_LogMessage(logger, ORT_LOGGING_LEVEL_INFO, msg.c_str(),
                                ORT_FILE, __LINE__, __FUNCTION__))
    api.ReleaseStatus(st);
}

std::string MigraphxGraphBackend::analyze(const RoutingGraph &graph) const {
  return migraphx_eligibility(graph.summary).reason;
}

OrtStatus *MigraphxGraphBackend::claim(OrtGraphWrapper &graph_viewer,
                                       const RoutingGraph &graph,
                                       OrtEpGraphSupportInfo &support,
                                       bool &claimed, std::string &why_not) {
  // ORT may call GetCapability more than once per session; compile once.
  if (!program_ || program_->model_path() != graph.model_path ||
      program_->input_names() != graph.input_names ||
      program_->input_dims() != graph.input_dims) {
    std::string error;
    program_ = MigraphxProgram::compile(graph.model_path, graph.input_names,
                                        graph.input_dims, error);
    if (!program_) {
      why_not = "unavailable: " + error;
      return nullptr;
    }
  }
  if (program_->output_dims().size() != graph.output_names.size()) {
    why_not = "program has " + std::to_string(program_->output_dims().size()) +
              " outputs, graph has " +
              std::to_string(graph.output_names.size());
    program_.reset();
    return nullptr;
  }
  // Eligible graphs have static outputs; ORT allocates them with these dims.
  for (size_t j = 0; j < graph.output_dims.size(); ++j) {
    if (program_->output_dims()[j] != graph.output_dims[j]) {
      why_not = "program output '" + graph.output_names[j] +
                "' shape differs from the graph's";
      program_.reset();
      return nullptr;
    }
  }
  output_names_ = graph.output_names;

  OrtNodeFusionOptions node_fusion_options = {};
  node_fusion_options.ort_version_supported = NegotiatedOrtApiVersion();
  // MIGraphX reads the weights from the model file itself.
  node_fusion_options.drop_constant_initializers = true;
  auto nodes = graph_viewer.nodes();
  auto *status = ep_api.EpGraphSupportInfo_AddNodesToFuse(
      &support, nodes.data(), nodes.size(), &node_fusion_options);
  if (status != nullptr) {
    program_.reset();
    return status;
  }
  claimed = true;
  return nullptr;
}

OrtStatus *MigraphxGraphBackend::compile(
    const OrtGraph ** /*graphs*/, const OrtNode **fused_nodes, size_t count,
    OrtNodeComputeInfo **node_compute_infos, OrtNode ** /*ep_context_nodes*/) {
  if (count != 1) {
    return ort_api.CreateStatus(
        ORT_EP_FAIL, "MIGraphX path expects one whole-graph fused node");
  }
  if (ep_context_) {
    return ort_api.CreateStatus(
        ORT_NOT_IMPLEMENTED,
        "ep.context_enable=1 is not supported when hip-ep routes the graph "
        "to the MIGraphX backend; use gpu_backend=hip");
  }
  auto info = std::make_unique<MorphiZenEP_ComputeInfo>();
  info->ort_version_supported = NegotiatedOrtApiVersion();
  info->mgx_program = program_;
  info->node_name = Ort::ConstNode{fused_nodes[0]}.GetName();

  Ort::ConstNode node{fused_nodes[0]};
  const auto &program_inputs = program_->input_names();
  for (const auto &vi : node.GetInputs()) {
    const auto it =
        std::find(program_inputs.begin(), program_inputs.end(), vi.GetName());
    if (it == program_inputs.end()) {
      return ort_api.CreateStatus(ORT_EP_FAIL,
                                  ("MIGraphX: fused-node input '" +
                                   vi.GetName() + "' is not a graph input")
                                      .c_str());
    }
    info->mgx_inputs.push_back(
        static_cast<size_t>(it - program_inputs.begin()));
  }
  for (const auto &vi : node.GetOutputs()) {
    const auto it =
        std::find(output_names_.begin(), output_names_.end(), vi.GetName());
    if (it == output_names_.end()) {
      return ort_api.CreateStatus(ORT_EP_FAIL,
                                  ("MIGraphX: fused-node output '" +
                                   vi.GetName() + "' is not a graph output")
                                      .c_str());
    }
    info->mgx_outputs.push_back(
        static_cast<size_t>(it - output_names_.begin()));
  }

  // The compiled program is shared and stateless across runs.
  info->CreateState = [](OrtNodeComputeInfo *, OrtNodeComputeContext *,
                         void **compute_state) -> OrtStatus * {
    *compute_state = nullptr;
    return nullptr;
  };
  info->ReleaseState = [](OrtNodeComputeInfo *, void *) {};
  info->Compute = [](OrtNodeComputeInfo *this_ptr, void * /*compute_state*/,
                     OrtKernelContext *kernel_context) -> OrtStatus * {
    auto self = static_cast<MorphiZenEP_ComputeInfo *>(this_ptr);
    try {
      auto &program = *self->mgx_program;
      Ort::KernelContext ctx{kernel_context};
      std::vector<void *> inputs(program.input_names().size(), nullptr);
      for (size_t k = 0; k < self->mgx_inputs.size(); ++k) {
        const size_t p = self->mgx_inputs[k];
        auto value = ctx.GetInput(k);
        if (value.GetTensorTypeAndShapeInfo().GetShape() !=
            program.input_dims()[p]) {
          throw std::runtime_error(
              "input '" + program.input_names()[p] +
              "' shape differs from the compiled static shape");
        }
        inputs[p] = const_cast<void *>(value.GetTensorRawData());
      }
      std::vector<void *> outputs(program.output_dims().size(), nullptr);
      for (size_t k = 0; k < self->mgx_outputs.size(); ++k) {
        const size_t j = self->mgx_outputs[k];
        const auto &dims = program.output_dims()[j];
        auto value = ctx.GetOutput(k, dims.data(), dims.size());
        outputs[j] = value.GetTensorMutableRawData();
      }
      program.run(inputs, outputs);
      log_first_run(self->first_run_logged, kernel_context, "migraphx",
                    self->node_name);
      return nullptr;
    } catch (...) {
      return status_from_current_exception(Ort::GetApi(),
                                           "MorphiZenEP::Compute (MIGraphX)");
    }
  };
  node_compute_infos[0] = info.release();
  return nullptr;
}

} // namespace morphizen

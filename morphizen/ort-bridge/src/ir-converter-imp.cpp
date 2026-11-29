/*
 * Copyright (C) 2023 - 2025 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#define MORPHIZEN_USER 1
#include "./ir-converter-imp.hpp"
#include "./ort-graph-wrapper.hpp"
#include <filesystem>
#include <fstream>
#include <glog/logging.h>
#include <limits>
#include <morphizen-utils/morphizen-utils.hpp>
#include <morphizen/graph.hpp>
#include <morphizen/morphizen-ort-api-ext.hpp>
#include <morphizen/node_attr.hpp>
#include <string_view>
#include <unordered_set>
DEF_ENV_PARAM(MORPHIZEN_DEBUG_IR_CONVERTER, "0")
DEF_ENV_PARAM_2(MORPHIZEN_DEBUG_IR_CONVERTER_OUTPUT_FILE,
                "MorphiZen-EP-IR-Converter.onnx", std::string)
#define MY_LOG(n) LOG_IF(INFO, ENV_PARAM(MORPHIZEN_DEBUG_IR_CONVERTER) >= n)
namespace morphizen {

// Constructor definition
IRConverterImp::IRConverterImp(const ApiPtrs &api_ptrs, const OrtGraph &graph,
                               const IRConverterConfig &config)
    : ApiPtrs(api_ptrs), graph_(*this, graph), config_(config) {}

ModelUniquePtr IRConverterImp::to_onnx_model(const ApiPtrs &api_ptrs,
                                             const OrtGraph &graph,
                                             const IRConverterConfig &config) {
  // Forward call to instance method
  const ORTCHAR_T *api_model_path = nullptr;
  api_ptrs.throw_if_error(
      api_ptrs.ort_api.Graph_GetModelPath(&graph, &api_model_path));
  auto model_path = std::filesystem::path(api_model_path);
  MY_LOG(1) << "Converting ORT graph to ONNX model at: " << model_path;
  auto opset_imports = std::vector<std::pair<std::string, int64_t>>();
  auto graph_wrapper = OrtGraphWrapper(api_ptrs, graph);
  for (const auto &[domain, version] : graph_wrapper.guess_opset()) {
    opset_imports.emplace_back(domain, (int64_t)version);
    MY_LOG(3) << "Add opset: " << domain << " with version: " << version;
  }
  // Use MORPHIZEN_ORT_API for model creation
  auto model = ModelUniquePtr(
      MORPHIZEN_ORT_API(create_empty_model)(model_path, opset_imports),
      [](onnxruntime::Model *model) {
        MORPHIZEN_ORT_API(model_delete)(model);
      });
  IRConverterImp converter(api_ptrs, graph, config);
  converter.throw_if_error(converter.convert_to_model(*model.get()));
  return model;
}

OrtStatus *IRConverterImp::convert_to_model(morphizen::Model &model) const {
  MY_LOG(1) << "graph name =" << graph_.name();
  auto &main_graph = MORPHIZEN_ORT_API(model_main_graph)(model);

  throw_if_error(convert_metadata(main_graph, model));
  throw_if_error(convert_graph(main_graph));
  // Top-level graph drives its own resolve(true); sub graphs are
  // resolved by the backend when graph_add_node consumes their
  // attr_proto_new_graph attribute.
  morphizen_cxx::GraphRef(main_graph).resolve(true);

  // Serialize dim_params as model metadata for the level-1 pass.
  // Format: "name1:p0,p1;name2:p0,p1,p2;..." (parsed by parse_dim_params_map)
  if (!dim_params_map_.empty()) {
    std::string encoded;
    for (const auto &[name, params] : dim_params_map_) {
      if (!encoded.empty())
        encoded += ';';
      encoded += name + ':';
      for (size_t i = 0; i < params.size(); ++i) {
        if (i > 0)
          encoded += ',';
        encoded += params[i];
      }
    }
    MORPHIZEN_ORT_API(model_set_meta_data)(model, "dim_params_map", encoded);
  }

  // Save converted model to file for debugging if enabled
  save_model_for_debugging(model);

  return nullptr;
}
OrtStatus *IRConverterImp::convert_metadata(morphizen::Graph & /*graph*/,
                                            morphizen::Model &model) const {
  Ort::AllocatorWithDefaultOptions allocator;
  auto metadata = graph_.get_model_metadata();
  auto customized_keys = metadata.GetCustomMetadataMapKeysAllocated(allocator);
  for (auto &key : customized_keys) {
    auto value =
        metadata.LookupCustomMetadataMapAllocated(key.get(), allocator);
    auto cxx_key = std::string(key.get());
    auto cxx_value = std::string(value.get());
    MORPHIZEN_ORT_API(model_set_meta_data)(model, cxx_key, cxx_value);
  }
  return nullptr;
}

void IRConverterImp::save_model_for_debugging(
    const morphizen::Model &model) const {
  // Save converted model to file if debug level > 4 and output file is
  // specified
  if (ENV_PARAM(MORPHIZEN_DEBUG_IR_CONVERTER) > 4) {
    std::string output_file =
        ENV_PARAM(MORPHIZEN_DEBUG_IR_CONVERTER_OUTPUT_FILE);
    if (!output_file.empty()) {
      MY_LOG(4) << "Saving converted ONNX model to: " << output_file;
      auto &main_graph = MORPHIZEN_ORT_API(model_main_graph)(
          const_cast<morphizen::Model &>(model));
      morphizen_cxx::GraphConstRef(main_graph)
          .save(output_file, output_file + ".dat",
                std::numeric_limits<size_t>::max());
    } else {
      MY_LOG(4)
          << "Debug level > 4 but no output file specified. Set "
             "MORPHIZEN_DEBUG_IR_CONVERTER_OUTPUT_FILE to save the model.";
    }
  }
}

OrtStatus *IRConverterImp::convert_graph(morphizen::Graph &graph) const {
  MY_LOG(2) << "Converting ORT graph '" << graph_.name() << "' to ONNX graph";
  // Set basic graph properties
  morphizen_cxx::GraphRef(graph).set_name(graph_.name());
  // throw_if_error(convert_nodes(graph, graph_proto));
  // - Converting inputs
  throw_if_error(convert_graph_inputs(graph));
  // - Converting initializers
  throw_if_error(convert_graph_initializers(graph));
  // - Converting Nodes
  throw_if_error(convert_graph_nodes(graph));
  // - Converting outputs
  throw_if_error(convert_graph_outputs(graph));
  // Caller drives resolve(true): top-level via convert_to_model, sub
  // graphs by the backend inside graph_add_node.
  MY_LOG(2) << "Graph conversion completed";
  return nullptr;
}

OrtStatus *IRConverterImp::convert_graph_inputs(morphizen::Graph &graph) const {
  MY_LOG(2) << "Converting graph inputs to ONNX format";
  // An initializer whose name is also a graph input is imported below as a
  // constant. Binding it as a function argument first makes
  // add_constant_initialized_tensor reject the name as already in use.
  // IR version 3 lists every initializer this way. From IR version 4 the
  // initializer is only the default of an overridable input, but exporters
  // routinely list all weights as inputs, so they stay constants too and a
  // runtime override of such an input is ignored.
  std::unordered_set<std::string> initializer_names;
  for (const OrtValueInfo *initializer : graph_.initializers()) {
    initializer_names.emplace(Ort::ConstValueInfo(initializer).GetName());
  }
  auto inputs = graph_.inputs();
  auto new_inputs = std::vector<morphizen::NodeArg *>();
  new_inputs.reserve(inputs.size());
  size_t num_skipped = 0;
  for (const OrtValueInfo *input : inputs) {
    auto value_info = Ort::ConstValueInfo(input);
    if (initializer_names.count(value_info.GetName()) != 0) {
      MY_LOG(3) << "Skipping initializer listed as graph input: "
                << value_info.GetName();
      ++num_skipped;
      continue;
    }
    morphizen::NodeArg *node_arg = nullptr;
    throw_if_error(convert_value_info_proto(value_info, graph, &node_arg));
    CHECK(node_arg != nullptr);
    new_inputs.push_back(node_arg);
    MY_LOG(3) << "Added input: " << value_info.GetName();
  }
  morphizen_cxx::GraphRef(graph).set_inputs(new_inputs);
  LOG_IF(WARNING, num_skipped != 0 && graph_.ir_version() >= 4)
      << num_skipped << " initializers are also listed as graph inputs; "
      << "hip-ep treats them as constants and ignores runtime overrides";
  MY_LOG(2) << "Converted " << new_inputs.size() << " inputs";
  return nullptr;
}

OrtStatus *
IRConverterImp::convert_graph_outputs(morphizen::Graph &graph) const {
  MY_LOG(2) << "Converting graph outputs to ONNX format";
  auto outputs = graph_.outputs();
  auto graph_ref = morphizen_cxx::GraphRef(graph);
  const bool omit_producerless =
      config_.omit_producerless_main_graph_outputs && !graph_.is_subgraph();
  auto new_outputs = std::vector<morphizen::NodeArg *>();
  new_outputs.reserve(outputs.size());
  for (const OrtValueInfo *output : outputs) {
    auto value_info = Ort::ConstValueInfo(output);
    // ORT serves direct graph input and initializer outputs itself. Leaving
    // them in the compiled return can keep an input live that the fused node
    // does not receive, or reserve an output slot that the node does not own.
    // Nested graph yields belong to their parent op and must stay intact.
    if (omit_producerless && !graph_ref.find_node(value_info.GetName())) {
      MY_LOG(3) << "Leaving producerless output with ORT: "
                << value_info.GetName();
      continue;
    }
    morphizen::NodeArg *node_arg = nullptr;
    throw_if_error(convert_value_info_proto(value_info, graph, &node_arg));
    CHECK(node_arg != nullptr);
    new_outputs.push_back(node_arg);
    MY_LOG(3) << "Added output: " << value_info.GetName();
  }
  graph_ref.set_outputs(new_outputs);
  MY_LOG(2) << "Converted " << new_outputs.size() << " outputs";
  return nullptr;
}

OrtStatus *
IRConverterImp::convert_graph_initializers(morphizen::Graph &graph) const {
  MY_LOG(2) << "Converting graph initializers to ONNX format";

  // Get the model path so we can resolve relative external-data paths
  // returned by OrtApi to absolute paths that downstream passes can fopen.
  const ORTCHAR_T *api_model_path = nullptr;
  throw_if_error(ort_api.Graph_GetModelPath(&graph_.get(), &api_model_path));
  std::filesystem::path model_path = api_model_path
                                         ? std::filesystem::path(api_model_path)
                                         : std::filesystem::path();
  std::filesystem::path model_dir =
      model_path.has_parent_path() ? model_path.parent_path() : model_path;

  // Get initializers from the ORT graph
  auto initializers = graph_.initializers();
  for (const OrtValueInfo *initializer : initializers) {
    // Create ValueInfo wrapper for the initializer
    auto value_info =
        Ort::ConstValueInfo(initializer); // Create ONNX ValueInfoProto

    // Try the file-reference path first: ValueInfo_GetExternalInitializerInfo
    // returns the {file_path, offset, byte_size} triple WITHOUT triggering
    // ORT to mmap the data. Avoiding mmap here is the whole point of this
    // path -- for multi-GB models, mmap pulls the whole external data file
    // into the system page cache, doubling peak memory alongside the
    // hipMalloc'd VRAM blob.
    Ort::ExternalInitializerInfo ext_info{nullptr};
    auto ext_status = value_info.GetExternalInitializerInfo(ext_info);
    if (!ext_status.IsOK()) {
      throw_if_error(ext_status.release());
    }

    morphizen::TensorProto *raw_proto = nullptr;

    if (ext_info && static_cast<size_t>(ext_info.GetByteSize()) >
                        config_.external_data_threshold) {
      // External data above threshold: emit a real file path + file offset
      // into the IR. pass_main / OnnxToHip will fread the data per-tensor
      // into a small staging buffer at upload time.
      auto rel_path_ws = ext_info.GetFilePath();
      std::filesystem::path rel_path(rel_path_ws);
      // The OrtApi guarantees a relative path; we resolve against the model
      // directory to get an absolute path the runtime can fopen without
      // needing to know the model location.
      std::filesystem::path abs_path =
          rel_path.is_absolute() ? rel_path : (model_dir / rel_path);
      std::string abs_path_str = abs_path.u8string();
      int64_t file_offset = ext_info.GetFileOffset();
      size_t byte_size = ext_info.GetByteSize();

      // Need shape + element type, which require the OrtValue. ORT will
      // construct a stub tensor descriptor without materializing the data
      // bytes here, but the call API still expects an OrtValue handle.
      // (Retrieving type info via a separate API would be cleaner; this
      // matches the existing wrapper surface area for now.)
      const OrtValue *ort_value = nullptr;
      throw_if_error(
          ort_api.ValueInfo_GetInitializerValue(value_info, &ort_value));
      if (ort_value == nullptr) {
        throw_error(
            std::string("cannot get OrtValue from OrtValueInfo: name=") +
            value_info.GetName());
      }
      auto tensor_value = Ort::ConstValue(ort_value);
      auto type_info = tensor_value.GetTypeInfo();
      auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
      auto element_type = tensor_info.GetElementType();
      auto shape = tensor_info.GetShape();

      MY_LOG(2) << "Initializer '" << value_info.GetName()
                << "': file-ref path (size=" << byte_size << ", file=\""
                << abs_path_str << "\", offset=" << file_offset << ")";
      raw_proto = MORPHIZEN_ORT_API_EXT(tensor_proto_new_with_external_data)(
          value_info.GetName(), shape, element_type, abs_path_str, byte_size,
          static_cast<size_t>(file_offset));
    } else {
      // No external file info available for this initializer (either it is
      // stored inline in the .onnx, or ORT chose not to expose its file
      // location). Resolve the OrtValue and pick between the legacy
      // no-copy mem-addr path (large tensors -- pointer aliases an OrtValue
      // backing buffer that lives for the session) and the inline copy path
      // (small tensors -- bytes are memcpy'd into the morphizen
      // TensorProto so we don't carry an extra liveness dependency).
      //
      // IMPORTANT: do NOT default to tensor_proto_new_raw_data for large
      // tensors. The morphizen-core wrapper memcpy's `data_size` bytes into
      // the TensorProto, but downstream OnnxToHip emits a DenseElementsAttr
      // pointing into that copy whose lifetime is the MLIRContext --
      // released as soon as compile_mlir() returns. The mem-addr pointer
      // we record into the transfer file would then be dangling by the
      // time pass_main streams it into hipMemcpy.
      const OrtValue *ort_value = nullptr;
      throw_if_error(
          ort_api.ValueInfo_GetInitializerValue(value_info, &ort_value));
      if (ort_value == nullptr) {
        MY_LOG(2) << "Initializer value is null for: " << value_info.GetName();
        throw_error(
            std::string("cannot get OrtValue from OrtValueInfo: name=") +
            value_info.GetName());
      }
      auto tensor_value = Ort::ConstValue(ort_value);
      auto type_info = tensor_value.GetTypeInfo();
      auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
      auto element_type = tensor_info.GetElementType();
      auto shape = tensor_info.GetShape();
      const void *tensor_data = tensor_value.GetTensorRawData();
      size_t data_size = tensor_value.GetTensorSizeInBytes();

      // ONNX packs INT4/UINT4 two values per byte, so `data_size` is
      // ceil(numel/2) while the importers map both to an 8-bit MLIR element
      // type. The inline copy path ends in
      // DenseElementsAttr::getFromRawBuffer, which derives the expected buffer
      // size from that 8-bit type and aborts on the halved buffer. The
      // mem-addr path instead records the true byte count, which is also the
      // signal the packed-nibble lowering keys on, so 4-bit initializers take
      // it regardless of size.
      const bool is_packed_4bit =
          element_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4 ||
          element_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4;

      if (data_size > config_.external_data_threshold || is_packed_4bit) {
        // Large tensor: use the no-copy memory-address mechanism. Encode the
        // raw pointer as an int64 in the external_data offset field with
        // location sentinel "*/_ORT_MEM_ADDR_/*". ORT owns the tensor data
        // for the session lifetime, so the pointer remains valid.
        MY_LOG(2) << "Initializer '" << value_info.GetName()
                  << "': no-copy mem-addr path (size=" << data_size << ")";
        raw_proto = MORPHIZEN_ORT_API_EXT(tensor_proto_new_with_external_data)(
            value_info.GetName(), shape, element_type, "*/_ORT_MEM_ADDR_/*",
            data_size,
            static_cast<int64_t>(reinterpret_cast<uintptr_t>(tensor_data)));
      } else {
        // Small tensor: memcpy the bytes into the morphizen TensorProto so
        // there is no liveness dependency on the OrtValue backing buffer.
        MY_LOG(2) << "Initializer '" << value_info.GetName()
                  << "': copy path (size=" << data_size << ")";
        raw_proto = MORPHIZEN_ORT_API_EXT(tensor_proto_new_raw_data)(
            value_info.GetName(), shape, element_type, tensor_data, data_size);
      }
    }

    morphizen_cxx::GraphRef(graph).add_initialized_tensor(*raw_proto);
    MORPHIZEN_ORT_API(tensor_proto_delete)(raw_proto);
    MY_LOG(3) << "Added initializer: " << value_info.GetName();
  }

  MY_LOG(2) << "Converted " << initializers.size() << " initializers";
  return nullptr;
}
OrtStatus *
IRConverterImp::convert_value_info_proto(const Ort::ConstValueInfo &value_info,
                                         morphizen::Graph &graph,
                                         morphizen::NodeArg **node_arg) const {
  MY_LOG(3) << "Converting ORT ValueInfo to ONNX ValueInfoProto";
  // Get type information and convert it
  auto type_info = value_info.TypeInfo();
  auto shape = std::vector<int64_t>();
  auto name = value_info.GetName();
  int element_type = 0; // Placeholder for element type
  throw_if_error(convert_type_proto(type_info, &element_type, &shape));

  // ORT's GetShape() returns an empty vector for both unranked tensors and
  // rank-0 scalars; HasShape() is the only signal that disambiguates them.
  // Feed nullptr to node_arg_new for unranked, per its contract that
  // "nullptr shape = unknown rank" (mapped to UnrankedTensorType downstream).
  const std::vector<int64_t> *shape_for_api = &shape;
  if (type_info.GetONNXType() == ONNX_TYPE_TENSOR &&
      !type_info.GetTensorTypeAndShapeInfo().HasShape()) {
    shape_for_api = nullptr;
  }

  auto existing_node_arg_opt =
      morphizen_cxx::GraphConstRef(graph).find_node_arg(name);
  if (existing_node_arg_opt.has_value()) {
    *node_arg =
        const_cast<morphizen::NodeArg *>(existing_node_arg_opt.value().ptr());
  } else {
    *node_arg =
        &morphizen::node_arg_new(graph, name, shape_for_api, element_type);
  }

  // Collect ONNX symbolic dimension names (dim_param) for each tensor.
  // Data flow: ORT GetSymbolicDimensions → dim_params_map_ → model metadata
  // "dim_params_map" → level-1 pass builds DimSource entries → custom op
  // resolves dynamic output shapes at runtime from input tensor shapes.
  auto onnx_type = type_info.GetONNXType();
  if (onnx_type == ONNX_TYPE_TENSOR) {
    auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
    auto symbolic_dims = tensor_info.GetSymbolicDimensions();
    std::vector<std::string> dim_params;
    dim_params.reserve(symbolic_dims.size());
    bool has_any = false;
    for (const char *s : symbolic_dims) {
      if (s && s[0] != '\0') {
        dim_params.emplace_back(s);
        has_any = true;
      } else {
        dim_params.emplace_back();
      }
    }
    if (has_any) {
      dim_params_map_[name] = std::move(dim_params);
    }
  }

  return nullptr;
};
OrtStatus *
IRConverterImp::convert_type_proto(const Ort::ConstTypeInfo &type_info,
                                   int *element_type,
                                   std::vector<int64_t> *shape) const {
  MY_LOG(3) << "Converting ORT TypeInfo to ONNX TypeProto";

  try {
    // Get the ONNX type from the type info
    auto onnx_type = type_info.GetONNXType();

    switch (onnx_type) {
    case ONNX_TYPE_TENSOR: {
      MY_LOG(4) << "Converting tensor type";
      auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
      // Set element type
      *element_type = tensor_info.GetElementType();
      // Set shape information
      *shape = tensor_info.GetShape();
      break;
    }

    case ONNX_TYPE_SEQUENCE: {
      MY_LOG(4) << "Converting sequence type";
      return ort_api.CreateStatus(
          ORT_NOT_IMPLEMENTED,
          "Sequence type conversion is not implemented yet.");
    }

    case ONNX_TYPE_MAP: {
      MY_LOG(4) << "Converting map type";
      return ort_api.CreateStatus(
          ORT_NOT_IMPLEMENTED, "Map type conversion is not implemented yet.");
    }

    default:
      MY_LOG(2) << "Unknown or unsupported ONNX type: " << onnx_type;
      return ort_api.CreateStatus(
          ORT_INVALID_ARGUMENT,
          "Unsupported ONNX type encountered during conversion");
    }

    MY_LOG(3) << "TypeProto conversion completed";
    return nullptr;
  } catch (const std::exception &e) {
    return ort_api.CreateStatus(ORT_RUNTIME_EXCEPTION, e.what());
  }
}

static int64_t get_attr_value_int(const OrtApi &ort_api,
                                  const OrtOpAttr *attr) {
  int64_t value = 0;
  size_t out = {};
  Ort::ThrowOnError(ort_api.ReadOpAttr(attr, OrtOpAttrType::ORT_OP_ATTR_INT,
                                       &value, sizeof(value), &out));
  return value;
}
static std::vector<int64_t> get_attr_value_ints(const OrtApi &ort_api,
                                                const OrtOpAttr *attr) {
  int64_t i = {};
  size_t out = {};
  // first call to get the bytes needed
  // 1. A status == nullptr means that ReadOpAttr was successful. A status !=
  // nullptr means failure.
  // 2. The ReadOpAttr function should normally be called twice: once to get the
  // needed buffer size (returns a status != nullptr), and a second time to
  // actually read the ints (returns status == null on success).
  // 3. This code tries a subtle optimization in the first call to ReadOpAttr.
  // It passes in a buffer (&i) of size 1 just in case there is only 1 int. In
  // this case, status == nullptr and we need to return {i}.
  auto status = ort_api.ReadOpAttr(attr, OrtOpAttrType::ORT_OP_ATTR_INTS, &i,
                                   sizeof(i), &out);
  if (status) {
    size_t num_i = out / sizeof(int64_t);
    std::vector<int64_t> ints(num_i, 0);
    Ort::ThrowOnError(ort_api.ReadOpAttr(attr, OrtOpAttrType::ORT_OP_ATTR_INTS,
                                         ints.data(), out, &out));
    return ints;
  } else {
    if (out == 0u) {
      return {};
    }
    return {i};
  }
}
static float get_attr_value_float(const OrtApi &ort_api,
                                  const OrtOpAttr *attr) {
  float value = 0.0f;
  size_t out = {};
  Ort::ThrowOnError(ort_api.ReadOpAttr(attr, OrtOpAttrType::ORT_OP_ATTR_FLOAT,
                                       &value, sizeof(value), &out));
  return value;
}
static std::vector<float> get_attr_value_floats(const OrtApi &ort_api,
                                                const OrtOpAttr *attr) {
  float f = {};
  size_t out = {};
  auto status = ort_api.ReadOpAttr(attr, OrtOpAttrType::ORT_OP_ATTR_FLOATS, &f,
                                   sizeof(f), &out);
  if (status) {
    size_t num_f = out / sizeof(float);
    std::vector<float> floats(num_f, 0.0f);
    Ort::ThrowOnError(ort_api.ReadOpAttr(
        attr, OrtOpAttrType::ORT_OP_ATTR_FLOATS, floats.data(), out, &out));
    return floats;
  } else {
    if (out == 0u) {
      return {};
    }
    return {f};
  }
}
static std::string get_attr_value_string(const OrtApi &ort_api,
                                         const OrtOpAttr *attr) {
  char c = {};
  size_t out = {};
  // first call to get the bytes needed
  auto status =
      ort_api.ReadOpAttr(attr, OrtOpAttrType::ORT_OP_ATTR_STRING, &c, 1, &out);
  if (status) {
    std::string chars(out, '\0');
    Ort::ThrowOnError(ort_api.ReadOpAttr(
        attr, OrtOpAttrType::ORT_OP_ATTR_STRING, chars.data(), out, &out));
    return chars;
  } else {
    return {c};
  }
}
static std::vector<std::string> get_attr_value_strings(const OrtApi &ort_api,
                                                       const OrtOpAttr *attr) {
  char c = {};
  size_t out = {};
  auto status = ort_api.ReadOpAttr(attr, OrtOpAttrType::ORT_OP_ATTR_STRINGS, &c,
                                   sizeof(char), &out);
  if (status) {
    std::vector<char> chars(out, '\0');
    Ort::ThrowOnError(ort_api.ReadOpAttr(
        attr, OrtOpAttrType::ORT_OP_ATTR_STRINGS, chars.data(), out, &out));
    std::vector<std::string> strings;
    char *char_st = chars.data();
    char *char_ed = char_st + out;
    while (char_st < char_ed) {
      strings.emplace_back(char_st);
      while (*char_st != '\0') {
        char_st++;
      }
      char_st++;
    }
    return strings;
  } else {
    if (out == 0u) {
      return {};
    }
    return {std::string{c}};
  }
}

morphizen::AttributeProtoPtr
IRConverterImp::make_subgraph_attribute(morphizen::Graph &parent_graph,
                                        const OrtNode &node,
                                        const std::string &attr_name) const {
  // OpAttr surface exposes name + type for GRAPH attributes but not the
  // embedded sub graph; resolve it via Node_GetSubgraphs.
  const OrtGraph *ort_sub = nullptr;
  for (const auto &p : Ort::ConstNode(&node).GetSubgraphs()) {
    if (p.attr_name == attr_name) {
      ort_sub = p.sub_graph;
      break;
    }
  }
  if (ort_sub == nullptr) {
    throw_if_error(ort_api.CreateStatus(
        ORT_INVALID_ARGUMENT,
        "GRAPH attribute has no matching subgraph from Node_GetSubgraphs"));
  }
  morphizen::Graph &sub =
      MORPHIZEN_ORT_API_EXT(graph_new_subgraph)(parent_graph);
  IRConverterConfig sub_config = config_;
  sub_config.external_data_threshold = std::numeric_limits<size_t>::max();
  IRConverterImp sub_converter(*this, *ort_sub, sub_config);
  sub_converter.throw_if_error(sub_converter.convert_graph(sub));
  return morphizen::AttributeProtoPtr(
      MORPHIZEN_ORT_API_EXT(attr_proto_new_graph)(attr_name, sub));
}

OrtStatus *IRConverterImp::convert_graph_nodes(morphizen::Graph &graph) const {
  MY_LOG(2) << "Converting graph nodes to ONNX format";
  // Get nodes from the ORT graph
  auto nodes = graph_.nodes();

  for (const OrtNode *node : nodes) {
    // Get node information from ORT API
    const char *op_type = nullptr;
    const char *name = nullptr;
    const char *domain = nullptr;
    const char *description = nullptr;
    std::vector<const OrtValueInfo *> inputs = {};
    size_t num_of_inputs = 0;
    throw_if_error(ort_api.Node_GetNumInputs(node, &num_of_inputs));
    inputs.resize(num_of_inputs);
    throw_if_error(ort_api.Node_GetInputs(node, inputs.data(), num_of_inputs));
    std::vector<const OrtValueInfo *> outputs = {};
    size_t num_of_outputs = 0;
    throw_if_error(ort_api.Node_GetNumOutputs(node, &num_of_outputs));
    outputs.resize(num_of_outputs);
    throw_if_error(
        ort_api.Node_GetOutputs(node, outputs.data(), num_of_outputs));
    size_t node_id = 0;
    throw_if_error(ort_api.Node_GetOperatorType(node, &op_type));
    throw_if_error(ort_api.Node_GetName(node, &name));
    // throw_if_error(ort_api.Node_GetDescription(node, &description));
    description = ""; // Default to empty string if not available
    throw_if_error(ort_api.Node_GetDomain(node, &domain));
    throw_if_error(ort_api.Node_GetId(node, &node_id));
    auto node_inputs = std::vector<const morphizen::NodeArg *>();
    node_inputs.reserve(inputs.size());
    for (auto input : inputs) {
      morphizen::NodeArg *node_arg = nullptr;
      if (input != nullptr) { // input == nullptr mean optionsl argument.
        throw_if_error(convert_value_info_proto(Ort::ConstValueInfo(input),
                                                graph, &node_arg));
      }
      node_inputs.push_back(node_arg);
    }
    auto node_outputs = std::vector<const morphizen::NodeArg *>();
    node_outputs.reserve(outputs.size());
    for (auto output : outputs) {
      morphizen::NodeArg *node_arg = nullptr;
      if (output != nullptr) { // output == nullptr mean optionsl argument.
        throw_if_error(convert_value_info_proto(Ort::ConstValueInfo(output),
                                                graph, &node_arg));
      }
      node_outputs.push_back(node_arg);
    }

    morphizen::NodeAttributesBuilder attrs_builder;
    // GRAPH attributes are also exposed by Node_GetSubgraphs. Track names
    // already imported so a body is attached once.
    std::unordered_set<std::string> graph_attr_names;

    std::vector<const OrtOpAttr *> api_node_attributes;
    size_t num_of_attributes = 0;
    throw_if_error(ort_api.Node_GetNumAttributes(node, &num_of_attributes));
    api_node_attributes.resize(num_of_attributes);
    throw_if_error(ort_api.Node_GetAttributes(node, api_node_attributes.data(),
                                              api_node_attributes.size()));

    bool has_coordinate_transformation_mode = false;
    bool has_axis = false;
    for (const OrtOpAttr *attr : api_node_attributes) {
      const char *attr_name = nullptr;
      OrtOpAttrType attr_type = OrtOpAttrType::ORT_OP_ATTR_UNDEFINED;
      throw_if_error(ort_api.OpAttr_GetName(attr, &attr_name));
      throw_if_error(ort_api.OpAttr_GetType(attr, &attr_type));
      if (std::string_view(attr_name) == "coordinate_transformation_mode")
        has_coordinate_transformation_mode = true;
      if (std::string_view(attr_name) == "axis")
        has_axis = true;
      MY_LOG(3) << "Processing attribute: " << attr_name
                << " with type: " << static_cast<int>(attr_type);
      switch (attr_type) {
      case OrtOpAttrType::ORT_OP_ATTR_INT: {
        auto value = get_attr_value_int(ort_api, attr);
        MY_LOG(3) << "Attribute " << attr_name << " is of type INT with value "
                  << value;
        attrs_builder.add(attr_name, value);
        break;
      }
      case OrtOpAttrType::ORT_OP_ATTR_INTS: {
        attrs_builder.add(attr_name, get_attr_value_ints(ort_api, attr));
        break;
      }
      case OrtOpAttrType::ORT_OP_ATTR_FLOAT: {
        auto value = get_attr_value_float(ort_api, attr);
        MY_LOG(3) << "Attribute " << attr_name
                  << " is of type FLOAT with value " << value;
        attrs_builder.add(attr_name, value);
        break;
      }
      case OrtOpAttrType::ORT_OP_ATTR_FLOATS: {
        attrs_builder.add(attr_name, get_attr_value_floats(ort_api, attr));
        break;
      }
      case OrtOpAttrType::ORT_OP_ATTR_STRING: {
        auto value = get_attr_value_string(ort_api, attr);
        MY_LOG(3) << "Attribute " << attr_name
                  << " is of type STRING with value " << value;
        attrs_builder.add(attr_name, value);
        break;
      }
      case OrtOpAttrType::ORT_OP_ATTR_STRINGS: {
        attrs_builder.add(attr_name, get_attr_value_strings(ort_api, attr));
        break;
      }
      case OrtOpAttrType::ORT_OP_ATTR_GRAPH: {
        graph_attr_names.insert(attr_name);
        attrs_builder.add(attr_name,
                          make_subgraph_attribute(graph, *node, attr_name));
        break;
      }
      case OrtOpAttrType::ORT_OP_ATTR_TENSOR: {
        // ONNX ops like Constant and ConstantOfShape carry a `value` TENSOR
        // attribute that is not pre-folded into the graph initializer list.
        // ORT exposes it via OpAttr_GetTensorAttributeAsOrtValue (returns a
        // freshly-created OrtValue we must release).  Mirror the initializer
        // copy path in convert_initializers above: extract shape /
        // element_type / raw bytes, build a morphizen TensorProto, attach it
        // as the attribute, then free both the TensorProto and the OrtValue.
        OrtValue *raw_tensor = nullptr;
        throw_if_error(
            ort_api.OpAttr_GetTensorAttributeAsOrtValue(attr, &raw_tensor));
        Ort::Value tensor_value{raw_tensor}; // takes ownership
        auto type_info = tensor_value.GetTypeInfo();
        auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
        auto element_type = tensor_info.GetElementType();
        auto shape = tensor_info.GetShape();
        const void *tensor_data = tensor_value.GetTensorRawData();
        size_t data_size = tensor_value.GetTensorSizeInBytes();

        morphizen::TensorProto *raw_proto =
            MORPHIZEN_ORT_API_EXT(tensor_proto_new_raw_data)(
                attr_name, shape, element_type, tensor_data, data_size);
        MY_LOG(3) << "Attribute " << attr_name
                  << " is of type TENSOR, shape=" << shape.size()
                  << "D, elem_type=" << element_type << ", size=" << data_size;
        attrs_builder.add(attr_name, *raw_proto);
        MORPHIZEN_ORT_API(tensor_proto_delete)(raw_proto);
        break;
      }
      default: {
        MY_LOG(2) << "Unsupported attribute type: " << attr_type
                  << " for attribute: " << attr_name;
        return ort_api.CreateStatus(
            ORT_INVALID_ARGUMENT,
            "Unsupported attribute type encountered during conversion");
      }
      }
    }

    // Softmax-13 normalizes one axis; older schemas flatten from that axis.
    // Preserve the schema version so the compiler can distinguish them.
    if (std::string_view(op_type) == "Softmax" &&
        (domain == nullptr || domain[0] == '\0' ||
         std::string_view(domain) == "ai.onnx")) {
      int since_version = 0;
      throw_if_error(ort_api.Node_GetSinceVersion(node, &since_version));
      attrs_builder.add("onnx.since_version", int64_t(since_version));
      if (!has_axis)
        attrs_builder.add("axis", int64_t(since_version >= 13 ? -1 : 1));
    }

    // RoiAlign-10 has no coordinate_transformation_mode and samples like
    // output_half_pixel; opset 16 added the attribute with a half_pixel
    // default. Attributes do not carry the opset, so record the older
    // behaviour explicitly.
    if (!has_coordinate_transformation_mode &&
        std::string_view(op_type) == "RoiAlign" &&
        (domain == nullptr || domain[0] == '\0' ||
         std::string_view(domain) == "ai.onnx")) {
      int since_version = 0;
      throw_if_error(ort_api.Node_GetSinceVersion(node, &since_version));
      if (since_version < 16)
        attrs_builder.add("coordinate_transformation_mode",
                          std::string("output_half_pixel"));
    }

    // Node_GetAttributes does not always surface subgraph attributes.
    // Loop / If / Scan bodies are available from Node_GetSubgraphs, which
    // is the API ORT documents for reading them. Without this, onnx.Loop
    // is emitted with zero regions and onnx-loop-outline rejects it.
    auto subgraphs = Ort::ConstNode(node).GetSubgraphs();
    for (const auto &sub : subgraphs) {
      if (!graph_attr_names.insert(sub.attr_name).second)
        continue;
      MY_LOG(3) << "Importing subgraph attribute " << sub.attr_name
                << " from Node_GetSubgraphs";
      attrs_builder.add(sub.attr_name,
                        make_subgraph_attribute(graph, *node, sub.attr_name));
    }

    auto node_attributes = attrs_builder.build();
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4996) // deprecated declaration
#else
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
    morphizen::graph_add_node(graph, name, op_type, description, node_inputs,
                              node_outputs, std::move(node_attributes), domain);
#ifdef _MSC_VER
#pragma warning(pop)
#else
#pragma GCC diagnostic pop
#endif
    MY_LOG(3) << "Added node: " << name << " (op_type: " << op_type << ")";
  }

  MY_LOG(2) << "Converted " << nodes.size() << " nodes";
  return nullptr;
}

} // namespace morphizen

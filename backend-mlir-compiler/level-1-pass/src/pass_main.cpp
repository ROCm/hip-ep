/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "../../common/dynamic_batch.hpp"
#include "MlirCompiler.h"
#include "hip/Compiler/BatchIndependence.h"
#include "hip/Compiler/RocMlir/RocMlirArtifactTarget.h"
#include "hip/debug_log.h"
#include "hip/env.h"

// Morphizen headers
#include "hip/native_artifacts.h"
#include "hip/timing.h"
#include "morphizen/env_config.hpp"
#include "morphizen/morphizen.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <glog/logging.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

// Protobuf
#include "google/protobuf/util/json_util.h"
#include "metadata.pb.h"

using namespace morphizen;
using namespace morphizen_cxx;

DEF_ENV_PARAM(MORPHIZEN_DEBUG_MLIR_BACKEND, "0")
#define MY_LOG(n) LOG_IF(INFO, ENV_PARAM(MORPHIZEN_DEBUG_MLIR_BACKEND) >= n)

// Types are now defined in MlirCompiler.h

using namespace hipdnn::level1pass;

namespace {

// ============================================================================
// Static Helper Functions
// ============================================================================

// Step 2: Get MLIR bytecode from graph
static std::string get_mlir_bytecode(PassContext *ctx, Graph &graph) {
  auto bytecode = GraphConstRef(GraphRef(graph)).save_string();
  if (bytecode->empty()) {
    return "";
  }

  MY_LOG(1) << "MLIR bytecode size: " << bytecode->size() << " bytes";

  // Dump bytecode to file for troubleshooting if env var is set
  if (ENV_PARAM(MORPHIZEN_DEBUG_MLIR_BACKEND) >= 2) {
    auto dump_path = ctx->get_dump_directory() / "mlir_bytecode_dump.mlir";
    MY_LOG(1) << "Dumping MLIR bytecode to " << dump_path;
    CHECK(std::ofstream(dump_path, std::ios::binary)
              .write(bytecode->data(), bytecode->size())
              .good())
        << "Failed to dump MLIR bytecode to " << dump_path;
    MY_LOG(1) << "Dumped MLIR bytecode to " << dump_path;
  }

  return std::string(bytecode->data(), bytecode->size());
}

// Step 3: Compile MLIR bytecode to artifact
static std::optional<CompilationArtifact>
compile_mlir(const std::string &mlir_bytecode, const CompilationConfig &config,
             morphizen::FileSystem *fs) {
  return MlirCompiler::compileFromBytecode(mlir_bytecode, config, fs);
}

// Step 4: Write artifact to EPContext
static bool write_artifact_to_epcontext(PassContext *ctx,
                                        const CompilationArtifact &artifact) {
  MY_LOG(1) << "Writing artifact to EPContext: " << artifact.filename;

  auto stream = ctx->open_file_for_write(artifact.filename);
  if (!stream) {
    LOG(WARNING) << "Failed to open EPContext file for writing: "
                 << artifact.filename;
    return false;
  }

  size_t written = stream->fwrite(artifact.bytes.data(), artifact.bytes.size());
  if (written != artifact.bytes.size()) {
    LOG(WARNING) << "Failed to write complete artifact to EPContext";
    return false;
  }

  stream.reset(); // Close file
  MY_LOG(1) << "Wrote " << written << " bytes to EPContext";
  return true;
}

// MLIR uses kDynamic (INT64_MIN) for dynamic dims; ONNX metadata uses -1.
// The MLIR backend may mutate graph shapes during bytecode construction,
// replacing -1 with kDynamic.  Normalize back to -1 for the metadata.
static constexpr int64_t kMLIRDynamic = std::numeric_limits<int64_t>::min();
static int64_t normalizeDim(int64_t dim) {
  return dim == kMLIRDynamic ? -1 : dim;
}

// Name of the ONNX-dialect bytecode kept for run-time batch compiles.
static constexpr const char *kSourceBytecodeName = "model_onnx.mlirbc";

// Provider option, else its env twin, else "".
static std::string option_or_env(PassContext *ctx, const char *option,
                                 const char *env) {
  if (auto value = ctx->get_provider_option(option))
    return *value;
  return hipdnn_ep::env_string(env);
}

// Step 4b: dynamic batch (provider options max_dynamic_batch and
// compile_batches, with the MIGraphX backend's meaning). Compiles one more
// artifact per batch bucket, each with every dynamic-batch input fixed to
// that batch, and returns the metadata that lists them; empty metadata when
// the options are unset or the model does not qualify, which leaves the
// session exactly as without the options. The options are read, and the model
// qualified, by the same code as in the EP's GetCapability
// (mlir_compiler_utils::readDynamicBatchRequest / dynamicBatchRefusal).
static mlir_metadata::Metadata
compile_batch_specializations(PassContext *ctx, const CompilationConfig &config,
                              Graph &graph, const std::string &mlir_bytecode,
                              morphizen::FileSystem *fs) {
  mlir_metadata::Metadata out;
  const auto request = mlir_compiler_utils::readDynamicBatchRequest(
      [&](const char *option, const char *env) {
        return option_or_env(ctx, option, env);
      });
  for (const std::string &warning : request.warnings)
    LOG(WARNING) << warning;
  const std::vector<size_t> &buckets = request.buckets;
  if (buckets.empty())
    return out;

  auto skip = [&](const std::string &why) {
    LOG(WARNING) << "max_dynamic_batch / compile_batches ignored: " << why
                 << "; the model runs as compiled for its dynamic shapes";
    return mlir_metadata::Metadata();
  };
  std::vector<mlir_compiler_utils::InputShape> shapes;
  std::vector<std::pair<std::string, std::vector<int64_t>>> batch_inputs;
  for (const auto &input : GraphRef(graph).inputs()) {
    mlir_compiler_utils::InputShape in;
    in.name = input.name();
    auto shape = input.shape();
    in.known = shape && !input.is_unknown_shape();
    if (in.known)
      for (int64_t dim : *shape)
        in.dims.push_back(normalizeDim(dim));
    if (in.known && !in.dims.empty() && in.dims[0] < 0)
      batch_inputs.emplace_back(in.name, in.dims);
    shapes.push_back(std::move(in));
  }
  const std::string refusal =
      mlir_compiler_utils::dynamicBatchRefusal(config.rocMlir.enabled, shapes);
  if (!refusal.empty())
    return skip(refusal);

  // The bytecode is kept for compiles at run time, after ORT has released the
  // initializers and, from an EPContext model, in another process. A constant
  // held by address of ORT's memory (INT4 weights always, any weight when
  // they were not copied) would then be read from freed memory, so such a
  // model keeps only the buckets compiled now.
  bool keep_source = !mlir_compiler_utils::referencesOrtMemory(mlir_bytecode);
  if (!keep_source)
    LOG(WARNING) << "dynamic batch: the model has initializers held by "
                    "address of ORT memory (e.g. INT4); a batch outside the "
                    "compiled buckets runs the generic artifact and is not "
                    "compiled at run time";
  else if (auto source = ctx->open_file_for_write(kSourceBytecodeName);
           !source ||
           source->fwrite(mlir_bytecode.data(), mlir_bytecode.size()) !=
               mlir_bytecode.size()) {
    LOG(WARNING) << "dynamic batch: cannot write " << kSourceBytecodeName
                 << "; a batch outside the compiled buckets is not compiled "
                    "at run time";
    keep_source = false;
  }

  std::string reason;
  const bool independent =
      hip::compiler::isBatchIndependent(mlir_bytecode, reason);
  if (!independent)
    LOG(INFO) << "dynamic batch: a batch between buckets gets its own compile "
                 "rather than padding: "
              << reason;

  for (size_t batch : buckets) {
    const auto start = std::chrono::steady_clock::now();
    CompilationConfig spec_config = config;
    for (const auto &[name, dims] : batch_inputs)
      spec_config.inputShapes.push_back(mlir_compiler_utils::inputShapeSpec(
          name, dims, static_cast<int64_t>(batch)));
    auto artifact =
        MlirCompiler::compileFromBytecode(mlir_bytecode, spec_config, fs);
    if (!artifact) {
      LOG(WARNING) << "dynamic batch: compiling batch " << batch
                   << " failed; it will compile again on first use";
      continue;
    }
    artifact->filename = "model_compiled_b" + std::to_string(batch);
    if (!write_artifact_to_epcontext(ctx, *artifact))
      continue;
    auto *entry = out.add_specializations();
    entry->set_batch(static_cast<int64_t>(batch));
    entry->set_artifact_filename(artifact->filename);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    LOG(INFO) << "dynamic batch: compiled batch " << batch << " in " << seconds
              << " s";
    TIMING_LOG("[dynamic-batch] compiled batch %zu: %.3fs\n", batch, seconds);
  }
  if (keep_source)
    out.set_source_bytecode(kSourceBytecodeName);
  out.set_specialization_rocmlir(config.rocMlir.enabled);
  out.set_specialization_autotune(config.rocMlir.autotune);
  out.set_batch_independent(independent);
  return out;
}

// Step 5: Build metadata JSON from graph inputs and outputs.
// Output shapes are emitted verbatim (static extent or -1 for dynamic dims);
// the DLL sizes dynamic outputs in-graph at runtime via the output-allocator
// callback.
static std::string build_metadata_json(const CompilationArtifact &artifact,
                                       const CompilationConfig &config,
                                       Graph &graph,
                                       const mlir_metadata::Metadata &extra) {
  mlir_metadata::Metadata metadata;
  metadata.set_artifact_filename(artifact.filename);
  // Record the artifact format so the EP picks the matching loader before it
  // opens the artifact (the artifact's own metadata blob is inside the
  // artifact and cannot drive the load decision).
  metadata.set_artifact_format(
      artifact.format == ArtifactFormat::NATIVE ? "NATIVE" : "LLVM_IR");
  // The same session settings the compile that just ran used, so this is the
  // arch CompilerDriver embedded rocMLIR kernels for (empty if it did not).
  metadata.set_rocmlir_arch(
      hip::compiler::rocMlirArtifactTarget(config.rocMlir));
  metadata.set_pool_domain_resolution_disabled(
      !config.resolvePoolDomainConflicts);

  GraphRef graphRef(graph);

  for (const auto &input : graphRef.inputs()) {
    auto *input_proto = metadata.add_inputs();
    input_proto->set_name(input.name());
    input_proto->set_elem_type(input.element_type());

    auto shape_ptr = input.shape();
    if (shape_ptr && !input.is_unknown_shape()) {
      input_proto->set_rank(static_cast<int32_t>(shape_ptr->size()));
      for (int64_t dim : *shape_ptr) {
        input_proto->add_shape(normalizeDim(dim));
      }
    } else {
      input_proto->set_rank(-1);
    }
  }

  for (const auto &output : graphRef.outputs()) {
    // Skip producerless (constant) outputs, mirroring fuse_graph(): excluding
    // them here keeps the artifact metadata outputs consistent with the
    // meta_def outputs (see build_output_index_map).
    if (!output.find_producer().has_value()) {
      continue;
    }
    auto *output_proto = metadata.add_outputs();
    output_proto->set_name(output.name());
    output_proto->set_elem_type(output.element_type());

    auto shape_ptr = output.shape();
    if (shape_ptr && !output.is_unknown_shape()) {
      output_proto->set_rank(static_cast<int32_t>(shape_ptr->size()));

      // Emit the output shape verbatim (static extent, or -1 for a dynamic
      // dim). Dynamic output dims are sized in-graph at runtime by the DLL's
      // output-allocator callback.
      for (int d = 0; d < static_cast<int>(shape_ptr->size()); ++d) {
        output_proto->add_shape(normalizeDim((*shape_ptr)[d]));
      }
    } else {
      output_proto->set_rank(-1);
    }

    MY_LOG(2) << "Output " << output.name() << ": rank=" << output_proto->rank()
              << ", elem_type=" << output_proto->elem_type();
  }

  metadata.MergeFrom(extra);

  std::string json;
  auto status = google::protobuf::util::MessageToJsonString(metadata, &json);
  CHECK(status.ok()) << "Failed to serialize metadata to JSON: "
                     << status.ToString();

  MY_LOG(1) << "Metadata JSON: " << json;
  return json;
}

// Step 7: Fuse graph into single MLIR custom op
static bool fuse_graph(IPass &self, Graph &graph, const std::string &metadata,
                       const std::string &unique_id) {
  MY_LOG(1) << "Attempting to fuse entire graph with domain 'MLIR'";

  GraphRef graphRef(graph);

  // Extract graph input names
  std::vector<std::string> input_names;
  for (const auto &input : graphRef.inputs()) {
    input_names.push_back(input.name());
  }
  MY_LOG(1) << "Graph inputs: " << input_names.size();

  // Skip graph outputs with no producer node -- a constant initializer surfaced
  // directly as a graph output (e.g. an Identity(constant) that ORT constant
  // folding collapses to a bare initializer). It has no value inside the fused
  // region, so claiming it would build an invalid fused-function return; ORT
  // serves such initializer-backed outputs directly.
  std::vector<std::string> output_names;
  for (const auto &output : graphRef.outputs()) {
    if (!output.find_producer().has_value()) {
      MY_LOG(1) << "Skipping producerless (constant) graph output: "
                << output.name();
      continue;
    }
    output_names.push_back(output.name());
  }
  MY_LOG(1) << "Graph outputs: " << output_names.size();

  // Try to fuse
  auto [meta_def, fuse_error] =
      self.try_fuse(graphRef, unique_id, input_names, output_names,
                    {},    // constant_initializers (empty for now)
                    "MLIR" // domain name
      );

  if (meta_def == nullptr) {
    MY_LOG(1) << "Fusion failed: " << fuse_error.comments;
    LOG(WARNING) << "Failed to create MLIR fusion: " << fuse_error.comments;
    return false;
  }

  // try_fuse follows explicit operands, so a graph input used only through
  // an If/Loop/Scan body is missing from MetaDef::inputs. Put those used
  // inputs back, in graph-argument order. Leave an argument out when nothing
  // in the graph reads it: it is not a fused-node input, and listing it makes
  // MetaDef longer than the ORT node.
  {
    std::vector<std::string> discovered{meta_def->inputs().begin(),
                                        meta_def->inputs().end()};
    std::unordered_set<std::string> discoveredSet(discovered.begin(),
                                                  discovered.end());
    std::vector<std::string> kept;
    kept.reserve(input_names.size());
    for (const auto &input : graphRef.inputs()) {
      const std::string &name = input.name();
      if (discoveredSet.count(name) != 0 || !input.find_consumers().empty())
        kept.push_back(name);
    }
    for (const auto &name : discovered) {
      if (std::find(kept.begin(), kept.end(), name) == kept.end())
        kept.push_back(name);
    }
    if (kept != discovered) {
      MY_LOG(1) << "Restoring used graph inputs (" << kept.size()
                << ") over try_fuse inputs (" << discovered.size() << ")";
      meta_def->clear_inputs();
      for (const auto &name : kept)
        meta_def->add_inputs(name);
    }
  }

  MY_LOG(1) << "Fusion successful, attaching metadata";

  // Attach metadata to MetaDefProto
  self.attach_meta_def_param(*meta_def, metadata.c_str());

  // Fuse the graph (replace nodes with custom op)
  self.fuse(graphRef, std::move(*meta_def));

  MY_LOG(1) << "MLIR compilation and fusion completed";
  return true;
}

// ============================================================================
// Pass Implementation
// ============================================================================

struct Level1MlirPass {
  Level1MlirPass(IPass &self) : self_{self} {}

  void process(IPass &self, Graph &graph) {
    MY_LOG(1) << "Level1MlirPass::process() called";

    auto t0 = timing_now();
    auto t_prev = t0;

    // Step 1: Load configuration from provider options
    auto config = MlirCompiler::loadConfig(*self.get_context());

    TIMING_LOG("[Session] load_config: %.3fs\n", record_elapsed(t_prev));

    // Step 2: Get MLIR bytecode from graph
    auto mlir_bytecode = get_mlir_bytecode(self.get_context().get(), graph);
    if (mlir_bytecode.empty()) {
      LOG(WARNING) << "Empty graph bytecode, skipping compilation";
      return;
    }

    TIMING_LOG("[Session] MLIR bytecode serialization: %.3fs (%zu bytes)\n",
               record_elapsed(t_prev), mlir_bytecode.size());

    // Step 3: Compile bytecode to artifact
    auto fs = self.get_context()->get_file_system();
    auto artifactOpt = compile_mlir(mlir_bytecode, config, fs.get());
    if (!artifactOpt) {
      LOG(WARNING) << "MLIR compilation failed, skipping";
      return;
    }
    CompilationArtifact artifact = *artifactOpt;

    TIMING_LOG("[Session] MLIR compilation (CompilerDriver): %.3fs\n",
               record_elapsed(t_prev));

    // Step 4: Write artifact to EPContext
    if (!write_artifact_to_epcontext(self.get_context().get(), artifact)) {
      return;
    }

    TIMING_LOG("[Session] Write artifact to EPContext: %.3fs\n",
               record_elapsed(t_prev));

    // Step 4b: dynamic-batch specializations (no-op unless requested)
    auto dynamic_batch = compile_batch_specializations(
        self.get_context().get(), config, graph, mlir_bytecode, fs.get());

    TIMING_LOG("[Session] Dynamic-batch specializations: %.3fs\n",
               record_elapsed(t_prev));

    // Step 5: Build metadata JSON from graph outputs
    auto metadata_json =
        build_metadata_json(artifact, config, graph, dynamic_batch);

    TIMING_LOG("[Session] Build metadata JSON: %.3fs\n",
               record_elapsed(t_prev));

    // Step 6: Fuse graph into single MLIR custom op
    if (!fuse_graph(self, graph, metadata_json, artifact.filename)) {
      LOG(WARNING) << "Graph fusion failed";
      return;
    }

    TIMING_LOG("[Session] Fuse graph: %.3fs\n", record_elapsed(t_prev));
    TIMING_LOG("[Session] Level1MlirPass::process total: %.3fs\n",
               elapsed_since(t0));

    MY_LOG(1) << "MLIR compilation completed: " << artifact.filename << " ("
              << artifact.bytes.size() << " bytes)";
  }

  IPass &self_;
};

} // namespace

DEFINE_MORPHIZEN_PASS(Level1MlirPass, morphizen_pass_level1_mlir)

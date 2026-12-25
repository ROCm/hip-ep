/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "MlirCompiler.h"

// CRITICAL: morphizen.hpp must be included before any other morphizen headers
#include "../../common/temp_path.hpp"
#include "hip/debug_log.h"
#include "hip/native_artifacts.h"
#include "morphizen/env_config.hpp"
#include "morphizen/morphizen.hpp"
#include "morphizen/plugin.hpp"
#include <fstream>
#include <glog/logging.h>
#include <sstream>
#include <stdexcept>

DEF_ENV_PARAM(MORPHIZEN_DEBUG_MLIR_BACKEND, "0")
#define MY_LOG(n) LOG_IF(INFO, ENV_PARAM(MORPHIZEN_DEBUG_MLIR_BACKEND) >= n)

namespace hipdnn::level1pass {

namespace {

// Error codes from hip-compiler plugin C API
enum CompilerErrorCode {
  COMPILER_SUCCESS = 0,
  COMPILER_ERROR_INVALID_INPUT = 1,
  COMPILER_ERROR_PARSE_FAILED = 2,
  COMPILER_ERROR_PASS_FAILED = 3,
  COMPILER_ERROR_TRANSLATION_FAILED = 4,
  COMPILER_ERROR_LINKING_FAILED = 5,
  COMPILER_ERROR_IO_ERROR = 6,
  COMPILER_ERROR_COMPILATION_FAILED = 7,
  COMPILER_ERROR_VALIDATION_FAILED = 8,
  COMPILER_ERROR_INTERNAL = 99
};

// Error struct from hip-compiler plugin C API
struct CompilerError {
  CompilerErrorCode code;
  char message[1024];
};

// A JSON string literal for \p value. Only user-set strings need it: the
// autotune mode (a provider option) and input names (input_shapes).
std::string json_string(const std::string &value) {
  std::ostringstream out;
  out << '"';
  for (unsigned char c : value) {
    if (c == '"' || c == '\\')
      out << '\\' << c;
    else if (c < 0x20)
      out << "\\u00"
          << "0123456789abcdef"[c >> 4] << "0123456789abcdef"[c & 0xf];
    else
      out << c;
  }
  out << '"';
  return out.str();
}

// Build JSON options string from compilation config
std::string build_compiler_options_json(const CompilationConfig &config) {
  std::ostringstream json;
  json << "{";
  json << "\"opt_level\": " << config.optLevel;
  json << ", \"skip_constant_data\": "
       << (config.skipConstantData ? "true" : "false");
  // output_mode maps to the flatbuffers OutputMode enum
  // (schemas/compilation_options.fbs). The flatbuffers JSON parser accepts
  // the enum value name.
  json << ", \"output_mode\": \""
       << (config.artifactFormat == ArtifactFormat::NATIVE ? "NATIVE"
                                                           : "LLVM_IR")
       << "\"";
  // Always sent, so the compiler uses this session's resolved selection rather
  // than re-reading the process env (schemas/compilation_options.fbs).
  json << ", \"rocmlir\": {\"enabled\": "
       << (config.rocMlir.enabled ? "true" : "false")
       << ", \"autotune\": " << json_string(config.rocMlir.autotune)
       << ", \"autotune_from_option\": "
       << (config.rocMlir.autotuneFromOption ? "true" : "false") << "}";
  json << ", \"qmoe_expert_offload\": "
       << (config.qmoeExpertOffload ? "true" : "false");
  json << ", \"resolve_pool_domain_conflicts\": "
       << (config.resolvePoolDomainConflicts ? "true" : "false");
  if (!config.inputShapes.empty()) {
    json << ", \"input_shapes\": [";
    for (size_t i = 0; i < config.inputShapes.size(); ++i)
      json << (i ? ", " : "") << json_string(config.inputShapes[i]);
    json << "]";
  }
  json << "}";
  return json.str();
}

} // anonymous namespace

CompilationConfig MlirCompiler::loadConfig(const morphizen::PassContext &ctx) {
  CompilationConfig config;
  config.artifactFormat = ArtifactFormat::LLVM_IR;
  config.optLevel = 2;

  auto ep_ctx = ctx.get_session_config("ep.context_enable");
  bool epctxExport = ep_ctx.has_value() && ep_ctx.value() == "1";
  config.skipConstantData = !epctxExport;
  const auto qmoe_offload = ctx.get_provider_option("qmoe_expert_offload");
  config.qmoeExpertOffload =
      !qmoe_offload.has_value() || hip_value_is_on(*qmoe_offload);
  // Only an explicit zero disables this correctness pass.
  config.resolvePoolDomainConflicts =
      ctx.get_provider_option("resolve_pool_domain_conflicts") != "0";

  // Single compile option selecting the per-model artifact format.
  //   "LLVM_IR" (default) -> OS-portable LLVM IR (.bc), JIT-loaded by the EP.
  //   "NATIVE"            -> per-OS native .dll/.so loaded via LoadLibrary/
  //                          dlopen. Requires HIPDNN_EP_ENABLE_NATIVE_ARTIFACTS
  //                          (default OFF); otherwise this throws.
  // Unknown values are logged and coerced to LLVM_IR.
  std::string artifact_format_str = "LLVM_IR";
  try {
    artifact_format_str = ctx.get_provider_option("artifact_format", "LLVM_IR");

    std::string opt_level_str =
        ctx.get_provider_option("optimization_level", "2");
    config.optLevel = std::stoi(opt_level_str);

  } catch (const std::exception &ex) {
    MY_LOG(1) << "Failed to parse provider options: " << ex.what()
              << ", using defaults";
    artifact_format_str = "LLVM_IR";
  }

  // Thrown outside the parse try/catch so a disabled native build cannot
  // swallow the failure and silently compile LLVM IR instead.
  if (artifact_format_str == "NATIVE") {
#if !HIPDNN_EP_ENABLE_NATIVE_ARTIFACTS
    throw std::runtime_error(hipdnn::kNativeArtifactsDisabledMessage);
#else
    config.artifactFormat = ArtifactFormat::NATIVE;
#endif
  } else if (artifact_format_str != "LLVM_IR") {
    MY_LOG(1) << "artifact_format=" << artifact_format_str
              << " is not recognized; falling back to LLVM_IR.";
  }

  // Provider option > env var > default, resolved once for the session and
  // then used for the compile and the artifact metadata alike.
  config.rocMlir = hip::compiler::resolveRocMlirSettings(
      ctx.get_provider_option(hip::compiler::kRocMlirOption),
      ctx.get_provider_option(hip::compiler::kRocMlirAutotuneOption));
  MY_LOG(1) << "rocMLIR: " << (config.rocMlir.enabled ? "on" : "off")
            << "; autotune='" << config.rocMlir.autotune << "' (from "
            << (config.rocMlir.autotuneFromOption
                    ? hip::compiler::kRocMlirAutotuneOption
                    : hip::compiler::kRocMlirAutotuneEnv)
            << ")";

  MY_LOG(1) << "Artifact format: "
            << (config.artifactFormat == ArtifactFormat::NATIVE ? "NATIVE"
                                                                : "LLVM_IR")
            << "; skipConstantData="
            << (config.skipConstantData ? "true" : "false")
            << (epctxExport ? " (EPContext export -> constants file)"
                            : " (streaming default)")
            << "; qmoeExpertOffload="
            << (config.qmoeExpertOffload ? "true" : "false");

  return config;
}

std::optional<CompilationArtifact>
MlirCompiler::compileFromBytecode(const std::string &mlir_bytecode,
                                  const CompilationConfig &config,
                                  morphizen::FileSystem *fs) {

  LOG(INFO) << "Compiling MLIR bytecode using hip-compiler plugin";
  LOG(INFO) << "Bytecode size: " << mlir_bytecode.size() << " bytes";

  // Load plugin via MorphiZen Plugin API by static.
  auto plugin = morphizen::Plugin::get("hip-compiler");
  if (!plugin) {
    LOG(ERROR) << "Failed to resolve hip-compiler plugin";
    return std::nullopt;
  }

  // Get plugin version
  auto version = plugin->invoke<const char *>("hip_get_version");
  LOG(INFO) << "Plugin version: " << version;

  // Generate temporary output path for compilation. The compiler always
  // emits bitcode; no extension required.
  std::string temp_output_path = mlir_compiler_utils::generateTempPath("");

  // Build JSON options string from config
  std::string options_json = build_compiler_options_json(config);

  LOG(INFO) << "Compilation options (JSON): " << options_json;

  // Check if symbol exists
  if (!plugin->has_method("hip_compile_with_fs")) {
    LOG(ERROR)
        << "Symbol 'hip_compile_with_fs' NOT found in hip-compiler plugin";
    return std::nullopt;
  }

  LOG(INFO) << "Calling hip_compile_with_fs with JSON options: "
            << options_json;

  // Get method with explicit types (avoids template forwarding ref issues)
  // Signature: CompilerErrorCode (*)(const void*, size_t, const char*, const
  // char*, CompilerError*, void* fs)
  auto func =
      plugin->get_method<CompilerErrorCode, const void *, size_t, const char *,
                         const char *, CompilerError *, void *>(
          "hip_compile_with_fs");

  MY_LOG(2) << "get_method returned func = " << (void *)func;
  MY_LOG(2) << "Bytecode data() = " << (void *)mlir_bytecode.data();
  MY_LOG(2) << "Bytecode size() = " << mlir_bytecode.size();

  if (func == nullptr) {
    LOG(ERROR) << "get_method returned nullptr for hip_compile_with_fs";
    return std::nullopt;
  }

  // Call the function with binary-safe parameters
  MY_LOG(2) << "About to call func with size = " << mlir_bytecode.size();

  CompilerError error = {};
  auto result =
      func(mlir_bytecode.data(), mlir_bytecode.size(), temp_output_path.c_str(),
           options_json.c_str(), &error, fs);

  if (result != COMPILER_SUCCESS) {
    LOG(ERROR) << "Compilation failed: " << error.message;
    return std::nullopt;
  }

  LOG(INFO) << "Compilation successful";
  LOG(INFO) << "Reading artifact from: " << temp_output_path;

  // Read compiled DLL into memory
  std::ifstream file(temp_output_path, std::ios::binary | std::ios::ate);
  if (!file.is_open()) {
    LOG(ERROR) << "Failed to open compiled artifact: " << temp_output_path;
    return std::nullopt;
  }

  std::streamsize size = file.tellg();
  file.seekg(0, std::ios::beg);

  std::vector<uint8_t> buffer(size);
  if (!file.read(reinterpret_cast<char *>(buffer.data()), size)) {
    LOG(ERROR) << "Failed to read compiled artifact";
    file.close();
    return std::nullopt;
  }
  file.close();

  // Clean up temporary file
  std::remove(temp_output_path.c_str());

  // Build artifact
  CompilationArtifact artifact;
  artifact.filename = "model_compiled";
  artifact.bytes = std::move(buffer);
  artifact.format = config.artifactFormat;

  LOG(INFO) << "Artifact created: " << artifact.bytes.size() << " bytes";

  return artifact;
}

} // namespace hipdnn::level1pass

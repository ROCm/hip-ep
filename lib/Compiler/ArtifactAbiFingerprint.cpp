/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Compiler/ArtifactAbiFingerprint.h"

#include "custom_op_mlir.hpp"
#include "hip/Compiler/AbiFingerprintCore.h"
#include "hip/Compiler/PluginRegistry.h"
#include "hip/artifact_abi.h"
#include "hip/init_config_abi.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/MemoryBufferRef.h"
#include "llvm/Support/raw_ostream.h"

#include <cstddef>

// Generated from runtime.bc by tools/hip-abi-fingerprint into runtime-bc-embed.
extern "C" const char runtime_abi_fingerprint[];

namespace hip::compiler {

namespace {

std::string hostLayoutDigest() {
  using mlir_compilation::output_allocator_t;
  using mlir_compilation::span_t;
  using mlir_compilation::tensor_t;
  std::string text;
  llvm::raw_string_ostream os(text);
  os << "ptr=" << sizeof(void *);
  os << ";tensor_t=" << sizeof(tensor_t) << ':' << offsetof(tensor_t, data)
     << ',' << offsetof(tensor_t, shape) << ',' << offsetof(tensor_t, rank)
     << ',' << offsetof(tensor_t, element_size) << ','
     << offsetof(tensor_t, memory_type);
  os << ";memory_type=" << mlir_compilation::TENSOR_MEMORY_CPU << ','
     << mlir_compilation::TENSOR_MEMORY_GPU << ','
     << mlir_compilation::TENSOR_MEMORY_FPGA << ','
     << mlir_compilation::TENSOR_MEMORY_NPU;
  os << ";span_t=" << sizeof(span_t) << ':' << offsetof(span_t, data) << ','
     << offsetof(span_t, count);
  os << ";output_allocator_t=" << sizeof(output_allocator_t) << ':'
     << offsetof(output_allocator_t, self) << ','
     << offsetof(output_allocator_t, allocate);
  os << ";hipdnn_ep_init_config=" << sizeof(hipdnn_ep_init_config) << ':'
     << offsetof(hipdnn_ep_init_config, self) << ','
     << offsetof(hipdnn_ep_init_config, provider_option_count) << ','
     << offsetof(hipdnn_ep_init_config, provider_option_at);
  return abiDigest(text);
}

// Not cached: a plugin may register bitcode after the first session.
std::string pluginsDigest() {
  const auto buffers = pluginBitcodeBuffers();
  if (buffers.empty())
    return "none";
  std::string joined;
  for (const PluginBitcodeBuffer &buffer : buffers) {
    const llvm::MemoryBufferRef ref(
        llvm::StringRef(static_cast<const char *>(buffer.data),
                        buffer.sizeBytes),
        "plugin-runtime.bc");
    std::string error;
    if (auto digest = hashBitcodeInterface(ref, error))
      joined += *digest;
    else
      joined += "raw:" + abiDigest(ref.getBuffer());
    joined += ';';
  }
  return abiDigest(joined);
}

} // namespace

std::string artifactAbiFingerprint() {
  static const std::string host = hostLayoutDigest();
  return composeAbiFingerprint(hipdnn::abi::kArtifactAbiEpoch,
                               runtime_abi_fingerprint, host, pluginsDigest());
}

} // namespace hip::compiler

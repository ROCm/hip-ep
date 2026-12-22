/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The pure half of hip/Compiler/ArtifactAbiFingerprint.h: composing and
// comparing fingerprints. Lives in HipAbiFingerprintCore so the unit test needs
// neither the plugin registry nor the embedded runtime.

#include "hip/Compiler/ArtifactAbiFingerprint.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <map>

namespace hip::compiler {

namespace {

// "abi1;rt=..;host=.." -> {abi: 1, rt: .., host: ..}; nullopt when malformed.
std::optional<std::map<std::string, std::string>>
parseFingerprint(llvm::StringRef fingerprint) {
  llvm::SmallVector<llvm::StringRef> parts;
  fingerprint.split(parts, ';');
  if (parts.empty() || !parts.front().consume_front("abi") ||
      parts.front().empty())
    return std::nullopt;
  std::map<std::string, std::string> fields;
  fields["abi"] = parts.front().str();
  for (llvm::StringRef part :
       llvm::ArrayRef<llvm::StringRef>(parts).drop_front()) {
    auto [key, value] = part.split('=');
    if (key.empty() || value.empty() ||
        !fields.emplace(key.str(), value.str()).second)
      return std::nullopt;
  }
  return fields;
}

} // namespace

std::string composeAbiFingerprint(unsigned epoch, const std::string &runtime,
                                  const std::string &host,
                                  const std::string &plugins) {
  return "abi" + std::to_string(epoch) + ";rt=" + runtime + ";host=" + host +
         ";plugins=" + plugins;
}

std::optional<std::string> describeAbiMismatch(const std::string &recorded,
                                               const std::string &current) {
  if (recorded == current)
    return std::nullopt;
  if (recorded.empty())
    return std::string("the artifact has no ABI fingerprint; it was compiled "
                       "before ABI fingerprinting");
  const auto was = parseFingerprint(recorded);
  const auto is = parseFingerprint(current);
  if (!was || !is)
    return std::string("the artifact's ABI fingerprint is not in a format "
                       "this EP recognizes");

  struct Part {
    const char *key;
    const char *what;
  };
  static const Part kParts[] = {
      {"abi", "the artifact ABI epoch (hipdnn::abi::kArtifactAbiEpoch) "
              "differs"},
      {"rt", "the runtime interface differs (the exported runtime.bc "
             "signatures or the model metadata schema)"},
      {"host", "the EP's boundary struct layouts differ (tensor_t, span_t, "
               "output_allocator_t, hipdnn_ep_init_config)"},
      {"plugins", "the plugin runtime bitcode differs (a compiler plugin that "
                  "contributes runtime bitcode was added, removed or "
                  "changed)"},
  };
  for (const Part &part : kParts) {
    auto a = was->find(part.key);
    auto b = is->find(part.key);
    const bool hasA = a != was->end();
    const bool hasB = b != is->end();
    if (hasA != hasB || (hasA && a->second != b->second))
      return std::string(part.what);
  }
  return std::string("the artifact's ABI fingerprint has parts this EP does "
                     "not record");
}

} // namespace hip::compiler

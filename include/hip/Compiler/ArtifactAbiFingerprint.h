/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Dependency-free so the level-1 pass and the custom op can both include it
// without pulling in LLVM headers.

#ifndef HIP_COMPILER_ARTIFACTABIFINGERPRINT_H
#define HIP_COMPILER_ARTIFACTABIFINGERPRINT_H

#include <optional>
#include <string>

namespace hip::compiler {

/// The runtime ABI this EP links artifacts against, as
/// `abi<epoch>;rt=<hex>;host=<hex>;plugins=<hex|none>`:
///   abi      hipdnn::abi::kArtifactAbiEpoch, bumped by hand for semantic
///            changes no signature or layout shows.
///   rt       runtime.bc's exported C symbols and their LLVM types, plus the
///            model metadata schema; computed at build time.
///   host     sizes and offsets of the EP-side boundary structs (tensor_t,
///            span_t, output_allocator_t, hipdnn_ep_init_config).
///   plugins  the exported symbols of every plugin's runtime bitcode, in
///            registration order, or `none`.
///
/// The model cache / EPContext identity is derived from the graph alone, and an
/// LLVM IR artifact is linked against this EP's runtime by symbol name only.
/// The level-1 pass records this value in the artifact metadata and the custom
/// op refuses an artifact whose value differs.
std::string artifactAbiFingerprint();

/// The fingerprint with explicit parts, as artifactAbiFingerprint() writes it.
std::string composeAbiFingerprint(unsigned epoch, const std::string &runtime,
                                  const std::string &host,
                                  const std::string &plugins);

/// Why an artifact stamped \p recorded must not be loaded by an EP whose
/// fingerprint is \p current, naming the first part that differs; nullopt when
/// they match. An empty \p recorded is an artifact compiled before
/// fingerprinting.
std::optional<std::string> describeAbiMismatch(const std::string &recorded,
                                               const std::string &current);

} // namespace hip::compiler

#endif // HIP_COMPILER_ARTIFACTABIFINGERPRINT_H

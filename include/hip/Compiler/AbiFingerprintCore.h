/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Canonical forms behind the artifact ABI fingerprint
// (hip/Compiler/ArtifactAbiFingerprint.h). Depends on LLVM alone: the
// hip-abi-fingerprint tool runs it on runtime.bc at build time, and the EP runs
// the same code on plugin runtime bitcode, so both produce identical digests.

#ifndef HIP_COMPILER_ABIFINGERPRINTCORE_H
#define HIP_COMPILER_ABIFINGERPRINTCORE_H

#include "llvm/ADT/StringRef.h"
#include <optional>
#include <string>

namespace llvm {
class MemoryBufferRef;
class Module;
} // namespace llvm

namespace hip::compiler {

/// The first 8 bytes of the SHA-256 of \p text, as 16 lowercase hex digits.
std::string abiDigest(llvm::StringRef text);

/// One `fn|var|alias <name> : <type>` line per symbol generated code can bind
/// to, sorted: definitions with external or weak linkage and C (unmangled)
/// names.
/// Function bodies, attributes and initializers are left out, so only a change
/// to what a caller links against changes the text. Mangled C++ names and
/// `llvm.*` globals are left out because generated code never references them.
std::string canonicalModuleInterface(const llvm::Module &module);

/// abiDigest(canonicalModuleInterface(module)).
std::string hashModuleInterface(const llvm::Module &module);

/// hashModuleInterface of a bitcode buffer, read lazily so function bodies are
/// not materialized. nullopt, with \p error set, when it does not parse.
std::optional<std::string> hashBitcodeInterface(llvm::MemoryBufferRef buffer,
                                                std::string &error);

/// \p text with `//` and `/* */` comments removed, whitespace runs collapsed to
/// one space, and the ends trimmed. String literals are kept verbatim.
std::string normalizeSchemaText(llvm::StringRef text);

/// abiDigest(normalizeSchemaText(text)).
std::string hashSchemaText(llvm::StringRef text);

/// The fingerprint's `rt` part: the runtime's exported interface together with
/// the model metadata schema the runtime reads from the artifact.
std::string runtimeAbiDigest(llvm::StringRef interfaceDigest,
                             llvm::StringRef schemaDigest);

} // namespace hip::compiler

#endif // HIP_COMPILER_ABIFINGERPRINTCORE_H

/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// The driver's side of option resolution: today's compile-time environment
// and CompilationOptions turned into a resolved OptionSet. Internal to
// LibHipCompiler; it is the only code here that sees the resolver.
#pragma once

#include "Resolver.h"

#include <optional>
#include <string>

namespace hip::compiler {

struct Resolution {
  hip::options::ResolvedCompilation compilation;
  /// HIPDNN_EP_PIPELINE is set: the driver runs that pipeline and ignores the
  /// option set when building passes.
  bool rawPipeline = false;
  /// What LLVM code generation optimises with.
  int codegenOptLevel = 2;

  const hip::options::OptionSet &options() const { return compilation.options; }
  /// The chip rocMLIR code is generated for; empty outside the rocMLIR
  /// variant.
  const std::string &chip() const { return compilation.target.chip; }
};

/// Resolve from the process environment and the optimisation level the caller
/// asked for. Warnings about bad values go to stderr, notes to the compiler
/// debug log. On failure returns nullopt and sets \p error.
///
/// An optimisation level outside the declared range is resolved as the default
/// level, and `codegenOptLevel` keeps the caller's value so that the LLVM
/// backend reports it and skips optimisation, as it always did.
std::optional<Resolution> resolveFromEnvironment(int optLevel,
                                                 std::string &error);

/// Whether the hipsr variant is requested. It decides which ONNX dialect parses
/// the input, so validate() needs it without the rest of the resolution, which
/// can ask a GPU which chip it is.
bool hipsrRequested();

/// What rocMlirArtifactTarget() reports for this resolution: the chip plus the
/// kernel plan's suffix, or empty when the rocMLIR arm is not reached. It
/// mirrors the dispatch order: HIPDNN_EP_PIPELINE and the hipsr variant take
/// precedence over rocMLIR.
std::string artifactTarget(const Resolution &resolution);

} // namespace hip::compiler

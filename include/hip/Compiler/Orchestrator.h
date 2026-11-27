/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// The orchestrator's decisions: which pipeline variant to build and with which
// pass parameters, all taken from a resolved OptionSet.
//
// The orchestrator never sees a hardware target or an optimisation level, only
// the options they resolved to. The driver turns these decisions into passes;
// keeping the decisions here makes them testable without MLIR or a rocMLIR
// build.
#pragma once

#include "hip/Options/OptionSet.h"

#include <string>
#include <vector>

namespace hip::compiler {

enum class PipelineVariant { Default, Hipsr, RocMlir };

/// hipsr wins over rocmlir-fusion, as the driver always dispatched. The
/// resolver's legacy translation never turns both on.
PipelineVariant pipelineVariant(const hip::options::OptionSet &options);

/// One-shot bufferize copies before writes instead of analysing conflicts.
bool bufferizeCopyBeforeWrite(const hip::options::OptionSet &options);

/// LLVM optimisation level for code generation.
int llvmOptLevel(const hip::options::OptionSet &options);

/// What the rocMLIR variant does, as plain values for the driver to hand to
/// the fusion pass, the autotuner and the kernel embedding.
struct RocMlirPlan {
  /// Element types with matrix acceleration, for the gemm anchors.
  std::vector<std::string> gemmAccelTypes;
  bool standaloneElementwise = true;
  bool autotune = false;
  /// Packed-int4 weight dequantizes join the kernel. Autotuning skips the
  /// perfConfigs under which rocMLIR cannot pack an i4 filter, so it is
  /// exactly as on as autotune.
  bool int4Weights = false;
  /// The remaining fields describe the autotuner and mean nothing unless
  /// `autotune`.
  std::string space = "quick";
  std::string benchmark = "adaptive";
  /// 0: one compile job per hardware thread.
  unsigned compileJobs = 0;
  /// Consult the tuning table shipped with the compiler before searching.
  bool shippedLut = true;
};

/// Precondition: rocmlir-fusion is on, i.e. pipelineVariant() is RocMlir.
RocMlirPlan rocMlirPlan(const hip::options::OptionSet &options);

/// What a rocMLIR artifact adds to the chip name in its identity, so that an
/// artifact made under another kernel plan is not reused: "+autotune=<space>"
/// when autotuning, then "+no-standalone-ew" without standalone elementwise
/// kernels. Empty unless the rocMLIR variant is selected. The shipped table
/// is deliberately not part of it.
std::string artifactTargetSuffix(const hip::options::OptionSet &options);

} // namespace hip::compiler

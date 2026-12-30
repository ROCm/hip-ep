/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_COMPILER_OP_REPORT_H
#define HIP_COMPILER_OP_REPORT_H

#include <memory>

namespace mlir {
class PassManager;
} // namespace mlir

namespace hip::compiler {

/// What each op of the model (ONNX, Torch, ggml) became, grouped by op type,
/// among the output of HIPDNN_EP_DEBUG=1. See docs/design/op-report.md.
///
/// Attach one report to every pass manager that runs on a module, in order. The
/// report prints to stderr once it and those pass managers are destroyed, so a
/// failed compile reports too. The module must outlive the pass managers.
class OpReport {
public:
  static bool enabled();

  /// Watch the passes of `pm`. Does nothing when the report is off.
  void attach(mlir::PassManager &pm);

  /// End `pm` with a pass that takes the report's numbers out of the locations,
  /// for a tool that prints them. Does nothing when the report is off.
  static void addCleanup(mlir::PassManager &pm);

  /// Register that pass, so that a crash reproducer that names it can run.
  static void registerCleanup();

private:
  struct State;
  class Instrumentation;
  struct CleanupPass;
  std::shared_ptr<State> state_;
};

} // namespace hip::compiler

#endif // HIP_COMPILER_OP_REPORT_H

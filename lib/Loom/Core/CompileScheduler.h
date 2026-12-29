/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/ThreadPool.h"

#include <memory>

namespace mlir::hip::loom {

/// A product belongs to its provider's plan and carries no worker-accessed IR.
/// One worker prepares it before any unit runs. Unit calls may overlap, so
/// the implementation must keep shared preparation state read-only.
class CompileProduct {
public:
  virtual ~CompileProduct() = default;
  virtual llvm::Expected<size_t>
  prepare(llvm::function_ref<bool()> shouldRun) = 0;
  virtual llvm::Error compileUnit(size_t index) = 0;
};

/// A session's shared pool. Call run from the pass thread and keep all products
/// alive until it returns. All work joins before return. The first failure in
/// product order wins, and work after that product may be cancelled.
class CompileScheduler {
public:
  explicit CompileScheduler(unsigned jobs);
  /// Empty work does not create a pool.
  bool hasWorkerPool() const { return bool(pool); }
  llvm::Error run(llvm::ArrayRef<CompileProduct *> products, size_t &index);

private:
  llvm::ThreadPoolStrategy strategy;
  std::unique_ptr<llvm::DefaultThreadPool> pool;
};

} // namespace mlir::hip::loom

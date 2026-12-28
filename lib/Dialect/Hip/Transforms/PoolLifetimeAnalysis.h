/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_TRANSFORMS_POOLLIFETIMEANALYSIS_H
#define HIP_TRANSFORMS_POOLLIFETIMEANALYSIS_H

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::hip {

/// Module analysis for the single-block IR emitted by hip-pool-allocs.
/// Lifetimes refer to acquisitions, not IDs: clients can evaluate different
/// mappings without changing IR or rebuilding the call graph.
class PoolLifetimeAnalysis {
public:
  struct Call {
    Operation *site;
    unsigned target;
    bool isolated;
    /// A direct call in the entry block runs before subsequent calls.
    /// An outlined driver may choose another arm or execute zero times.
    bool unconditional;
    /// Local acquisitions live at this call, including last-use captures.
    SmallVector<GetPoolOp, 2> live;
  };

  struct Function {
    func::FuncOp op;
    SmallVector<GetPoolOp> pools;
    SmallVector<Call, 2> calls;
    unsigned incoming = 0;
  };

  explicit PoolLifetimeAnalysis(ModuleOp module);
  /// A failed analysis diagnoses the unsupported IR before returning.
  bool isValid() const { return valid; }
  ArrayRef<Function> getFunctions() const { return functions; }
  ArrayRef<unsigned> getCallerFirstOrder() const { return order; }

  using Mapping = DenseMap<Operation *, unsigned>;
  static unsigned domain(GetPoolOp pool, const Mapping &mapping);

  /// Independently check each use against transitive callee acquisitions.
  /// Unmapped pools keep their current IDs.
  LogicalResult verify(const Mapping &mapping) const;

private:
  LogicalResult collectFunctions(ModuleOp module);
  LogicalResult computeCallerFirstOrder(ModuleOp module);
  LogicalResult collectLivePools();

  SmallVector<Function, 0> functions;
  SmallVector<unsigned> order;
  bool valid;
};

} // namespace mlir::hip

#endif // HIP_TRANSFORMS_POOLLIFETIMEANALYSIS_H

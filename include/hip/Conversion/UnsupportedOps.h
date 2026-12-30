/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_CONVERSION_UNSUPPORTED_OPS_H
#define HIP_CONVERSION_UNSUPPORTED_OPS_H

#include "hip/debug_log.h"

#include "mlir/Transforms/DialectConversion.h"

namespace mlir::hip {

/// Set on each source op that a failed conversion cannot convert.
inline constexpr llvm::StringLiteral kUnsupportedAttrName =
    "hipdnn.unsupported";

/// Mark every op that `patterns` cannot convert, for the op report
/// (HIPDNN_EP_DEBUG). A full conversion stops at the first such op and rolls
/// back, so call this after it failed.
inline void markUnsupportedOps(Operation *root, ConversionTarget &target,
                               const FrozenRewritePatternSet &patterns) {
  if (!hipdnn_ep_debug_enabled())
    return;
  DenseSet<Operation *> convertible;
  ConversionConfig config;
  config.legalizableOps = &convertible;
  // The analysis fills the set, then fails where the type of an unsupported
  // op's value does not convert. Only the set matters.
  ScopedDiagnosticHandler silence(root->getContext(),
                                  [](Diagnostic &) { return success(); });
  (void)applyAnalysisConversion(root, target, patterns, config);
  root->walk([&](Operation *op) {
    if (target.isIllegal(op) && !convertible.contains(op))
      op->setAttr(kUnsupportedAttrName, UnitAttr::get(op->getContext()));
  });
}

} // namespace mlir::hip

#endif // HIP_CONVERSION_UNSUPPORTED_OPS_H

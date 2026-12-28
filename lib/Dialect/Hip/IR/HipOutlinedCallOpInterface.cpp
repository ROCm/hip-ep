/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/IR/HipOutlinedCallOpInterface.cpp.inc"

namespace mlir::hip {

SmallVector<FlatSymbolRefAttr, 2> IfOp::getOutlinedCallees() {
  return {getThenFuncAttr(), getElseFuncAttr()};
}

bool IfOp::usesIsolatedPool() { return false; }

SmallVector<FlatSymbolRefAttr, 2> LoopOp::getOutlinedCallees() {
  return {getBodyFuncAttr()};
}

bool LoopOp::usesIsolatedPool() { return false; }

SmallVector<FlatSymbolRefAttr, 2> ScanOp::getOutlinedCallees() {
  return {getBodyFuncAttr()};
}

// hipdnn_ep_run_scan swaps arrays until the body and its callees return.
bool ScanOp::usesIsolatedPool() { return true; }

} // namespace mlir::hip

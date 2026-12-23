/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_DIALECT_TRANSFORMS_KERNELOUTLINE_H
#define HIP_DIALECT_TRANSFORMS_KERNELOUTLINE_H

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/FusionAnchor.h"

#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/SetVector.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/PatternMatch.h>

#include <string>

namespace mlir::hip {

/// The kernel ABI rocMLIR expects for a scalar: tensor<1xT> for a rank-0
/// value, every other type unchanged.
Type promoteRankZero(Type type);

bool isStaticTensor(Value v);

/// A pointwise op that lowers inside the kernel (isTosaLowerableInKernel), or
/// a QDQ op: a dequantize on the way in lets the kernel read the narrow type,
/// and a quantize feeding it folds the round trip into the load.
bool isFusablePrologue(Operation *op);

/// A view that the kernel may absorb on one of its inputs.
bool allowsInputView(Operation *op);

/// A view that the kernel may absorb past the anchor.
bool allowsForwardView(Operation *op);

/// Anchors whose result is computed in integers, so the dequantize, pointwise,
/// and quantize ops after it can run in its epilogue.
bool isQuantizedAnchor(Operation *op);

/// A rank-0 value the kernel can recompute from inline scalar constants: such
/// a constant, or a dequantize or reciprocal of them.
bool isConstantScalarExpr(Value v);

/// The ops isConstantScalarExpr walked, which the kernel clones.
void collectConstantScalarExpr(Value v, SetVector<Operation *> &ops);

/// Symbol for one outlined rocMLIR kernel: `mlir_<ops>_<n>`. `ops` is the
/// clone-order list. A `hip.rocmlir_elementwise` contributes its body ops, a
/// `hip.rocmlir_attention` the one name `attention`, and bookkeeping (empty,
/// reshape, constants, poison, return) is left out. `counter` ends one past the
/// suffix that was used. A suffix already present in `module` is skipped, so
/// two copies of the same chain stay unique.
std::string rocMlirKernelName(ModuleOp module, ArrayRef<Operation *> ops,
                              int &counter);

} // namespace mlir::hip

#endif // HIP_DIALECT_TRANSFORMS_KERNELOUTLINE_H

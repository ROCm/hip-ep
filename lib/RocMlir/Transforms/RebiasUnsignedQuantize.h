/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_DIALECT_TRANSFORMS_REBIASUNSIGNEDQUANTIZE_H
#define HIP_DIALECT_TRANSFORMS_REBIASUNSIGNEDQUANTIZE_H

#include <mlir/Dialect/Func/IR/FuncOps.h>

namespace mlir::hip {

/// Marks each quantize and dequantize whose 8-bit values
/// `rebiasUnsignedQuantizedTrees` retyped from ui8 to i8. A pass that needs
/// ORT's ui8 arithmetic reads it as proof that a signed byte is a ui8 code
/// lowered by 128, which an i8 the graph itself holds is not.
inline constexpr llvm::StringLiteral kRebiasedFromUnsignedAttr =
    "hip.rebiased_from_ui8";

/// Retypes each connected tree of ui8 quantized values that reaches an integer
/// anchor to i8 and lowers every zero point in it by 128, so the anchor reads
/// signed bytes with no shift. The tree runs from quantizes and QLinear
/// results through ElementMoveOpInterface ops to dequantizes, QLinear inputs
/// and the data inputs of hip.quant_conv and hip.quant_matmul.
/// `isIntegerAnchor` tells which QLinear ops and dequantized convs will become
/// integer anchors; only those may join a tree.
void rebiasUnsignedQuantizedTrees(
    func::FuncOp funcOp, llvm::function_ref<bool(Operation *)> isIntegerAnchor);

} // namespace mlir::hip

#endif // HIP_DIALECT_TRANSFORMS_REBIASUNSIGNEDQUANTIZE_H

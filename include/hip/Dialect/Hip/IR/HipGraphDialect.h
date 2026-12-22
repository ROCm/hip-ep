/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Quantized element types (`!quant.uniform`) on hip tensors.
//
// A hip op whose operands/result are quantized dequantizes its inputs and
// quantizes its output; the same op on float tensors is the float op. The
// types therefore select the kernel, and fusion patterns stay identical for
// QDQ and float models. See docs/design/hip-graph-dialect.md.
#ifndef HIP_DIALECT_IR_HIPGRAPHDIALECT_H
#define HIP_DIALECT_IR_HIPGRAPHDIALECT_H

#include "mlir/Dialect/Quant/IR/QuantTypes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/TypeUtilities.h"

namespace mlir::hip {

/// hip storage integer for `type`: `uiN` if unsigned, signless `iN` if signed.
/// Sub-byte storage (`i4`/`u4`) lives packed two per byte in an 8-bit tensor
/// at the logical element count (the `packed_int4` convention), so N is 8.
IntegerType getHipStorageType(quant::QuantizedType type);

/// `type` (scalar or shaped) with any quantized element type replaced by its
/// hip storage type; other types are returned unchanged.
Type toHipStorageType(Type type);

/// True if the shaped or scalar `type` has a quantized element type.
bool isQuantized(Type type);

/// True if the element type of `type` is a quant type whose parameters are
/// laid out along the tensor's dims (per-axis or sub-channel), so the same
/// element type does not stay valid across a reshape, transpose or collapse.
bool isLayoutDependentQuantType(Type type);

/// Checks that the quantized element type `quantType` fits a tensor of
/// `shaped`'s shape: a per-axis axis is in range with one scale per index; a
/// sub-channel scale tensor has the tensor's rank and tiles each static dim.
/// Per-tensor and non-quantized types always fit.
LogicalResult
verifyQuantTypeFitsShape(Type quantType, ShapedType shaped,
                         function_ref<InFlightDiagnostic()> emitError);

// Interface queries for any Operation *; an op without the interface is
// answered from its own element types.

/// The interface's isQuantized(), else any quantized operand or result.
bool isQuantizedOp(Operation *op);

/// The interface's getOperandQuantTypes(), else the element types of the
/// shaped operands, then the results.
SmallVector<Type> getOperandQuantTypes(Operation *op);

/// Per-tensor quant types of a quant-capable op (getQuantOperands order);
/// empty unless every one is per-tensor quantized (per-axis, sub-channel or
/// float operands give an empty result).
SmallVector<quant::UniformQuantizedType, 3> getQuantElementTypes(Operation *op);

/// HipQuantCapableOpInterface's verifier. Operands may mix quantized and float
/// types, and each quant type must fit its operand's shape. After
/// legalization, `quant_types` has one entry per operand, each quantized with
/// a matching storage type or equal to the operand type.
LogicalResult verifyQuantTypes(Operation *op, ValueRange operands);

/// Default getQuantOperands(): shaped DPS inputs, then the inits (non-DPS:
/// shaped operands, then the results).
SmallVector<Value> getDefaultQuantOperands(Operation *op);

/// Default getOperandQuantTypes(): `quant_types` if set, else the element
/// types of `quantOperands`.
SmallVector<Type> getDefaultOperandQuantTypes(Operation *op,
                                              ValueRange quantOperands);

/// Attach HipQuantCapableOpInterface to every DPS op of `dialect` that does
/// not declare it, except the deny-listed ones.
void attachQuantCapableInterface(Dialect *dialect);

} // namespace mlir::hip

#endif // HIP_DIALECT_IR_HIPGRAPHDIALECT_H

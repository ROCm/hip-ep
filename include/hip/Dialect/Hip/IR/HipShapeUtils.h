/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_DIALECT_IR_HIP_SHAPE_UTILS_H
#define HIP_DIALECT_IR_HIP_SHAPE_UTILS_H

#include "mlir/IR/Builders.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <optional>

namespace mlir {
namespace hip {

/// Parse the payload of a rank-0 or rank-1 dense integer tensor into signed
/// i64 values. `expectedRank` may restrict callers to scalar or vector form.
bool parseDenseIntElements(DenseElementsAttr dense,
                           SmallVectorImpl<int64_t> &out,
                           std::optional<int64_t> expectedRank = std::nullopt);

/// Match an inline `arith.constant` rank-0/rank-1 integer tensor and parse it
/// with `parseDenseIntElements`. Generic HIP dialect code intentionally does
/// not inspect frontend operations or conversion-side storage wrappers.
bool matchConstantIntTensor(Value value, SmallVectorImpl<int64_t> &out,
                            std::optional<int64_t> expectedRank = std::nullopt);

// A failed reification must leave the IR unchanged.

/// Infer the matmul result shape with right-aligned batch broadcasting.
/// transA and transB swap the last two dimensions before contraction.
/// Dynamic extents must satisfy the matmul contract at runtime.
/// Return failure and emit a diagnostic for incompatible ranks or dimensions.
FailureOr<SmallVector<int64_t>>
inferMatmulShape(ArrayRef<int64_t> aShape, ArrayRef<int64_t> bShape,
                 function_ref<InFlightDiagnostic()> emitError,
                 int64_t transA = 0, int64_t transB = 0);

/// Reify the matmul result shape that inferMatmulShape computes. Each batch
/// dim comes from the operand that carries it, with the batch dims right
/// aligned: A's, unless A has no such dim or it is 1. M comes from A and N
/// from B (swapped under transA / transB). Static extents stay attributes and
/// dynamic ones are tensor.dim queries. Failure leaves the IR unchanged.
FailureOr<SmallVector<OpFoldResult>>
reifyMatmulShape(OpBuilder &b, Location loc, Value A, Value B, int64_t transA,
                 int64_t transB, function_ref<InFlightDiagnostic()> emitError);

/// An ellipsis axis of an einsum gets a letter of its own, which no equation
/// letter can be: kEinsumFirstEllipsisLetter + i for the i-th of
/// kEinsumMaxEllipsisRank axes.
inline constexpr char kEinsumFirstEllipsisLetter = '0';
inline constexpr int64_t kEinsumMaxEllipsisRank = 10;

/// The letter of every axis of an einsum: one list per operand, and the
/// result's.
struct EinsumLetters {
  SmallVector<SmallVector<char, 8>, 2> operands;
  SmallVector<char, 8> result;
};

/// Parse an einsum equation against the operand ranks.
/// - `...` stands for the leading axes an operand has beyond its letters;
///   those of different operands align at the right.
/// - Without `->` the result is the ellipsis axes, then the letters that
///   occur once, a-z before A-Z, as ONNX Runtime orders them.
/// Fails for a malformed equation, a term whose letters do not match its
/// operand's rank, or a result letter no operand has. `reason` then names the
/// cause.
FailureOr<EinsumLetters> parseEinsumEquation(StringRef equation,
                                             ArrayRef<int64_t> operandRanks,
                                             StringRef *reason = nullptr);

/// The extent of every letter of `letters` over operands of `operandShapes`,
/// kDynamic when it is only known at run time.
/// - An axis of extent 1 broadcasts against a longer one of the same letter.
/// - A dynamic axis takes the static extent another axis gives its letter:
///   dynamic extents must match at run time and do not broadcast.
/// Fails when two static extents of one letter differ and neither is 1.
FailureOr<llvm::DenseMap<char, int64_t>>
inferEinsumExtents(const EinsumLetters &letters,
                   ArrayRef<ArrayRef<int64_t>> operandShapes);

/// Verify one DPS destination against the shape returned by inferShape.
/// The operation must implement DestinationStyleOpInterface.
/// Propagate inference failure without a second diagnostic.
/// Operation verifiers must check element types separately.
LogicalResult
verifyHipOpShape(Operation *op,
                 function_ref<FailureOr<SmallVector<int64_t>>()> inferShape,
                 unsigned initIndex = 0);

/// Verify the common tensor/memref and result/init invariants of a HIP DPS
/// compute operation.
LogicalResult verifyDpsComputeOp(Operation *op, ArrayRef<Value> dataOperands,
                                 unsigned numInits);

/// Pure NumPy right-aligned broadcast over static shapes.
FailureOr<SmallVector<int64_t>>
inferBroadcastShape(ArrayRef<ArrayRef<int64_t>> shapes,
                    function_ref<InFlightDiagnostic()> emitError);

/// Return a static index attribute or a folded tensor.dim of source.
/// The source must be a ranked tensor.
OpFoldResult reifyDimOrConstant(OpBuilder &b, Location loc, int64_t staticDim,
                                Value source, int64_t sourceDim);

/// Return the shape of the designated input for a shape-preserving operation.
/// Keep static extents as attributes. Query dynamic extents with tensor.dim.
/// FailureOr distinguishes failure from a valid rank-zero shape.
FailureOr<SmallVector<OpFoldResult>>
reifyElementwiseSameShape(OpBuilder &b, Location loc, Value source);

/// Store the designated input shape as the operation's reified result shape.
LogicalResult
reifyElementwiseSameShapeFor(OpBuilder &b, Location loc, Value source,
                             Operation *op,
                             ReifiedRankedShapedTypeDims &reified);

/// Compute the NumPy-broadcast result shape over `operands`. Failure leaves the
/// IR unchanged, including when folding dynamic dimensions exposes a conflict.
FailureOr<SmallVector<OpFoldResult>>
reifyBroadcastResultShape(OpBuilder &b, Location loc, ValueRange operands,
                          function_ref<InFlightDiagnostic()> emitError);

/// Reify a transpose with output[i] = input[perm[i]].
/// The permutation must contain each input axis exactly once.
/// FailureOr distinguishes failure from a valid rank-zero shape.
FailureOr<SmallVector<OpFoldResult>>
reifyTransposeByPerm(OpBuilder &b, Location loc, Value input,
                     ArrayRef<int64_t> perm);

/// Reify gather as data.shape[:axis] + indices.shape + data.shape[axis+1:].
/// Normalize a negative axis against the data rank. Reject an invalid axis.
FailureOr<SmallVector<OpFoldResult>>
reifyGatherWithAxis(OpBuilder &b, Location loc, Value data, Value indices,
                    int64_t axis);

/// Reify gather_nd from the data shape, index shape, and batch dimensions.
/// Return failure if the index-tuple width is dynamic or the axes are invalid.
/// FailureOr distinguishes failure from a valid rank-zero shape.
FailureOr<SmallVector<OpFoldResult>> reifyGatherND(OpBuilder &b, Location loc,
                                                   Value data, Value indices,
                                                   int64_t batchDims);

/// Wrap negative reduction axes against `rank`, reject out-of-range ones and
/// return the axes sorted with repeats removed. The one axis rule shared by
/// reduction destination construction and reification.
FailureOr<SmallVector<int64_t>> normalizeReductionAxes(int64_t rank,
                                                       ArrayRef<int64_t> axes);

/// Pure shape rule of a reduction over explicit axes: reduced axes keep extent
/// 1 when keepdims is set and are removed otherwise. Dynamic extents pass
/// through. Fails for an empty or invalid axis list; the empty-axes meaning
/// (all axes or no-op) is frontend specific and is resolved by the caller.
FailureOr<SmallVector<int64_t>>
inferReductionShape(ArrayRef<int64_t> inputShape, ArrayRef<int64_t> axes,
                    bool keepdims);

/// Reify a reduction with constant axes.
/// Keep reduced axes at extent 1 when keepdims is set. Otherwise, remove them.
/// Empty axes select all axes unless noopWithEmptyAxes is set.
/// Return failure for unknown or invalid axes. A rank-zero result is valid.
LogicalResult reifyReductionWithKeepdims(OpBuilder &b, Location loc, Value data,
                                         Value axes, int64_t keepdims,
                                         int64_t noopWithEmptyAxes,
                                         SmallVectorImpl<OpFoldResult> &out);

/// Same rule with the axes already known; they may be negative or repeated.
LogicalResult reifyReductionWithKeepdims(OpBuilder &b, Location loc, Value data,
                                         ArrayRef<int64_t> axes,
                                         int64_t keepdims,
                                         int64_t noopWithEmptyAxes,
                                         SmallVectorImpl<OpFoldResult> &out);

/// Reify a reduction from constant axes when possible.
/// If the axes cannot be used, query the DPS destination shape.
/// Require a ranked tensor input and at least one result.
LogicalResult reifyReductionShape(OpBuilder &b, Location loc, Value data,
                                  Value axes, int64_t keepdims,
                                  int64_t noopWithEmptyAxes, Operation *op,
                                  ReifiedRankedShapedTypeDims &reified);

/// Store the exact right-aligned broadcast shape in reified.
/// Reject missing results, non-tensor operands, or incompatible shapes.
/// The Hip_DpsOp_Broadcast family uses this interface implementation.
LogicalResult reifyBroadcastShapeFor(OpBuilder &b, Location loc,
                                     ValueRange operands, Operation *op,
                                     ReifiedRankedShapedTypeDims &reified);

/// Fold pad extents as input + leading padding + trailing padding.
/// Require constant pads, constant axes, and static output extents.
/// A null axes operand selects all input axes.
/// Return failure when these conditions do not hold.
LogicalResult reifyPadShape(OpBuilder &b, Location loc, Value data, Value pads,
                            Value axes, SmallVectorImpl<OpFoldResult> &out);

/// Fold tile extents as input.shape[d] * repeats[d].
/// Require constant repeats and static output extents. Otherwise, return
/// failure.
LogicalResult reifyTileShape(OpBuilder &b, Location loc, Value input,
                             Value repeats, SmallVectorImpl<OpFoldResult> &out);

/// Broadcast the input shape against a constant target-shape tensor.
/// Return failure for unknown, invalid, or dynamic output extents.
LogicalResult reifyExpandShape(OpBuilder &b, Location loc, Value input,
                               Value shape, SmallVectorImpl<OpFoldResult> &out);

/// Fold slice extents with the ONNX index, step, and clamping rules.
/// Require constant bounds and static output extents. Otherwise, return
/// failure. Null axes select all input axes. Null steps use a step of 1.
LogicalResult reifySliceShape(OpBuilder &b, Location loc, Value data,
                              Value starts, Value ends, Value axes, Value steps,
                              SmallVectorImpl<OpFoldResult> &out);

/// Fold the range length from constant integer start, limit, and delta tensors.
/// The limit is exclusive. Each operand must contain one element.
/// Return failure if the length cannot be folded.
LogicalResult reifyRangeShape(OpBuilder &b, Location loc, Value start,
                              Value limit, Value delta,
                              SmallVectorImpl<OpFoldResult> &out);

} // namespace hip
} // namespace mlir

#endif // HIP_DIALECT_IR_HIP_SHAPE_UTILS_H

/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_CONVERSION_HIP_CONVERSION_UTILS_H
#define HIP_CONVERSION_HIP_CONVERSION_UTILS_H

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/ArrayRef.h"

#include <optional>

namespace mlir {
namespace hip {

/// Check an imported ranked type against an inferred shape.
/// A dynamic extent is compatible with any extent. Static extents must match.
bool isResultTypeCompatibleWithInferredShape(
    RankedTensorType resultType, llvm::ArrayRef<int64_t> inferredShape);

/// Build a tensor.empty with the exact NumPy broadcast shape.
/// Keep the imported result type and encoding. Reject known shape conflicts.
/// On failure, leave the IR unchanged.
FailureOr<Value> createBroadcastEmptyTensor(OpBuilder &builder, Location loc,
                                            RankedTensorType resultType,
                                            ValueRange operands);

/// Build the tensor.empty destination of a reduction over constant axes.
/// Extents follow reifyReductionWithKeepdims, so the destination agrees with
/// the result-shape reification: with keepdims=0 a dynamic result extent is
/// taken from the data dim it survives from, not from the same position.
/// Reject invalid axes and conflicts with resultType, leaving the IR
/// unchanged.
FailureOr<Value> createReductionEmptyTensor(
    OpBuilder &builder, Location loc, RankedTensorType resultType, Value data,
    llvm::ArrayRef<int64_t> axes, int64_t keepdims, int64_t noopWithEmptyAxes);

/// Build the tensor.empty destination of a matmul. Extents follow
/// reifyMatmulShape, so the destination agrees with the result-shape
/// reification: a batch dim comes from the operand that carries it (right
/// aligned), not from A's dim at the same position. Reject conflicts with
/// resultType, leaving the IR unchanged.
FailureOr<Value> createMatmulEmptyTensor(OpBuilder &builder, Location loc,
                                         RankedTensorType resultType, Value a,
                                         Value b, int64_t transA,
                                         int64_t transB);

/// Largest positive integer exponent unrolled into a hip.mul chain.
inline constexpr int64_t kMaxConstPowUnroll = 16;

/// How x^exponent is emitted for a compile-time scalar exponent.
enum class ConstPowKind {
  Identity,    ///< exponent == 1: x
  MulChain,    ///< integer 2..kMaxConstPowUnroll: hip.mul chain
  Sqrt,        ///< 0.5: hip.sqrt
  Reciprocal,  ///< -1: hip.reciprocal
  RsqrtChain,  ///< -0.5: hip.reciprocal(hip.sqrt)
  NegMulChain, ///< integer -kMaxConstPowUnroll..-2: hip.reciprocal(mul chain)
  Pow,         ///< anything else finite: hip.pow
};

/// Classify \p exponent. Pure; shared by emitConstPow and callers that must
/// know whether a rewrite would fall back to hip.pow. Returns std::nullopt for
/// a non-finite exponent.
std::optional<ConstPowKind> classifyConstPow(double exponent);

/// Emit x^exponent for a compile-time scalar exponent using only HIP ops.
/// The op sequence follows classifyConstPow; mul chains are correct for every
/// input sign. \p x and \p resultType must be ranked tensors of the same
/// element type and shape. Fails without touching the IR otherwise.
FailureOr<Value> emitConstPow(OpBuilder &builder, Location loc, Value ctx,
                              Value x, double exponent,
                              RankedTensorType resultType);

/// Return !hip.context from function argument 0.
FailureOr<Value> getContextArg(Operation *op, PatternRewriter &rewriter);

} // namespace hip
} // namespace mlir

#endif // HIP_CONVERSION_HIP_CONVERSION_UTILS_H

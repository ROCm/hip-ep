/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===----------------------------------------------------------------------===//
// Fold a last-two-dims Transpose into a matmul or gemm operand.
//
//   %kt = hip.transpose(%k) {perm = [0, 1, 3, 2]}
//   %s  = hip.matmul(%q, %kt)
//
// becomes
//
//   %s  = hip.matmul(%q, %k) {transB = 1}
//
// hip.matmul and hip.gemm apply transA / transB inside the hipBLASLt call, so
// the transposed copy is never materialized. A Transpose that is already
// folded (transB = 1) flips back to 0 when it feeds the operand a second time.
//
// This is not a canonicalization: the rocMLIR flow fuses the Transpose into
// its kernel and its int4 weights need transB = 0, so only the
// hip-fold-transpose-into-matmul pass, which the rocMLIR head does not run,
// applies these patterns. The result type and the destination are untouched.
//===----------------------------------------------------------------------===//

#include "HipTransposeUtilsInternal.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"

#include "llvm/ADT/SmallVector.h"

#include <type_traits>

using namespace mlir;
using namespace mlir::hip;

namespace {

/// True when `consumer` is the only reader of `value` that is not a
/// tensor.dim. A tensor.dim reads only the type, which the fold keeps, so it
/// must not block the fold: the shape queries are still unresolved here, and
/// resolving them first would change what the fusions after this pass match.
bool isOnlyReadBy(Value value, Operation *consumer) {
  Operation *reader = nullptr;
  for (OpOperand &use : value.getUses()) {
    if (isa<tensor::DimOp>(use.getOwner()))
      continue;
    if (reader)
      return false;
    reader = use.getOwner();
  }
  return reader == consumer;
}

/// The source of `operand` when it is a Transpose read only by `consumer`
/// that swaps exactly the last two dims. Null otherwise.
Value getLastTwoSwapSource(Value operand, Operation *consumer) {
  auto transpose = operand.getDefiningOp<TransposeOp>();
  if (!transpose || transpose->getNumResults() != 1 ||
      !isOnlyReadBy(transpose->getResult(0), consumer))
    return nullptr;

  SmallVector<int64_t> perm;
  if (!hip::detail::getPermutation(transpose, perm))
    return nullptr;
  const int64_t rank = perm.size();
  if (rank < 2 || perm[rank - 2] != rank - 1 || perm[rank - 1] != rank - 2)
    return nullptr;
  for (int64_t i = 0; i < rank - 2; ++i)
    if (perm[i] != i)
      return nullptr;

  Value source = transpose.getInput();
  if (!isa<RankedTensorType>(source.getType()) ||
      !hip::detail::permutesIntoResultType(source, transpose->getResult(0),
                                           perm))
    return nullptr;
  return source;
}

template <typename OpT, typename GetA, typename GetB>
struct FoldTransposeIntoOperands : public OpRewritePattern<OpT> {
  using OpRewritePattern<OpT>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpT op,
                                PatternRewriter &rewriter) const override {
    if (op->getNumResults() != 1)
      return rewriter.notifyMatchFailure(op, "not in tensor form");

    // The i32 matmul lowering takes no transpose flags (MatmulLowering.cpp).
    if constexpr (std::is_same_v<OpT, MatmulOp>) {
      if (cast<ShapedType>(op.getA().getType()).getElementType().isInteger(32))
        return rewriter.notifyMatchFailure(op, "i32 matmul has no transpose");
    }

    Value a = GetA::get(op);
    Value b = GetB::get(op);
    Value newA = getLastTwoSwapSource(a, op);
    Value newB = getLastTwoSwapSource(b, op);
    if (!newA && !newB)
      return rewriter.notifyMatchFailure(op, "no foldable transpose");

    Operation *oldA = newA ? a.getDefiningOp() : nullptr;
    Operation *oldB = newB ? b.getDefiningOp() : nullptr;
    rewriter.modifyOpInPlace(op, [&] {
      if (newA) {
        GetA::set(op, newA);
        op.setTransA(op.getTransA() ? 0 : 1);
      }
      if (newB) {
        GetB::set(op, newB);
        op.setTransB(op.getTransB() ? 0 : 1);
      }
    });
    // The Transpose's only reader was this op, so it is dead now. Its shape
    // queries move to its destination, which has the result's type.
    for (Operation *dead : {oldA, oldB}) {
      if (!dead)
        continue;
      Value init = cast<DestinationStyleOpInterface>(dead).getDpsInits()[0];
      rewriter.replaceUsesWithIf(dead->getResult(0), init, [](OpOperand &use) {
        return isa<tensor::DimOp>(use.getOwner());
      });
      rewriter.eraseOp(dead);
    }
    return success();
  }
};

struct MatmulA {
  static Value get(MatmulOp op) { return op.getA(); }
  static void set(MatmulOp op, Value v) { op.getAMutable().assign(v); }
};
struct MatmulB {
  static Value get(MatmulOp op) { return op.getB(); }
  static void set(MatmulOp op, Value v) { op.getBMutable().assign(v); }
};
struct GemmA {
  static Value get(GemmOp op) { return op.getInputA(); }
  static void set(GemmOp op, Value v) { op.getInputAMutable().assign(v); }
};
struct GemmB {
  static Value get(GemmOp op) { return op.getInputB(); }
  static void set(GemmOp op, Value v) { op.getInputBMutable().assign(v); }
};

} // namespace

void mlir::hip::populateFoldTransposeIntoMatmulPatterns(
    RewritePatternSet &patterns) {
  MLIRContext *context = patterns.getContext();
  patterns.add<FoldTransposeIntoOperands<MatmulOp, MatmulA, MatmulB>>(context);
  patterns.add<FoldTransposeIntoOperands<GemmOp, GemmA, GemmB>>(context);
}

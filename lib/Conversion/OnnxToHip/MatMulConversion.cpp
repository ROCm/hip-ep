/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "OnnxToHipUtils.h"

#include "mlir/Dialect/Traits.h"

namespace mlir {
namespace hip {
namespace {

// hip.matmul's lowerings broadcast one batch pattern only: a B whose batch dims
// are all 1, which the library path reads with a zero batch stride and the TOSA
// lowering folds into M. Any other batch mismatch -- an unbatched or unit-batch
// A against a batched B, or dims that broadcast in both directions -- is read
// with A's batch stride on the library path (wrong values) and refused by
// HipToTosa, so ONNX's batch broadcast is materialized with hip.expand here.
// Only static shapes are handled; dynamic batch dims keep the old lowering.
// Returns the ops it created, in creation order, so a declined rewrite can
// erase them; leaves `a` and `b` untouched when no broadcast is needed.
// Declines (returning failure, with IR untouched) when a data-copying
// broadcast would exceed hip_expand's kExpandMaxRank (8) limit.
static constexpr int64_t kMaxHipExpandRank = 8;

FailureOr<llvm::SmallVector<mlir::Operation *>>
broadcastMatmulBatch(mlir::PatternRewriter &rewriter, mlir::Location loc,
                     mlir::Value context, mlir::Value &a, mlir::Value &b) {
  auto aType = mlir::dyn_cast<mlir::RankedTensorType>(a.getType());
  auto bType = mlir::dyn_cast<mlir::RankedTensorType>(b.getType());
  if (!aType || !bType || !aType.hasStaticShape() || !bType.hasStaticShape() ||
      aType.getRank() < 2 || bType.getRank() < 2)
    return llvm::SmallVector<mlir::Operation *>{};
  llvm::ArrayRef<int64_t> aBatch = aType.getShape().drop_back(2);
  llvm::ArrayRef<int64_t> bBatch = bType.getShape().drop_back(2);
  if (llvm::all_of(bBatch, [](int64_t dim) { return dim == 1; }))
    return llvm::SmallVector<mlir::Operation *>{};
  llvm::SmallVector<int64_t> batch;
  if (!mlir::OpTrait::util::getBroadcastedShape(aBatch, bBatch, batch))
    return llvm::SmallVector<mlir::Operation *>{}; // inferMatmulShape reports
                                                   // the incompatible pair.

  llvm::SmallVector<mlir::Operation *> created;
  auto broadcast = [&](mlir::Value &value,
                       mlir::RankedTensorType type) -> mlir::LogicalResult {
    llvm::ArrayRef<int64_t> shape = type.getShape();
    llvm::ArrayRef<int64_t> valBatch = shape.drop_back(2);
    if (valBatch == llvm::ArrayRef<int64_t>(batch))
      return mlir::success();
    llvm::SmallVector<int64_t> target(batch);
    target.append(shape.end() - 2, shape.end());
    const int64_t rankDiff = static_cast<int64_t>(batch.size()) -
                             static_cast<int64_t>(valBatch.size());
    if (rankDiff > 0 &&
        llvm::all_of(llvm::ArrayRef<int64_t>(batch).take_front(rankDiff),
                     [](int64_t dim) { return dim == 1; }) &&
        valBatch == llvm::ArrayRef<int64_t>(batch).drop_front(rankDiff)) {
      llvm::SmallVector<mlir::ReassociationIndices> reassociation;
      reassociation.reserve(shape.size());
      mlir::ReassociationIndices leading;
      for (int64_t i : llvm::seq<int64_t>(rankDiff + 1))
        leading.push_back(i);
      reassociation.push_back(std::move(leading));
      for (int64_t i : llvm::seq<int64_t>(1, shape.size()))
        reassociation.push_back({rankDiff + i});
      auto expandShape = mlir::tensor::ExpandShapeOp::create(
          rewriter, loc,
          mlir::RankedTensorType::get(target, type.getElementType()), value,
          reassociation);
      created.push_back(expandShape);
      value = expandShape.getResult();
      return mlir::success();
    }
    auto buildUnitBatchReassociation =
        [](llvm::ArrayRef<bool> keepBatch) {
          llvm::SmallVector<mlir::ReassociationIndices> reassoc;
          mlir::ReassociationIndices pending;
          const int64_t batchRank = static_cast<int64_t>(keepBatch.size());
          for (int64_t i = 0; i < batchRank; ++i) {
            pending.push_back(i);
            if (keepBatch[i]) {
              reassoc.push_back(std::move(pending));
              pending.clear();
            }
          }
          pending.push_back(batchRank);
          reassoc.push_back(std::move(pending));
          reassoc.push_back({batchRank + 1});
          return reassoc;
        };

    mlir::Value expandInput = value;
    llvm::SmallVector<int64_t> expandTarget(target);
    bool unsqueezeAfterExpand = false;
    llvm::SmallVector<bool> keepTargetBatch;
    if (static_cast<int64_t>(target.size()) > kMaxHipExpandRank) {
      keepTargetBatch.reserve(batch.size());
      llvm::SmallVector<int64_t> squeezedTarget;
      for (int64_t dim : batch) {
        const bool keep = dim != 1;
        keepTargetBatch.push_back(keep);
        if (keep)
          squeezedTarget.push_back(dim);
      }
      squeezedTarget.append(shape.end() - 2, shape.end());
      if (static_cast<int64_t>(squeezedTarget.size()) > kMaxHipExpandRank)
        return mlir::failure();

      llvm::SmallVector<bool> keepValBatch;
      llvm::SmallVector<int64_t> squeezedValShape;
      bool droppedValDim = false;
      for (int64_t i = 0, e = static_cast<int64_t>(valBatch.size()); i < e;
           ++i) {
        const bool keep = keepTargetBatch[rankDiff + i];
        keepValBatch.push_back(keep);
        if (keep)
          squeezedValShape.push_back(valBatch[i]);
        else
          droppedValDim = true;
      }
      if (droppedValDim) {
        squeezedValShape.append(shape.end() - 2, shape.end());
        auto collapseOp = mlir::tensor::CollapseShapeOp::create(
            rewriter, loc,
            mlir::RankedTensorType::get(squeezedValShape,
                                        type.getElementType()),
            value, buildUnitBatchReassociation(keepValBatch));
        created.push_back(collapseOp);
        expandInput = collapseOp.getResult();
      }
      expandTarget = std::move(squeezedTarget);
      unsqueezeAfterExpand = true;
    }

    auto shapeType = mlir::RankedTensorType::get(
        {static_cast<int64_t>(expandTarget.size())}, rewriter.getI64Type());
    auto shapeOp = mlir::arith::ConstantOp::create(
        rewriter, loc, shapeType,
        mlir::DenseElementsAttr::get(shapeType, llvm::ArrayRef(expandTarget)));
    auto init = mlir::tensor::EmptyOp::create(rewriter, loc, expandTarget,
                                              type.getElementType());
    auto expand = mlir::hip::ExpandOp::create(
        rewriter, loc, context, expandInput, shapeOp.getResult(),
        init.getResult());
    created.append({shapeOp, init, expand});
    mlir::Value expandedVal = expand->getResult(0);
    if (unsqueezeAfterExpand) {
      auto expandShape = mlir::tensor::ExpandShapeOp::create(
          rewriter, loc,
          mlir::RankedTensorType::get(target, type.getElementType()),
          expandedVal, buildUnitBatchReassociation(keepTargetBatch));
      created.push_back(expandShape);
      expandedVal = expandShape.getResult();
    }
    value = expandedVal;
    return mlir::success();
  };
  if (failed(broadcast(a, aType)) || failed(broadcast(b, bType))) {
    for (mlir::Operation *createdOp : llvm::reverse(created))
      rewriter.eraseOp(createdOp);
    return mlir::failure();
  }
  return created;
}

/// onnx.MatMul -> hip.hipblaslt.matmul
struct MatMulToHip : public mlir::RewritePattern {
  MatMulToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.MatMul", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;

private:
  mlir::LogicalResult rewriteVectorOperand(
      mlir::Operation *op, mlir::PatternRewriter &rewriter, mlir::Value context,
      mlir::Value a, mlir::Value b, mlir::RankedTensorType aType,
      mlir::RankedTensorType bType, mlir::RankedTensorType resultType,
      int64_t transA, int64_t transB) const;
};

// ONNX MatMul follows numpy.matmul: a 1-D A is promoted to [1, K] and a 1-D B
// to [K, 1], and the inserted dims are dropped from the result. hip.matmul
// needs rank >= 2 on both sides, so the operands are expanded, multiplied and
// the result collapsed back to the type the importer declared.
//
// Before: %y = "onnx.MatMul"(%a, %w) : (tensor<2x8x16xf32>, tensor<16xf32>)
//                                     -> tensor<2x8xf32>
// After:  %w2 = tensor.expand_shape %w [[0, 1]] : tensor<16x1xf32>
//         %m = hip.matmul ins(%a, %w2) outs(%init : tensor<2x8x1xf32>)
//         %y = tensor.collapse_shape %m [[0], [1, 2]] : tensor<2x8xf32>
mlir::LogicalResult MatMulToHip::rewriteVectorOperand(
    mlir::Operation *op, mlir::PatternRewriter &rewriter, mlir::Value context,
    mlir::Value a, mlir::Value b, mlir::RankedTensorType aType,
    mlir::RankedTensorType bType, mlir::RankedTensorType resultType,
    int64_t transA, int64_t transB) const {
  const bool promoteA = aType.getRank() == 1;
  const bool promoteB = bType.getRank() == 1;
  // Only rank >= 2 operands can carry a last-two-dim transpose.
  if ((promoteA && transA) || (promoteB && transB))
    return rewriter.notifyMatchFailure(op, "matmul.vector_operand_transposed");
  llvm::SmallVector<int64_t> aShape(aType.getShape());
  llvm::SmallVector<int64_t> bShape(bType.getShape());
  if (promoteA)
    aShape.insert(aShape.begin(), 1);
  if (promoteB)
    bShape.push_back(1);

  // broadcastMatmulBatch only handles static shapes. When A is promoted from a
  // vector, decline before emitting IR if dynamic extents skip broadcasting A
  // against a B whose batch dims are not all statically 1.
  if (promoteA && (!aType.hasStaticShape() || !bType.hasStaticShape()) &&
      !llvm::all_of(llvm::ArrayRef<int64_t>(bShape).drop_back(2),
                    [](int64_t dim) { return dim == 1; }))
    return rewriter.notifyMatchFailure(
        op, "matmul.vector_a_dynamic_batched_broadcast");

  // Validate on the promoted shapes before building anything, so a decline
  // leaves the IR unchanged.
  FailureOr<llvm::SmallVector<int64_t>> promotedShape = inferMatmulShape(
      aShape, bShape, [&] { return op->emitError(); }, transA, transB);
  if (failed(promotedShape))
    return mlir::failure();
  const int64_t promotedRank = promotedShape->size();
  const int64_t targetRank = promotedRank - promoteA - promoteB;
  llvm::SmallVector<int64_t> collapsedShape;
  collapsedShape.reserve(targetRank);
  llvm::append_range(collapsedShape,
                     llvm::ArrayRef<int64_t>(*promotedShape).drop_back(2));
  if (!promoteA)
    collapsedShape.push_back((*promotedShape)[promotedRank - 2]);
  if (!promoteB)
    collapsedShape.push_back((*promotedShape)[promotedRank - 1]);
  if (!isResultTypeCompatibleWithInferredShape(resultType, collapsedShape))
    return rewriter.notifyMatchFailure(op, "matmul.vector_result_shape");

  mlir::Location loc = op->getLoc();
  llvm::SmallVector<mlir::ReassociationIndices> pairToVector = {{0, 1}};
  llvm::SmallVector<mlir::Operation *> expanded;
  auto expand = [&](mlir::Value value, llvm::ArrayRef<int64_t> shape,
                    mlir::Type elemType) {
    llvm::SmallVector<mlir::OpFoldResult> outputShape;
    for (int64_t dim : shape) {
      if (mlir::ShapedType::isDynamic(dim)) {
        auto dimOp = mlir::tensor::DimOp::create(rewriter, loc, value, 0);
        expanded.push_back(dimOp);
        outputShape.push_back(dimOp.getResult());
      } else {
        outputShape.push_back(rewriter.getIndexAttr(dim));
      }
    }
    auto expandOp = mlir::tensor::ExpandShapeOp::create(
        rewriter, loc, mlir::RankedTensorType::get(shape, elemType), value,
        pairToVector, outputShape);
    expanded.push_back(expandOp);
    return expandOp.getResult();
  };
  if (promoteA)
    a = expand(a, aShape, aType.getElementType());
  if (promoteB)
    b = expand(b, bShape, bType.getElementType());
  FailureOr<llvm::SmallVector<mlir::Operation *>> broadcastOps =
      broadcastMatmulBatch(rewriter, loc, context, a, b);
  if (failed(broadcastOps)) {
    for (mlir::Operation *created : llvm::reverse(expanded))
      rewriter.eraseOp(created);
    return rewriter.notifyMatchFailure(
        op, "matmul batch broadcast requires hip.expand rank > 8");
  }
  expanded.append(*broadcastOps);

  auto promotedType = mlir::RankedTensorType::get(
      *promotedShape, resultType.getElementType(), resultType.getEncoding());
  FailureOr<mlir::Value> init = createMatmulEmptyTensor(
      rewriter, loc, promotedType, a, b, transA, transB);
  if (failed(init)) {
    // A declined rewrite must leave the IR as it was.
    for (mlir::Operation *created : llvm::reverse(expanded))
      rewriter.eraseOp(created);
    return rewriter.notifyMatchFailure(
        op, "matmul destination does not match the operand shapes");
  }
  llvm::SmallVector<mlir::NamedAttribute> attrs = {
      rewriter.getNamedAttr("transA", rewriter.getI64IntegerAttr(transA)),
      rewriter.getNamedAttr("transB", rewriter.getI64IntegerAttr(transB))};
  llvm::SmallVector<mlir::Value> operands = {context, a, b, *init};
  mlir::Value product =
      mlir::hip::MatmulOp::create(rewriter, loc, operands, attrs).getResult(0);

  // The promoted unit dims are the trailing ones; fold them into the last
  // kept dim. Both operands 1-D gives a rank-0 result and no groups.
  llvm::SmallVector<mlir::ReassociationIndices> collapse;
  for (int64_t dim : llvm::seq<int64_t>(targetRank))
    collapse.push_back({dim});
  if (!collapse.empty())
    for (int64_t dim : llvm::seq<int64_t>(targetRank, promotedRank))
      collapse.back().push_back(dim);
  auto collapsedType = mlir::RankedTensorType::get(
      collapsedShape, resultType.getElementType(), resultType.getEncoding());
  mlir::Value collapsed = mlir::tensor::CollapseShapeOp::create(
                              rewriter, loc, collapsedType, product, collapse)
                              .getResult();
  if (collapsedType != resultType)
    collapsed =
        mlir::tensor::CastOp::create(rewriter, loc, resultType, collapsed)
            .getResult();
  rewriter.replaceOp(op, collapsed);
  return mlir::success();
}

mlir::LogicalResult
MatMulToHip::matchAndRewrite(mlir::Operation *op,
                             mlir::PatternRewriter &rewriter) const {
  auto ctxOrFailure = getContextArg(op, rewriter);
  if (mlir::failed(ctxOrFailure))
    return mlir::failure();
  mlir::Value context = *ctxOrFailure;

  mlir::Location loc = op->getLoc();
  mlir::Value a = op->getOperand(0);
  mlir::Value b = op->getOperand(1);
  auto resultType =
      mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());

  int64_t transA = 0;
  int64_t transB = 0;
  // TransposeMatMulFold stamps these with getI64IntegerAttr, i.e. signless i64,
  // so read through getValue(); getSInt() asserts on a non-signed type.
  if (auto attr = op->getAttrOfType<mlir::IntegerAttr>("hipdnn.transA"))
    transA = attr.getValue().getSExtValue();
  if (auto attr = op->getAttrOfType<mlir::IntegerAttr>("hipdnn.transB"))
    transB = attr.getValue().getSExtValue();

  auto aType = mlir::dyn_cast<mlir::RankedTensorType>(a.getType());
  auto bType = mlir::dyn_cast<mlir::RankedTensorType>(b.getType());
  if (aType && bType && (aType.getRank() == 1 || bType.getRank() == 1))
    return rewriteVectorOperand(op, rewriter, context, a, b, aType, bType,
                                resultType, transA, transB);

  // MatMul: result[..., M, N] = A[..., M, K] @ B[..., K, N]. The destination
  // takes its extents from the same rule as hip.matmul's result-shape
  // reification: a batch dim comes from the operand that carries it, which is
  // B's when A has no such dim or it is 1.
  FailureOr<llvm::SmallVector<mlir::Operation *>> broadcastOps =
      broadcastMatmulBatch(rewriter, loc, context, a, b);
  if (failed(broadcastOps))
    return rewriter.notifyMatchFailure(
        op, "matmul batch broadcast requires hip.expand rank > 8");
  FailureOr<mlir::Value> init =
      createMatmulEmptyTensor(rewriter, loc, resultType, a, b, transA, transB);
  if (failed(init)) {
    // A declined rewrite must leave the IR as it was.
    for (mlir::Operation *created : llvm::reverse(*broadcastOps))
      rewriter.eraseOp(created);
    return rewriter.notifyMatchFailure(
        op, "matmul destination does not match the operand shapes");
  }
  llvm::SmallVector<mlir::NamedAttribute> attrs;
  attrs.push_back(
      rewriter.getNamedAttr("transA", rewriter.getI64IntegerAttr(transA)));
  attrs.push_back(
      rewriter.getNamedAttr("transB", rewriter.getI64IntegerAttr(transB)));
  llvm::SmallVector<mlir::Value> operands = {context, a, b, *init};
  auto hipOp = mlir::hip::MatmulOp::create(rewriter, loc, operands, attrs);
  rewriter.replaceOp(op, hipOp.getResult(0));
  return mlir::success();
}

} // namespace

void populateMatMulConversionPatterns(RewritePatternSet &patterns,
                                      MLIRContext *ctx) {
  patterns.add<MatMulToHip>(ctx);
}

} // namespace hip
} // namespace mlir

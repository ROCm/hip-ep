/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "OnnxToHipUtils.h"

#include "mlir/Dialect/Traits.h"

namespace mlir {
namespace hip {
namespace {

/// Broadcast the batch dims of \p operand to \p batch with hip.expand, keeping
/// its two matrix dims. The target ends in [1, 1], which Expand broadcasts
/// against the operand, so dynamic matrix dims need no runtime shape.
static mlir::Value expandBatch(mlir::PatternRewriter &rewriter,
                               mlir::Location loc, mlir::Value context,
                               mlir::Value operand,
                               llvm::ArrayRef<int64_t> batch) {
  auto type = mlir::cast<mlir::RankedTensorType>(operand.getType());
  const int64_t rank = type.getRank();
  llvm::SmallVector<int64_t> shape(batch);
  shape.push_back(type.getDimSize(rank - 2));
  shape.push_back(type.getDimSize(rank - 1));

  llvm::SmallVector<int64_t> target(batch);
  target.append({1, 1});
  auto shapeType = mlir::RankedTensorType::get(
      {static_cast<int64_t>(target.size())}, rewriter.getI64Type());
  mlir::Value shapeValue = mlir::arith::ConstantOp::create(
      rewriter, loc, shapeType,
      mlir::DenseElementsAttr::get(shapeType, llvm::ArrayRef<int64_t>(target)));

  llvm::SmallVector<mlir::Value> dynSizes;
  for (int64_t i : {rank - 2, rank - 1})
    if (type.isDynamicDim(i))
      dynSizes.push_back(
          mlir::tensor::DimOp::create(rewriter, loc, operand, i));
  mlir::Value init = mlir::tensor::EmptyOp::create(
      rewriter, loc, shape, type.getElementType(), dynSizes);
  return mlir::hip::ExpandOp::create(rewriter, loc, context, operand,
                                     shapeValue, init)
      ->getResult(0);
}

/// hip.matmul takes its batch count from A and steps B either not at all (B's
/// batch dims multiply to 1) or once per batch of A. Any other numpy batch
/// broadcast, such as grouped-query attention scores [G, H, M, K] @
/// [G, 1, K, N], would read B out of bounds. When B broadcasts only over the
/// batch dims next to its matrix and A is not transposed, those dims fold into
/// M without a copy; any other partial broadcast expands the short operand to
/// the result batch.
struct BatchPlan {
  enum Kind { None, FoldIntoM, Expand };
  Kind kind = None;
  llvm::SmallVector<int64_t> batch;
  // FoldIntoM: first batch dim that B broadcasts over.
  int64_t foldStart = 0;
  bool expandA = false;
  bool expandB = false;
};

static BatchPlan planBatchBroadcast(mlir::RankedTensorType aType,
                                    mlir::RankedTensorType bType,
                                    int64_t transA) {
  BatchPlan plan;
  if (aType.getRank() < 2 || bType.getRank() < 2)
    return plan;
  llvm::ArrayRef<int64_t> aBatch = aType.getShape().drop_back(2);
  llvm::ArrayRef<int64_t> bBatch = bType.getShape().drop_back(2);
  if (mlir::ShapedType::isDynamicShape(aBatch) ||
      mlir::ShapedType::isDynamicShape(bBatch))
    return plan;
  llvm::SmallVector<int64_t> batch;
  if (!mlir::OpTrait::util::getBroadcastedShape(aBatch, bBatch, batch) ||
      batch.empty())
    return plan;

  auto padded = [&](llvm::ArrayRef<int64_t> dims) {
    llvm::SmallVector<int64_t> out(batch.size() - dims.size(), 1);
    out.append(dims.begin(), dims.end());
    return out;
  };
  auto isShared = [](llvm::ArrayRef<int64_t> dims) {
    return llvm::all_of(dims, [](int64_t d) { return d == 1; });
  };
  // An A shared by every batch is left as is: the rocMLIR lowering folds B's
  // batch into N for it instead of copying A.
  plan.expandA = !isShared(aBatch) && padded(aBatch) != batch;
  plan.expandB = !isShared(bBatch) && padded(bBatch) != batch;
  if (!plan.expandA && !plan.expandB)
    return plan;
  plan.batch = batch;

  const int64_t rank = static_cast<int64_t>(batch.size());
  if (!plan.expandA && transA == 0 && bType.getRank() == aType.getRank()) {
    int64_t start = rank;
    while (start > 0 && bBatch[start - 1] == 1)
      --start;
    const bool prefixMatches = llvm::equal(
        bBatch.take_front(start), llvm::ArrayRef(batch).take_front(start));
    if (start > 0 && start < rank && prefixMatches) {
      plan.kind = BatchPlan::FoldIntoM;
      plan.foldStart = start;
      return plan;
    }
  }
  plan.kind = BatchPlan::Expand;
  return plan;
}

/// \p type with each \p reassoc group collapsed to one dim.
static mlir::RankedTensorType
collapsedType(mlir::RankedTensorType type,
              llvm::ArrayRef<mlir::ReassociationIndices> reassoc) {
  llvm::SmallVector<int64_t> shape;
  for (const mlir::ReassociationIndices &group : reassoc) {
    int64_t extent = 1;
    for (int64_t i : group) {
      if (type.isDynamicDim(i)) {
        extent = mlir::ShapedType::kDynamic;
        break;
      }
      extent *= type.getDimSize(i);
    }
    shape.push_back(extent);
  }
  return mlir::RankedTensorType::get(shape, type.getElementType());
}

/// result[..., H, M, N] = A[..., H, M, K] @ B[..., 1, K, N] as one batched
/// matmul over [..., H*M, K] @ [..., K, N]: A's broadcast batch dims and M
/// collapse into one row dim, B drops its unit dims, and the product expands
/// back. Every reshape is a view.
static mlir::Value
buildFoldedMatmul(mlir::PatternRewriter &rewriter, mlir::Location loc,
                  mlir::Value context, mlir::Value a, mlir::Value b,
                  mlir::Value init, mlir::RankedTensorType resultType,
                  int64_t foldStart,
                  llvm::ArrayRef<mlir::NamedAttribute> attrs) {
  const int64_t rank = resultType.getRank();
  llvm::SmallVector<mlir::ReassociationIndices> rowReassoc;
  for (int64_t i : llvm::seq<int64_t>(0, foldStart))
    rowReassoc.push_back({i});
  mlir::ReassociationIndices rows;
  for (int64_t i : llvm::seq<int64_t>(foldStart, rank - 1))
    rows.push_back(i);
  rowReassoc.push_back(rows);
  rowReassoc.push_back({rank - 1});

  // B's unit batch dims join the batch dim before them.
  llvm::SmallVector<mlir::ReassociationIndices> bReassoc;
  for (int64_t i : llvm::seq<int64_t>(0, foldStart - 1))
    bReassoc.push_back({i});
  mlir::ReassociationIndices lastBatch;
  for (int64_t i : llvm::seq<int64_t>(foldStart - 1, rank - 2))
    lastBatch.push_back(i);
  bReassoc.push_back(lastBatch);
  bReassoc.push_back({rank - 2});
  bReassoc.push_back({rank - 1});

  auto aType = mlir::cast<mlir::RankedTensorType>(a.getType());
  auto bType = mlir::cast<mlir::RankedTensorType>(b.getType());
  mlir::Value foldedA = mlir::tensor::CollapseShapeOp::create(
      rewriter, loc, collapsedType(aType, rowReassoc), a, rowReassoc);
  mlir::Value foldedB = mlir::tensor::CollapseShapeOp::create(
      rewriter, loc, collapsedType(bType, bReassoc), b, bReassoc);
  mlir::Value foldedInit = mlir::tensor::CollapseShapeOp::create(
      rewriter, loc, collapsedType(resultType, rowReassoc), init, rowReassoc);

  llvm::SmallVector<mlir::Value> operands = {context, foldedA, foldedB,
                                             foldedInit};
  mlir::Value product =
      mlir::hip::MatmulOp::create(rewriter, loc, operands, attrs).getResult(0);

  llvm::SmallVector<mlir::OpFoldResult> outputShape;
  for (int64_t i : llvm::seq<int64_t>(0, rank)) {
    if (resultType.isDynamicDim(i))
      outputShape.push_back(
          mlir::tensor::DimOp::create(rewriter, loc, init, i).getResult());
    else
      outputShape.push_back(rewriter.getIndexAttr(resultType.getDimSize(i)));
  }
  return mlir::tensor::ExpandShapeOp::create(rewriter, loc, resultType, product,
                                             rowReassoc, outputShape)
      .getResult();
}

/// onnx.MatMul -> hip.matmul (custom dense GEMM).
struct MatMulToHip : public mlir::RewritePattern {
  MatMulToHip(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.MatMul", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override;
};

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

  // MatMul: result[..., M, N] = A[..., M, K] @ B[..., K, N]. The destination
  // takes its extents from the same rule as hip.matmul's result-shape
  // reification: a batch dim comes from the operand that carries it, which is
  // B's when A has no such dim or it is 1. It inserts IR only on success, and
  // nothing below fails, so a match failure leaves the IR untouched.
  FailureOr<mlir::Value> init =
      createMatmulEmptyTensor(rewriter, loc, resultType, a, b, transA, transB);
  if (failed(init))
    return rewriter.notifyMatchFailure(
        op, "matmul destination does not match the operand shapes");
  llvm::SmallVector<mlir::NamedAttribute> attrs;
  attrs.push_back(
      rewriter.getNamedAttr("transA", rewriter.getI64IntegerAttr(transA)));
  attrs.push_back(
      rewriter.getNamedAttr("transB", rewriter.getI64IntegerAttr(transB)));

  const BatchPlan plan = planBatchBroadcast(
      mlir::cast<mlir::RankedTensorType>(a.getType()),
      mlir::cast<mlir::RankedTensorType>(b.getType()), transA);
  if (plan.kind == BatchPlan::FoldIntoM) {
    rewriter.replaceOp(op,
                       buildFoldedMatmul(rewriter, loc, context, a, b, *init,
                                         resultType, plan.foldStart, attrs));
    return mlir::success();
  }
  if (plan.kind == BatchPlan::Expand) {
    if (plan.expandA)
      a = expandBatch(rewriter, loc, context, a, plan.batch);
    if (plan.expandB)
      b = expandBatch(rewriter, loc, context, b, plan.batch);
  }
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

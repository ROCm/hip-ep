/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- conv1x1_transpose_to_matmul.cpp - 1x1 conv read channels-last ------===//
//
// A 1x1 Conv with unit stride contracts the channel axis independently at
// every spatial position:
//
//   conv[n, m, s] = bias[m] + sum_c x[n, c, s] * W[m, c]
//
// Read through a transpose to channels-last, that is one GEMM per batch
// element, with the spatial positions as rows:
//
//   out[n, s, m] = bias[m] + sum_c x[n, c, s] * W[m, c]
//                = (x[n]^T @ W^T)[s, m] + bias[m]
//
// x[n] is [C, S] and W is [M, C] in memory, so both operands are read
// transposed, which hipBLASLt does through its operand flags rather than by
// moving data. The bias is one value per output column, which the matmul
// adds in its epilogue.
//
// Why this is a native C++ pattern and when it applies is in the header; what
// follows is the IR it emits.
//
//   Before:
//     %y = hip.conv(%ctx) ins(%x, %w, %b)  outs(...) : tensor<N x M x H x W>
//     %t = hip.transpose(%ctx) ins(%y) outs(...) {perm = [0, 2, 3, 1]}
//                                                  : tensor<N x H x W x M>
//   After:
//     %xs = tensor.collapse_shape %x [[0], [1], [2, 3]] : tensor<N x C x HW>
//     %wf = tensor.collapse_shape %w [[0], [1, 2, 3]]   : tensor<M x C>
//     %mm = hip.matmul(%ctx) ins(%xs, %wf, %b) outs(...)
//               {transA = 1, transB = 1}                : tensor<N x HW x M>
//     %t  = tensor.expand_shape %mm [[0], [1, 2], [3]]  : tensor<N x H x W x M>
//
// With a single spatial axis there is nothing to flatten, so the input
// reshape and the output reshape are both omitted.
//===----------------------------------------------------------------------===//

#include "conv1x1_transpose_to_matmul.hpp"

#include "hip/Dialect/IR/HipDialect.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>

namespace hip {
namespace fusion_transform {
namespace {

llvm::SmallVector<int64_t> readI64Array(mlir::ArrayAttr attr) {
  llvm::SmallVector<int64_t> values;
  if (!attr)
    return values;
  for (mlir::Attribute a : attr)
    if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(a))
      values.push_back(ia.getValue().getSExtValue());
  return values;
}

/// True for the permutation [0, 2, ..., rank-1, 1], which moves the channel
/// axis of a channels-first tensor to the end.
bool isToChannelsLast(llvm::ArrayRef<int64_t> perm, int64_t rank) {
  if (static_cast<int64_t>(perm.size()) != rank || perm.front() != 0 ||
      perm.back() != 1)
    return false;
  for (int64_t i : llvm::seq<int64_t>(1, rank - 1))
    if (perm[i] != i + 1)
      return false;
  return true;
}

struct Conv1x1TransposeToMatmul
    : public mlir::OpRewritePattern<mlir::hip::TransposeOp> {
  Conv1x1TransposeToMatmul(mlir::MLIRContext *ctx, mlir::PatternBenefit benefit)
      : mlir::OpRewritePattern<mlir::hip::TransposeOp>(ctx, benefit) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::TransposeOp transpose,
                  mlir::PatternRewriter &rewriter) const override {
    // Runs pre-bufferization, where a HIP DPS op carries its result as a
    // tensor. In memref mode there is no result to replace.
    if (transpose->getNumResults() != 1)
      return rewriter.notifyMatchFailure(transpose, "transpose.no_tensor");

    auto conv = transpose.getInput().getDefiningOp<mlir::hip::ConvOp>();
    if (!conv || conv->getNumResults() != 1)
      return rewriter.notifyMatchFailure(transpose, "transpose.not_of_conv");
    // Another reader would still need the channels-first result, so the conv
    // would stay and the matmul would only add work.
    if (!conv->getResult(0).hasOneUse())
      return rewriter.notifyMatchFailure(conv, "conv.multiple_uses");

    mlir::Value x = conv.getInput();
    mlir::Value w = conv.getWeights();
    mlir::Value bias = conv.getBias();
    auto xType = mlir::dyn_cast<mlir::RankedTensorType>(x.getType());
    auto wType = mlir::dyn_cast<mlir::RankedTensorType>(w.getType());
    auto yType =
        mlir::dyn_cast<mlir::RankedTensorType>(conv->getResult(0).getType());
    auto tType = mlir::dyn_cast<mlir::RankedTensorType>(
        transpose->getResult(0).getType());
    if (!xType || !wType || !yType || !tType)
      return rewriter.notifyMatchFailure(conv, "conv.not_ranked");

    const int64_t rank = xType.getRank();
    if (rank < 3 || wType.getRank() != rank || yType.getRank() != rank ||
        tType.getRank() != rank)
      return rewriter.notifyMatchFailure(conv, "conv.rank_mismatch");
    const int64_t nSpatial = rank - 2;

    if (!isToChannelsLast(readI64Array(transpose.getPerm()), rank))
      return rewriter.notifyMatchFailure(transpose, "transpose.perm");

    // hip.matmul reads 2-byte elements as f16, so bf16 would be misread, and
    // its bias epilogue covers f16 and f32 only.
    mlir::Type elemType = xType.getElementType();
    if (!elemType.isF16() && !elemType.isF32())
      return rewriter.notifyMatchFailure(conv, "conv.element_type");
    if (wType.getElementType() != elemType ||
        yType.getElementType() != elemType ||
        tType.getElementType() != elemType)
      return rewriter.notifyMatchFailure(conv, "conv.mixed_element_types");
    auto biasType =
        bias ? mlir::dyn_cast<mlir::RankedTensorType>(bias.getType()) : nullptr;
    if (bias && (!biasType || biasType.getRank() != 1 ||
                 biasType.getElementType() != elemType))
      return rewriter.notifyMatchFailure(conv, "conv.bias_type");

    if (conv.getGroup() != 1)
      return rewriter.notifyMatchFailure(conv, "conv.group_ne_1");
    auto allEqual = [](llvm::ArrayRef<int64_t> values, int64_t expected) {
      return llvm::all_of(values, [&](int64_t v) { return v == expected; });
    };
    llvm::SmallVector<int64_t> strides = readI64Array(conv.getStrides());
    llvm::SmallVector<int64_t> pads = readI64Array(conv.getPads());
    llvm::SmallVector<int64_t> dilations = readI64Array(conv.getDilations());
    if (static_cast<int64_t>(strides.size()) != nSpatial ||
        !allEqual(strides, 1))
      return rewriter.notifyMatchFailure(conv, "conv.stride_ne_1");
    if (!allEqual(pads, 0))
      return rewriter.notifyMatchFailure(conv, "conv.has_padding");
    if (!allEqual(dilations, 1))
      return rewriter.notifyMatchFailure(conv, "conv.has_dilation");
    if (!allEqual(wType.getShape().drop_front(2), 1))
      return rewriter.notifyMatchFailure(conv, "conv.kernel_not_1x1");

    // Batch is the only extent left dynamic: the reshapes and the matmul init
    // below restate every other one as a constant.
    const int64_t N = xType.getDimSize(0);
    const int64_t C = xType.getDimSize(1);
    const int64_t M = wType.getDimSize(0);
    if (C == mlir::ShapedType::kDynamic || M == mlir::ShapedType::kDynamic)
      return rewriter.notifyMatchFailure(conv, "conv.channels_dynamic");
    if (wType.getDimSize(1) != C || yType.getDimSize(1) != M)
      return rewriter.notifyMatchFailure(conv, "conv.channels_mismatch");
    llvm::ArrayRef<int64_t> spatial = xType.getShape().drop_front(2);
    if (llvm::any_of(spatial,
                     [](int64_t s) { return mlir::ShapedType::isDynamic(s); }))
      return rewriter.notifyMatchFailure(conv, "conv.spatial_dynamic");
    if (yType.getShape().drop_front(2) != spatial)
      return rewriter.notifyMatchFailure(conv, "conv.spatial_mismatch");
    if (bias && biasType.getDimSize(0) != M)
      return rewriter.notifyMatchFailure(conv, "conv.bias_length");
    // The transpose result must be exactly [N, S..., M] for the expand below
    // to stand in for it.
    if (tType.getShape().drop_front(1).drop_back(1) != spatial ||
        tType.getDimSize(rank - 1) != M ||
        tType.isDynamicDim(0) != xType.isDynamicDim(0) ||
        (!xType.isDynamicDim(0) && tType.getDimSize(0) != N))
      return rewriter.notifyMatchFailure(transpose, "transpose.result_type");

    int64_t P = 1;
    for (int64_t s : spatial)
      P *= s;

    mlir::Location loc = transpose.getLoc();
    mlir::Value ctx = conv.getCtx();

    mlir::Value dynBatch;
    if (xType.isDynamicDim(0))
      dynBatch = mlir::tensor::DimOp::create(rewriter, loc, x, 0).getResult();

    // [N, C, S_0, ..., S_{d-1}] -> [N, C, P]
    mlir::Value xFlat = x;
    if (nSpatial > 1) {
      llvm::SmallVector<mlir::ReassociationIndices> reassoc{{0}, {1}, {}};
      for (int64_t i : llvm::seq<int64_t>(2, rank))
        reassoc[2].push_back(i);
      xFlat = mlir::tensor::CollapseShapeOp::create(
          rewriter, loc, mlir::RankedTensorType::get({N, C, P}, elemType), x,
          reassoc);
    }

    // [M, C, 1, ..., 1] -> [M, C]
    llvm::SmallVector<mlir::ReassociationIndices> wReassoc{{0}, {}};
    for (int64_t i : llvm::seq<int64_t>(1, rank))
      wReassoc[1].push_back(i);
    mlir::Value wFlat = mlir::tensor::CollapseShapeOp::create(
        rewriter, loc, mlir::RankedTensorType::get({M, C}, elemType), w,
        wReassoc);

    auto mmType = mlir::RankedTensorType::get({N, P, M}, elemType);
    llvm::SmallVector<mlir::Value> mmDynSizes;
    if (dynBatch)
      mmDynSizes.push_back(dynBatch);
    mlir::Value mmInit =
        mlir::tensor::EmptyOp::create(rewriter, loc, mmType.getShape(),
                                      elemType, mmDynSizes)
            .getResult();

    llvm::SmallVector<mlir::Value> mmOperands{ctx, xFlat, wFlat};
    if (bias)
      mmOperands.push_back(bias);
    mmOperands.push_back(mmInit);
    // A arrives as [N, C, P] and B as [M, C]; the matmul wants [N, P, C] and
    // [C, M], and gets them by reading both operands transposed.
    llvm::SmallVector<mlir::NamedAttribute> mmAttrs{
        rewriter.getNamedAttr("transA", rewriter.getI64IntegerAttr(1)),
        rewriter.getNamedAttr("transB", rewriter.getI64IntegerAttr(1))};
    mlir::Value mm =
        mlir::hip::MatmulOp::create(rewriter, loc, mmOperands, mmAttrs)
            ->getResult(0);

    // [N, P, M] -> [N, S_0, ..., S_{d-1}, M]
    mlir::Value result = mm;
    if (nSpatial > 1) {
      llvm::SmallVector<mlir::ReassociationIndices> reassoc{
          {0}, {}, {rank - 1}};
      llvm::SmallVector<mlir::OpFoldResult> sizes{
          dynBatch ? mlir::OpFoldResult(dynBatch)
                   : mlir::OpFoldResult(rewriter.getIndexAttr(N))};
      for (int64_t i : llvm::seq<int64_t>(0, nSpatial)) {
        reassoc[1].push_back(1 + i);
        sizes.push_back(rewriter.getIndexAttr(spatial[i]));
      }
      sizes.push_back(rewriter.getIndexAttr(M));
      result = mlir::tensor::ExpandShapeOp::create(rewriter, loc, tType, mm,
                                                   reassoc, sizes);
    }

    rewriter.replaceOp(transpose, result);
    rewriter.eraseOp(conv);
    return mlir::success();
  }
};

} // namespace

void populateConv1x1TransposeToMatmulPattern(mlir::RewritePatternSet &patterns,
                                             mlir::PatternBenefit benefit) {
  patterns.add<Conv1x1TransposeToMatmul>(patterns.getContext(), benefit);
}

} // namespace fusion_transform
} // namespace hip

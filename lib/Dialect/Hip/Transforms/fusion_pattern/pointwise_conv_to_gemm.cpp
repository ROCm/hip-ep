/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- pointwise_conv_to_gemm.cpp - 1x1 hip.conv as a GEMM ----------------===//
//
// Why and when: pointwise_conv_to_gemm.hpp. The IR for N == 1, a stride of 2,
// 1024 -> 2048 channels over 14x14 (the resnet50 layer4.0 downsample):
//
//   Before:
//     %y = hip.conv(%ctx) ins(%x, %w, %b) outs(%init : tensor<1x2048x7x7>)
//            {strides = [2, 2]}          // %w : tensor<2048x1024x1x1>
//   After:
//     %s  = tensor.extract_slice %x[0,0,0,0] [1,1024,7,7] [1,1,2,2]
//     %xc = tensor.collapse_shape %s [[0,1],[2,3]]      -> [1024, 49]
//     %wt = hip.constant dense<W^T>                     -> [1024, 2048]
//     %g  = hip.gemm(%ctx) ins(%xc, %wt, %b) outs(...)  -> [49, 2048]
//            {transA = 1}                // A is read as [49, 1024]
//     %r  = tensor.expand_shape %g [[0,1],[2,3]]        -> [7, 7, 1, 2048]
//     %y  = hip.transpose %r {perm = [2, 3, 0, 1]}      -> [1, 2048, 7, 7]
//
// This is the form that results when the same conv is written in ONNX as
// Reshape, Transpose, Gemm, Transpose, Reshape: the input needs no transpose
// (the GEMM reads it through transA) and the result is transposed once, back
// to channels-first, so rocMLIR can keep the elementwise ops after neighbouring
// GEMMs in the GEMM's layout. Writing the transposes out as separate ops on
// both sides (a transpose of [C, P] in, one of [P, M] out) measured slower:
// rocMLIR then fuses the next layer's input transpose into the epilogue of the
// producing convolution. The bias is the GEMM's C operand (one value per
// column), and an activation after the conv stays a separate op for the
// rocMLIR epilogue fusion to take. A batch above 1 is not taken: its rows are
// not one collapse of the NCHW input.
//===----------------------------------------------------------------------===//

#include "pointwise_conv_to_gemm.hpp"

#include "hip/Dialect/Hip/IR/HipConstantData.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "fusion_utils.hpp"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <vector>

namespace hip {
namespace fusion_transform {
namespace {

/// Rewrite only when the activations read and written, P * (C + M) elements,
/// are at most this many times the filter, M * C.
constexpr double kMaxActivationToFilterRatio = 4.0;

llvm::SmallVector<int64_t> readI64Array(mlir::ArrayAttr attr) {
  llvm::SmallVector<int64_t> values;
  if (!attr)
    return values;
  for (mlir::Attribute a : attr)
    if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(a))
      values.push_back(ia.getValue().getSExtValue());
  return values;
}

/// W[M, C, 1, 1] as an inline constant W^T[C, M], or null when `weights` is
/// not a constant carrier whose payload can be read here.
mlir::Value transposedWeights(mlir::PatternRewriter &rewriter,
                              mlir::Location loc, mlir::Value weights,
                              mlir::RankedTensorType wType) {
  auto carrier = weights.getDefiningOp<mlir::hip::ConstantOp>();
  if (!carrier)
    return {};
  mlir::FailureOr<mlir::DenseElementsAttr> data =
      mlir::hip::readConstantData(carrier, wType);
  if (mlir::failed(data))
    return {};
  const int64_t M = wType.getDimSize(0);
  const int64_t C = wType.getDimSize(1);
  std::vector<float> src(data->value_begin<float>(), data->value_end<float>());
  std::vector<float> dst(src.size());
  for (int64_t m = 0; m < M; ++m)
    for (int64_t c = 0; c < C; ++c)
      dst[c * M + m] = src[m * C + c];
  auto type = mlir::RankedTensorType::get({C, M}, wType.getElementType());
  return mlir::hip::ConstantOp::create(
             rewriter, loc, type,
             mlir::DenseElementsAttr::get(type, llvm::ArrayRef<float>(dst)))
      .getResult();
}

struct PointwiseConvToGemm : public mlir::OpRewritePattern<mlir::hip::ConvOp> {
  using mlir::OpRewritePattern<mlir::hip::ConvOp>::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::ConvOp conv,
                  mlir::PatternRewriter &rewriter) const override {
    if (conv->getNumResults() != 1)
      return rewriter.notifyMatchFailure(conv, "conv.no_tensor_result");
    // The integer and QDQ flows have their own anchors.
    if (isQuantizedConv(conv))
      return rewriter.notifyMatchFailure(conv, "conv.quantized");

    mlir::Value x = conv.getInput();
    auto xType = mlir::dyn_cast<mlir::RankedTensorType>(x.getType());
    auto wType =
        mlir::dyn_cast<mlir::RankedTensorType>(conv.getWeights().getType());
    auto yType =
        mlir::dyn_cast<mlir::RankedTensorType>(conv->getResult(0).getType());
    if (!xType || !wType || !yType || xType.getRank() != 4 ||
        wType.getRank() != 4 || yType.getRank() != 4 ||
        !xType.hasStaticShape() || !wType.hasStaticShape() ||
        !yType.hasStaticShape())
      return rewriter.notifyMatchFailure(conv, "conv.not_static_rank4");
    // f32 only: rocMLIR already runs f16/bf16 convolutions on the
    // matrix units; measure those before widening this.
    mlir::Type elemType = xType.getElementType();
    if (!elemType.isF32() || wType.getElementType() != elemType ||
        yType.getElementType() != elemType)
      return rewriter.notifyMatchFailure(conv, "conv.not_f32");
    if (conv.getGroup() != 1)
      return rewriter.notifyMatchFailure(conv, "conv.group_ne_1");
    if (wType.getDimSize(2) != 1 || wType.getDimSize(3) != 1)
      return rewriter.notifyMatchFailure(conv, "conv.not_1x1");
    llvm::SmallVector<int64_t> strides = readI64Array(conv.getStrides());
    llvm::SmallVector<int64_t> pads = readI64Array(conv.getPads());
    if (strides.size() != 2 || strides[0] < 1 || strides[1] < 1 ||
        llvm::any_of(pads, [](int64_t p) { return p != 0; }))
      return rewriter.notifyMatchFailure(conv, "conv.strides_or_pads");

    const int64_t N = xType.getDimSize(0);
    const int64_t C = xType.getDimSize(1);
    const int64_t H = xType.getDimSize(2);
    const int64_t W = xType.getDimSize(3);
    const int64_t M = wType.getDimSize(0);
    const int64_t H2 = (H - 1) / strides[0] + 1;
    const int64_t W2 = (W - 1) / strides[1] + 1;
    const int64_t P = H2 * W2;
    if (wType.getDimSize(1) != C ||
        yType.getShape() != llvm::ArrayRef<int64_t>{N, M, H2, W2})
      return rewriter.notifyMatchFailure(conv, "conv.shape_mismatch");
    if (N != 1)
      return rewriter.notifyMatchFailure(conv, "conv.batch_ne_1");
    // A single position is the patch-embed pattern's single-patch case.
    if (P == 1)
      return rewriter.notifyMatchFailure(conv, "conv.single_position");
    // The GEMM form pays for the filter read and costs a transpose of the
    // result, so it wins only where the filter is not dwarfed by the
    // activations. Measured on halo06 (f32, avg ms; opt4 -> this pass with the
    // cutoff at 4 / with no cutoff): resnet50 3.23 -> 2.62 / 2.67, effnetv2_s
    // 4.40 -> 4.00 / 4.14, yolo12n 2.53 -> 2.52 / 2.61, deeplabv3_resnet50
    // 40.0 -> 40.3 / 38.4, hrnetv2_w48 51.6 -> 51.8 / 52.3, centerpoint_dense
    // 43.5 -> 43.7 / 44.4. The cutoff keeps the 1x1 convs of yolo12n (160x160
    // to 20x20 positions, filters under 400 KiB) off the GEMM path, which no
    // cutoff-free run could without losing 3%.
    if (static_cast<double>(P) * static_cast<double>(C + M) >
        kMaxActivationToFilterRatio * static_cast<double>(M) * C)
      return rewriter.notifyMatchFailure(conv, "conv.activation_bound");

    mlir::Location loc = conv.getLoc();
    mlir::Value ctx = conv.getCtx();
    mlir::Value wT = transposedWeights(rewriter, loc, conv.getWeights(), wType);
    if (!wT)
      return rewriter.notifyMatchFailure(conv, "conv.weights_not_readable");

    auto tensorOf = [&](llvm::ArrayRef<int64_t> shape) {
      return mlir::RankedTensorType::get(shape, elemType);
    };
    auto sizes = [&](llvm::ArrayRef<int64_t> shape) {
      llvm::SmallVector<mlir::OpFoldResult> out;
      for (int64_t d : shape)
        out.push_back(rewriter.getIndexAttr(d));
      return out;
    };
    auto empty = [&](mlir::RankedTensorType type) {
      return mlir::tensor::EmptyOp::create(rewriter, loc, type.getShape(),
                                           elemType)
          .getResult();
    };
    auto transpose = [&](mlir::Value src, llvm::ArrayRef<int64_t> perm,
                         mlir::RankedTensorType type) -> mlir::Value {
      llvm::SmallVector<mlir::NamedAttribute> attrs{
          rewriter.getNamedAttr("perm", rewriter.getI64ArrayAttr(perm))};
      return mlir::hip::TransposeOp::create(
                 rewriter, loc, mlir::ValueRange{ctx, src, empty(type)}, attrs)
          ->getResult(0);
    };
    auto collapse = [&](mlir::Value src, llvm::ArrayRef<int64_t> shape,
                        llvm::ArrayRef<mlir::ReassociationIndices> reassoc) {
      return mlir::tensor::CollapseShapeOp::create(
                 rewriter, loc, tensorOf(shape), src, reassoc)
          .getResult();
    };
    auto expand = [&](mlir::Value src, llvm::ArrayRef<int64_t> shape,
                      llvm::ArrayRef<mlir::ReassociationIndices> reassoc) {
      return mlir::tensor::ExpandShapeOp::create(rewriter, loc, tensorOf(shape),
                                                 src, reassoc, sizes(shape))
          .getResult();
    };

    // The positions the stride keeps: a strided view of the input.
    if (strides[0] != 1 || strides[1] != 1)
      x = mlir::tensor::ExtractSliceOp::create(
              rewriter, loc, tensorOf({N, C, H2, W2}), x,
              /*offsets=*/sizes({0, 0, 0, 0}), /*sizes=*/sizes({N, C, H2, W2}),
              /*strides=*/sizes({1, 1, strides[0], strides[1]}))
              .getResult();

    // GEMM rows: one per position, read through transA from [C, P].
    mlir::Value xc = collapse(x, {C, P}, {{0, 1}, {2, 3}});
    llvm::SmallVector<mlir::Value> operands{ctx, xc, wT};
    if (mlir::Value bias = conv.getBias())
      operands.push_back(bias);
    operands.push_back(empty(tensorOf({P, M})));
    llvm::SmallVector<mlir::NamedAttribute> attrs{
        rewriter.getNamedAttr("transA", rewriter.getI64IntegerAttr(1)),
        rewriter.getNamedAttr("transB", rewriter.getI64IntegerAttr(0))};
    mlir::Value g =
        mlir::hip::GemmOp::create(rewriter, loc, operands, attrs)->getResult(0);

    mlir::Value rows = expand(g, {H2, W2, 1, M}, {{0, 1}, {2, 3}});
    mlir::Value result = transpose(rows, {2, 3, 0, 1}, yType);
    rewriter.replaceOp(conv, result);
    return mlir::success();
  }
};

} // namespace

void populatePointwiseConvToGemmPattern(mlir::RewritePatternSet &patterns,
                                        mlir::PatternBenefit benefit) {
  patterns.add<PointwiseConvToGemm>(patterns.getContext(), benefit);
}

} // namespace fusion_transform
} // namespace hip

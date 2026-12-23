/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/IR/HipQdqIo.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/PatternMatch.h"

using namespace mlir;
using namespace mlir::hip;

namespace {

// An average pool whose one window covers the whole input is the mean over
// the spatial dims.
//
// Before:
//   %y = hip.pool(%ctx) ins(%x : tensor<?x96x56x56xf16>)
//          outs(%i : tensor<?x96x1x1xf16>)
//          {pool_mode = 0, kernel_shape = [56, 56], strides = [56, 56],
//           pads = [0, 0, 0, 0], dilations = [1, 1], ...}
// After:
//   %axes = arith.constant dense<[2, 3]> : tensor<2xi64>
//   %y = hip.reduce_mean(%ctx) ins(%x, %axes : ...)
//          outs(%i : tensor<?x96x1x1xf16>)
//          {keepdims = 1, reduced_axes = array<i64: 2, 3>}
//
// The window covers the input when, on every spatial axis, the input extent
// is static, the kernel is at least that extent, and there is no padding or
// dilation; the output extent is then 1 whatever the stride or ceil_mode.
// Without padding the divisor of either count_include_pad mode is the number
// of input elements, so the result is the mean, also for a kernel larger
// than the input. The reduction is a single kernel over contiguous spatial
// elements instead of a sliding-window pass.
struct WholeInputAvgPoolToReduceMean : OpRewritePattern<PoolOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(PoolOp op,
                                PatternRewriter &rewriter) const override {
    // The patterns read (N, C, spatial...); a channels-last pool is in the
    // tiling class, which neither pattern is for.
    if (static_cast<int64_t>(op.getPoolMode()) != kPoolAverage ||
        op->getNumResults() != 1 || op.getOutputs().size() != 1 ||
        op.getChannelsLast() != 0)
      return rewriter.notifyMatchFailure(op, "not a tensor average pool");
    auto inputType = dyn_cast<RankedTensorType>(op.getInput().getType());
    auto resultType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!inputType || !resultType || inputType.getRank() < 3 ||
        resultType.getRank() != inputType.getRank())
      return rewriter.notifyMatchFailure(op, "expected ranked NC... tensors");
    // hip.reduce_mean computes in f16 and f32 only.
    Type elementType = inputType.getElementType();
    if (!elementType.isF16() && !elementType.isF32())
      return rewriter.notifyMatchFailure(op, "reduce_mean element type");

    const int64_t rank = inputType.getRank();
    const int64_t spatialRank = rank - 2;
    ArrayAttr kernel = op.getKernelShape();
    ArrayAttr dilations = op.getDilations();
    ArrayAttr pads = op.getPads();
    if (static_cast<int64_t>(kernel.size()) != spatialRank ||
        static_cast<int64_t>(dilations.size()) != spatialRank ||
        static_cast<int64_t>(pads.size()) != 2 * spatialRank)
      return rewriter.notifyMatchFailure(op, "attribute arity");
    auto value = [](Attribute attr) {
      return cast<IntegerAttr>(attr).getInt();
    };
    if (llvm::any_of(pads, [&](Attribute pad) { return value(pad) != 0; }))
      return rewriter.notifyMatchFailure(op, "padded");
    SmallVector<int64_t> axes;
    for (int64_t i : llvm::seq<int64_t>(spatialRank)) {
      const int64_t axis = 2 + i;
      if (inputType.isDynamicDim(axis) ||
          value(kernel[i]) < inputType.getDimSize(axis) ||
          value(dilations[i]) != 1 || resultType.getDimSize(axis) != 1)
        return rewriter.notifyMatchFailure(op, "window is not the whole input");
      axes.push_back(axis);
    }

    auto axesType = RankedTensorType::get({spatialRank}, rewriter.getI64Type());
    Value axesValue = arith::ConstantOp::create(
        rewriter, op.getLoc(), axesType,
        DenseIntElementsAttr::get(axesType, ArrayRef<int64_t>(axes)));
    auto mean = ReduceMeanOp::create(
        rewriter, op.getLoc(), op.getCtx(), op.getInput(), axesValue,
        op.getOutputs().front(), rewriter.getI64IntegerAttr(1),
        rewriter.getI64IntegerAttr(0), rewriter.getDenseI64ArrayAttr(axes));
    rewriter.replaceOp(op, mean->getResults());
    return success();
  }
};

// A max pool of a max pool is one max pool when, on each spatial axis, the
// windows of the outer pool cover one contiguous run of input:
//
// - Without padding and with stride s1 <= kernel k1 (no input skipped), the
//   outer window over k2 inner outputs at stride s2 reads input
//   [o*s1*s2, o*s1*s2 + (k2 - 1)*s1 + k1): kernel k1 + (k2 - 1)*s1, stride
//   s1*s2, and floor((H - K) / (s1*s2)) + 1 outputs as the two pools give.
// - With stride 1 in both, the windows are k1 and k2 long and the pads add up:
//   kernel k1 + k2 - 1 and pads b1 + b2, e1 + e2. An inner output that the
//   outer pool reads as padding covers only input that its in-bounds
//   neighbours cover too, as long as every pad is shorter than its kernel.
//
// Before (pool_mode = 1, no padding):
//   %p = hip.pool(%ctx) ins(%x : tensor<1x8x32x32xf16>)
//          outs(%i0 : tensor<1x8x16x16xf16>)
//          {kernel_shape = [2, 2], strides = [2, 2], ...}
//   %y = hip.pool(%ctx) ins(%p : tensor<1x8x16x16xf16>)
//          outs(%i1 : tensor<1x8x8x8xf16>)
//          {kernel_shape = [2, 2], strides = [2, 2], ...}
// After:
//   %y = hip.pool(%ctx) ins(%x : tensor<1x8x32x32xf16>)
//          outs(%i1 : tensor<1x8x8x8xf16>)
//          {kernel_shape = [4, 4], strides = [4, 4], ...}
//
// The merged window is larger, so it is taken only when it reads no more
// input per input element than the two pools do with the inner result
// written and read back: prod(K/S) <= prod(k1/s1) + (1 + prod(k2/s2)) /
// prod(s1). A 2x2 pool of a 2x2 pool merges; a chain of stride-1 pools
// (whose windows only grow) does not.
struct MergeChainedMaxPools : OpRewritePattern<PoolOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(PoolOp outer,
                                PatternRewriter &rewriter) const override {
    auto inner = outer.getInput().getDefiningOp<PoolOp>();
    if (!inner || !isPlainMaxPool(outer) || !isPlainMaxPool(inner) ||
        !inner->getResult(0).hasOneUse())
      return rewriter.notifyMatchFailure(outer, "not a max pool of a max pool");
    auto inputType = dyn_cast<RankedTensorType>(inner.getInput().getType());
    auto middleType = dyn_cast<RankedTensorType>(outer.getInput().getType());
    auto resultType = dyn_cast<RankedTensorType>(outer->getResult(0).getType());
    if (!inputType || !middleType || !resultType ||
        !inputType.hasStaticShape() || !middleType.hasStaticShape() ||
        !resultType.hasStaticShape())
      return rewriter.notifyMatchFailure(outer, "dynamic shapes");

    const int64_t spatialRank = inputType.getRank() - 2;
    auto ints = [](ArrayAttr attr) {
      SmallVector<int64_t> out;
      for (Attribute a : attr)
        out.push_back(cast<IntegerAttr>(a).getInt());
      return out;
    };
    SmallVector<int64_t> k1 = ints(inner.getKernelShape()),
                         s1 = ints(inner.getStrides()),
                         p1 = ints(inner.getPads()),
                         k2 = ints(outer.getKernelShape()),
                         s2 = ints(outer.getStrides()),
                         p2 = ints(outer.getPads());
    if (static_cast<int64_t>(k1.size()) != spatialRank ||
        k2.size() != k1.size() || s1.size() != k1.size() ||
        s2.size() != k1.size() || p1.size() != 2 * k1.size() ||
        p2.size() != 2 * k1.size())
      return rewriter.notifyMatchFailure(outer, "attribute arity");

    // The pools' outputs must be the floor-mode extents the analysis assumes.
    auto floorExtent = [](int64_t in, int64_t k, int64_t s, int64_t b,
                          int64_t e) { return (in + b + e - k) / s + 1; };
    SmallVector<int64_t> kernel, strides, padBegin, padEnd;
    double mergedReads = 1, innerReads = 1, outerReads = 1, innerOutputs = 1;
    for (int64_t i : llvm::seq<int64_t>(spatialRank)) {
      const int64_t axis = 2 + i;
      int64_t in = inputType.getDimSize(axis);
      int64_t mid = middleType.getDimSize(axis);
      int64_t out = resultType.getDimSize(axis);
      int64_t b1 = p1[i], e1 = p1[spatialRank + i];
      int64_t b2 = p2[i], e2 = p2[spatialRank + i];
      if (in + b1 + e1 < k1[i] ||
          floorExtent(in, k1[i], s1[i], b1, e1) != mid ||
          mid + b2 + e2 < k2[i] ||
          floorExtent(mid, k2[i], s2[i], b2, e2) != out)
        return rewriter.notifyMatchFailure(outer, "not floor-mode extents");
      if (b1 == 0 && e1 == 0 && b2 == 0 && e2 == 0 && s1[i] <= k1[i]) {
        kernel.push_back(k1[i] + (k2[i] - 1) * s1[i]);
        strides.push_back(s1[i] * s2[i]);
        padBegin.push_back(0);
        padEnd.push_back(0);
      } else if (s1[i] == 1 && s2[i] == 1 && b1 < k1[i] && e1 < k1[i] &&
                 b2 < k2[i] && e2 < k2[i]) {
        kernel.push_back(k1[i] + k2[i] - 1);
        strides.push_back(1);
        padBegin.push_back(b1 + b2);
        padEnd.push_back(e1 + e2);
      } else {
        return rewriter.notifyMatchFailure(outer, "windows do not compose");
      }
      if (floorExtent(in, kernel.back(), strides.back(), padBegin.back(),
                      padEnd.back()) != out)
        return rewriter.notifyMatchFailure(outer, "merged extent differs");
      mergedReads *= static_cast<double>(kernel.back()) / strides.back();
      innerReads *= static_cast<double>(k1[i]) / s1[i];
      outerReads *= static_cast<double>(k2[i]) / s2[i];
      innerOutputs /= static_cast<double>(s1[i]);
    }
    if (mergedReads > innerReads + innerOutputs * (1 + outerReads))
      return rewriter.notifyMatchFailure(outer, "merged window reads more");
    SmallVector<int64_t> pads(padBegin);
    llvm::append_range(pads, padEnd);
    // A pool that runs on the small-window kernel must not merge into one
    // that does not: the generic kernel costs more than the saved launch.
    unsigned bits = inputType.getElementTypeBitWidth();
    if ((takesSmallWindowKernel(k1, s1, p1, bits) ||
         takesSmallWindowKernel(k2, s2, p2, bits)) &&
        !takesSmallWindowKernel(kernel, strides, pads, bits))
      return rewriter.notifyMatchFailure(outer,
                                         "merged window has no fast kernel");

    rewriter.modifyOpInPlace(outer, [&] {
      outer.getInputMutable().assign(inner.getInput());
      outer.setKernelShapeAttr(rewriter.getI64ArrayAttr(kernel));
      outer.setStridesAttr(rewriter.getI64ArrayAttr(strides));
      outer.setPadsAttr(rewriter.getI64ArrayAttr(pads));
    });
    return success();
  }

private:
  // The pool kernel's small-window path (trySmallPool): two spatial axes, a
  // square window of 2 to 7, one stride for both axes, pads smaller than the
  // window, elements of at most four bytes.
  static bool takesSmallWindowKernel(ArrayRef<int64_t> kernel,
                                     ArrayRef<int64_t> strides,
                                     ArrayRef<int64_t> pads, unsigned bits) {
    return kernel.size() == 2 && kernel[0] == kernel[1] && kernel[0] >= 2 &&
           kernel[0] * kernel[0] < 64 && strides[0] == strides[1] &&
           bits <= 32 && llvm::all_of(pads, [&](int64_t pad) {
             return pad >= 0 && pad < kernel[0];
           });
  }

  // A pool with quantized I/O requantizes its result, so it is not the
  // maximum of its input codes and does not merge with a neighbour.
  static bool isPlainMaxPool(PoolOp op) {
    return static_cast<int64_t>(op.getPoolMode()) == kPoolMax &&
           op.getChannelsLast() == 0 && !getQdqIo(op.getOperation()) &&
           op->getNumResults() == 1 && op.getOutputs().size() == 1 &&
           llvm::all_of(op.getDilations(), [](Attribute a) {
             return cast<IntegerAttr>(a).getInt() == 1;
           });
  }
};

} // namespace

void PoolOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                         MLIRContext *context) {
  patterns.add<WholeInputAvgPoolToReduceMean, MergeChainedMaxPools>(context);
}

/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// A channels-last max pool spelled for the NCHW hip.pool:
//
//   %t = hip.transpose(%ctx) ins(%x : tensor<NxHxWxC>) {perm = [0, 3, 1, 2]}
//   %p = hip.pool(%ctx) ins(%t) {pool_mode = 1, kernel_shape = [kh, kw],
//                                strides = [kh, kw], pads = 0, dilations = 1}
//   %y = hip.transpose(%ctx) ins(%p) {perm = [0, 2, 3, 1]}
//
// becomes the pool's reduction over the kh * kw window offsets of %x, each a
// unit-stride view:
//
//   %e = tensor.expand_shape %x [[0], [1, 2], [3, 4], [5]]
//       : tensor<NxHxWxC> into tensor<NxHoxkhxWoxkwxC>
//   %m = hip.constant {value = dense<seed>}
//   %s_ij = tensor.extract_slice %e[0, 0, i, 0, j, 0] [N, Ho, 1, Wo, 1, C]
//   %v_ij = tensor.collapse_shape %s_ij [[0], [1, 2], [3, 4], [5]]
//   %c_ij = hip.less(%m, %v_ij)
//   %m = hip.where(%c_ij, %v_ij, %m)
//
// with %y the last %m. This is the pool kernel's `if (v > best) best = v`
// from its own seed (see getPoolSeed), not a hip.max chain: hip.max propagates
// a NaN and has no seed, so a window that holds a NaN, or only -inf, would
// change value.
//
// When %x reshapes another value, as a query sliced from a fused QKV and
// regrouped into windows does, the views expand that value instead, through
// the finest shape both group (see getCommonRefinement).
//
// The rocMLIR fusion folds the views into the kernel that reads them, so the
// two transposes, the pool and a copy of a sliced %x become one elementwise
// kernel or the prologue of the kernel that reads %y. A window that tiles the
// input (stride equal to the kernel, no padding or dilation) reads each
// element once, as the pool does.

#include "KernelOutline.h"

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include <llvm/ADT/SetVector.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>

namespace mlir::hip {
#define GEN_PASS_DEF_ROCMLIRMAXPOOLASVIEWSPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

constexpr int64_t kPoolMax = 1;
// Each window offset is one view, one hip.less and one hip.where; a larger
// window stays a pool.
constexpr int64_t kMaxWindowElements = 16;

SmallVector<int64_t> getI64Values(ArrayAttr attr) {
  return llvm::map_to_vector(
      attr, [](Attribute a) { return cast<IntegerAttr>(a).getInt(); });
}

bool isPerm(TransposeOp transpose, ArrayRef<int64_t> perm) {
  return getI64Values(transpose.getPerm()) == perm;
}

// The finest shape that both `a` and `b` group, row-major, with the dims of
// that shape each group of `a` and of `b` holds. [1024, 64, 1, 2, 96] and
// [1024, 8, 8, 192] give [1024, 8, 8, 1, 2, 96].
struct Refinement {
  SmallVector<int64_t> shape;
  SmallVector<ReassociationIndices> aGroups, bGroups;
};

std::optional<Refinement> getCommonRefinement(ArrayRef<int64_t> a,
                                              ArrayRef<int64_t> b) {
  if (a.empty() || b.empty() ||
      llvm::any_of(a, [](int64_t d) { return d < 1; }) ||
      llvm::any_of(b, [](int64_t d) { return d < 1; }))
    return std::nullopt;
  Refinement r;
  r.aGroups.resize(a.size());
  r.bGroups.resize(b.size());
  auto emit = [&](int64_t d, size_t i, size_t j) {
    r.aGroups[i].push_back(r.shape.size());
    r.bGroups[j].push_back(r.shape.size());
    r.shape.push_back(d);
  };
  size_t i = 0, j = 0;
  int64_t ra = 0, rb = 0;
  while (i < a.size() || j < b.size()) {
    if (ra == 0 && i < a.size())
      ra = a[i];
    if (rb == 0 && j < b.size())
      rb = b[j];
    // Trailing unit dims of one shape join the last group of the other.
    if (j == b.size()) {
      if (ra != 1)
        return std::nullopt;
      emit(1, i++, b.size() - 1);
      ra = 0;
      continue;
    }
    if (i == a.size()) {
      if (rb != 1)
        return std::nullopt;
      emit(1, a.size() - 1, j++);
      rb = 0;
      continue;
    }
    int64_t d;
    if (ra == 1 || rb == 1)
      d = 1;
    else if (ra % rb == 0)
      d = rb;
    else if (rb % ra == 0)
      d = ra;
    else
      return std::nullopt;
    emit(d, i, j);
    ra /= d;
    rb /= d;
    if (ra == 1 && (d != 1 || a[i] == 1)) {
      ++i;
      ra = 0;
    }
    if (rb == 1 && (d != 1 || b[j] == 1)) {
      ++j;
      rb = 0;
    }
  }
  return r;
}

// The value that `v` reshapes, through any static expand and collapse ops.
Value getReshapeSource(Value v) {
  while (Operation *def = v.getDefiningOp()) {
    if (!isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(def))
      break;
    auto type = dyn_cast<RankedTensorType>(def->getOperand(0).getType());
    if (!type || !type.hasStaticShape())
      break;
    v = def->getOperand(0);
  }
  return v;
}

// The value the pool kernels start a max from and return for a window with no
// element above it: from_float<T>(-FLT_MAX) in
// lib/Runtime/Kernels/hip/pool_kernel.hip, which rounds to -inf in f16 and
// bf16.
APFloat getPoolSeed(FloatType type) {
  APFloat seed = APFloat::getLargest(APFloat::IEEEsingle(), /*Negative=*/true);
  bool losesInfo = false;
  seed.convert(type.getFloatSemantics(), APFloat::rmNearestTiesToEven,
               &losesInfo);
  return seed;
}

struct MaxPoolAsViews : OpRewritePattern<TransposeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TransposeOp toNhwc,
                                PatternRewriter &rewriter) const override {
    if (!isPerm(toNhwc, {0, 2, 3, 1}))
      return rewriter.notifyMatchFailure(toNhwc, "not NCHW -> NHWC");
    auto pool = toNhwc.getInput().getDefiningOp<PoolOp>();
    if (!pool || pool->getNumResults() != 1 || !pool->hasOneUse())
      return rewriter.notifyMatchFailure(toNhwc, "not the one reader of a "
                                                 "pool without indices");
    auto toNchw = pool.getInput().getDefiningOp<TransposeOp>();
    if (!toNchw || !isPerm(toNchw, {0, 3, 1, 2}))
      return rewriter.notifyMatchFailure(toNhwc, "pool input not NHWC -> NCHW");

    if (pool.getPoolMode() != kPoolMax || pool.getStorageOrder() != 0 ||
        pool.getChannelsLast() != 0)
      return rewriter.notifyMatchFailure(pool, "not a row-major max pool");
    SmallVector<int64_t> kernel = getI64Values(pool.getKernelShape());
    if (kernel.size() != 2 || getI64Values(pool.getStrides()) != kernel ||
        llvm::any_of(getI64Values(pool.getPads()),
                     [](int64_t p) { return p != 0; }) ||
        llvm::any_of(getI64Values(pool.getDilations()),
                     [](int64_t d) { return d != 1; }))
      return rewriter.notifyMatchFailure(pool, "window does not tile");
    int64_t kh = kernel[0], kw = kernel[1];
    if (kh < 1 || kw < 1 || kh * kw > kMaxWindowElements)
      return rewriter.notifyMatchFailure(pool, "window size");

    Value x = toNchw.getInput();
    auto xType = dyn_cast<RankedTensorType>(x.getType());
    auto yType = dyn_cast<RankedTensorType>(toNhwc->getResult(0).getType());
    // A kernel takes f16, bf16 and f32. An f64 pool has a host kernel, which
    // the reduction would not: it keeps the pool.
    if (!xType || !yType || !xType.hasStaticShape() ||
        !yType.hasStaticShape() || !isa<FloatType>(xType.getElementType()) ||
        !isKernelIOType(xType) ||
        yType.getElementType() != xType.getElementType())
      return rewriter.notifyMatchFailure(pool, "not static tensors of a "
                                               "kernel float type");
    int64_t n = xType.getDimSize(0), h = xType.getDimSize(1),
            w = xType.getDimSize(2), c = xType.getDimSize(3);
    // ceil_mode adds a partial window only when the kernel does not divide
    // the extent.
    if (h % kh != 0 || w % kw != 0)
      return rewriter.notifyMatchFailure(pool, "kernel does not divide H, W");
    int64_t ho = h / kh, wo = w / kw;
    if (yType.getShape() != ArrayRef<int64_t>{n, ho, wo, c})
      return rewriter.notifyMatchFailure(pool, "unexpected output shape");

    // Window the value %x reshapes, so that each view is an expand of it.
    // Through a collapse to fewer dims, a kernel would index a sliced source
    // with a division per element and without vector loads.
    Value source = x;
    std::optional<Refinement> refinement;
    if (Value s = getReshapeSource(x); s != x) {
      refinement = getCommonRefinement(
          cast<RankedTensorType>(s.getType()).getShape(), xType.getShape());
      if (refinement)
        source = s;
    }
    if (!refinement)
      refinement = getCommonRefinement(xType.getShape(), xType.getShape());
    // An empty tensor has no refinement, and no window to read.
    if (!refinement)
      return rewriter.notifyMatchFailure(pool, "empty input");
    // The refined dim that holds all of H (or W), so it can be split.
    auto spatialDim = [&](int64_t xDim) -> std::optional<int64_t> {
      for (int64_t r : refinement->bGroups[xDim])
        if (refinement->shape[r] == xType.getDimSize(xDim))
          return r;
      return std::nullopt;
    };
    std::optional<int64_t> hDim = spatialDim(1), wDim = spatialDim(2);
    if (!hDim || !wDim || *hDim == *wDim)
      return rewriter.notifyMatchFailure(pool, "H or W spans several dims of "
                                               "the reshaped value");

    // The refined shape with H split into (Ho, kh) and W into (Wo, kw).
    SmallVector<int64_t> windowedShape;
    SmallVector<ReassociationIndices> refinedToWindowed;
    int64_t khDim = -1, kwDim = -1;
    for (auto [r, d] : llvm::enumerate(refinement->shape)) {
      ReassociationIndices dims = {static_cast<int64_t>(windowedShape.size())};
      if (static_cast<int64_t>(r) == *hDim ||
          static_cast<int64_t>(r) == *wDim) {
        bool isH = static_cast<int64_t>(r) == *hDim;
        windowedShape.push_back(isH ? ho : wo);
        dims.push_back(windowedShape.size());
        (isH ? khDim : kwDim) = windowedShape.size();
        windowedShape.push_back(isH ? kh : kw);
      } else {
        windowedShape.push_back(d);
      }
      refinedToWindowed.push_back(dims);
    }
    auto regroup = [&](ArrayRef<ReassociationIndices> groups) {
      return llvm::map_to_vector(groups, [&](const ReassociationIndices &g) {
        ReassociationIndices out;
        for (int64_t r : g)
          llvm::append_range(out, refinedToWindowed[r]);
        return out;
      });
    };
    SmallVector<ReassociationIndices> sourceGroups =
        regroup(refinement->aGroups);
    SmallVector<ReassociationIndices> groups = regroup(refinement->bGroups);

    Location loc = pool.getLoc();
    Type elementType = xType.getElementType();
    auto windowedType = RankedTensorType::get(windowedShape, elementType);
    Value windowed = tensor::ExpandShapeOp::create(rewriter, loc, windowedType,
                                                   source, sourceGroups);
    SmallVector<int64_t> sliceShape(windowedShape);
    sliceShape[khDim] = 1;
    sliceShape[kwDim] = 1;
    auto sliceType = RankedTensorType::get(sliceShape, elementType);
    SmallVector<OpFoldResult> sizes =
        llvm::map_to_vector(sliceShape, [&](int64_t d) -> OpFoldResult {
          return rewriter.getIndexAttr(d);
        });
    SmallVector<OpFoldResult> strides(sliceShape.size(),
                                      rewriter.getIndexAttr(1));

    auto seedType = RankedTensorType::get({}, elementType);
    APFloat seed = getPoolSeed(cast<FloatType>(elementType));
    Value result = ConstantOp::create(
                       rewriter, loc, seedType,
                       DenseElementsAttr::get(
                           seedType, rewriter.getFloatAttr(elementType, seed)))
                       .getResult();
    Type i1 = rewriter.getI1Type();
    auto maskType = RankedTensorType::get(yType.getShape(), i1);
    for (int64_t i = 0; i < kh; ++i) {
      for (int64_t j = 0; j < kw; ++j) {
        SmallVector<OpFoldResult> offsets(sliceShape.size(),
                                          rewriter.getIndexAttr(0));
        offsets[khDim] = rewriter.getIndexAttr(i);
        offsets[kwDim] = rewriter.getIndexAttr(j);
        Value slice = tensor::ExtractSliceOp::create(
            rewriter, loc, sliceType, windowed, offsets, sizes, strides);
        Value view = tensor::CollapseShapeOp::create(rewriter, loc, yType,
                                                     slice, groups);
        // An ordered compare is false for a NaN on either side, and the
        // seed is not one, so a NaN in the window is skipped.
        Value maskInit =
            tensor::EmptyOp::create(rewriter, loc, yType.getShape(), i1);
        Value greater = LessOp::create(rewriter, loc, TypeRange{maskType},
                                       pool.getCtx(), result, view, maskInit)
                            .getResult(0);
        Value init = tensor::EmptyOp::create(rewriter, loc, yType.getShape(),
                                             elementType);
        result = WhereOp::create(rewriter, loc, TypeRange{yType}, pool.getCtx(),
                                 greater, view, result, init)
                     .getResult(0);
      }
    }
    llvm::SmallSetVector<Value, 4> inits;
    inits.insert(toNhwc.getOutput());
    inits.insert_range(pool.getOutputs());
    rewriter.replaceOp(toNhwc, result);
    rewriter.eraseOp(pool);
    if (toNchw->use_empty()) {
      inits.insert(toNchw.getOutput());
      rewriter.eraseOp(toNchw);
    }
    for (Value init : inits)
      if (auto empty = init.getDefiningOp<tensor::EmptyOp>();
          empty && empty->use_empty())
        rewriter.eraseOp(empty);
    return success();
  }
};

struct RocMlirMaxPoolAsViewsPass
    : public impl::RocMlirMaxPoolAsViewsPassBase<RocMlirMaxPoolAsViewsPass> {
  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    if (funcOp.getSymName() != "main_graph" || funcOp.isExternal())
      return;
    RewritePatternSet patterns(&getContext());
    patterns.add<MaxPoolAsViews>(&getContext());
    SmallVector<Operation *> ops = llvm::map_to_vector(
        funcOp.getBody().front(), [](Operation &op) { return &op; });
    GreedyRewriteConfig config;
    config.setStrictness(GreedyRewriteStrictness::ExistingOps);
    config.enableFolding(false);
    (void)applyOpPatternsGreedily(ops, std::move(patterns), config);
  }
};

} // namespace
} // namespace mlir::hip

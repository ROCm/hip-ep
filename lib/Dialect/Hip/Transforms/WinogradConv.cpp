/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- WinogradConv.cpp - fp16 3x3 convs as Winograd F(2x2, 3x3) ----------===//
//
// Rewrites an eligible fp16 3x3 conv, and the activation that follows it, into
// one hip.winograd_conv. The compiler later picks a compiled kernel instance
// for each one (assignWinogradConfigs).
//
// Before:
//   %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x64x72x84xf16>,
//                         tensor<64x64x3x3xf16>, tensor<64xf16>)
//                     outs(%e0 : tensor<1x64x72x84xf16>) {kernel_shape = [3,
//                     3], strides = [1, 1], pads = [1, 1, 1, 1], dilations =
//                     [1, 1], group = 1}
//   %y = hip.leaky_relu(%ctx) ins(%c : ...) outs(%e1 : ...) {alpha = 0.1}
// After:
//   %y = hip.winograd_conv(%ctx) ins(%x, %w, %b : ...) outs(%e1 : ...)
//                              {activation = "leaky_relu", alpha = 0.1}
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipConstantData.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"
#include "hip/Dialect/Hip/Transforms/WinogradTable.h"
#include "hip/artifact_abi.h"

#include <llvm/ADT/SmallPtrSet.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/PatternMatch.h>

#include <algorithm>
#include <optional>

namespace mlir::hip {
#define GEN_PASS_DEF_WINOGRADCONVPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

bool isI64Array(ArrayAttr attr, ArrayRef<int64_t> want) {
  if (!attr || attr.size() != want.size())
    return false;
  for (auto [a, w] : llvm::zip_equal(attr, want)) {
    auto i = dyn_cast<IntegerAttr>(a);
    if (!i || i.getInt() != w)
      return false;
  }
  return true;
}

// Whether the Winograd kernel beats the rocMLIR conv for this NCHW fp16 shape.
// The rule is MIGraphX's NCHW fp16 heuristic (winograd_f23_profitable,
// src/targets/gpu/prefuse_ops.cpp), which the kernel was tuned with, minus the
// band where hip-ep's tuned rocMLIR convs are faster: large channel counts at
// small spatial sizes (both channel counts >= 511, side <= 32).
bool isProfitable(int64_t inC, int64_t outC, int64_t height, int64_t width) {
  const int64_t spatial = std::min(height, width);
  const int64_t minC = std::min(inC, outC), maxC = std::max(inC, outC);
  if (minC >= 511 && spatial <= 32)
    return false;
  if (inC < 16 && (maxC > 16 || inC < 8))
    return false;
  if (inC * outC >= 700000)
    return false;
  if (minC >= 224) {
    if (spatial <= 32)
      return true;
    return spatial >= 48 && outC >= 288 && outC <= 384;
  }
  if (minC >= 128 && spatial >= 128)
    return false;
  return true;
}

// A producer that the rocMLIR conv would read as a view (an upsample, a
// transpose, a reshape or a slice) costs a copy when the conv runs on its own
// kernel, which can outweigh the Winograd gain.
bool isAbsorbedView(Value input) {
  Operation *def = input.getDefiningOp();
  return def && isa<ResizeOp, TransposeOp, tensor::ExtractSliceOp,
                    tensor::ExpandShapeOp, tensor::CollapseShapeOp>(def);
}

// The convs whose results reach the sampling coordinates of a warp: the grid
// of a hip.grid_sample, or the indices of a gather (a bilinear warp written
// with Floor and Gather). A warp turns a small flow error into a large image
// error: on dtd-v4-fgnet 4x, Winograd on the flow network alone took the
// model's rel_l2 against the CPU EP from 6.8e-3 to 1.74e-2. So these convs,
// and every conv upstream of them, stay on the exact rocMLIR path. The walk
// stops at constants and at hip.size, whose result does not depend on the
// values of its input.
llvm::SmallPtrSet<Operation *, 16> findWarpCoordinateConvs(func::FuncOp func) {
  SmallVector<Value> worklist;
  func.walk([&](Operation *op) {
    if (auto sample = dyn_cast<GridSampleOp>(op))
      worklist.push_back(sample.getGrid());
    else if (auto gather = dyn_cast<GatherOp>(op))
      worklist.push_back(gather.getIndices());
    else if (auto gather = dyn_cast<GatherElementsOp>(op))
      worklist.push_back(gather.getIndices());
    else if (auto gather = dyn_cast<GatherNDOp>(op))
      worklist.push_back(gather.getIndices());
  });
  llvm::SmallPtrSet<Operation *, 16> convs;
  // LLVM caps SmallPtrSet's inline size at 32.
  llvm::SmallPtrSet<Operation *, 32> visited;
  while (!worklist.empty()) {
    Operation *def = worklist.pop_back_val().getDefiningOp();
    if (!def || isa<ConstantOp, SizeOp>(def) || !visited.insert(def).second)
      continue;
    if (isa<ConvOp>(def))
      convs.insert(def);
    for (Value operand : def->getOperands())
      if (isa<RankedTensorType>(operand.getType()))
        worklist.push_back(operand);
  }
  return convs;
}

// The performance decision for an eligible [n, c, h, w] -> [n, k, h, w] conv,
// and the kernel when a table row picks one: the per-arch table's
// specialized, exact or nearest row, else the shape rule (isProfitable, with
// the configuration left to the compiler). The accuracy gates stay in
// isEligible and the warp-coordinate check, so a table cannot reopen them.
// See "Eligibility and gate" in docs/design/winograd-conv.md.
struct ShapeDecision {
  bool use = false;
  WinogradKernelDigits kernel; // waves 0: the compiler chooses
  bool specialized = false;
};

ShapeDecision admitsShape(ArrayRef<WinogradTableRow> table, bool specialize,
                          int64_t n, int64_t c, int64_t k, int64_t h,
                          int64_t w) {
  ShapeDecision d;
  const WinogradTableDecision row =
      lookupWinogradTable(table, n, c, k, h, w, specialize);
  if (row.source == WinogradTableDecision::Source::None) {
    d.use = isProfitable(c, k, h, w);
    return d;
  }
  d.use = row.use;
  // A row without a valid kernel leaves the choice to the compiler.
  if (d.use && decodeWinogradKernel(row.cfg, d.kernel))
    d.specialized = row.specialized;
  return d;
}

std::optional<ShapeDecision>
isEligible(ConvOp conv, ArrayRef<WinogradTableRow> table, bool specialize) {
  auto input = dyn_cast<RankedTensorType>(conv.getInput().getType());
  auto weights = dyn_cast<RankedTensorType>(conv.getWeights().getType());
  auto output = dyn_cast<RankedTensorType>(conv.getOutput().getType());
  if (!input || !weights || !output || !input.hasStaticShape() ||
      !weights.hasStaticShape() || !output.hasStaticShape() ||
      input.getRank() != 4 || weights.getRank() != 4)
    return std::nullopt;
  if (!input.getElementType().isF16() || !weights.getElementType().isF16() ||
      !output.getElementType().isF16())
    return std::nullopt;
  if (!isI64Array(conv.getKernelShape(), {3, 3}) ||
      !isI64Array(conv.getStrides(), {1, 1}) ||
      !isI64Array(conv.getDilations(), {1, 1}) ||
      !isI64Array(conv.getPads(), {1, 1, 1, 1}) || conv.getGroup() != 1)
    return std::nullopt;
  // The runtime builds the filter store once per session, so the filter must
  // be a model constant.
  if (!conv.getWeights().getDefiningOp<ConstantOp>())
    return std::nullopt;
  if (Value bias = conv.getBias()) {
    auto b = dyn_cast<RankedTensorType>(bias.getType());
    if (!b || !b.getElementType().isF16())
      return std::nullopt;
  }
  if (isAbsorbedView(conv.getInput()))
    return std::nullopt;
  // The kernel reads a few bytes around its input, so the input must sit in
  // a runtime pool (hip-winograd-guard-inputs). hip-pool-allocs only pools
  // allocations in the function's entry block, so a conv in a nested region
  // could not get a pooled copy of its input.
  auto func = conv->getParentOfType<func::FuncOp>();
  if (!func || conv->getBlock() != &func.getBody().front())
    return std::nullopt;
  // The kernel addresses its input with 32-bit byte offsets, and the
  // descriptor range includes the guard bytes on each side.
  if (input.getNumElements() * 2 + 2 * hipdnn::abi::kWinogradInputGuardBytes >=
      (int64_t{1} << 31))
    return std::nullopt;
  ArrayRef<int64_t> x = input.getShape(), w = weights.getShape();
  // An odd input channel count (concat-fed convs) loses accuracy in this
  // kernel: per-conv rel_l2 vs an fp32 reference is 3-15x the fp16 rounding
  // floor for C = 49, 51, 403, 635, 659, 727 and 1091, against 2.6-2.8x for
  // every even C measured (50 and 52 included), on gfx1150 and gfx1151.
  if (x[1] % 2 != 0)
    return std::nullopt;
  ShapeDecision d =
      admitsShape(table, specialize, x[0], x[1], w[0], x[2], x[3]);
  if (!d.use)
    return std::nullopt;
  return d;
}

// True for a constant whose every element is 0.
bool isZeroSplat(Value value) {
  auto constant = value.getDefiningOp<ConstantOp>();
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!constant || !type || !type.hasStaticShape() ||
      type.getNumElements() > 64 || !isa<FloatType>(type.getElementType()))
    return false;
  FailureOr<DenseElementsAttr> data = readConstantData(constant, type);
  if (failed(data))
    return false;
  return llvm::all_of(data->getValues<APFloat>(),
                      [](const APFloat &v) { return v.isZero(); });
}

// The splat value of a constant with at most 64 elements.
std::optional<double> splatValue(Value value) {
  auto constant = value.getDefiningOp<ConstantOp>();
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!constant || !type || !type.hasStaticShape() ||
      type.getNumElements() > 64 || !type.getElementType().isF16())
    return std::nullopt;
  FailureOr<DenseElementsAttr> data = readConstantData(constant, type);
  if (failed(data))
    return std::nullopt;
  auto values = data->getValues<APFloat>();
  if (values.empty())
    return std::nullopt;
  const APFloat first = *values.begin();
  if (!llvm::all_of(values,
                    [&](const APFloat &v) { return v.bitwiseIsEqual(first); }))
    return std::nullopt;
  return first.convertToDouble();
}

// The ops after the conv that the kernel takes:
//   conv -> [act] -> [Mul(x, scalar)] -> Add(x, r) -> [act]
// with act a LeakyRelu or a ReLU (hip.max with zero), every intermediate
// value read once and of the conv result's type. Without the residual part,
// only the activation.
struct Epilogue {
  SmallVector<Operation *, 4> ops; // in order; the last one is replaced
  StringRef activation = "none";
  double alpha = 0.0;
  Value residual;
  double scale = 1.0;
  StringRef postActivation = "none";
  double postAlpha = 0.0;
};

// The single reader of `value` when it keeps the type, else null.
Operation *soleReader(Value value) {
  if (!value.hasOneUse())
    return nullptr;
  Operation *user = *value.getUsers().begin();
  if (user->getNumResults() != 1 ||
      user->getResult(0).getType() != value.getType())
    return nullptr;
  return user;
}

// `user` as an activation of `value`: a LeakyRelu or a ReLU (max with 0).
// The kernel computes it as max(s, s * alpha), which is a LeakyRelu only for
// alpha <= 1: a steeper one stays its own op.
bool matchActivation(Operation *user, Value value, StringRef &activation,
                     double &alpha) {
  if (!user)
    return false;
  if (auto leaky = dyn_cast<LeakyReluOp>(user)) {
    const double slope = leaky.getAlpha().convertToDouble();
    if (!(slope <= 1.0))
      return false;
    activation = "leaky_relu";
    alpha = slope;
    return true;
  }
  if (auto max = dyn_cast<MaxOp>(user)) {
    Value other = max.getLhs() == value ? max.getRhs() : max.getLhs();
    if (isZeroSplat(other)) {
      activation = "relu";
      alpha = 0.0;
      return true;
    }
  }
  return false;
}

// The other operand of a binary `op` that reads `value`.
Value otherOperand(Operation *op, Value value) {
  if (op->getNumOperands() < 3)
    return {};
  // Binary hip ops: (ctx, lhs, rhs, output).
  Value lhs = op->getOperand(1), rhs = op->getOperand(2);
  if (lhs == value && rhs != value)
    return rhs;
  if (rhs == value && lhs != value)
    return lhs;
  return {};
}

// The residual instances are shape-class kernels: a bias, an even H and W,
// K a multiple of 16 (C is even: isEligible).
bool residualShapeOk(ConvOp conv) {
  auto x = cast<RankedTensorType>(conv.getInput().getType()).getShape();
  const int64_t k =
      cast<RankedTensorType>(conv.getWeights().getType()).getDimSize(0);
  return conv.getBias() && x[2] % 2 == 0 && x[3] % 2 == 0 && k % 16 == 0 &&
         x[1] % 2 == 0;
}

Epilogue findEpilogue(ConvOp conv, bool fuseResidual) {
  Epilogue e;
  Value value = conv->getResult(0);
  Operation *user = soleReader(value);
  if (matchActivation(user, value, e.activation, e.alpha)) {
    e.ops.push_back(user);
    value = user->getResult(0);
    user = soleReader(value);
  }
  if (!fuseResidual || !user || !residualShapeOk(conv))
    return e;
  Epilogue r = e;
  if (isa<MulOp>(user)) {
    std::optional<double> scale = splatValue(otherOperand(user, value));
    if (!scale)
      return e;
    r.scale = *scale;
    r.ops.push_back(user);
    value = user->getResult(0);
    user = soleReader(value);
  }
  if (!user || !isa<AddOp>(user))
    return e;
  Value residual = otherOperand(user, value);
  // Same shape and type as the result (no broadcast); a view the rocMLIR
  // kernel would read in place would cost a copy here.
  if (!residual || residual.getType() != value.getType() ||
      isAbsorbedView(residual))
    return e;
  r.residual = residual;
  r.ops.push_back(user);
  value = user->getResult(0);
  user = soleReader(value);
  if (matchActivation(user, value, r.postActivation, r.postAlpha))
    r.ops.push_back(user);
  return r;
}

// The configurations with a residual instance for C input channels:
// 4,1,1,1,0, and 8,1,1,0,1 and 8,1,1,1,0 when C % 16 == 0.
bool hasResidualInstance(const WinogradKernelDigits &k, int64_t c) {
  if (k.outBlocks != 1 || k.channelSplit != 1)
    return false;
  if (k.waves == 4)
    return k.foldAtEnd && !k.fullTransform;
  return c % 16 == 0 && k.waves == 8 && k.foldAtEnd != k.fullTransform;
}

// A conv whose result, after the pointwise ops that read it alone, is read
// only through slices is a merged sibling group (hip-merge-sibling-matmuls
// applies the members' shared leading pointwise ops to the merged result,
// then slices it): the rocMLIR kernel reads those slices in place, and the
// group is wide only in K, so it stays on rocMLIR.
bool isSlicedGroup(ConvOp conv) {
  Value result = conv->getResult(0);
  while (Operation *user = soleReader(result)) {
    if (user->getNumOperands() == 0 || isa<tensor::ExtractSliceOp>(user))
      break;
    result = user->getResult(0);
  }
  return !result.use_empty() &&
         llvm::all_of(result.getUsers(), [](Operation *user) {
           return isa<tensor::ExtractSliceOp>(user);
         });
}

struct WinogradConvPass : public impl::WinogradConvPassBase<WinogradConvPass> {
  using impl::WinogradConvPassBase<WinogradConvPass>::WinogradConvPassBase;

  void runOnOperation() override {
    ArrayRef<WinogradTableRow> rows = winogradTable(table);
    if (!table.empty() && rows.empty()) {
      getOperation().emitError("no built-in Winograd table '") << table << "'";
      return signalPassFailure();
    }
    llvm::SmallPtrSet<Operation *, 16> warpConvs =
        findWarpCoordinateConvs(getOperation());
    SmallVector<std::pair<ConvOp, ShapeDecision>> convs;
    getOperation().walk([&](ConvOp op) {
      if (warpConvs.contains(op) || isSlicedGroup(op))
        return;
      if (std::optional<ShapeDecision> d = isEligible(op, rows, specialize))
        convs.emplace_back(op, *d);
    });
    IRRewriter rewriter(&getContext());
    for (auto [conv, d] : convs) {
      Epilogue e = findEpilogue(conv, fuseResidual);
      if (e.residual) {
        // A fused op runs a residual instance: a table row's kernel without
        // one, or a specialized kernel, leaves the choice to the compiler.
        const int64_t c =
            cast<RankedTensorType>(conv.getInput().getType()).getDimSize(1);
        if (d.kernel.waves != 0 && !hasResidualInstance(d.kernel, c))
          d.kernel = WinogradKernelDigits();
        d.specialized = false;
      }
      Operation *replaced = e.ops.empty() ? conv.getOperation() : e.ops.back();
      auto dps = cast<DestinationStyleOpInterface>(replaced);
      Value output = dps.getDpsInitOperand(0)->get();
      rewriter.setInsertionPoint(replaced);
      auto wg = WinogradConvOp::create(
          rewriter, conv.getLoc(), replaced->getResultTypes(), conv.getCtx(),
          conv.getInput(), conv.getWeights(), conv.getBias(), e.residual,
          output, rewriter.getStringAttr(e.activation),
          rewriter.getF64FloatAttr(e.alpha),
          /*waves=*/rewriter.getI64IntegerAttr(d.kernel.waves),
          /*out_blocks=*/rewriter.getI64IntegerAttr(d.kernel.outBlocks),
          /*channel_split=*/rewriter.getI64IntegerAttr(d.kernel.channelSplit),
          /*fold_at_end=*/rewriter.getBoolAttr(d.kernel.foldAtEnd),
          /*full_transform=*/rewriter.getBoolAttr(d.kernel.fullTransform),
          /*input_guard_bytes=*/rewriter.getI64IntegerAttr(0),
          /*specialized=*/rewriter.getBoolAttr(d.specialized),
          /*shape_class=*/rewriter.getBoolAttr(false),
          /*post_scale=*/rewriter.getF64FloatAttr(e.scale),
          /*post_activation=*/rewriter.getStringAttr(e.postActivation),
          /*post_alpha=*/rewriter.getF64FloatAttr(e.postAlpha));
      rewriter.replaceOp(replaced, wg->getResults());
      // The other matched ops, last to first (each one's only reader is
      // gone), then the conv.
      if (!e.ops.empty()) {
        for (Operation *op : llvm::reverse(ArrayRef(e.ops).drop_back()))
          rewriter.eraseOp(op);
        rewriter.eraseOp(conv);
      }
    }
  }
};

} // namespace
} // namespace mlir::hip

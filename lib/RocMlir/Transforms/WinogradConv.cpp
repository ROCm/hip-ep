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

#include "RocMlirFusionPredicates.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/WinogradRewrite.h"
#include "hip/RocMlir/Transforms/ConvLayoutParams.h"
#include "hip/RocMlir/Transforms/Passes.h"

#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/PatternMatch.h>

#include <llvm/ADT/StringRef.h>

#include <algorithm>

namespace mlir::hip {
#define GEN_PASS_DEF_WINOGRADCONVPASS
#include "hip/RocMlir/Transforms/Passes.h.inc"

namespace {

// The gate: whether the Winograd kernel beats the rocMLIR conv for this fp16
// shape, by the clause lists of the arch's parameter set
// (ConvLayoutParams.h). \p layoutOn: the channels-last layout is on. The
// rocMLIR conv the Winograd kernel competes with is then taken to read
// channels-last when both channel counts fill the 8-channel loads and the
// input is not known to stay channels-first (\p staysChannelsFirst,
// inputStaysChannelsFirst); any other conv is judged channels-first.
// Which instance runs an admitted conv is the rule's choice
// (pickWinogradInstance, lib/Compiler).
bool isProfitable(const ConvLayoutParams &params, int64_t inC, int64_t outC,
                  int64_t height, int64_t width, bool layoutOn,
                  bool staysChannelsFirst = false) {
  const bool channelsLast =
      layoutOn && !staysChannelsFirst && inC % 8 == 0 && outC % 8 == 0;
  return winogradGate(params, {inC, outC, height, width}, channelsLast,
                      layoutOn);
}

// The views of the conv input that the Winograd kernel reads in place
// (view-read), parsed from the pass option.
struct ViewReadKinds {
  // DepthToSpace, blocksize 2, DCR, of a source that
  // hip-rocmlir-channels-last will store channels-last.
  bool d2s = false;
  bool up2 = false;    // nearest 2x upsample
  bool linear = false; // a resize that is not a repeat view is a producer
  // The smallest height x width of a channels-last tensor (the layout's).
  int64_t minSpatial = 0;
  // The pass's layout-params and channels-last-gate options: the parameter
  // set of the gate, and whether the channels-last layout is on (carried
  // here because the view analysis asks the gate about a view's producer).
  const ConvLayoutParams *params = &convLayoutParamsNone();
  bool channelsLastGate = false;
  // Ops a caller is about to erase (hip-split-conv-over-concat asks about a
  // conv as it will be once they are gone): not counted as readers.
  ArrayRef<Operation *> leaving;
};

ViewReadKinds parseViewReadKinds(StringRef text) {
  ViewReadKinds kinds;
  SmallVector<StringRef, 4> items;
  text.split(items, ',', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
  for (StringRef item : items) {
    item = item.trim();
    const bool all = item == "1" || item.equals_insensitive("all");
    kinds.d2s |= all || item.equals_insensitive("d2s");
    kinds.up2 |= all || item.equals_insensitive("up2");
    kinds.linear |= all || item.equals_insensitive("linear");
  }
  return kinds;
}

// A producer that the rocMLIR conv would read as a view (an upsample, a
// transpose, a reshape or a slice) costs a copy when the conv runs on its own
// kernel, which can outweigh the Winograd gain. With `linearIsProducer`, a
// resize that is not a nearest repeat is no view: it runs as its own kernel
// and stores its result whoever reads it.
bool isAbsorbedView(Value input, bool linearIsProducer = false) {
  if (linearIsProducer)
    if (auto resize = input.getDefiningOp<ResizeOp>())
      return isNearestRepeatResize(resize);
  return winograd::isViewProducer(input);
}

// The source S of `value` when `value` is the DepthToSpace of S with
// blocksize 2 in DCR mode, as the importer writes it:
//   %e = tensor.expand_shape %S [[0], [1, 2, 3], [4], [5]] : [N, 2, 2, C, H, W]
//   %t = hip.transpose ins(%e) {perm = [0, 3, 4, 1, 5, 2]}
//   %v = tensor.collapse_shape %t [[0], [1], [2, 3], [4, 5]] : [N, C, 2H, 2W]
Value matchDepthToSpace2(Value value, SmallVectorImpl<Operation *> &ops) {
  auto collapse = value.getDefiningOp<tensor::CollapseShapeOp>();
  if (!collapse)
    return {};
  auto transpose = collapse.getSrc().getDefiningOp<TransposeOp>();
  if (!transpose ||
      !winograd::isI64Array(transpose.getPerm(), {0, 3, 4, 1, 5, 2}))
    return {};
  auto expand = transpose.getInput().getDefiningOp<tensor::ExpandShapeOp>();
  if (!expand)
    return {};
  auto same = [](ArrayRef<ReassociationIndices> got,
                 std::initializer_list<std::initializer_list<int64_t>> want) {
    return got.size() == want.size() &&
           llvm::all_of(llvm::zip(got, want), [](const auto &pair) {
             return ArrayRef<int64_t>(std::get<0>(pair)) ==
                    ArrayRef<int64_t>(std::get<1>(pair));
           });
  };
  if (!same(expand.getReassociationIndices(), {{0}, {1, 2, 3}, {4}, {5}}) ||
      !same(collapse.getReassociationIndices(), {{0}, {1}, {2, 3}, {4, 5}}))
    return {};
  auto source = dyn_cast<RankedTensorType>(expand.getSrc().getType());
  auto split = dyn_cast<RankedTensorType>(expand.getResult().getType());
  auto view = dyn_cast<RankedTensorType>(value.getType());
  if (!source || !split || !view || !source.hasStaticShape() ||
      !split.hasStaticShape() || !view.hasStaticShape() ||
      source.getRank() != 4 || split.getDimSize(1) != 2 ||
      split.getDimSize(2) != 2)
    return {};
  ArrayRef<int64_t> s = source.getShape(), v = view.getShape();
  if (v[0] != s[0] || 4 * v[1] != s[1] || v[2] != 2 * s[2] || v[3] != 2 * s[3])
    return {};
  ops.append({collapse.getOperation(), transpose.getOperation(),
              expand.getOperation()});
  return expand.getSrc();
}

// The source S of `value` when `value` is the nearest upsample of S by 2 in
// H and W that reads S[y / 2, x / 2] (isNearestRepeatResize).
Value matchNearestUpsample2(Value value, SmallVectorImpl<Operation *> &ops) {
  auto resize = value.getDefiningOp<ResizeOp>();
  if (!resize || !isNearestRepeatResize(resize))
    return {};
  auto source = dyn_cast<RankedTensorType>(resize.getInput().getType());
  auto view = dyn_cast<RankedTensorType>(value.getType());
  if (!source || !view || source.getRank() != 4)
    return {};
  ArrayRef<int64_t> s = source.getShape(), v = view.getShape();
  if (v[0] != s[0] || v[1] != s[1] || v[2] != 2 * s[2] || v[3] != 2 * s[3])
    return {};
  ops.push_back(resize.getOperation());
  return resize.getInput();
}

// A conv input the kernel reads in place from the view's source: the view
// kind ("d2s", "up2"; "none" when there is no such view), the source, and
// the LeakyRelu between the view and the conv, if any. A LeakyRelu maps each
// element on its own, so it commutes with a view that only moves elements:
// the rewrite runs it on the source.
struct ViewRead {
  StringRef kind = "none";
  Value source;
  LeakyReluOp pointwise;
  // The LeakyRelu and the view's ops, reader first.
  SmallVector<Operation *, 4> ops;
};

bool isEligible(ConvOp conv, const ViewReadKinds &kinds, ViewRead &view);

// Whether the input of `conv` is known to stay channels-first when the
// layout is on. hip-rocmlir-channels-last chooses the layout after the
// kernels are outlined, so this reads the ops as they are before that and
// answers true only for what no outlining changes: a tensor smaller than the
// layout's minimum, a graph input, the result of a concat, and a tensor that
// a concat copies or the function returns -- at the conv or behind the
// activation, pad, resize and pool ops on the way to its producer, which
// either keep the layout of what they read or run as kernels of their own.
// Also an input that another conv reads which becomes a Winograd conv
// without a channels-last load (K not a multiple of 8): one reader that does
// not take the tensor keeps it channels-first for all. Anything else can be
// channels-last (false): the direct conv the Winograd kernel competes with
// is then the channels-last one.
bool inputStaysChannelsFirst(ConvOp conv, const ViewReadKinds &kinds) {
  Value input = conv.getInput();
  auto type = dyn_cast<RankedTensorType>(input.getType());
  if (!type || type.getRank() != 4 || !type.hasStaticShape() ||
      type.getDimSize(2) * type.getDimSize(3) < kinds.minSpatial)
    return true;
  for (OpOperand &use : input.getUses()) {
    auto reader = dyn_cast<ConvOp>(use.getOwner());
    if (!reader || reader == conv || &use != &reader.getInputMutable())
      continue;
    auto weights = dyn_cast<RankedTensorType>(reader.getWeights().getType());
    // Its own gate never asks for this layout: no recursion.
    ViewRead view;
    if (weights && weights.hasStaticShape() && weights.getRank() == 4 &&
        weights.getDimSize(0) % 8 != 0 && isEligible(reader, kinds, view) &&
        view.kind == "none")
      return true;
  }
  auto copiedOrReturned = [&](Value value) {
    return llvm::any_of(value.getUsers(), [&](Operation *user) {
      return isa<ConcatOp, tensor::InsertSliceOp, func::ReturnOp>(user) &&
             !llvm::is_contained(kinds.leaving, user);
    });
  };
  for (Value value = input;;) {
    if (copiedOrReturned(value))
      return true;
    Operation *def = value.getDefiningOp();
    if (!def || isa<ConcatOp, tensor::InsertSliceOp>(def))
      return true;
    if (auto leaky = dyn_cast<LeakyReluOp>(def))
      value = leaky.getInput();
    else if (auto pad = dyn_cast<PadOp>(def))
      value = pad.getData();
    else if (auto resize = dyn_cast<ResizeOp>(def))
      value = resize.getInput();
    else if (auto pool = dyn_cast<PoolOp>(def))
      value = pool.getInput();
    else
      return false;
  }
}

// Whether hip-rocmlir-channels-last will store `source`, the source of a
// DepthToSpace view, channels-last: it is the result of a conv, directly or
// through the LeakyRelu that becomes that conv's activation, nothing else
// reads it, its channels fill whole vector loads (4 C with C a multiple of
// 8) and it is large enough for the layout. A conv that becomes a Winograd
// conv stores channels-last only in the shape class and not when it reads a
// view itself. Read from a packed source the view costs twice the loads of
// a stored input, so without this the conv is left as it is.
bool sourceStoresChannelsLast(Value source, const ViewReadKinds &kinds) {
  auto type = dyn_cast<RankedTensorType>(source.getType());
  if (!type || type.getRank() != 4 || !type.hasStaticShape() ||
      !type.getElementType().isF16() || type.getDimSize(1) % 32 != 0 ||
      type.getDimSize(2) * type.getDimSize(3) < kinds.minSpatial)
    return false;
  Value value = source;
  if (auto leaky = value.getDefiningOp<LeakyReluOp>()) {
    if (!value.hasOneUse())
      return false;
    value = leaky.getInput();
  }
  auto conv = value.getDefiningOp<ConvOp>();
  if (!conv || !value.hasOneUse())
    return false;
  ViewRead producerView;
  if (!isEligible(conv, kinds, producerView))
    return true; // a rocMLIR conv kernel
  auto in = dyn_cast<RankedTensorType>(conv.getInput().getType());
  return producerView.kind == "none" &&
         WinogradConvOp::isResidualClass(static_cast<bool>(conv.getBias()),
                                         type.getDimSize(2), type.getDimSize(3),
                                         type.getDimSize(1)) &&
         in && in.getRank() == 4 && in.hasStaticShape() &&
         winogradFormKeepsInstance(*kinds.params, in.getDimSize(0),
                                   in.getDimSize(1), type.getDimSize(1));
}

ViewRead matchViewRead(ConvOp conv, const ViewReadKinds &kinds) {
  ViewRead read;
  Value value = conv.getInput();
  if (auto leaky = value.getDefiningOp<LeakyReluOp>();
      leaky && leaky->hasOneUse() && leaky->getNumResults() == 1 &&
      leaky->getBlock() == conv->getBlock() &&
      leaky.getInput().getType() == value.getType()) {
    read.pointwise = leaky;
    read.ops.push_back(leaky.getOperation());
    value = leaky.getInput();
  }
  if (Value source =
          kinds.d2s ? matchDepthToSpace2(value, read.ops) : Value()) {
    read.kind = "d2s";
    read.source = source;
  } else if (Value source =
                 kinds.up2 ? matchNearestUpsample2(value, read.ops) : Value()) {
    read.kind = "up2";
    read.source = source;
  } else {
    return {};
  }
  // A source that is itself a view would be copied for the kernel.
  if (isAbsorbedView(read.source, kinds.linear))
    return {};
  // The source a moved LeakyRelu will read has one reader, the view.
  if (read.kind == "d2s" && (!sourceStoresChannelsLast(read.source, kinds) ||
                             (read.pointwise && !read.source.hasOneUse())))
    return {};
  return read;
}

// Whether an fp16 3x3 conv can and should run as a Winograd kernel: the
// layout checks here, then the gate (isProfitable); the compiler chooses the
// configuration (the rule). See "Eligibility and gate" in
// docs/design/winograd-conv.md.
// `view` is set when the kernel is to read the conv input in place from the
// source of a view (view-read).
bool isEligible(ConvOp conv, const ViewReadKinds &kinds, ViewRead &view) {
  if (!winograd::isCandidate(conv))
    return false;
  auto input = cast<RankedTensorType>(conv.getInput().getType());
  auto weights = cast<RankedTensorType>(conv.getWeights().getType());
  view = matchViewRead(conv, kinds);
  // The view instances are shape-class kernels, and the view read must
  // leave the conv on the instance it runs on a stored input.
  if (view.kind != "none" &&
      (!WinogradConvOp::isResidualClass(
           static_cast<bool>(conv.getBias()), input.getDimSize(2),
           input.getDimSize(3), weights.getDimSize(0)) ||
       !winogradFormKeepsInstance(*kinds.params, input.getDimSize(0),
                                  input.getDimSize(1), weights.getDimSize(0))))
    view = {};
  if (view.kind == "none" && isAbsorbedView(conv.getInput(), kinds.linear))
    return false;
  // Merged sibling groups are wide only in K. Leave them to rocMLIR,
  // which fuses the pointwise tail and reads the slices in place.
  if (winograd::hasOnlySliceConsumers(conv))
    return false;
  ArrayRef<int64_t> x = input.getShape(), w = weights.getShape();
  const bool aligned = x[1] % 8 == 0 && w[0] % 8 == 0;
  // With the layout on and a gate list fitted for it, an odd H or W follows
  // the list's tile bound through the odd shape class, which has no residual
  // form: the residual tail of such a conv would run as a kernel of its own,
  // while the rocMLIR conv takes it and stays in the chain. Not measured, so
  // that conv stays as it is.
  if (kinds.channelsLastGate && kinds.params->gateCL &&
      (x[2] % 2 != 0 || x[3] % 2 != 0) &&
      winograd::matchEpilogue(conv, /*fuseResidual=*/true, /*anyShape=*/true)
          .residual)
    return false;
  // A view read has its own layout rule (matchViewRead); a conv that cannot
  // read channels-last is judged channels-first anyway.
  const bool staysChannelsFirst = kinds.channelsLastGate && aligned &&
                                  view.kind == "none" &&
                                  inputStaysChannelsFirst(conv, kinds);
  return isProfitable(*kinds.params, x[1], w[0], x[2], x[3],
                      kinds.channelsLastGate, staysChannelsFirst);
}

} // namespace

bool winogradGateAdmits(StringRef layoutParams, int64_t inC, int64_t outC,
                        int64_t height, int64_t width, bool layoutOn) {
  return isProfitable(findConvLayoutParams(layoutParams), inC, outC, height,
                      width, layoutOn);
}

bool winogradConvEligible(ConvOp conv, StringRef viewRead,
                          int64_t viewMinSpatial, StringRef layoutParams,
                          bool layoutOn, ArrayRef<Operation *> leaving) {
  ViewReadKinds kinds = parseViewReadKinds(viewRead);
  kinds.minSpatial = viewMinSpatial;
  kinds.params = &findConvLayoutParams(layoutParams);
  kinds.channelsLastGate = layoutOn;
  kinds.leaving = leaving;
  ViewRead view;
  return isEligible(conv, kinds, view);
}

namespace {

struct WinogradConvPass : public impl::WinogradConvPassBase<WinogradConvPass> {
  using impl::WinogradConvPassBase<WinogradConvPass>::WinogradConvPassBase;

  void runOnOperation() override {
    ViewReadKinds kinds = parseViewReadKinds(viewRead);
    kinds.minSpatial = viewMinSpatial;
    kinds.params = &findConvLayoutParams(layoutParams);
    kinds.channelsLastGate = channelsLastGate;
    // Whether a conv reads a view is decided here; what it reads is matched
    // again when the conv is rewritten, because the rewrite of another conv
    // replaces values (a view's source can be that conv's result).
    SmallVector<std::pair<ConvOp, bool>> convs;
    getOperation().walk([&](ConvOp op) {
      ViewRead view;
      if (isEligible(op, kinds, view))
        convs.emplace_back(op, view.kind != "none");
    });
    // The view reads first: the LeakyRelu such a rewrite moves onto the
    // source is then in place when the source's own conv is rewritten, which
    // takes it as its activation.
    std::stable_partition(convs.begin(), convs.end(),
                          [](const auto &entry) { return entry.second; });
    IRRewriter rewriter(&getContext());
    for (auto [conv, readsView] : convs) {
      ViewRead view;
      if (readsView) {
        view = matchViewRead(conv, kinds);
        // Cannot happen: nothing rewritten so far touches a view's ops.
        if (view.kind == "none")
          continue;
      }
      // The view instances have no residual form.
      // The matcher also excludes residual views: a view rocMLIR would
      // read in place would cost a copy in the standalone kernel.
      auto e = winograd::matchEpilogue(conv, fuseResidual && !readsView);
      Operation *replaced = e.ops.empty() ? conv.getOperation() : e.ops.back();
      auto dps = cast<DestinationStyleOpInterface>(replaced);
      Value output = dps.getDpsInitOperand(0)->get();
      rewriter.setInsertionPoint(replaced);
      Value input = conv.getInput();
      if (readsView) {
        input = view.source;
        if (LeakyReluOp leaky = view.pointwise) {
          auto type = cast<RankedTensorType>(input.getType());
          Value init = tensor::EmptyOp::create(
              rewriter, leaky.getLoc(), type.getShape(), type.getElementType());
          OperationState state(leaky.getLoc(), leaky->getName());
          state.addOperands({leaky.getCtx(), input, init});
          state.addAttributes(leaky->getAttrs());
          state.addTypes(type);
          input = rewriter.create(state)->getResult(0);
        }
      }
      auto wg = WinogradConvOp::create(
          rewriter, conv.getLoc(), replaced->getResultTypes(), conv.getCtx(),
          input, conv.getWeights(), conv.getBias(), e.residual, output,
          e.activation, e.alpha, e.scale, e.postActivation, e.postAlpha);
      if (readsView)
        wg.setInputViewAttr(rewriter.getStringAttr(view.kind));
      rewriter.replaceOp(replaced, wg->getResults());
      // The other matched ops, last to first (each one's only reader is
      // gone), then the conv.
      if (!e.ops.empty()) {
        for (Operation *op : llvm::reverse(ArrayRef(e.ops).drop_back()))
          rewriter.eraseOp(op);
        rewriter.eraseOp(conv);
      }
      // The LeakyRelu on the view and the view ops, reader first, when
      // nothing else reads them: the conv was their reader.
      for (Operation *op : view.ops) {
        if (!op->use_empty())
          break;
        rewriter.eraseOp(op);
      }
    }
  }
};

} // namespace
} // namespace mlir::hip

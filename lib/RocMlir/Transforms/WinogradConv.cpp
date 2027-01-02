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

#include "KernelOutline.h"
#include "RocMlirFusionPredicates.h"
#include "hip/Dialect/Hip/IR/HipConstantData.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/FusionPredicates.h"
#include "hip/RocMlir/Transforms/ConvLayoutParams.h"
#include "hip/RocMlir/Transforms/Passes.h"
#include "hip/artifact_abi.h"

#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/PatternMatch.h>

#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SetVector.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <array>
#include <iterator>
#include <optional>
#include <tuple>
#include <vector>

namespace mlir::hip {
#define GEN_PASS_DEF_WINOGRADCONVPASS
#include "hip/RocMlir/Transforms/Passes.h.inc"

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
  // The pass's f16 and f32 options: which convs are candidates.
  bool f16 = true;
  bool f32 = false;
  // The pass's fuse-residual option, as the rules of the fp32 convs see it.
  bool fuseResidual = true;
  // The convs in front of the one asked about that become Winograd convs, and
  // the ops of their epilogues (fp32 rule losesFusedProducer). Null: none.
  const DenseSet<Operation *> *fused = nullptr;
  // Whether the convs that read a slice are eligible, as far as
  // keepsSlicesInPlace asked. Only valid while the IR does not change. Null:
  // not kept.
  DenseMap<Operation *, bool> *sliceReaders = nullptr;
  // Ops a caller is about to erase (hip-split-conv-over-concat asks about a
  // conv as it will be once they are gone): not counted as readers.
  ArrayRef<Operation *> leaving;
};

// What the pass decides for an fp32 conv of the form the kernel computes (3x3,
// stride 1, pad 1, a constant filter): it becomes a Winograd conv, or the
// check that keeps it on rocMLIR.
enum class F32Outcome : unsigned {
  Admitted,
  Shape,       // not a shape or a place the kernel takes
  ViewInput,   // rocMLIR reads the input as a view
  SlicedGroup, // a merged sibling group
  Gate,        // gateF32
  RowPadding,  // f32MaxRowPadding alone
  Tail,        // leavesFusableTail
  Producer,    // losesFusedProducer
  Count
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
  Operation *def = input.getDefiningOp();
  if (!def)
    return false;
  if (auto resize = dyn_cast<ResizeOp>(def))
    return !linearIsProducer || isNearestRepeatResize(resize);
  return isa<TransposeOp, tensor::ExtractSliceOp, tensor::ExpandShapeOp,
             tensor::CollapseShapeOp>(def);
}

// Whether `value` is a channel slice that the Winograd kernel reads in place: a
// static slice along C with unit strides of one image (batch 1). Stored
// channels-first it is one run of its source, so hip-promote-strided-operands
// makes no copy. The source stays channels-first, because
// hip-rocmlir-channels-last does not take a tensor that a slice of main_graph
// reads. The run has to start on the 16 bytes that pass asks for.
bool isChannelRun(Value value) {
  auto slice = value.getDefiningOp<tensor::ExtractSliceOp>();
  if (!slice)
    return false;
  auto source = dyn_cast<RankedTensorType>(slice.getSource().getType());
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!source || !type || source.getRank() != 4 || type.getRank() != 4 ||
      !source.hasStaticShape() || !type.hasStaticShape() ||
      source.getDimSize(0) != 1 || type.getDimSize(2) != source.getDimSize(2) ||
      type.getDimSize(3) != source.getDimSize(3) ||
      !llvm::all_of(slice.getStaticStrides(),
                    [](int64_t stride) { return stride == 1; }))
    return false;
  const int64_t offset = slice.getStaticOffsets()[1];
  return !ShapedType::isDynamic(offset) &&
         offset * source.getDimSize(2) * source.getDimSize(3) *
                 type.getElementTypeBitWidth() % 128 ==
             0;
}

// isAbsorbedView for an fp16 conv: a channel run is read in place, unless it
// is a slice of a view, which would have to be stored first.
bool needsStoredView(Value input, bool linearIsProducer) {
  if (isChannelRun(input))
    return isAbsorbedView(
        input.getDefiningOp<tensor::ExtractSliceOp>().getSource(),
        linearIsProducer);
  return isAbsorbedView(input, linearIsProducer);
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
  if (!transpose || !isI64Array(transpose.getPerm(), {0, 3, 4, 1, 5, 2}))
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

bool isEligible(ConvOp conv, const ViewReadKinds &kinds, ViewRead &view,
                std::optional<F32Outcome> *f32Outcome = nullptr);

// Whether the input of `conv` is known to stay channels-first when the
// layout is on. hip-rocmlir-channels-last chooses the layout after the
// kernels are outlined, so this reads the ops as they are before that and
// answers true only for what no outlining changes: a tensor smaller than the
// layout's minimum, a graph input, the result of a concat, and a tensor that
// a concat copies or the function returns -- at the conv or behind the
// activation, pad, resize and pool ops on the way to its producer, which
// either keep the layout of what they read or run as kernels of their own.
// A channel run counts too: its rocMLIR conv has the filter order of a
// channels-first input, which is no faster behind a channels-last one.
// Also an input that another conv reads which becomes a Winograd conv
// without a channels-last load (K not a multiple of 8): one reader that does
// not take the tensor keeps it channels-first for all. Anything else can be
// channels-last (false): the direct conv the Winograd kernel competes with
// is then the channels-last one.
bool inputStaysChannelsFirst(ConvOp conv, const ViewReadKinds &kinds) {
  Value input = conv.getInput();
  auto type = dyn_cast<RankedTensorType>(input.getType());
  if (!type || type.getRank() != 4 || !type.hasStaticShape() ||
      type.getDimSize(2) * type.getDimSize(3) < kinds.minSpatial ||
      isChannelRun(input))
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

// The splat value of a constant with at most 64 elements.
std::optional<double> splatValue(Value value) {
  if (!value)
    return std::nullopt;
  auto constant = value.getDefiningOp<ConstantOp>();
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!constant || !type || !type.hasStaticShape() ||
      type.getNumElements() > 64 ||
      !(type.getElementType().isF16() || type.getElementType().isF32()))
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

// The single reader of `value` when it keeps the type and sits in the block
// that defines `value`, else null. A reader in a nested region stays its own
// op: the fused op would replace it there, outside the entry block.
Operation *soleReader(Value value) {
  if (!value.hasOneUse())
    return nullptr;
  Operation *user = *value.getUsers().begin();
  if (user->getBlock() != value.getParentBlock() ||
      user->getNumResults() != 1 ||
      user->getResult(0).getType() != value.getType())
    return nullptr;
  return user;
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

// `user` as an activation of `value`: a LeakyRelu or a ReLU (max with 0).
// The kernel computes it as max(s, s * alpha), which is a LeakyRelu only for
// alpha <= 1: a steeper one stays its own op.
bool matchActivation(Operation *user, Value value, StringRef &activation,
                     double &alpha) {
  if (!user)
    return false;
  if (auto leaky = dyn_cast<LeakyReluOp>(user)) {
    if (leaky.getInput() != value)
      return false;
    const double slope = leaky.getAlpha().convertToDouble();
    if (!(slope <= 1.0))
      return false;
    activation = "leaky_relu";
    alpha = slope;
    return true;
  }
  if (auto max = dyn_cast<MaxOp>(user)) {
    Value other = otherOperand(max, value);
    if (other && splatValue(other) == 0.0) {
      activation = "relu";
      alpha = 0.0;
      return true;
    }
  }
  return false;
}

// Whether the residual instances take this conv's shape. The fp32 kernel
// takes a residual on every shape it runs.
bool residualShapeOk(ConvOp conv) {
  auto input = cast<RankedTensorType>(conv.getInput().getType());
  if (input.getElementType().isF32())
    return true;
  auto x = input.getShape();
  const int64_t k =
      cast<RankedTensorType>(conv.getWeights().getType()).getDimSize(0);
  return WinogradConvOp::isResidualClass(static_cast<bool>(conv.getBias()),
                                         x[2], x[3], k);
}

// \p anyShape: also a residual tail the residual instances do not take
// (what a rocMLIR conv kernel would fuse).
Epilogue findEpilogue(ConvOp conv, bool fuseResidual, bool anyShape = false) {
  Epilogue e;
  Value value = conv->getResult(0);
  Operation *user = soleReader(value);
  if (matchActivation(user, value, e.activation, e.alpha)) {
    e.ops.push_back(user);
    value = user->getResult(0);
    user = soleReader(value);
  }
  if (!fuseResidual || !user || !(anyShape || residualShapeOk(conv)))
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

// A conv whose result, after the pointwise ops that alone read it, is read
// only through slices is the merged result of a sibling group: rocMLIR fuses
// those pointwise ops into the conv and its readers take the slices in place,
// and the group is wide only in K, so it stays on rocMLIR, but for the fp16
// groups of keepsSlicesInPlace. Any other op on the way ends the walk, and the
// conv is then not such a group.
bool isSlicedGroup(ConvOp conv) {
  Value result = conv->getResult(0);
  while (Operation *user = soleReader(result)) {
    if (!isFusablePointwise(user))
      break;
    result = user->getResult(0);
  }
  return !result.use_empty() &&
         llvm::all_of(result.getUsers(), [&](Operation *user) {
           auto slice = dyn_cast<tensor::ExtractSliceOp>(user);
           return slice && slice.getSource() == result;
         });
}

// Whether the fp16 conv `conv` of a sliced group runs as a Winograd conv that
// costs its readers nothing: every slice is a channel run, and the kernel takes
// all the pointwise ops in front of the slices. An op it leaves would become a
// kernel of its own, which reads and writes the whole merged result again. A
// conv that reads a view (\p readsView) takes no residual.
// One slice has to feed a Winograd conv. Without one, all readers are rocMLIR
// kernels that slice a channels-last tensor themselves, and the group stays in
// that chain: as a Winograd conv, 384 -> 3 x 384 at 8x8 with 1x1 readers made
// the model 1.5% slower on gfx1201.
bool keepsSlicesInPlace(ConvOp conv, const ViewReadKinds &kinds,
                        bool readsView) {
  const Epilogue e = findEpilogue(conv, kinds.fuseResidual && !readsView);
  const Value result =
      e.ops.empty() ? conv->getResult(0) : e.ops.back()->getResult(0);
  // The reader can be a sliced group too, which asks about its own readers.
  // With the answers kept, a chain of such convs asks about each conv once.
  auto isWinogradReader = [&](ConvOp reader) {
    if (kinds.sliceReaders)
      if (auto it = kinds.sliceReaders->find(reader);
          it != kinds.sliceReaders->end())
        return it->second;
    ViewRead view;
    const bool eligible = isEligible(reader, kinds, view);
    if (kinds.sliceReaders)
      kinds.sliceReaders->insert({reader, eligible});
    return eligible;
  };
  bool feedsWinograd = false;
  for (Operation *user : result.getUsers()) {
    if (!isa<tensor::ExtractSliceOp>(user) || !isChannelRun(user->getResult(0)))
      return false;
    feedsWinograd =
        feedsWinograd || llvm::any_of(user->getUsers(), [&](Operation *reader) {
          auto next = dyn_cast<ConvOp>(reader);
          return next && next.getInput() == user->getResult(0) &&
                 isWinogradReader(next);
        });
  }
  return feedsWinograd;
}

// Whether `anchor` takes the whole pointwise module `ops`, which reads its
// result as `value`, into its epilogue. It computes no value that a dequantize
// of its own result widened.
bool anchorTakesModule(Operation *anchor, Value value,
                       ArrayRef<Operation *> ops) {
  SmallVector<Operation *> sorted(ops);
  llvm::sort(sorted,
             [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });
  DenseSet<Value> fromKernel = {value};
  for (Operation *op : sorted) {
    if (llvm::none_of(op->getOperands(),
                      [&](Value v) { return fromKernel.contains(v); }))
      continue;
    if (isa<DequantizeLinearOp>(op) ||
        !anchorTakesEpilogueOp(anchor, *op, fromKernel))
      return false;
    fromKernel.insert(op->result_begin(), op->result_end());
  }
  return true;
}

// Whether the anchor in front of `op`, an op of the pointwise module `module`,
// computes the module and stores its result: the op reads the anchor's result,
// directly or through reshapes and transposes, which join the module, or
// through these and then a crop (a decomposed ConvTranspose), over which
// hip-hoist-pointwise-over-views moves the op. Behind any other move, such as
// an upsample, the anchor stores what the move reads. An anchor that leaves one
// op of the module outside (a PRelu) takes none of it.
bool isComputedByAnchor(Operation *op, Value operand,
                        ArrayRef<Operation *> module,
                        const DenseSet<Operation *> *fused) {
  auto takes = [&](Operation *def) {
    return def && isAnchorOp(def) && !(fused && fused->contains(def)) &&
           anchorTakesModule(def, operand, module);
  };
  Value root = operand;
  while (root.hasOneUse() && root.getDefiningOp() &&
         allowsForwardView(root.getDefiningOp()))
    root = isa<TransposeOp>(root.getDefiningOp())
               ? cast<TransposeOp>(root.getDefiningOp()).getInput()
               : root.getDefiningOp()->getOperand(0);
  if (takes(root.getDefiningOp()))
    return true;
  std::optional<PointwiseOverViews> match = matchPointwiseOverViews(op);
  return match && isa<tensor::ExtractSliceOp>(match->chain.front()) &&
         llvm::all_of(ArrayRef(match->chain).drop_front(),
                      [](ElementMoveOpInterface move) {
                        return allowsForwardView(move);
                      }) &&
         takes(match->root.getDefiningOp()) &&
         anchorTakesHoisted(match->root.getDefiningOp(), op,
                            match->data->get());
}

// Whether a rocMLIR conv would fuse a pointwise op behind `conv` and its
// epilogue that the Winograd kernel does not take: the op that alone reads the
// result, directly or through single-reader ops that only move elements. Behind
// a Winograd conv that op becomes a kernel of its own, which reads and writes
// the whole output again. So does a transpose that no anchor reads, such as the
// one of a DepthToSpace. A result with more readers does not count, although
// the conv kernel could take one of them and store the result too: models whose
// activation reads the result twice (a Mish or a SiLU written out) gain from
// Winograd with that kernel included.
bool leavesFusableTail(ConvOp conv, bool fuseResidual) {
  const Epilogue e = findEpilogue(conv, fuseResidual);
  const Value tail =
      e.ops.empty() ? conv->getResult(0) : e.ops.back()->getResult(0);
  bool forwardViews = true;
  // A transpose that the conv kernel would store through (planEpilogue).
  bool storesThrough = false;
  Value value = tail;
  while (value.hasOneUse()) {
    Operation *user = *value.getUsers().begin();
    if (!getFusableViewKind(user) && isFusablePrologue(user)) {
      // An op that the conv leaves outside is no loss (a PRelu).
      if (!anchorTakesModule(conv, value, user))
        return storesThrough;
      // hip-fuse-rocmlir-elementwise groups the op with the reshapes and
      // transposes in front of it, and the conv takes the group.
      if (forwardViews)
        return true;
      // Behind any other move, hip-hoist-pointwise-over-views has to put the
      // op directly onto the conv.
      std::optional<PointwiseOverViews> match = matchPointwiseOverViews(user);
      return storesThrough ||
             (match && match->root == conv->getResult(0) &&
              anchorTakesHoisted(conv, user, match->data->get()));
    }
    if (!isa<ElementMoveOpInterface>(user) || user->getNumResults() != 1)
      break;
    forwardViews &= allowsForwardView(user);
    storesThrough |= forwardViews && isa<TransposeOp>(user);
    value = user->getResult(0);
  }
  // An anchor reads the transpose as an index remap of its input instead
  // (claimInputViews), and the conv stores its natural layout.
  return storesThrough && !llvm::all_of(value.getUsers(), isAnchorOp);
}

// Whether a rocMLIR conv would compute the pointwise op that produces the input
// of `conv` while it loads the input, so that the op is no kernel of its own.
// The Winograd kernel reads a stored input. This follows
// hip-fuse-rocmlir-elementwise, which puts the op into a module with the
// pointwise ops in front of it, and the anchor fusion: an anchor in front takes
// the module into its epilogue; else the conv takes it when nothing else reads
// the module and its loads stay in the budget. A dequantize counts as a
// pointwise op, and its module has to stay in the budget with one input too.
bool losesFusedProducer(ConvOp conv, const DenseSet<Operation *> *fused) {
  auto inWinogradConv = [&](Operation *op) {
    return fused && fused->contains(op);
  };
  auto isPointwise = [&](Operation *op) {
    return op &&
           (isa<DequantizeLinearOp>(op)
                ? isTosaLowerableQdq(op)
                : isFusablePointwise(op) && isTosaLowerableInKernel(op)) &&
           op->getNumResults() == 1 && op->getBlock() == conv->getBlock() &&
           !inWinogradConv(op);
  };
  // The operands `op` reads per element: not the context, not a scalar.
  auto dataOperands = [](Operation *op) {
    SmallVector<Value> operands;
    for (Value v : cast<DestinationStyleOpInterface>(op).getDpsInputs())
      if (isa<ShapedType>(v.getType()) && !isInlineScalarConstant(v))
        operands.push_back(v);
    return operands;
  };
  // A value that a module broadcasts comes from outside of it.
  auto sameShape = [](Value v, Operation *op) {
    return cast<ShapedType>(v.getType()).getShape() ==
           cast<ShapedType>(op->getResult(0).getType()).getShape();
  };
  Operation *last = conv.getInput().getDefiningOp();
  if (!conv.getInput().hasOneUse() || !isPointwise(last))
    return false;
  // The pointwise ops that lead to `last`. A module starts at its first op in
  // the block and takes what it reaches, so where two branches meet, the later
  // one is a module of its own, which `last` reads.
  llvm::SetVector<Operation *> above;
  above.insert(last);
  Operation *first = last;
  for (size_t i = 0; i < above.size(); ++i) {
    if (above[i]->isBeforeInBlock(first))
      first = above[i];
    // A dequantize only starts a module.
    if (isa<DequantizeLinearOp>(above[i]))
      continue;
    for (Value v : dataOperands(above[i]))
      if (isPointwise(v.getDefiningOp()) && sameShape(v, above[i]))
        above.insert(v.getDefiningOp());
  }
  llvm::SetVector<Operation *> module;
  module.insert(first);
  for (size_t i = 0; i < module.size(); ++i)
    for (Operation *user : module[i]->getUsers())
      if (above.contains(user) && sameShape(module[i]->getResult(0), user))
        module.insert(user);
  llvm::SetVector<Value> inputs;
  for (Operation *op : module) {
    if (op != last && !llvm::all_of(op->getUsers(), [&](Operation *user) {
          return module.contains(user);
        }))
      return false;
    for (Value v : dataOperands(op)) {
      Operation *def = v.getDefiningOp();
      if (def && module.contains(def))
        continue;
      if (sameShape(v, op) &&
          isComputedByAnchor(op, v, module.getArrayRef(), fused))
        return false;
      inputs.insert(v);
    }
  }
  const int64_t size =
      cast<ShapedType>(conv.getInput().getType()).getNumElements();
  return llvm::all_of(inputs, isStaticTensor) &&
         llvm::all_of(inputs, isKernelIOValue) &&
         ((inputs.size() == 1 && !isa<DequantizeLinearOp>(first)) ||
          fitsPrologueLoadBudget(
              /*fullLoads=*/1, countFullSizeLoads(inputs.getArrayRef(), size),
              estimateActivationReloads(conv)));
}

// The part of isEligible for an fp32 conv: Admitted, or the first check that
// refuses it. The kernel has one form: no view read, no layout, no guard bytes.
F32Outcome checkF32(ConvOp conv, const ViewReadKinds &kinds) {
  auto input = cast<RankedTensorType>(conv.getInput().getType());
  auto output = cast<RankedTensorType>(conv.getOutput().getType());
  const int64_t k =
      cast<RankedTensorType>(conv.getWeights().getType()).getDimSize(0);
  ArrayRef<int64_t> x = input.getShape();
  auto func = conv->getParentOfType<func::FuncOp>();
  if (!WinogradConvOp::isF32Class(x[0], x[1], x[2], x[3]) ||
      output.getNumElements() >= (int64_t{1} << 31) || !func ||
      conv->getBlock() != &func.getBody().front())
    return F32Outcome::Shape;
  if (isAbsorbedView(conv.getInput(), kinds.linear))
    return F32Outcome::ViewInput;
  if (isSlicedGroup(conv))
    return F32Outcome::SlicedGroup;
  const ConvLayoutParams &params = *kinds.params;
  const ConvShape shape = {x[1], k, x[2], x[3]};
  if (!winogradGateF32(params, shape))
    return params.gateF32 && evalClauseList(*params.gateF32, shape) ==
                                 ClauseVerdict::Winograd
               ? F32Outcome::RowPadding
               : F32Outcome::Gate;
  if (leavesFusableTail(conv, kinds.fuseResidual))
    return F32Outcome::Tail;
  if (losesFusedProducer(conv, kinds.fused))
    return F32Outcome::Producer;
  return F32Outcome::Admitted;
}

// Whether an fp16 or fp32 3x3 conv can and should run as a Winograd kernel: the
// layout checks here, then the gate (isProfitable); the compiler chooses the
// configuration (the rule). See "Eligibility and gate" in
// docs/design/winograd-conv.md.
// `view` is set when the kernel is to read the conv input in place from the
// source of a view (view-read). `f32Outcome`, when given, is set for an fp32
// conv that reaches the fp32 checks.
bool isEligible(ConvOp conv, const ViewReadKinds &kinds, ViewRead &view,
                std::optional<F32Outcome> *f32Outcome) {
  auto input = dyn_cast<RankedTensorType>(conv.getInput().getType());
  auto weights = dyn_cast<RankedTensorType>(conv.getWeights().getType());
  auto output = dyn_cast<RankedTensorType>(conv.getOutput().getType());
  if (!input || !weights || !output || !input.hasStaticShape() ||
      !weights.hasStaticShape() || !output.hasStaticShape() ||
      input.getRank() != 4 || weights.getRank() != 4)
    return false;
  const Type element = input.getElementType();
  if (!(element.isF16() || element.isF32()) ||
      weights.getElementType() != element || output.getElementType() != element)
    return false;
  if (!isI64Array(conv.getKernelShape(), {3, 3}) ||
      !isI64Array(conv.getStrides(), {1, 1}) ||
      !isI64Array(conv.getDilations(), {1, 1}) ||
      !isI64Array(conv.getPads(), {1, 1, 1, 1}) || conv.getGroup() != 1)
    return false;
  // The runtime builds the filter store once per session, so the filter must
  // be a model constant.
  if (!conv.getWeights().getDefiningOp<ConstantOp>())
    return false;
  if (Value bias = conv.getBias()) {
    auto b = dyn_cast<RankedTensorType>(bias.getType());
    if (!b || b.getElementType() != element)
      return false;
  }
  if (element.isF32()) {
    view = {};
    if (!kinds.f32)
      return false;
    const F32Outcome outcome = checkF32(conv, kinds);
    if (f32Outcome)
      *f32Outcome = outcome;
    return outcome == F32Outcome::Admitted;
  }
  if (!kinds.f16)
    return false;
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
  if (view.kind == "none" && needsStoredView(conv.getInput(), kinds.linear))
    return false;
  if (isSlicedGroup(conv) &&
      !keepsSlicesInPlace(conv, kinds, view.kind != "none"))
    return false;
  // The kernel reads a few bytes around its input, so the input must sit in
  // a runtime pool (hip-winograd-guard-inputs). hip-pool-allocs only pools
  // allocations in the function's entry block, so a conv in a nested region
  // could not get a pooled copy of its input.
  auto func = conv->getParentOfType<func::FuncOp>();
  if (!func || conv->getBlock() != &func.getBody().front())
    return false;
  // The kernel addresses its input with 32-bit byte offsets, and the
  // descriptor range includes the guard bytes on each side.
  if (input.getNumElements() * 2 + 2 * hipdnn::abi::kWinogradInputGuardBytes >=
      (int64_t{1} << 31))
    return false;
  // The output and the filter store are indexed with 32-bit offsets too.
  if (output.getNumElements() >= (int64_t{1} << 31) ||
      12 * weights.getDimSize(0) * input.getDimSize(1) >= (int64_t{1} << 31))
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
      findEpilogue(conv, /*fuseResidual=*/true, /*anyShape=*/true).residual)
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

using F32Counts =
    std::array<unsigned, static_cast<unsigned>(F32Outcome::Count)>;

// "[winograd] f32 <function>: 41 candidates, 30 admitted; direct: 1 shape, ..."
void printF32Counts(llvm::raw_ostream &log, StringRef function,
                    const F32Counts &counts) {
  static constexpr llvm::StringLiteral kNames[] = {
      "admitted", "shape",     "view input", "sliced group",
      "gate",     "K padding", "tail",       "producer"};
  static_assert(std::size(kNames) == std::tuple_size_v<F32Counts>);
  unsigned candidates = 0;
  for (unsigned count : counts)
    candidates += count;
  if (!candidates)
    return;
  log << "[winograd] f32 " << function << ": " << candidates << " candidates, "
      << counts[0] << " admitted; direct:";
  for (unsigned i = 1; i < counts.size(); ++i)
    log << (i > 1 ? ", " : " ") << counts[i] << " " << kNames[i];
  log << "\n";
}

struct WinogradConvPass : public impl::WinogradConvPassBase<WinogradConvPass> {
  using impl::WinogradConvPassBase<WinogradConvPass>::WinogradConvPassBase;

  void getDependentDialects(DialectRegistry &registry) const override {
    impl::WinogradConvPassBase<WinogradConvPass>::getDependentDialects(
        registry);
    registerElementMoveExternalModels(registry);
  }

  void runOnOperation() override {
    ViewReadKinds kinds = parseViewReadKinds(viewRead);
    kinds.minSpatial = viewMinSpatial;
    kinds.params = &findConvLayoutParams(layoutParams);
    kinds.channelsLastGate = channelsLastGate;
    kinds.f16 = f16;
    kinds.f32 = f32;
    kinds.fuseResidual = fuseResidual;
    DenseSet<Operation *> fused;
    kinds.fused = &fused;
    DenseMap<Operation *, bool> sliceReaders;
    kinds.sliceReaders = &sliceReaders;
    // Whether a conv reads a view is decided here; what it reads is matched
    // again when the conv is rewritten, because the rewrite of another conv
    // replaces values (a view's source can be that conv's result).
    SmallVector<std::pair<ConvOp, bool>> convs;
    F32Counts f32Counts = {};
    getOperation().walk([&](ConvOp op) {
      ViewRead view;
      std::optional<F32Outcome> f32Outcome;
      const bool eligible = isEligible(op, kinds, view, &f32Outcome);
      if (f32Outcome)
        ++f32Counts[static_cast<unsigned>(*f32Outcome)];
      if (!eligible)
        return;
      const bool readsView = view.kind != "none";
      convs.emplace_back(op, readsView);
      if (!f32)
        return;
      fused.insert(op);
      for (Operation *taken : findEpilogue(op, fuseResidual && !readsView).ops)
        fused.insert(taken);
    });
    // The rewrites below erase convs.
    kinds.sliceReaders = nullptr;
    if (verbose)
      printF32Counts(llvm::errs(), getOperation().getSymName(), f32Counts);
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
      Epilogue e = findEpilogue(conv, fuseResidual && !readsView);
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

/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Dialect/Hip/IR/HipConstantData.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Support/LLVM.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/SetVector.h>

#include <optional>
#include <vector>

namespace mlir::hip {
#define GEN_PASS_DEF_FOLDSPACETODEPTHINTOCONVPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

/// A space-to-depth of block r, written as strided slices and a concatenation
/// (a YOLOv5 Focus layer) or as reshape / transpose / reshape (SpaceToDepth),
/// in front of a convolution:
///
///   %f = concat(x[:, :, 0::2, 0::2], x[:, :, 1::2, 0::2],
///               x[:, :, 0::2, 1::2], x[:, :, 1::2, 1::2]) on channels
///                                              // 1x3x640x640 -> 1x12x320x320
///   %y = hip.conv(%ctx) ins(%f, %w : ..., tensor<32x12x3x3xf32>)
///          {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1]}
///
/// Channel c' of the convolution input is x[:, c, r*u + dy, r*v + dx] for one
/// input channel c and offset (dy, dx) < r. A tap (i, j) on it reads x at
/// r*(u*s + i - p) + dy, so the convolution is one over x with kernel r*k,
/// stride r*s and pads r*p, whose filter holds w[o, c', i, j] at
/// [o, c, r*i + dy, r*j + dx]:
///
///   %y = hip.conv(%ctx) ins(%x, %w2 : tensor<1x3x640x640xf32>,
///                                     tensor<32x3x6x6xf32>)
///          {kernel_shape = [6, 6], strides = [2, 2], pads = [2, 2, 2, 2]}
///
/// The multiply-adds are the same; the space-to-depth copy of x is gone.
/// Padding agrees because x's extents are r times the input's: a position
/// outside the input is outside x too.
///
/// Which element of x each input element is follows from applying the ops
/// between them to a tensor of element numbers at compile time: static
/// `tensor.extract_slice`, `tensor.insert_slice` (into `tensor.empty`),
/// `tensor.expand_shape`, `tensor.collapse_shape`, `hip.transpose` and
/// `hip.concat`, reading one tensor of at most 2^24 elements.
constexpr int64_t kMaxElements = int64_t(1) << 24;
constexpr size_t kMaxOps = 256;
constexpr int32_t kUndefined = -1;

RankedTensorType getStaticType(Value value) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  return type && type.hasStaticShape() && type.getNumElements() <= kMaxElements
             ? type
             : RankedTensorType();
}

bool hasStaticSlice(OffsetSizeAndStrideOpInterface op) {
  auto isConst = [](OpFoldResult v) {
    return getConstantIntValue(v).has_value();
  };
  return llvm::all_of(op.getMixedOffsets(), isConst) &&
         llvm::all_of(op.getMixedSizes(), isConst) &&
         llvm::all_of(op.getMixedStrides(), [](OpFoldResult v) {
           std::optional<int64_t> stride = getConstantIntValue(v);
           return stride && *stride >= 1;
         });
}

/// The operands whose elements `op` moves to its result.
std::optional<SmallVector<Value>> getMovedOperands(Operation *op) {
  if (!op || op->getNumResults() != 1 || !getStaticType(op->getResult(0)))
    return std::nullopt;
  SmallVector<Value> moved;
  if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(op))
    moved.push_back(op->getOperand(0));
  else if (auto transpose = dyn_cast<TransposeOp>(op))
    moved.push_back(transpose.getInput());
  else if (auto slice = dyn_cast<tensor::ExtractSliceOp>(op);
           slice && hasStaticSlice(slice))
    moved.push_back(slice.getSource());
  else if (auto insert = dyn_cast<tensor::InsertSliceOp>(op);
           insert && hasStaticSlice(insert))
    moved = {insert.getSource(), insert.getDest()};
  else if (auto concat = dyn_cast<ConcatOp>(op))
    llvm::append_range(moved, concat.getInputs());
  else
    return std::nullopt;
  if (!llvm::all_of(moved, [](Value v) { return bool(getStaticType(v)); }))
    return std::nullopt;
  return moved;
}

SmallVector<int64_t> getStrides(ArrayRef<int64_t> shape) {
  SmallVector<int64_t> strides(shape.size(), 1);
  for (int64_t d = static_cast<int64_t>(shape.size()) - 2; d >= 0; --d)
    strides[d] = strides[d + 1] * shape[d + 1];
  return strides;
}

/// Calls fn(i, offset) for each element i of `shape` in row-major order, with
/// `offset` = base + sum(coordinate * strides).
template <typename Fn>
void forEachStrided(ArrayRef<int64_t> shape, ArrayRef<int64_t> strides,
                    int64_t base, Fn fn) {
  int64_t rank = static_cast<int64_t>(shape.size());
  int64_t count = 1;
  for (int64_t extent : shape)
    count *= extent;
  SmallVector<int64_t> coordinate(rank, 0);
  int64_t offset = base;
  for (int64_t i = 0; i < count; ++i) {
    fn(i, offset);
    for (int64_t d = rank - 1; d >= 0; --d) {
      offset += strides[d];
      if (++coordinate[d] < shape[d])
        break;
      offset -= strides[d] * shape[d];
      coordinate[d] = 0;
    }
  }
}

/// The number of the root element that each element holds.
struct Origins {
  SmallVector<int64_t> shape;
  std::vector<int32_t> elements;
};

/// The window of `slice` in a tensor of `shape`: the extent, the element
/// stride and the first element of each axis.
bool getWindow(OffsetSizeAndStrideOpInterface slice, ArrayRef<int64_t> shape,
               SmallVector<int64_t> &sizes, SmallVector<int64_t> &strides,
               int64_t &base) {
  SmallVector<int64_t> shapeStrides = getStrides(shape);
  base = 0;
  for (auto [d, offset, size, stride] :
       llvm::enumerate(slice.getMixedOffsets(), slice.getMixedSizes(),
                       slice.getMixedStrides())) {
    int64_t o = *getConstantIntValue(offset);
    int64_t n = *getConstantIntValue(size);
    int64_t t = *getConstantIntValue(stride);
    if (d >= shape.size() || o < 0 || (n > 0 && o + (n - 1) * t >= shape[d]))
      return false;
    sizes.push_back(n);
    strides.push_back(shapeStrides[d] * t);
    base += o * shapeStrides[d];
  }
  return sizes.size() == shape.size();
}

std::optional<Origins> evaluate(Operation *op,
                                ArrayRef<const Origins *> inputs) {
  auto resultType = cast<RankedTensorType>(op->getResult(0).getType());
  ArrayRef<int64_t> shape = resultType.getShape();
  Origins result;
  result.shape.assign(shape.begin(), shape.end());
  if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(op)) {
    result.elements = inputs[0]->elements;
    return result;
  }
  result.elements.assign(resultType.getNumElements(), kUndefined);
  auto gather = [&](const Origins &source, ArrayRef<int64_t> sizes,
                    ArrayRef<int64_t> strides, int64_t base) {
    forEachStrided(sizes, strides, base, [&](int64_t i, int64_t offset) {
      result.elements[i] = source.elements[offset];
    });
  };
  auto scatter = [&](const Origins &source, ArrayRef<int64_t> sizes,
                     ArrayRef<int64_t> strides, int64_t base) {
    forEachStrided(sizes, strides, base, [&](int64_t i, int64_t offset) {
      result.elements[offset] = source.elements[i];
    });
  };
  if (auto transpose = dyn_cast<TransposeOp>(op)) {
    SmallVector<int64_t> inStrides = getStrides(inputs[0]->shape);
    SmallVector<int64_t> strides;
    for (auto [d, attr] : llvm::enumerate(transpose.getPerm())) {
      int64_t from = cast<IntegerAttr>(attr).getInt();
      if (from < 0 || from >= static_cast<int64_t>(inStrides.size()) ||
          d >= shape.size() || inputs[0]->shape[from] != shape[d])
        return std::nullopt;
      strides.push_back(inStrides[from]);
    }
    if (strides.size() != shape.size())
      return std::nullopt;
    gather(*inputs[0], shape, strides, 0);
    return result;
  }
  if (auto slice = dyn_cast<tensor::ExtractSliceOp>(op)) {
    SmallVector<int64_t> sizes, strides;
    int64_t base;
    if (!getWindow(slice, inputs[0]->shape, sizes, strides, base) ||
        ArrayRef<int64_t>(sizes) != shape)
      return std::nullopt;
    gather(*inputs[0], sizes, strides, base);
    return result;
  }
  if (auto insert = dyn_cast<tensor::InsertSliceOp>(op)) {
    result.elements = inputs[1]->elements;
    SmallVector<int64_t> sizes, strides;
    int64_t base;
    if (!getWindow(insert, shape, sizes, strides, base) ||
        ArrayRef<int64_t>(sizes) != ArrayRef<int64_t>(inputs[0]->shape))
      return std::nullopt;
    scatter(*inputs[0], sizes, strides, base);
    return result;
  }
  if (auto concat = dyn_cast<ConcatOp>(op)) {
    int64_t axis = concat.getAxis();
    SmallVector<int64_t> strides = getStrides(shape);
    int64_t start = 0;
    for (const Origins *input : inputs) {
      if (input->shape.size() != shape.size())
        return std::nullopt;
      scatter(*input, input->shape, strides, start * strides[axis]);
      start += input->shape[axis];
    }
    if (start != shape[axis])
      return std::nullopt;
    return result;
  }
  return std::nullopt;
}

/// The tensor whose elements `value` holds, moved by the ops that produce
/// it, and the element of it at each position of `value`.
std::optional<std::pair<Value, Origins>> traceMoves(Value value) {
  llvm::SetVector<Operation *> group;
  SmallVector<Value> worklist = {value};
  Value root;
  while (!worklist.empty()) {
    Value current = worklist.pop_back_val();
    Operation *def = current.getDefiningOp();
    if (std::optional<SmallVector<Value>> moved = getMovedOperands(def)) {
      if (group.size() >= kMaxOps)
        return std::nullopt;
      if (group.insert(def))
        llvm::append_range(worklist, *moved);
      continue;
    }
    if (def && isa<tensor::EmptyOp>(def))
      continue;
    if (root && root != current)
      return std::nullopt;
    root = current;
  }
  RankedTensorType rootType = root ? getStaticType(root) : RankedTensorType();
  if (group.empty() || !rootType)
    return std::nullopt;

  DenseMap<Value, Origins> values;
  Origins &rootOrigins = values[root];
  rootOrigins.shape.assign(rootType.getShape().begin(),
                           rootType.getShape().end());
  rootOrigins.elements.resize(rootType.getNumElements());
  for (int64_t i = 0, e = rootType.getNumElements(); i < e; ++i)
    rootOrigins.elements[i] = static_cast<int32_t>(i);

  SmallVector<Operation *> ops(group.begin(), group.end());
  if (!llvm::all_of(ops, [&](Operation *op) {
        return op->getBlock() == ops.front()->getBlock();
      }))
    return std::nullopt;
  llvm::sort(ops,
             [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });
  for (Operation *op : ops) {
    SmallVector<Value> moved = *getMovedOperands(op);
    std::vector<Origins> empties;
    empties.reserve(moved.size());
    SmallVector<const Origins *> inputs;
    for (Value input : moved) {
      auto it = values.find(input);
      if (it != values.end()) {
        inputs.push_back(&it->second);
        continue;
      }
      if (!input.getDefiningOp<tensor::EmptyOp>())
        return std::nullopt;
      auto type = cast<RankedTensorType>(input.getType());
      Origins &empty = empties.emplace_back();
      empty.shape.assign(type.getShape().begin(), type.getShape().end());
      empty.elements.assign(type.getNumElements(), kUndefined);
      inputs.push_back(&empty);
    }
    std::optional<Origins> result = evaluate(op, inputs);
    if (!result)
      return std::nullopt;
    values[op->getResult(0)] = std::move(*result);
  }
  auto it = values.find(value);
  if (it == values.end())
    return std::nullopt;
  return std::make_pair(root, std::move(it->second));
}

/// Channel c' of a space-to-depth: x channel c at offset (dy, dx).
struct Phase {
  int64_t channel, dy, dx;
};

/// The phase of each channel of `origins` (shape [N, C', H/r, W/r]) over x
/// of shape [N, C, H, W], when every channel is one strided phase of one x
/// channel of the same batch.
std::optional<SmallVector<Phase>>
getPhases(const Origins &origins, ArrayRef<int64_t> xShape, int64_t r) {
  ArrayRef<int64_t> shape = origins.shape;
  int64_t n = shape[0], channels = shape[1], h = shape[2], w = shape[3];
  int64_t xc = xShape[1], xh = xShape[2], xw = xShape[3];
  SmallVector<Phase> phases;
  for (int64_t c = 0; c < channels; ++c) {
    std::optional<Phase> phase;
    for (int64_t b = 0; b < n; ++b) {
      for (int64_t u = 0; u < h; ++u) {
        for (int64_t v = 0; v < w; ++v) {
          int32_t origin =
              origins.elements[((b * channels + c) * h + u) * w + v];
          if (origin == kUndefined)
            return std::nullopt;
          if (!phase) {
            int64_t x = v == 0 && u == 0 && b == 0 ? origin : -1;
            if (x < 0)
              return std::nullopt;
            int64_t dx = x % xw, dy = (x / xw) % xh, ch = (x / xw / xh) % xc;
            if (x / xw / xh / xc != 0 || dy >= r || dx >= r)
              return std::nullopt;
            phase = Phase{ch, dy, dx};
          }
          int64_t expected =
              ((b * xc + phase->channel) * xh + r * u + phase->dy) * xw +
              r * v + phase->dx;
          if (origin != expected)
            return std::nullopt;
        }
      }
    }
    phases.push_back(*phase);
  }
  return phases;
}

/// Every phase of every channel of x is read by at least one channel. A
/// missing phase is a block of zero taps in the folded filter: the convolution
/// would do the arithmetic of the whole block for the part that is read.
bool coversEveryPhase(ArrayRef<Phase> phases, int64_t xChannels, int64_t r) {
  SmallVector<bool> seen(xChannels * r * r, false);
  for (const Phase &phase : phases)
    seen[(phase.channel * r + phase.dy) * r + phase.dx] = true;
  return llvm::all_of(seen, [](bool s) { return s; });
}

/// The moves between x and `value` have no reader but each other, so they go
/// away with the fold. With another reader the copy would stay next to the
/// larger convolution.
bool movesHaveOneReader(Value value, Value x) {
  if (value == x || value.getDefiningOp<tensor::EmptyOp>())
    return true;
  Operation *def = value.getDefiningOp();
  std::optional<SmallVector<Value>> moved = getMovedOperands(def);
  if (!moved)
    return false;
  // One reader, which may read it more than once (a concat of a slice with
  // itself).
  Operation *reader = nullptr;
  for (Operation *user : value.getUsers()) {
    if (reader && user != reader)
      return false;
    reader = user;
  }
  return llvm::all_of(
      *moved, [&](Value operand) { return movesHaveOneReader(operand, x); });
}

SmallVector<int64_t> getI64s(ArrayAttr attr) {
  SmallVector<int64_t> out;
  for (Attribute a : attr)
    out.push_back(cast<IntegerAttr>(a).getInt());
  return out;
}

struct FoldSpaceToDepthIntoConv : public OpRewritePattern<ConvOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ConvOp conv,
                                PatternRewriter &rewriter) const override {
    if (conv->getNumResults() != 1 || conv.getGroup() != 1)
      return rewriter.notifyMatchFailure(conv, "not an ungrouped tensor conv");
    auto inputType = getStaticType(conv.getInput());
    auto weightType = dyn_cast<RankedTensorType>(conv.getWeights().getType());
    auto weightConst = conv.getWeights().getDefiningOp<ConstantOp>();
    if (!inputType || inputType.getRank() != 4 || !weightType ||
        !weightType.hasStaticShape() || !weightConst ||
        !isa<FloatType>(weightType.getElementType()))
      return rewriter.notifyMatchFailure(conv, "not a static 2-D float conv "
                                               "with constant weights");
    SmallVector<int64_t> kernel = getI64s(conv.getKernelShape());
    SmallVector<int64_t> strides = getI64s(conv.getStrides());
    SmallVector<int64_t> pads = getI64s(conv.getPads());
    SmallVector<int64_t> dilations = getI64s(conv.getDilations());
    if (kernel.size() != 2 || strides.size() != 2 || pads.size() != 4 ||
        llvm::any_of(dilations, [](int64_t d) { return d != 1; }))
      return rewriter.notifyMatchFailure(conv, "dilated or not 2-D");

    if (inputType.getNumElements() == 0)
      return rewriter.notifyMatchFailure(conv, "empty input");
    std::optional<std::pair<Value, Origins>> traced =
        traceMoves(conv.getInput());
    if (!traced)
      return rewriter.notifyMatchFailure(conv, "input is not moves of one "
                                               "tensor");
    auto [x, origins] = std::move(*traced);
    auto xType = cast<RankedTensorType>(x.getType());
    ArrayRef<int64_t> xShape = xType.getShape();
    ArrayRef<int64_t> inShape = inputType.getShape();
    // An empty tensor has no element to follow and no extent to divide by.
    if (xType.getNumElements() == 0 || inputType.getNumElements() == 0)
      return rewriter.notifyMatchFailure(conv, "empty tensor");
    if (xShape.size() != 4 ||
        xType.getElementType() != inputType.getElementType() ||
        xShape[0] != inShape[0] || xShape[2] % inShape[2] != 0 ||
        xShape[3] % inShape[3] != 0 ||
        xShape[2] / inShape[2] != xShape[3] / inShape[3] ||
        xShape[2] / inShape[2] < 2)
      return rewriter.notifyMatchFailure(conv, "not a space-to-depth shape");
    int64_t r = xShape[2] / inShape[2];
    std::optional<SmallVector<Phase>> phases = getPhases(origins, xShape, r);
    if (!phases)
      return rewriter.notifyMatchFailure(conv, "not a space-to-depth");
    if (!coversEveryPhase(*phases, xShape[1], r))
      return rewriter.notifyMatchFailure(conv, "a phase of x is not read");
    if (!movesHaveOneReader(conv.getInput(), x))
      return rewriter.notifyMatchFailure(conv, "the moved tensor has another "
                                               "reader");

    FailureOr<DenseElementsAttr> data =
        readConstantData(weightConst, weightType);
    if (failed(data))
      return rewriter.notifyMatchFailure(conv, "weights are not readable");

    // w2[o, c, r*i + dy, r*j + dx] += w[o, c', i, j].
    ArrayRef<int64_t> wShape = weightType.getShape();
    int64_t outChannels = wShape[0], inChannels = wShape[1];
    int64_t kh = wShape[2], kw = wShape[3];
    int64_t xChannels = xShape[1];
    SmallVector<int64_t> newShape = {outChannels, xChannels, r * kh, r * kw};
    std::vector<double> folded(outChannels * xChannels * r * kh * r * kw, 0.0);
    int64_t index = 0;
    for (const APFloat &value : data->getValues<APFloat>()) {
      int64_t j = index % kw, i = (index / kw) % kh;
      int64_t c = (index / kw / kh) % inChannels,
              o = index / kw / kh / inChannels;
      const Phase &phase = (*phases)[c];
      int64_t row = r * i + phase.dy, col = r * j + phase.dx;
      folded[((o * xChannels + phase.channel) * r * kh + row) * r * kw + col] +=
          value.convertToDouble();
      ++index;
    }
    auto newType = RankedTensorType::get(newShape, weightType.getElementType());
    const llvm::fltSemantics &semantics =
        cast<FloatType>(weightType.getElementType()).getFloatSemantics();
    SmallVector<APFloat> values;
    values.reserve(folded.size());
    for (double v : folded) {
      APFloat f(v);
      bool losesInfo = false;
      f.convert(semantics, APFloat::rmNearestTiesToEven, &losesInfo);
      // Channels that read one phase add their weights, and the sum can
      // leave the range of the element type.
      if (!f.isFinite())
        return rewriter.notifyMatchFailure(
            conv, "a folded weight is not finite in the element type");
      values.push_back(f);
    }

    rewriter.setInsertionPoint(conv);
    Value weights = ConstantOp::create(rewriter, conv.getLoc(), newType,
                                       DenseElementsAttr::get(newType, values))
                        .getResult();
    rewriter.modifyOpInPlace(conv, [&] {
      conv.getInputMutable().assign(x);
      conv.getWeightsMutable().assign(weights);
      conv.setKernelShapeAttr(rewriter.getI64ArrayAttr({r * kh, r * kw}));
      conv.setStridesAttr(
          rewriter.getI64ArrayAttr({r * strides[0], r * strides[1]}));
      conv.setPadsAttr(rewriter.getI64ArrayAttr(
          {r * pads[0], r * pads[1], r * pads[2], r * pads[3]}));
    });
    return success();
  }
};

struct FoldSpaceToDepthIntoConvPass
    : public impl::FoldSpaceToDepthIntoConvPassBase<
          FoldSpaceToDepthIntoConvPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<FoldSpaceToDepthIntoConv>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
} // namespace mlir::hip

/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- HipAddCanonicalize.cpp - hip.add canonicalization ------------------===//
//
// Rotary position embedding written as primitives, as models exported without
// a fused RotaryEmbedding op compute it:
//
//   q_embed = q * cos + rotate_half(q) * sin
//   rotate_half(q) = concat(-q[..., d/2:], q[..., :d/2])        // last axis
//
// where cos and sin hold the same value in both halves of the last axis
// (cos = Cos(Concat(freqs, freqs))). Then q_embed[..., j] =
// q[j] * cos[j] - q[j + d/2] * sin[j] and q_embed[..., j + d/2] =
// q[j + d/2] * cos[j] + q[j] * sin[j] for j < d/2, which is hip.rope with
// half-rotated pairs and the first halves of cos and sin as its tables:
//
//   // q: 1x4x8x16, cos and sin: 1x1x8x16
//   %c  = hip.mul(%ctx) ins(%q, %cos)
//   %lo = tensor.extract_slice %q[0, 0, 0, 0] [1, 4, 8, 8]
//   %hi = tensor.extract_slice %q[0, 0, 0, 8] [1, 4, 8, 8]
//   %n  = hip.neg(%ctx) ins(%hi)
//   %r  = concat(%n, %lo) on the last axis   // insert_slices or hip.concat
//   %s  = hip.mul(%ctx) ins(%r, %sin)
//   %y  = hip.add(%ctx) ins(%c, %s)
//
// becomes
//
//   %ch = cos[..., 0:8] as tensor<1x8x8>             // [batch, seq, d/2]
//   %sh = sin[..., 0:8] as tensor<1x8x8>
//   %y  = hip.rope(%ctx) ins(%q, %ch, %sh) outs(...)
//         {interleaved = 0, num_heads = 4, rotary_embedding_dim = 16}
//
// That the halves of cos and sin agree is proven, not assumed: their
// producers are followed back through reshapes, transposes, broadcasts,
// slices and concatenations, and through unary elementwise ops, and each
// element of the first half must come from the same element of one tensor
// as its partner in the second half.
//
// The other common form rotates neighbours instead of halves:
//
//   rotate_pairs(q)[..., 2j]     = -q[..., 2j + 1]
//   rotate_pairs(q)[..., 2j + 1] =  q[..., 2j]
//
// with cos and sin that hold each value twice in a row on the last axis:
//
//   // q: 1x8x4x16, cos and sin: 1x8x1x16
//   %p  = tensor.expand_shape %q : tensor<1x8x4x8x2>
//   %re = tensor.extract_slice %p[0, 0, 0, 0, 0] [1, 8, 4, 8, 1]
//   %im = tensor.extract_slice %p[0, 0, 0, 0, 1] [1, 8, 4, 8, 1]
//   %r  = tensor.collapse_shape of concat(hip.neg(%im), %re) on the last axis
//
// It becomes hip.rope {interleaved = 1} with every second element of cos and
// sin as its tables. That neighbours in cos and sin agree is proven op by op:
// a broadcast of a last axis of extent 1 makes them equal, and reshapes,
// unary elementwise ops and concatenations of such tensors keep them equal.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"

#include <optional>
#include <vector>

using namespace mlir;
using namespace mlir::hip;

namespace {

// cos and sin are followed element by element, so they are bounded.
constexpr int64_t kMaxElements = int64_t(1) << 22;
constexpr size_t kMaxOps = 64;
constexpr int32_t kUndefined = -1;

RankedTensorType getStaticType(Value value) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  return type && type.hasStaticShape() && type.getNumElements() <= kMaxElements
             ? type
             : RankedTensorType();
}

//===----------------------------------------------------------------------===//
// Element origins
//===----------------------------------------------------------------------===//

bool hasStaticSlice(OffsetSizeAndStrideOpInterface op) {
  auto isConst = [](OpFoldResult v) { return getConstantIntValue(v); };
  return llvm::all_of(op.getMixedOffsets(), isConst) &&
         llvm::all_of(op.getMixedSizes(), isConst) &&
         llvm::all_of(op.getMixedStrides(), [](OpFoldResult v) {
           std::optional<int64_t> stride = getConstantIntValue(v);
           return stride && *stride >= 1;
         });
}

// The operands whose elements `op` moves to its result, if it only moves
// elements of static, bounded tensors.
std::optional<SmallVector<Value>> getMovedOperands(Operation *op) {
  if (!op || op->getNumResults() != 1 || !getStaticType(op->getResult(0)))
    return std::nullopt;
  SmallVector<Value> moved;
  if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(op))
    moved.push_back(op->getOperand(0));
  else if (auto transpose = dyn_cast<TransposeOp>(op))
    moved.push_back(transpose.getInput());
  else if (auto expand = dyn_cast<ExpandOp>(op))
    moved.push_back(expand.getInput());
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

// An op that maps each element of its one tensor operand on its own, the
// same way for every element: a unary op, or a binary op whose other operand
// is a single element. Elements that come from one element of its input come
// out equal.
Value getUniformOperand(Operation *op) {
  if (!op || op->getNumResults() != 1)
    return {};
  if (isa<CosOp, SinOp, NegOp, CastOp>(op))
    return op->getOperand(1);
  if (!isa<MulOp, DivOp, AddOp, SubOp>(op))
    return {};
  Value data;
  for (Value operand : op->getOperands().slice(1, 2)) {
    auto type = dyn_cast<RankedTensorType>(operand.getType());
    if (type && type.hasStaticShape() && type.getNumElements() == 1)
      continue;
    if (data)
      return {};
    data = operand;
  }
  if (data && data.getType() != op->getResult(0).getType())
    return {};
  return data;
}

SmallVector<int64_t> getStrides(ArrayRef<int64_t> shape) {
  SmallVector<int64_t> strides(shape.size(), 1);
  for (int64_t d = static_cast<int64_t>(shape.size()) - 2; d >= 0; --d)
    strides[d] = strides[d + 1] * shape[d + 1];
  return strides;
}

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

// The number of the root element each element holds, in row-major order.
struct Origins {
  SmallVector<int64_t> shape;
  std::vector<int32_t> elements;
};

std::optional<Origins> evaluateMove(Operation *op,
                                    ArrayRef<const Origins *> inputs) {
  auto resultType = cast<RankedTensorType>(op->getResult(0).getType());
  ArrayRef<int64_t> shape = resultType.getShape();
  Origins result;
  result.shape.assign(shape.begin(), shape.end());
  if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(op)) {
    result.elements = inputs[0]->elements;
    return result;
  }
  result.elements.resize(resultType.getNumElements());
  auto gather = [&](const Origins &source, ArrayRef<int64_t> outShape,
                    ArrayRef<int64_t> strides, int64_t base) {
    std::vector<int32_t> out(resultType.getNumElements());
    forEachStrided(outShape, strides, base, [&](int64_t i, int64_t offset) {
      out[i] = source.elements[offset];
    });
    return out;
  };
  if (auto transpose = dyn_cast<TransposeOp>(op)) {
    SmallVector<int64_t> inStrides = getStrides(inputs[0]->shape);
    SmallVector<int64_t> strides;
    for (auto [d, attr] : llvm::enumerate(transpose.getPerm())) {
      int64_t from = cast<IntegerAttr>(attr).getInt();
      if (from < 0 || from >= static_cast<int64_t>(inStrides.size()) ||
          inputs[0]->shape[from] != shape[d])
        return std::nullopt;
      strides.push_back(inStrides[from]);
    }
    if (strides.size() != shape.size())
      return std::nullopt;
    result.elements = gather(*inputs[0], shape, strides, 0);
    return result;
  }
  if (isa<ExpandOp>(op)) {
    // A broadcast aligns the shapes at the last axis.
    const Origins &in = *inputs[0];
    int64_t lead = static_cast<int64_t>(shape.size() - in.shape.size());
    if (lead < 0)
      return std::nullopt;
    SmallVector<int64_t> inStrides = getStrides(in.shape);
    SmallVector<int64_t> strides(shape.size(), 0);
    for (int64_t d = 0; d < static_cast<int64_t>(in.shape.size()); ++d) {
      if (in.shape[d] != 1 && in.shape[d] != shape[lead + d])
        return std::nullopt;
      if (in.shape[d] != 1)
        strides[lead + d] = inStrides[d];
    }
    result.elements = gather(in, shape, strides, 0);
    return result;
  }
  auto window = [](OffsetSizeAndStrideOpInterface slice,
                   ArrayRef<int64_t> sourceShape, SmallVector<int64_t> &sizes,
                   SmallVector<int64_t> &strides, int64_t &base) {
    SmallVector<int64_t> sourceStrides = getStrides(sourceShape);
    base = 0;
    for (auto [d, offset, size, stride] :
         llvm::enumerate(slice.getMixedOffsets(), slice.getMixedSizes(),
                         slice.getMixedStrides())) {
      int64_t o = *getConstantIntValue(offset);
      int64_t s = *getConstantIntValue(size);
      int64_t t = *getConstantIntValue(stride);
      if (d >= sourceShape.size() || o < 0 ||
          (s > 0 && o + (s - 1) * t >= sourceShape[d]))
        return false;
      sizes.push_back(s);
      strides.push_back(sourceStrides[d] * t);
      base += o * sourceStrides[d];
    }
    return true;
  };
  if (auto slice = dyn_cast<tensor::ExtractSliceOp>(op)) {
    SmallVector<int64_t> sizes, strides;
    int64_t base;
    if (!window(slice, inputs[0]->shape, sizes, strides, base))
      return std::nullopt;
    result.elements = gather(*inputs[0], sizes, strides, base);
    return result;
  }
  auto scatter = [&](const Origins &source, ArrayRef<int64_t> sourceShape,
                     ArrayRef<int64_t> strides, int64_t base) {
    forEachStrided(sourceShape, strides, base, [&](int64_t i, int64_t offset) {
      result.elements[offset] = source.elements[i];
    });
  };
  if (auto insert = dyn_cast<tensor::InsertSliceOp>(op)) {
    result.elements = inputs[1]->elements;
    SmallVector<int64_t> sizes, strides;
    int64_t base;
    if (!window(insert, shape, sizes, strides, base))
      return std::nullopt;
    scatter(*inputs[0], sizes, strides, base);
    return result;
  }
  if (auto concat = dyn_cast<ConcatOp>(op)) {
    int64_t rank = resultType.getRank();
    int64_t axis = concat.getAxis();
    std::fill(result.elements.begin(), result.elements.end(), kUndefined);
    SmallVector<int64_t> strides = getStrides(shape);
    int64_t start = 0;
    for (const Origins *input : inputs) {
      if (static_cast<int64_t>(input->shape.size()) != rank)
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

// The root element (number or, for an inline constant root, value) that
// each element of `value` comes from, following moves and uniform
// elementwise ops back to one tensor. Elementwise ops are followed only on
// the single-input part above the first op with several inputs, so that
// every path from the root to `value` applies the same ones.
struct OriginMap {
  Origins origins;
  // The values of an inline constant root; empty when the root is computed.
  std::vector<double> rootValues;
};

std::optional<OriginMap> traceOrigins(Value value) {
  // The single-input part, from `value` back.
  SmallVector<Operation *> chain;
  Value cursor = value;
  while (chain.size() < kMaxOps) {
    Operation *def = cursor.getDefiningOp();
    if (Value data = getUniformOperand(def)) {
      chain.push_back(def);
      cursor = data;
      continue;
    }
    std::optional<SmallVector<Value>> moved = getMovedOperands(def);
    if (!moved || moved->size() != 1)
      break;
    chain.push_back(def);
    cursor = moved->front();
  }

  // Below it, the moves with several inputs and what feeds them, down to one
  // root tensor; an insert_slice may write into an empty tensor.
  llvm::SetVector<Operation *> dag;
  SmallVector<Value> worklist = {cursor};
  Value root;
  while (!worklist.empty()) {
    Value current = worklist.pop_back_val();
    Operation *def = current.getDefiningOp();
    std::optional<SmallVector<Value>> moved = getMovedOperands(def);
    if (moved && dag.size() < kMaxOps) {
      if (dag.insert(def))
        llvm::append_range(worklist, *moved);
      continue;
    }
    if (def && isa<tensor::EmptyOp>(def))
      continue;
    if (root && root != current)
      return std::nullopt;
    root = current;
  }
  if (!root)
    return std::nullopt;
  RankedTensorType rootType = getStaticType(root);
  if (!rootType)
    return std::nullopt;

  OriginMap map;
  if (DenseElementsAttr dense = [&]() -> DenseElementsAttr {
        if (auto constant = root.getDefiningOp<ConstantOp>())
          return dyn_cast_if_present<DenseElementsAttr>(
              constant.getValueAttr());
        DenseElementsAttr attr;
        if (matchPattern(root, m_Constant(&attr)))
          return attr;
        return {};
      }()) {
    if (!isa<FloatType>(dense.getElementType()))
      return std::nullopt;
    for (const APFloat &v : dense.getValues<APFloat>())
      map.rootValues.push_back(v.convertToDouble());
  }

  DenseMap<Value, Origins> values;
  Origins rootOrigins;
  rootOrigins.shape.assign(rootType.getShape().begin(),
                           rootType.getShape().end());
  rootOrigins.elements.resize(rootType.getNumElements());
  for (int64_t i = 0, e = rootType.getNumElements(); i < e; ++i)
    rootOrigins.elements[i] = static_cast<int32_t>(i);
  values[root] = std::move(rootOrigins);

  SmallVector<Operation *> ops(dag.begin(), dag.end());
  llvm::sort(ops, [](Operation *a, Operation *b) {
    return a->getBlock() == b->getBlock() ? a->isBeforeInBlock(b) : a < b;
  });
  for (Operation *op : llvm::concat<Operation *>(ops, llvm::reverse(chain))) {
    if (Value data = getUniformOperand(op)) {
      auto it = values.find(data);
      if (it == values.end())
        return std::nullopt;
      Origins same = it->second;
      values[op->getResult(0)] = std::move(same);
      continue;
    }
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
    std::optional<Origins> result = evaluateMove(op, inputs);
    if (!result)
      return std::nullopt;
    values[op->getResult(0)] = std::move(*result);
  }
  auto it = values.find(value);
  if (it == values.end())
    return std::nullopt;
  map.origins = std::move(it->second);
  return map;
}

// Whether every element of the first half of the last axis of `value`
// equals its partner in the second half.
bool hasEqualHalves(Value value) {
  RankedTensorType type = getStaticType(value);
  if (!type || type.getRank() < 1 || type.getShape().back() % 2 != 0)
    return false;
  std::optional<OriginMap> map = traceOrigins(value);
  if (!map || static_cast<int64_t>(map->origins.elements.size()) !=
                  type.getNumElements())
    return false;
  int64_t width = type.getShape().back();
  int64_t half = width / 2;
  const std::vector<int32_t> &origins = map->origins.elements;
  for (size_t row = 0; row < origins.size(); row += width)
    for (int64_t j = 0; j < half; ++j) {
      int32_t a = origins[row + j];
      int32_t b = origins[row + j + half];
      if (a == kUndefined || b == kUndefined)
        return false;
      if (a == b)
        continue;
      if (map->rootValues.empty() || map->rootValues[a] != map->rootValues[b])
        return false;
    }
  return true;
}

//===----------------------------------------------------------------------===//
// rotate_half
//===----------------------------------------------------------------------===//

// Whether `slice` reads the whole of `source` except the last axis, where it
// reads `size` positions from `offset`.
bool isLastAxisWindow(tensor::ExtractSliceOp slice, Value source,
                      int64_t offset, int64_t size) {
  if (!slice || slice.getSource() != source || !hasStaticSlice(slice))
    return false;
  auto sourceType = cast<RankedTensorType>(source.getType());
  auto resultType = cast<RankedTensorType>(slice.getResult().getType());
  int64_t rank = sourceType.getRank();
  if (resultType.getRank() != rank)
    return false;
  for (auto [d, o, s, t] :
       llvm::enumerate(slice.getMixedOffsets(), slice.getMixedSizes(),
                       slice.getMixedStrides())) {
    int64_t wantOffset = static_cast<int64_t>(d) == rank - 1 ? offset : 0;
    int64_t wantSize =
        static_cast<int64_t>(d) == rank - 1 ? size : sourceType.getDimSize(d);
    if (*getConstantIntValue(o) != wantOffset ||
        *getConstantIntValue(s) != wantSize || *getConstantIntValue(t) != 1)
      return false;
  }
  return true;
}

// The pieces `value` is put together from along one axis, in order: the
// inputs of a hip.concat, or what insert_slices into an empty tensor write
// when they cover it.
struct Pieces {
  int64_t axis;
  SmallVector<Value> values;
};

std::optional<Pieces> getPieces(Value value) {
  RankedTensorType type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || !type.hasStaticShape())
    return std::nullopt;
  int64_t rank = type.getRank();
  if (auto concat = value.getDefiningOp<ConcatOp>())
    return Pieces{static_cast<int64_t>(concat.getAxis()),
                  SmallVector<Value>(concat.getInputs())};

  std::optional<int64_t> axis;
  SmallVector<std::pair<int64_t, Value>> parts; // offset on the axis, source
  Value current = value;
  while (auto insert = current.getDefiningOp<tensor::InsertSliceOp>()) {
    if (!hasStaticSlice(insert) || insert.getSourceType().getRank() != rank)
      return std::nullopt;
    int64_t offset = 0;
    for (auto [d, o, s, t] :
         llvm::enumerate(insert.getMixedOffsets(), insert.getMixedSizes(),
                         insert.getMixedStrides())) {
      if (*getConstantIntValue(t) != 1)
        return std::nullopt;
      if (*getConstantIntValue(s) == type.getDimSize(d))
        continue;
      if (axis.value_or(d) != static_cast<int64_t>(d))
        return std::nullopt;
      axis = d;
      offset = *getConstantIntValue(o);
    }
    parts.push_back({offset, insert.getSource()});
    current = insert.getDest();
  }
  if (!axis || !current.getDefiningOp<tensor::EmptyOp>())
    return std::nullopt;
  llvm::sort(parts, llvm::less_first());
  Pieces pieces{*axis, {}};
  int64_t end = 0;
  for (auto [offset, source] : parts) {
    if (offset != end)
      return std::nullopt;
    end += cast<RankedTensorType>(source.getType()).getDimSize(*axis);
    pieces.values.push_back(source);
  }
  if (end != type.getDimSize(*axis))
    return std::nullopt;
  return pieces;
}

// The two pieces of `value` along its last axis, each half of it, when it is
// a concatenation.
std::optional<std::pair<Value, Value>> getHalves(Value value) {
  auto type = cast<RankedTensorType>(value.getType());
  std::optional<Pieces> pieces = getPieces(value);
  if (!pieces || pieces->axis != type.getRank() - 1 ||
      pieces->values.size() != 2)
    return std::nullopt;
  for (Value piece : pieces->values)
    if (2 * cast<RankedTensorType>(piece.getType()).getShape().back() !=
        type.getShape().back())
      return std::nullopt;
  return std::make_pair(pieces->values[0], pieces->values[1]);
}

// Whether `value` is rotate_half(q): concat(-q[..., h:], q[..., :h]).
bool isRotateHalf(Value value, Value q) {
  if (value.getType() != q.getType())
    return false;
  std::optional<std::pair<Value, Value>> halves = getHalves(value);
  if (!halves)
    return false;
  int64_t half = cast<RankedTensorType>(q.getType()).getShape().back() / 2;
  auto neg = halves->first.getDefiningOp<NegOp>();
  return neg &&
         isLastAxisWindow(neg.getX().getDefiningOp<tensor::ExtractSliceOp>(), q,
                          half, half) &&
         isLastAxisWindow(
             halves->second.getDefiningOp<tensor::ExtractSliceOp>(), q, 0,
             half);
}

//===----------------------------------------------------------------------===//
// rotate_pairs
//===----------------------------------------------------------------------===//

// `value` with the reshapes that define it removed: the same elements in the
// same row-major order.
Value skipReshapes(Value value) {
  while (Operation *def = value.getDefiningOp()) {
    if (!isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(def))
      break;
    value = def->getOperand(0);
  }
  return value;
}

// Whether `value` is, up to reshapes, element `index` of every pair of
// neighbours of `q` in row-major order: a slice of `q` seen as [..., 2].
bool isPairElement(Value value, Value q, int64_t index) {
  auto slice = skipReshapes(value).getDefiningOp<tensor::ExtractSliceOp>();
  if (!slice)
    return false;
  auto pairs = cast<RankedTensorType>(slice.getSource().getType());
  return pairs.hasStaticShape() && pairs.getRank() >= 1 &&
         pairs.getShape().back() == 2 &&
         isLastAxisWindow(slice, slice.getSource(), index, 1) &&
         skipReshapes(slice.getSource()) == skipReshapes(q);
}

// Whether `value` is rotate_pairs(q): each pair (a, b) of neighbours on the
// last axis of q turned into (-b, a).
bool isRotatePairs(Value value, Value q) {
  if (value.getType() != q.getType())
    return false;
  Value pairs = skipReshapes(value);
  auto type = dyn_cast<RankedTensorType>(pairs.getType());
  if (!type || !type.hasStaticShape() || type.getRank() < 1 ||
      type.getShape().back() != 2)
    return false;
  std::optional<std::pair<Value, Value>> halves = getHalves(pairs);
  if (!halves)
    return false;
  auto neg = skipReshapes(halves->first).getDefiningOp<NegOp>();
  return neg && isPairElement(neg.getX(), q, 1) &&
         isPairElement(halves->second, q, 0);
}

// Whether elements 2m and 2m + 1 of `value`, in row-major order, are equal
// for every m, by the way it is built. While the last axis is even these are
// neighbours on it, and a reshape does not change the row-major order.
bool hasEqualPairs(Value value) {
  auto isEven = [](RankedTensorType type) {
    return type.getShape().back() % 2 == 0;
  };
  // The tensors that have to hold equal pairs for `value` to do so.
  llvm::SetVector<Value> tensors;
  tensors.insert(value);
  for (size_t i = 0; i < tensors.size(); ++i) {
    Value current = tensors[i];
    auto type = dyn_cast<RankedTensorType>(current.getType());
    Operation *def = current.getDefiningOp();
    if (i >= kMaxOps || !def || !type || !type.hasStaticShape() ||
        type.getRank() < 1)
      return false;
    if (Value data = getUniformOperand(def)) {
      tensors.insert(data);
      continue;
    }
    if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(def)) {
      tensors.insert(def->getOperand(0));
      continue;
    }
    if (!isEven(type))
      return false;
    if (auto expand = dyn_cast<ExpandOp>(def)) {
      auto from = dyn_cast<RankedTensorType>(expand.getInput().getType());
      if (!from || !from.hasStaticShape() || from.getRank() < 1)
        return false;
      // A last axis of extent 1 repeated: all of its elements are equal.
      if (from.getShape().back() == 1)
        continue;
      if (from.getShape().back() != type.getShape().back())
        return false;
      tensors.insert(expand.getInput());
      continue;
    }
    std::optional<Pieces> pieces = getPieces(current);
    if (!pieces || !llvm::all_of(pieces->values, [&](Value piece) {
          return isEven(cast<RankedTensorType>(piece.getType()));
        }))
      return false;
    tensors.insert(pieces->values.begin(), pieces->values.end());
  }
  return true;
}

//===----------------------------------------------------------------------===//
// The pattern
//===----------------------------------------------------------------------===//

// The table hip.rope reads, [batch, seq, d / 2], from a cos or sin operand
// that broadcasts onto q: its first half on the last axis, or every second
// element of it when `interleaved`, with the head axis (of extent 1) dropped
// and the batch broadcast when q has more.
Value buildTable(PatternRewriter &rewriter, Location loc, Value context,
                 Value full, int64_t headAxis, int64_t batch,
                 bool interleaved) {
  auto type = cast<RankedTensorType>(full.getType());
  int64_t rank = type.getRank();
  int64_t half = type.getShape().back() / 2;
  SmallVector<int64_t> sizes(type.getShape());
  sizes.back() = half;
  SmallVector<OpFoldResult> offsets(rank, rewriter.getIndexAttr(0));
  SmallVector<OpFoldResult> sizeAttrs, strides(rank, rewriter.getIndexAttr(1));
  for (int64_t s : sizes)
    sizeAttrs.push_back(rewriter.getIndexAttr(s));
  if (interleaved)
    strides.back() = rewriter.getIndexAttr(2);
  Value slice = tensor::ExtractSliceOp::create(
      rewriter, loc, RankedTensorType::get(sizes, type.getElementType()), full,
      offsets, sizeAttrs, strides);

  // [b', 1, s, h] or [b', s, 1, h] or [b', s, h] -> [b', s, h].
  SmallVector<int64_t> tableShape;
  SmallVector<ReassociationIndices> groups;
  for (int64_t d = 0; d < rank; ++d) {
    if (d == headAxis) {
      groups.back().push_back(d);
      continue;
    }
    tableShape.push_back(sizes[d]);
    groups.push_back({d});
  }
  Value table = slice;
  if (headAxis >= 0)
    table = tensor::CollapseShapeOp::create(
        rewriter, loc, RankedTensorType::get(tableShape, type.getElementType()),
        slice, groups);
  if (tableShape.front() == batch)
    return table;
  SmallVector<int64_t> broadcastShape(tableShape);
  broadcastShape.front() = batch;
  auto shapeType = RankedTensorType::get(
      {static_cast<int64_t>(broadcastShape.size())}, rewriter.getI64Type());
  Value shape = arith::ConstantOp::create(
      rewriter, loc, shapeType,
      DenseIntElementsAttr::get(shapeType, ArrayRef<int64_t>(broadcastShape)));
  Value init = tensor::EmptyOp::create(rewriter, loc, broadcastShape,
                                       type.getElementType());
  return ExpandOp::create(rewriter, loc, context, table, shape, init)
      ->getResult(0);
}

struct RotationToRope : public OpRewritePattern<AddOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(AddOp add,
                                PatternRewriter &rewriter) const override {
    if (add->getNumResults() != 1)
      return rewriter.notifyMatchFailure(add, "not in tensor form");
    // q itself is only matched structurally, so its size is not bounded;
    // the bound applies to cos and sin, which are followed element by
    // element.
    auto resultType = dyn_cast<RankedTensorType>(add->getResult(0).getType());
    if (!resultType || !resultType.hasStaticShape() ||
        !(resultType.getElementType().isF16() ||
          resultType.getElementType().isF32()) ||
        (resultType.getRank() != 3 && resultType.getRank() != 4) ||
        resultType.getShape().back() % 2 != 0)
      return rewriter.notifyMatchFailure(add, "not a static f16/f32 rank-3 "
                                              "or rank-4 tensor");

    for (auto [cosTerm, sinTerm] : {std::pair(add.getLhs(), add.getRhs()),
                                    std::pair(add.getRhs(), add.getLhs())}) {
      auto cosMul = cosTerm.getDefiningOp<MulOp>();
      auto sinMul = sinTerm.getDefiningOp<MulOp>();
      if (!cosMul || !sinMul || !cosTerm.hasOneUse() || !sinTerm.hasOneUse() ||
          cosMul.getCtx() != add.getCtx() || sinMul.getCtx() != add.getCtx())
        continue;
      for (auto [q, cos] : {std::pair(cosMul.getLhs(), cosMul.getRhs()),
                            std::pair(cosMul.getRhs(), cosMul.getLhs())}) {
        if (q.getType() != resultType)
          continue;
        for (auto [rotated, sin] :
             {std::pair(sinMul.getLhs(), sinMul.getRhs()),
              std::pair(sinMul.getRhs(), sinMul.getLhs())}) {
          bool interleaved = isRotatePairs(rotated, q);
          if (!interleaved && !isRotateHalf(rotated, q))
            continue;
          if (succeeded(rewrite(add, q, cos, sin, interleaved, rewriter)))
            return success();
        }
      }
    }
    return rewriter.notifyMatchFailure(add, "not q * cos + rotate(q) * sin "
                                            "with matching halves or pairs");
  }

private:
  LogicalResult rewrite(AddOp add, Value q, Value cos, Value sin,
                        bool interleaved, PatternRewriter &rewriter) const {
    auto qType = cast<RankedTensorType>(q.getType());
    auto cosType = getStaticType(cos);
    int64_t rank = qType.getRank();
    // A scalar table has no last axis to hold the halves.
    if (!cosType || cos.getType() != sin.getType() || cosType.getRank() == 0 ||
        cosType.getRank() > rank ||
        cosType.getElementType() != qType.getElementType() ||
        cosType.getShape().back() != qType.getShape().back())
      return failure();
    ArrayRef<int64_t> qShape = qType.getShape();
    // cos and sin broadcast onto q, so leading axes they lack have extent 1.
    int64_t lead = rank - cosType.getRank();
    SmallVector<int64_t> cShape(lead, 1);
    llvm::append_range(cShape, cosType.getShape());
    int64_t batch = qShape[0];
    if (cShape[0] != batch && cShape[0] != 1)
      return failure();

    // Which axis holds the heads: cos has extent 1 there.
    //   rank 4, BNSH: q [b, n, s, d], cos [b, 1, s, d]
    //   rank 4, BSNH: q [b, s, n, d], cos [b, s, 1, d]
    //   rank 3:       q [b, s, d],    cos [b, s, d] (one head)
    int64_t headAxis = -1;
    int64_t numHeads = 1;
    bool bnsh = false;
    if (rank == 4) {
      if (cShape[1] == 1 && cShape[2] == qShape[2]) {
        headAxis = 1;
        bnsh = true;
      } else if (cShape[2] == 1 && cShape[1] == qShape[1]) {
        headAxis = 2;
      } else {
        return failure();
      }
      numHeads = qShape[headAxis];
    } else if (cShape[1] != qShape[1]) {
      return failure();
    }
    if (interleaved ? !hasEqualPairs(cos) || !hasEqualPairs(sin)
                    : !hasEqualHalves(cos) || !hasEqualHalves(sin))
      return failure();

    Location loc = add.getLoc();
    Value context = add.getCtx();
    if (lead > 0) {
      SmallVector<ReassociationIndices> groups(cosType.getRank());
      for (int64_t d = 0; d < rank; ++d)
        groups[std::max<int64_t>(d - lead, 0)].push_back(d);
      auto paddedType = RankedTensorType::get(cShape, cosType.getElementType());
      cos =
          tensor::ExpandShapeOp::create(rewriter, loc, paddedType, cos, groups);
      sin =
          tensor::ExpandShapeOp::create(rewriter, loc, paddedType, sin, groups);
    }
    Value cosTable =
        buildTable(rewriter, loc, context, cos, headAxis, batch, interleaved);
    Value sinTable =
        buildTable(rewriter, loc, context, sin, headAxis, batch, interleaved);
    Type elementType = qType.getElementType();
    int64_t headDim = qShape.back();

    // hip.rope reads BNSH as 4-D and BSNH as [b, s, n * d].
    Value input = q;
    if (rank == 4 && !bnsh)
      input = tensor::CollapseShapeOp::create(
          rewriter, loc,
          RankedTensorType::get({batch, qShape[1], numHeads * headDim},
                                elementType),
          q, ArrayRef<ReassociationIndices>{{0}, {1}, {2, 3}});
    auto inputType = cast<RankedTensorType>(input.getType());
    Value init = tensor::EmptyOp::create(rewriter, loc, inputType.getShape(),
                                         elementType);
    Value rope =
        RopeOp::create(rewriter, loc, context, input, /*position_ids=*/Value(),
                       cosTable, sinTable, init,
                       rewriter.getI64IntegerAttr(interleaved ? 1 : 0),
                       rewriter.getI64IntegerAttr(numHeads),
                       rewriter.getI64IntegerAttr(headDim))
            ->getResult(0);
    if (rope.getType() != add->getResult(0).getType())
      rope = tensor::ExpandShapeOp::create(
          rewriter, loc, add->getResult(0).getType(), rope,
          ArrayRef<ReassociationIndices>{{0}, {1}, {2, 3}});
    rewriter.replaceOp(add, rope);
    return success();
  }
};

} // namespace

void AddOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                        MLIRContext *context) {
  patterns.add<RotationToRope>(context);
}

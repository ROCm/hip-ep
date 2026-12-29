/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Slices, reshapes, transposes and concatenations of the pieces of one tensor
// only decide which element of that tensor each result element is. Exporters
// write a layout change this way: a split into equal pieces that are stacked
// again on a new axis and transposed,
//
//   %s0 = tensor.extract_slice %x[0, 0, 0, 0] [1, 12, 256, 256] [1, 1, 1, 1]
//   ...                                       // eight slices of 12 channels
//   %e0 = tensor.expand_shape %s0 ... into tensor<1x12x1x256x256xf32>
//   ...
//   %c  = hip.concat(%ctx) ins(%e0, ..., %e7) ... {axis = 2}
//                                              // tensor<1x12x8x256x256xf32>
//   %t  = hip.transpose(%ctx) ins(%c) ... {perm = [0, 3, 4, 2, 1]}
//   %y  = tensor.collapse_shape %t ... into tensor<1x256x256x96xf32>
//
// where %x is tensor<1x96x256x256xf32>. Result element (0, h, w, 12 * g + c)
// is %x[0, 12 * g + c, h, w], so the group is one NCHW -> NHWC transpose:
//
//   %y = hip.transpose(%ctx) ins(%x) ... {perm = [0, 2, 3, 1]}
//
// The pass follows such a group element by element at compile time and, when
// its result is a reshape of the tensor with its axes permuted, replaces the
// group by reshapes around at most one hip.transpose. One copy is left of the
// concatenation and the transpose, and on the rocMLIR path the transpose is a
// view that a neighbouring kernel takes.

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SetVector.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/PatternMatch.h>

#include <algorithm>
#include <optional>
#include <vector>

namespace mlir::hip {
#define GEN_PASS_DEF_RECOGNIZEPERMUTATIONPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

// The group is followed element by element, so its tensors are bounded, and
// so is the number of its ops.
constexpr int64_t kMaxElements = int64_t(1) << 24;
constexpr size_t kMaxOps = 256;
// The highest rank the transpose kernel takes.
constexpr size_t kMaxTransposeRank = 8;

// An element no op of the group wrote: the part of a tensor.empty that an
// insert_slice chain left unfilled.
constexpr int32_t kUndefined = -1;

bool isBoundedStaticTensor(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  return tensor && tensor.hasStaticShape() &&
         tensor.getNumElements() <= kMaxElements;
}

bool hasStaticSlice(OffsetSizeAndStrideOpInterface op) {
  return llvm::all_of(op.getMixedOffsets(),
                      [](OpFoldResult v) { return getConstantIntValue(v); }) &&
         llvm::all_of(op.getMixedSizes(),
                      [](OpFoldResult v) { return getConstantIntValue(v); }) &&
         llvm::all_of(op.getMixedStrides(), [](OpFoldResult v) {
           std::optional<int64_t> stride = getConstantIntValue(v);
           return stride && *stride >= 1;
         });
}

// The operands whose elements `op` moves, if `op` only moves elements of
// static, bounded tensors: a reshape, a transpose, a static slice, a
// concatenation, or an insert_slice into a tensor that is itself moved or
// empty.
std::optional<SmallVector<Value>> getMovedOperands(Operation *op) {
  if (!op || op->getNumResults() != 1 ||
      !isBoundedStaticTensor(op->getResult(0).getType()))
    return std::nullopt;
  SmallVector<Value> moved;
  if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(op)) {
    moved.push_back(op->getOperand(0));
  } else if (auto transpose = dyn_cast<TransposeOp>(op)) {
    moved.push_back(transpose.getInput());
  } else if (auto slice = dyn_cast<tensor::ExtractSliceOp>(op)) {
    if (!hasStaticSlice(slice))
      return std::nullopt;
    moved.push_back(slice.getSource());
  } else if (auto insert = dyn_cast<tensor::InsertSliceOp>(op)) {
    if (!hasStaticSlice(insert))
      return std::nullopt;
    moved.push_back(insert.getSource());
    moved.push_back(insert.getDest());
  } else if (auto concat = dyn_cast<ConcatOp>(op)) {
    llvm::append_range(moved, concat.getInputs());
  } else {
    return std::nullopt;
  }
  if (!llvm::all_of(moved, [](Value value) {
        return isBoundedStaticTensor(value.getType());
      }))
    return std::nullopt;
  return moved;
}

// The moved operands of `op`, which getMovedOperands accepts. Returned by
// value: a range-for over the dereferenced optional would read a destroyed
// temporary.
SmallVector<Value> getMovedOperandsOf(Operation *op) {
  return *getMovedOperands(op);
}

SmallVector<int64_t> getStrides(ArrayRef<int64_t> shape) {
  SmallVector<int64_t> strides(shape.size(), 1);
  for (int64_t d = static_cast<int64_t>(shape.size()) - 2; d >= 0; --d)
    strides[d] = strides[d + 1] * shape[d + 1];
  return strides;
}

int64_t getCount(ArrayRef<int64_t> shape) {
  int64_t count = 1;
  for (int64_t extent : shape)
    count *= extent;
  return count;
}

// Calls fn(i, offset) for each element i of a row-major tensor of `shape`,
// with offset = base + sum over d of coordinate d * strides[d].
template <typename Fn>
void forEachStrided(ArrayRef<int64_t> shape, ArrayRef<int64_t> strides,
                    int64_t base, Fn fn) {
  int64_t rank = static_cast<int64_t>(shape.size());
  int64_t count = getCount(shape);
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

// A tensor of the numbers of the root elements it holds, in row-major order.
// The root has at most kMaxElements elements, so a number fits in 32 bits.
struct IndexTensor {
  SmallVector<int64_t> shape;
  std::vector<int32_t> elements;
};

// The elements of `source` that a view with `shape`, `strides` and `base`
// reads, as a new tensor of `shape`.
IndexTensor gather(const IndexTensor &source, ArrayRef<int64_t> shape,
                   ArrayRef<int64_t> strides, int64_t base) {
  IndexTensor result;
  result.shape.assign(shape.begin(), shape.end());
  result.elements.resize(getCount(shape));
  forEachStrided(shape, strides, base, [&](int64_t i, int64_t offset) {
    result.elements[i] = source.elements[offset];
  });
  return result;
}

// Writes `source` into the elements of `dest` that a view with the shape of
// `source`, `strides` and `base` reads.
void scatter(const IndexTensor &source, IndexTensor &dest,
             ArrayRef<int64_t> strides, int64_t base) {
  forEachStrided(source.shape, strides, base, [&](int64_t i, int64_t offset) {
    dest.elements[offset] = source.elements[i];
  });
}

// The window of a static slice of a tensor of `shape`: the strides and base
// offset of the view, and the extents of the window at the full rank.
struct Window {
  SmallVector<int64_t> sizes;
  SmallVector<int64_t> strides;
  int64_t base = 0;
};

std::optional<Window> getWindow(OffsetSizeAndStrideOpInterface op,
                                ArrayRef<int64_t> shape) {
  Window window;
  SmallVector<int64_t> strides = getStrides(shape);
  for (auto [d, offset, size, stride] : llvm::enumerate(
           op.getMixedOffsets(), op.getMixedSizes(), op.getMixedStrides())) {
    int64_t o = *getConstantIntValue(offset);
    int64_t s = *getConstantIntValue(size);
    int64_t t = *getConstantIntValue(stride);
    if (o < 0 || s < 0 || (s > 0 && o + (s - 1) * t >= shape[d]))
      return std::nullopt;
    window.sizes.push_back(s);
    window.strides.push_back(strides[d] * t);
    window.base += o * strides[d];
  }
  return window;
}

// The result of `op` from its moved operands, or nullopt for a form the
// types do not describe.
std::optional<IndexTensor> evaluate(Operation *op,
                                    ArrayRef<const IndexTensor *> inputs) {
  auto resultType = cast<RankedTensorType>(op->getResult(0).getType());
  ArrayRef<int64_t> resultShape = resultType.getShape();
  if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(op)) {
    // A reshape keeps the row-major order.
    IndexTensor result = *inputs[0];
    result.shape.assign(resultShape.begin(), resultShape.end());
    return result;
  }
  if (auto transpose = dyn_cast<TransposeOp>(op)) {
    const IndexTensor &input = *inputs[0];
    SmallVector<int64_t> inputStrides = getStrides(input.shape);
    SmallVector<int64_t> strides;
    for (auto [d, attr] : llvm::enumerate(transpose.getPerm())) {
      int64_t from = cast<IntegerAttr>(attr).getInt();
      if (from < 0 || from >= static_cast<int64_t>(input.shape.size()) ||
          input.shape[from] != resultShape[d])
        return std::nullopt;
      strides.push_back(inputStrides[from]);
    }
    if (strides.size() != input.shape.size())
      return std::nullopt;
    return gather(input, resultShape, strides, 0);
  }
  if (auto slice = dyn_cast<tensor::ExtractSliceOp>(op)) {
    const IndexTensor &input = *inputs[0];
    std::optional<Window> window = getWindow(slice, input.shape);
    if (!window || getCount(window->sizes) != resultType.getNumElements())
      return std::nullopt;
    // A rank-reducing slice drops unit axes, which keeps the order.
    IndexTensor result =
        gather(input, window->sizes, window->strides, window->base);
    result.shape.assign(resultShape.begin(), resultShape.end());
    return result;
  }
  if (auto insert = dyn_cast<tensor::InsertSliceOp>(op)) {
    IndexTensor result = *inputs[1];
    std::optional<Window> window = getWindow(insert, result.shape);
    if (!window || getCount(window->sizes) != getCount(inputs[0]->shape))
      return std::nullopt;
    IndexTensor source = *inputs[0];
    source.shape = window->sizes;
    scatter(source, result, window->strides, window->base);
    return result;
  }
  if (auto concat = dyn_cast<ConcatOp>(op)) {
    int64_t rank = resultType.getRank();
    int64_t axis = concat.getAxis();
    if (axis < 0)
      axis += rank;
    if (axis < 0 || axis >= rank)
      return std::nullopt;
    IndexTensor result;
    result.shape.assign(resultShape.begin(), resultShape.end());
    result.elements.assign(resultType.getNumElements(), kUndefined);
    SmallVector<int64_t> strides = getStrides(resultShape);
    int64_t start = 0;
    for (const IndexTensor *input : inputs) {
      if (static_cast<int64_t>(input->shape.size()) != rank)
        return std::nullopt;
      for (int64_t d = 0; d < rank; ++d)
        if (d != axis && input->shape[d] != resultShape[d])
          return std::nullopt;
      scatter(*input, result, strides, start * strides[axis]);
      start += input->shape[axis];
    }
    if (start != resultShape[axis])
      return std::nullopt;
    return result;
  }
  return std::nullopt;
}

// Ops that copy elements, as against reshapes, which are views.
bool copies(Operation *op) {
  return !isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(op);
}

// A group of move ops of one block that ends in `sink`, and the one tensor
// they move the elements of.
struct Group {
  SmallVector<Operation *> ops; // block order
  Value root;
};

// The move ops that produce `sink` from one tensor, each read only by ops of
// the group, or nullopt when they read more than one tensor.
std::optional<Group> collectGroup(Operation *sink) {
  Block *block = sink->getBlock();
  llvm::SetVector<Operation *> members;
  SmallVector<Operation *> worklist = {sink};
  members.insert(sink);
  while (!worklist.empty()) {
    Operation *op = worklist.pop_back_val();
    for (Value value : getMovedOperandsOf(op)) {
      Operation *def = value.getDefiningOp();
      if (!def || def->getBlock() != block || members.contains(def) ||
          !getMovedOperands(def))
        continue;
      if (members.size() >= kMaxOps)
        return std::nullopt;
      members.insert(def);
      worklist.push_back(def);
    }
  }
  // An op with a reader outside the group runs either way: its result is a
  // tensor the group reads, not a step of the group. Drop such ops until
  // none is left, then the ops the sink no longer reaches.
  bool changed = true;
  while (changed) {
    changed = false;
    SmallVector<Operation *> outsideRead;
    for (Operation *op : members)
      if (op != sink && !llvm::all_of(op->getUsers(), [&](Operation *user) {
            return members.contains(user);
          }))
        outsideRead.push_back(op);
    for (Operation *op : outsideRead)
      members.remove(op);
    changed = !outsideRead.empty();
    llvm::SetVector<Operation *> reached;
    SmallVector<Operation *> stack = {sink};
    reached.insert(sink);
    while (!stack.empty()) {
      Operation *op = stack.pop_back_val();
      for (Value value : getMovedOperandsOf(op))
        if (Operation *def = value.getDefiningOp();
            def && members.contains(def) && reached.insert(def))
          stack.push_back(def);
    }
    if (reached.size() != members.size()) {
      members = std::move(reached);
      changed = true;
    }
  }

  Group group;
  for (Operation *op : members)
    for (Value value : getMovedOperandsOf(op)) {
      Operation *def = value.getDefiningOp();
      if (def && members.contains(def))
        continue;
      // An empty destination of an insert_slice holds no elements of the
      // root; evaluate marks what stays of it undefined.
      if (def && isa<tensor::EmptyOp>(def) && isa<tensor::InsertSliceOp>(op))
        continue;
      if (group.root && group.root != value)
        return std::nullopt;
      group.root = value;
    }
  if (!group.root)
    return std::nullopt;
  group.ops.assign(members.begin(), members.end());
  llvm::sort(group.ops,
             [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });
  return group;
}

// The root element numbers that the result of the group holds. A value is
// dropped after its last reader, so at most the live tensors are held.
std::optional<IndexTensor> evaluateGroup(const Group &group) {
  auto rootType = cast<RankedTensorType>(group.root.getType());
  IndexTensor root;
  root.shape.assign(rootType.getShape().begin(), rootType.getShape().end());
  root.elements.resize(rootType.getNumElements());
  for (int64_t i = 0, e = rootType.getNumElements(); i < e; ++i)
    root.elements[i] = static_cast<int32_t>(i);

  DenseMap<Value, int64_t> readers;
  for (Operation *op : group.ops)
    for (Value value : getMovedOperandsOf(op))
      ++readers[value];
  DenseMap<Value, IndexTensor> values;
  values[group.root] = std::move(root);
  for (Operation *op : group.ops) {
    SmallVector<Value> moved = *getMovedOperands(op);
    SmallVector<const IndexTensor *> inputs;
    std::vector<IndexTensor> empties;
    empties.reserve(moved.size());
    for (Value value : moved) {
      auto it = values.find(value);
      if (it != values.end()) {
        inputs.push_back(&it->second);
        continue;
      }
      auto type = cast<RankedTensorType>(value.getType());
      IndexTensor &empty = empties.emplace_back();
      empty.shape.assign(type.getShape().begin(), type.getShape().end());
      empty.elements.assign(type.getNumElements(), kUndefined);
      inputs.push_back(&empty);
    }
    std::optional<IndexTensor> result = evaluate(op, inputs);
    if (!result)
      return std::nullopt;
    for (Value value : moved)
      if (--readers[value] == 0)
        values.erase(value);
    values[op->getResult(0)] = std::move(*result);
  }
  return std::move(values[group.ops.back()->getResult(0)]);
}

// A tensor of the root's elements in another order, as the root reshaped to
// `shape` and transposed by `perm` (axis k of the transposed tensor is axis
// perm[k] of the reshaped root); the transposed tensor is then reshaped to
// the result. Unit axes are left out.
struct Permutation {
  SmallVector<int64_t> shape;
  SmallVector<int64_t> perm;
};

// Whether `result` is the root reshaped and transposed: each element is the
// root element at an offset that grows by a fixed stride along each axis of
// some refinement of the result shape, and those strides are the row-major
// strides of some order of the axes.
//
// A result axis can merge axes of the root in another order: after NCHW ->
// NHWC and a reshape that merges W and C, one axis of 15 = 5 x 3 steps by 20
// (C) three times, then by 1 (W). So each result axis, from the innermost,
// is split into factors: as many steps as keep the first step's stride and
// divide what is left of the axis. The whole tensor is then checked against
// those factors, so a split that does not describe it rejects the group.
std::optional<Permutation> matchPermutation(const IndexTensor &result,
                                            int64_t rootCount) {
  int64_t rank = static_cast<int64_t>(result.shape.size());
  if (getCount(result.shape) != rootCount || result.elements.empty() ||
      result.elements.front() != 0)
    return std::nullopt;
  // The factors, outermost first, and the element one step along each.
  SmallVector<int64_t> shape, strides;
  int64_t block = 1;
  for (int64_t d = rank - 1; d >= 0; --d) {
    int64_t remaining = result.shape[d];
    SmallVector<int64_t> factors, factorStrides;
    while (remaining > 1) {
      int64_t stride = result.elements[block];
      int64_t run = 1;
      while (run < remaining && result.elements[run * block] == run * stride)
        ++run;
      int64_t factor = run;
      while (remaining % factor != 0)
        --factor;
      if (factor < 2)
        return std::nullopt;
      factors.push_back(factor);
      factorStrides.push_back(stride);
      block *= factor;
      remaining /= factor;
    }
    shape.insert(shape.begin(), factors.rbegin(), factors.rend());
    strides.insert(strides.begin(), factorStrides.rbegin(),
                   factorStrides.rend());
  }
  bool affine = true;
  forEachStrided(shape, strides, 0, [&](int64_t i, int64_t offset) {
    affine &= result.elements[i] == offset;
  });
  if (!affine)
    return std::nullopt;

  // The factors ordered by decreasing stride must tile the root.
  int64_t factorCount = static_cast<int64_t>(shape.size());
  SmallVector<int64_t> axes =
      llvm::to_vector(llvm::seq<int64_t>(0, factorCount));
  llvm::stable_sort(
      axes, [&](int64_t a, int64_t b) { return strides[a] > strides[b]; });
  int64_t expected = 1;
  for (int64_t d : llvm::reverse(axes)) {
    if (strides[d] != expected)
      return std::nullopt;
    expected *= shape[d];
  }
  Permutation permutation;
  for (int64_t d : axes)
    permutation.shape.push_back(shape[d]);
  for (int64_t d = 0; d < factorCount; ++d)
    permutation.perm.push_back(
        std::distance(axes.begin(), llvm::find(axes, d)));
  return permutation;
}

// `value` reshaped to `shape`: through one dimension, so that any two
// static shapes of one size are reachable.
Value reshape(OpBuilder &builder, Location loc, Value value,
              ArrayRef<int64_t> shape) {
  auto type = cast<RankedTensorType>(value.getType());
  if (type.getShape() == shape)
    return value;
  Type elementType = type.getElementType();
  if (type.getRank() > 1) {
    SmallVector<ReassociationIndices> all(1);
    for (int64_t d = 0; d < type.getRank(); ++d)
      all.front().push_back(d);
    value = tensor::CollapseShapeOp::create(
        builder, loc,
        RankedTensorType::get({type.getNumElements()}, elementType), value,
        all);
  } else if (type.getRank() == 0) {
    value = tensor::ExpandShapeOp::create(
        builder, loc, RankedTensorType::get({1}, elementType), value,
        ArrayRef<ReassociationIndices>{});
  }
  if (shape.size() == 1)
    return value;
  if (shape.empty())
    return tensor::CollapseShapeOp::create(
        builder, loc, RankedTensorType::get({}, elementType), value,
        ArrayRef<ReassociationIndices>{});
  SmallVector<ReassociationIndices> all(1);
  for (int64_t d = 0; d < static_cast<int64_t>(shape.size()); ++d)
    all.front().push_back(d);
  return tensor::ExpandShapeOp::create(
      builder, loc, RankedTensorType::get(shape, elementType), value, all);
}

// The context of the first hip op of the group.
Value getContext(const Group &group) {
  for (Operation *op : group.ops)
    if (auto transpose = dyn_cast<TransposeOp>(op))
      return transpose.getCtx();
    else if (auto concat = dyn_cast<ConcatOp>(op))
      return concat.getCtx();
  return {};
}

bool rewriteGroup(IRRewriter &rewriter, const Group &group) {
  int64_t groupCopies = llvm::count_if(group.ops, copies);
  if (groupCopies == 0)
    return false;
  // A permutation keeps the number of elements; checked on the types before
  // the group is evaluated element by element.
  auto rootType = cast<RankedTensorType>(group.root.getType());
  auto sinkType =
      dyn_cast<RankedTensorType>(group.ops.back()->getResult(0).getType());
  if (rootType.getNumElements() <= 1 || !sinkType ||
      !sinkType.hasStaticShape() ||
      sinkType.getNumElements() != rootType.getNumElements())
    return false;
  std::optional<IndexTensor> result = evaluateGroup(group);
  if (!result || llvm::is_contained(result->elements, kUndefined))
    return false;
  std::optional<Permutation> permutation =
      matchPermutation(*result, rootType.getNumElements());
  if (!permutation)
    return false;
  bool transposes = !llvm::equal(
      permutation->perm, llvm::seq<int64_t>(0, permutation->perm.size()));
  // One transpose for a group that already is one transpose and its
  // reshapes gains nothing.
  if (transposes && groupCopies < 2)
    return false;
  // Transposes of a low rank with reshapes between them can amount to one
  // of more axes than the kernel has; the group, which runs, stays.
  if (transposes && permutation->perm.size() > kMaxTransposeRank)
    return false;
  Value context = getContext(group);
  if (transposes && !context)
    return false;

  Operation *sink = group.ops.back();
  rewriter.setInsertionPoint(sink);
  Location loc = sink->getLoc();
  Type elementType = rootType.getElementType();
  Value value = reshape(rewriter, loc, group.root, permutation->shape);
  if (transposes) {
    SmallVector<int64_t> shape;
    for (int64_t from : permutation->perm)
      shape.push_back(permutation->shape[from]);
    Value init = tensor::EmptyOp::create(rewriter, loc, shape, elementType);
    value = TransposeOp::create(rewriter, loc, context, value, init,
                                rewriter.getI64ArrayAttr(permutation->perm))
                ->getResult(0);
  }
  value = reshape(rewriter, loc, value, result->shape);
  rewriter.replaceAllUsesWith(sink->getResult(0), value);

  // Each op of the group is read only by later ops of the group, so the group
  // is dead from its end.
  for (Operation *op : llvm::reverse(group.ops)) {
    SmallVector<Value> operands(op->getOperands());
    rewriter.eraseOp(op);
    for (Value operand : operands)
      if (Operation *def = operand.getDefiningOp();
          def && isa<tensor::EmptyOp>(def) && def->use_empty())
        rewriter.eraseOp(def);
  }
  return true;
}

struct RecognizePermutationPass
    : public impl::RecognizePermutationPassBase<RecognizePermutationPass> {
  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    if (funcOp.isExternal())
      return;
    IRRewriter rewriter(&getContext());
    for (Block &block : funcOp.getBody()) {
      // From the end of the block, so that the first op of a group seen is
      // its sink.
      SmallVector<Operation *> candidates;
      for (Operation &op : llvm::reverse(block))
        if (getMovedOperands(&op))
          candidates.push_back(&op);
      DenseSet<Operation *> visited;
      for (Operation *op : candidates) {
        if (visited.contains(op))
          continue;
        std::optional<Group> group = collectGroup(op);
        if (!group) {
          visited.insert(op);
          continue;
        }
        visited.insert(group->ops.begin(), group->ops.end());
        rewriteGroup(rewriter, *group);
      }
    }
  }
};

} // namespace
} // namespace mlir::hip

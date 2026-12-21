/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// An integer nearest-neighbour upsample is often exported as reshapes,
// broadcasts and transposes instead of a Resize: every result element is a
// copy of one input element, and the chain only decides which. For a 2x
// upsample of NCHW:
//
//   %a = tensor.expand_shape %x ... into tensor<1x256x13x1x13xf32>
//   %b = hip.expand(%ctx) ins(%a, %s0) ... : tensor<1x256x13x2x13xf32>
//   %c = hip.transpose(%ctx) ins(%b) {perm = [0, 2, 3, 4, 1]}
//   %d = tensor.collapse_shape %c ... into tensor<86528xf32>
//   %e = tensor.expand_shape %d ... into tensor<1x26x13x1x256xf32>
//   %f = hip.expand(%ctx) ins(%e, %s1) ... : tensor<1x26x13x2x256xf32>
//   %g = tensor.collapse_shape %f ... into tensor<1x26x26x256xf32>
//   %y = hip.transpose(%ctx) ins(%g) {perm = [0, 3, 1, 2]}
//
// becomes
//
//   %y = hip.resize(%ctx) ins(%x : tensor<1x256x13x13xf32>)
//            outs(%e : tensor<1x256x26x26xf32>)
//            {mode = 0, coord_transform = 1, nearest_mode = 2}
//
// The pass does not match the shape of the chain. It follows which input
// element each result element copies, through any chain of these ops, and
// rewrites when that is the element a nearest upsample reads.

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include <llvm/ADT/STLExtras.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/PatternMatch.h>

#include <optional>
#include <vector>

namespace mlir::hip {
#define GEN_PASS_DEF_RECOGNIZENEARESTUPSAMPLEPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

// The chain is followed element by element, so the tensors it passes through
// are bounded.
constexpr int64_t kMaxElements = int64_t(1) << 24;

bool isBoundedStaticTensor(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  // Not empty either: the chain is matched by dividing by the extents.
  return tensor && tensor.hasStaticShape() && tensor.getNumElements() > 0 &&
         tensor.getNumElements() <= kMaxElements;
}

// The operand whose elements `op` copies, if `op` is a static reshape,
// transpose or broadcast of bounded size: an op that only decides which
// input element each result element is.
OpOperand *getMovedOperand(Operation *op) {
  if (!op || op->getNumResults() != 1 ||
      !isBoundedStaticTensor(op->getResult(0).getType()))
    return nullptr;
  OpOperand *moved = nullptr;
  if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(op))
    moved = &op->getOpOperand(0);
  else if (auto transpose = dyn_cast<TransposeOp>(op))
    moved = &transpose.getInputMutable();
  else if (auto expand = dyn_cast<ExpandOp>(op))
    moved = &expand.getInputMutable();
  if (!moved || !isBoundedStaticTensor(moved->get().getType()))
    return nullptr;
  return moved;
}

// A tensor of input element numbers in row-major order.
struct IndexTensor {
  SmallVector<int64_t> shape;
  std::vector<int64_t> elements;
};

SmallVector<int64_t> getStrides(ArrayRef<int64_t> shape) {
  SmallVector<int64_t> strides(shape.size(), 1);
  for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i)
    strides[i] = strides[i + 1] * shape[i + 1];
  return strides;
}

// Calls `visit` with the coordinates of each element of `shape`, in
// row-major order.
template <typename Fn>
void forEachCoordinate(ArrayRef<int64_t> shape, Fn visit) {
  SmallVector<int64_t> coordinate(shape.size(), 0);
  int64_t count = 1;
  for (int64_t extent : shape)
    count *= extent;
  for (int64_t n = 0; n < count; ++n) {
    visit(ArrayRef<int64_t>(coordinate));
    for (int64_t d = static_cast<int64_t>(shape.size()) - 1; d >= 0; --d) {
      if (++coordinate[d] < shape[d])
        break;
      coordinate[d] = 0;
    }
  }
}

// Runs `op` on `tensor`. False for an op whose attributes do not fit its
// types.
bool applyMove(Operation *op, IndexTensor &tensor) {
  ArrayRef<int64_t> resultShape =
      cast<RankedTensorType>(op->getResult(0).getType()).getShape();
  if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(op)) {
    // A reshape keeps the row-major order.
    tensor.shape.assign(resultShape.begin(), resultShape.end());
    return true;
  }
  int64_t rank = static_cast<int64_t>(tensor.shape.size());
  int64_t resultRank = static_cast<int64_t>(resultShape.size());
  SmallVector<int64_t> strides = getStrides(tensor.shape);
  std::vector<int64_t> result;
  if (auto transpose = dyn_cast<TransposeOp>(op)) {
    SmallVector<int64_t> perm;
    for (Attribute attr : transpose.getPerm())
      perm.push_back(cast<IntegerAttr>(attr).getInt());
    if (static_cast<int64_t>(perm.size()) != rank || resultRank != rank)
      return false;
    for (int64_t d = 0; d < rank; ++d)
      if (perm[d] < 0 || perm[d] >= rank ||
          resultShape[d] != tensor.shape[perm[d]])
        return false;
    result.reserve(tensor.elements.size());
    forEachCoordinate(resultShape, [&](ArrayRef<int64_t> coordinate) {
      int64_t source = 0;
      for (int64_t d = 0; d < rank; ++d)
        source += coordinate[d] * strides[perm[d]];
      result.push_back(tensor.elements[source]);
    });
  } else {
    // A broadcast aligns the shapes at the last axis and repeats along an
    // input axis of extent 1.
    int64_t lead = resultRank - rank;
    if (lead < 0)
      return false;
    for (int64_t d = 0; d < rank; ++d)
      if (tensor.shape[d] != 1 && tensor.shape[d] != resultShape[lead + d])
        return false;
    forEachCoordinate(resultShape, [&](ArrayRef<int64_t> coordinate) {
      int64_t source = 0;
      for (int64_t d = 0; d < rank; ++d)
        if (tensor.shape[d] != 1)
          source += coordinate[lead + d] * strides[d];
      result.push_back(tensor.elements[source]);
    });
  }
  tensor.shape.assign(resultShape.begin(), resultShape.end());
  tensor.elements = std::move(result);
  return true;
}

// Whether a tensor of `to` can be a nearest upsample of one of `from` that
// hip.resize runs: the same float type and rank, the first two axes copied,
// every other axis an integer multiple, and at least one of them a multiple
// of more than one element. Repeating a single element along an axis is a
// broadcast, which hip.expand already is.
bool isUpsampleOf(RankedTensorType from, RankedTensorType to) {
  Type elementType = to.getElementType();
  if (from.getElementType() != elementType ||
      !(elementType.isF16() || elementType.isBF16() || elementType.isF32() ||
        elementType.isF64()))
    return false;
  int64_t rank = to.getRank();
  if (from.getRank() != rank || rank < 3 || rank > 5 ||
      from.getDimSize(0) != to.getDimSize(0) ||
      from.getDimSize(1) != to.getDimSize(1))
    return false;
  bool larger = false;
  for (int64_t d = 2; d < rank; ++d) {
    if (from.getDimSize(d) == 0 || to.getDimSize(d) % from.getDimSize(d) != 0)
      return false;
    larger |= from.getDimSize(d) > 1 && to.getDimSize(d) > from.getDimSize(d);
  }
  return larger;
}

// Whether `ops`, applied in order to a tensor of `from`, give the tensor
// that a nearest upsample with integer factors gives: result element
// (n, c, i, j) is input element (n, c, i / fi, j / fj).
bool computesNearestUpsample(ArrayRef<Operation *> ops, RankedTensorType from,
                             RankedTensorType to) {
  IndexTensor tensor;
  tensor.shape.assign(from.getShape().begin(), from.getShape().end());
  tensor.elements.resize(from.getNumElements());
  for (int64_t i = 0, e = from.getNumElements(); i < e; ++i)
    tensor.elements[i] = i;
  for (Operation *op : ops)
    if (!applyMove(op, tensor))
      return false;
  if (ArrayRef<int64_t>(tensor.shape) != to.getShape())
    return false;

  int64_t rank = to.getRank();
  SmallVector<int64_t> strides = getStrides(from.getShape());
  SmallVector<int64_t> factors;
  for (int64_t d = 0; d < rank; ++d)
    factors.push_back(to.getDimSize(d) / from.getDimSize(d));
  bool same = true;
  int64_t position = 0;
  forEachCoordinate(to.getShape(), [&](ArrayRef<int64_t> coordinate) {
    int64_t source = 0;
    for (int64_t d = 0; d < rank; ++d)
      source += (coordinate[d] / factors[d]) * strides[d];
    same &= tensor.elements[position++] == source;
  });
  return same;
}

// The longest run of `chain` that is a nearest upsample, replaced by one
// hip.resize. `chain` holds ops that each read the result of the one before
// as its only reader.
bool rewriteChain(IRRewriter &rewriter, ArrayRef<Operation *> chain) {
  int64_t size = static_cast<int64_t>(chain.size());
  for (int64_t length = size; length >= 1; --length) {
    for (int64_t first = 0; first + length <= size; ++first) {
      ArrayRef<Operation *> ops = chain.slice(first, length);
      // Without a broadcast the ops only reorder the elements.
      auto *broadcast =
          llvm::find_if(ops, [](Operation *op) { return isa<ExpandOp>(op); });
      if (broadcast == ops.end())
        continue;
      Value input = getMovedOperand(ops.front())->get();
      Value result = ops.back()->getResult(0);
      auto from = cast<RankedTensorType>(input.getType());
      auto to = cast<RankedTensorType>(result.getType());
      if (!isUpsampleOf(from, to) || !computesNearestUpsample(ops, from, to))
        continue;

      Operation *last = ops.back();
      rewriter.setInsertionPoint(last);
      Value init = tensor::EmptyOp::create(rewriter, last->getLoc(),
                                           to.getShape(), to.getElementType());
      Value resize =
          ResizeOp::create(rewriter, last->getLoc(), to,
                           cast<ExpandOp>(*broadcast).getCtx(), input,
                           ValueRange{}, init,
                           rewriter.getI64IntegerAttr(/*nearest=*/0),
                           rewriter.getI64IntegerAttr(/*asymmetric=*/1),
                           rewriter.getI64IntegerAttr(/*floor=*/2), ArrayAttr())
              ->getResult(0);
      rewriter.replaceAllUsesWith(result, resize);
      // Each op was the only reader of the one before, so the run is dead
      // from its end, with the shapes and destinations only it used.
      for (Operation *op : llvm::reverse(ops)) {
        SmallVector<Value> operands(op->getOperands());
        rewriter.eraseOp(op);
        for (Value operand : operands)
          if (Operation *def = operand.getDefiningOp();
              def && isa<tensor::EmptyOp, ConstantOp>(def) && def->use_empty())
            rewriter.eraseOp(def);
      }
      return true;
    }
  }
  return false;
}

struct RecognizeNearestUpsamplePass
    : public impl::RecognizeNearestUpsamplePassBase<
          RecognizeNearestUpsamplePass> {
  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    if (funcOp.isExternal())
      return;
    IRRewriter rewriter(&getContext());
    for (Block &block : funcOp.getBody()) {
      // Each chain is found from its first broadcast.
      SmallVector<Operation *> broadcasts;
      for (Operation &op : block)
        if (isa<ExpandOp>(op))
          broadcasts.push_back(&op);
      DenseSet<Operation *> visited;
      for (Operation *broadcast : broadcasts) {
        if (visited.contains(broadcast) || !getMovedOperand(broadcast))
          continue;
        // Back to the first op of the chain, then forward to its last.
        Operation *head = broadcast;
        while (true) {
          Value source = getMovedOperand(head)->get();
          Operation *def = source.getDefiningOp();
          if (!def || !source.hasOneUse() || !getMovedOperand(def) ||
              def->getBlock() != &block)
            break;
          head = def;
        }
        SmallVector<Operation *> chain = {head};
        while (true) {
          Value result = chain.back()->getResult(0);
          if (!result.hasOneUse())
            break;
          OpOperand &use = *result.use_begin();
          Operation *user = use.getOwner();
          if (user->getBlock() != &block || getMovedOperand(user) != &use)
            break;
          chain.push_back(user);
        }
        visited.insert(chain.begin(), chain.end());
        rewriteChain(rewriter, chain);
      }
    }
  }
};

} // namespace
} // namespace mlir::hip

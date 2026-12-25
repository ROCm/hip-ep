/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- HoistPointwiseOverUpsample.cpp - Pointwise ops before upsampling ---===//
//
// A nearest-neighbour upsample copies each input element to several output
// positions, so an elementwise op behind it computes the same value several
// times:
//
//   %ra = hip.resize(%ctx) ins(%a : tensor<1x64x40x40xf16>)
//             outs(%e0 : tensor<1x64x80x80xf16>) {mode = 0, ...}
//   %rb = hip.resize(%ctx) ins(%b : tensor<1x64x40x40xf16>)
//             outs(%e1 : tensor<1x64x80x80xf16>) {mode = 0, ...}
//   %y  = hip.add(%ctx) ins(%ra, %rb : tensor<1x64x80x80xf16>, ...)
//             outs(%e2 : tensor<1x64x80x80xf16>)
//
// Both resizes place the same input position at each output position, so the
// sum of two copies is the copy of the sum:
//
//   %s = hip.add(%ctx) ins(%a, %b : tensor<1x64x40x40xf16>, ...)
//            outs(%e3 : tensor<1x64x40x40xf16>)
//   %y = hip.resize(%ctx) ins(%s : tensor<1x64x40x40xf16>)
//            outs(%e4 : tensor<1x64x80x80xf16>) {mode = 0, ...}
//
// The add runs on a quarter of the elements and one resize is gone. With one
// upsampled operand and single-element ones (a scalar constant, say), the op
// shrinks the same way and the kernel count is unchanged.
//
// The pass does not name hip.resize: it takes any op that implements
// ElementMoveOpInterface and moves elements, a hip.expand (a broadcast copies
// each input element along the axes it grows), and a chain of such ops in
// which each is the only reader of the one before. A pointwise op on a
// broadcast tensor and a scalar, Mul(Expand(x), 2), runs on x. An elementwise
// op commutes with such a chain when every one of its tensor operands is either
// a single element or the result of the same chain (same ops, attributes and
// other operands) of an input of one type.
//
// The chain need not grow the tensor when two operands come through it. A
// DepthToSpace is a reshape, a transpose and a reshape, and
//
//   Add(DepthToSpace(a), DepthToSpace(b))  ->  DepthToSpace(Add(a, b))
//
// runs one chain instead of two, with the add next to the producers of a and
// b. With one operand the op is hoisted only when the chain returns more
// elements than it reads.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/FusionPredicates.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/Statistic.h"

#define DEBUG_TYPE "hip-hoist-pointwise-over-upsample"

STATISTIC(NumOpsHoisted,
          "Number of pointwise ops moved before the upsample of their "
          "operands");

namespace mlir::hip {

#define GEN_PASS_DEF_HOISTPOINTWISEOVERUPSAMPLEPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

/// The one operand that `move` copies its result elements from, or null when
/// `move` does more than copy the elements of one operand. A move is an op
/// of ElementMoveOpInterface that moves elements, or a hip.expand: a
/// broadcast copies each input element along the axes it grows. hip.expand
/// does not implement the interface, whose other users would also rebuild
/// it on 8-bit types; this pass keeps the element type.
/// With `overBroadcasts` false a hip.expand is not a move.
static OpOperand *getMovedOperand(Operation *move, bool overBroadcasts = true) {
  if (!move || move->getNumResults() != 1)
    return nullptr;
  if (auto expand = dyn_cast<ExpandOp>(move))
    return overBroadcasts ? &expand.getInputMutable() : nullptr;
  auto interface = dyn_cast<ElementMoveOpInterface>(move);
  if (!interface || !interface.movesElements())
    return nullptr;
  SmallVector<OpOperand *> moved = interface.getMovedOperands();
  return moved.size() == 1 ? moved.front() : nullptr;
}

/// `move` again, on `input` of the type it read.
static Value cloneMove(RewriterBase &rewriter, Operation *move, Value input) {
  Type elementType =
      cast<RankedTensorType>(move->getResult(0).getType()).getElementType();
  if (auto interface = dyn_cast<ElementMoveOpInterface>(move))
    return interface.cloneWithElementType(rewriter, input, elementType);
  auto expand = cast<ExpandOp>(move);
  Value init = tensor::EmptyOp::create(
      rewriter, expand.getLoc(),
      cast<RankedTensorType>(expand.getOutput().getType()).getShape(),
      elementType);
  Operation *clone = rewriter.clone(*expand);
  clone->setOperand(expand.getInputMutable().getOperandNumber(), input);
  clone->setOperand(expand.getOutputMutable().getOperandNumber(), init);
  return clone->getResult(0);
}

/// Whether `lhs` and `rhs` are the same value, or inline constants of the
/// same value: the shapes of two broadcasts are separate constants until CSE.
static bool isSameValue(Value lhs, Value rhs) {
  if (lhs == rhs)
    return true;
  auto lhsConst = lhs.getDefiningOp<ConstantOp>();
  auto rhsConst = rhs.getDefiningOp<ConstantOp>();
  return lhsConst && rhsConst && lhs.getType() == rhs.getType() &&
         lhsConst.getValueAttr() &&
         lhsConst.getValueAttr() == rhsConst.getValueAttr();
}

/// Whether `lhs` and `rhs` place the same input position at each output
/// position: the same op with the same attributes and result type, reading
/// inputs of one type. Their destinations hold no data yet, and any other
/// operand must be the same value.
static bool isSameMove(Operation *lhs, Operation *rhs) {
  if (lhs->getName() != rhs->getName() ||
      lhs->getAttrDictionary() != rhs->getAttrDictionary() ||
      lhs->getNumOperands() != rhs->getNumOperands() ||
      lhs->getResult(0).getType() != rhs->getResult(0).getType())
    return false;
  unsigned movedIndex = getMovedOperand(lhs)->getOperandNumber();
  if (getMovedOperand(rhs)->getOperandNumber() != movedIndex)
    return false;
  auto lhsDps = dyn_cast<DestinationStyleOpInterface>(*lhs);
  for (unsigned index : llvm::seq<unsigned>(0, lhs->getNumOperands())) {
    Value lhsOperand = lhs->getOperand(index);
    Value rhsOperand = rhs->getOperand(index);
    bool sameType = lhsOperand.getType() == rhsOperand.getType();
    if (index == movedIndex ||
        (lhsDps && lhsDps.isDpsInit(&lhs->getOpOperand(index)))) {
      if (!sameType)
        return false;
    } else if (!isSameValue(lhsOperand, rhsOperand)) {
      return false;
    }
  }
  return true;
}

/// The moves that produce `value`, from the last one back, while each moves
/// the elements of one static operand and has `reader` (for the last one) or
/// the move after it as its only reader.
static SmallVector<Operation *> getMoveChain(Value value, Operation *reader,
                                             bool overBroadcasts) {
  SmallVector<Operation *> chain;
  while (Operation *move = value.getDefiningOp()) {
    auto type = dyn_cast<RankedTensorType>(value.getType());
    OpOperand *moved = getMovedOperand(move, overBroadcasts);
    if (!moved || !type || !type.hasStaticShape() ||
        !llvm::all_of(value.getUsers(),
                      [&](Operation *user) { return user == reader; }))
      break;
    chain.push_back(move);
    reader = move;
    value = moved->get();
  }
  return chain;
}

/// Rebuilds `op` on the inputs of the move chains that feed it and replays
/// one chain on its result. Returns false, leaving the IR unchanged, when
/// `op` does not commute with its producers or would not gain.
static bool hoist(Operation *op, RewriterBase &rewriter, bool overBroadcasts) {
  auto dps = dyn_cast<DestinationStyleOpInterface>(op);
  if (!dps || dps.getNumDpsInits() != 1 || op->getNumResults() != 1)
    return false;
  auto resultType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!resultType || !resultType.hasStaticShape())
    return false;
  // The op would also run on input elements the upsample does not copy; an
  // integer divide there may divide by zero, which the graph never did.
  if (isa<DivOp, ModOp>(op) && isa<IntegerType>(resultType.getElementType()))
    return false;

  // Every tensor operand is one element, which reads the same everywhere, or
  // the result of a chain of moves that this op is the only reader of. The
  // chains are compared from the op back, and the part they all share moves
  // behind the op.
  SmallVector<SmallVector<Operation *>, 2> chains;
  SmallVector<OpOperand *, 2> movedInputs;
  int64_t unmovedRank = 0;
  for (OpOperand *input : dps.getDpsInputOperands()) {
    auto type = dyn_cast<RankedTensorType>(input->get().getType());
    if (!type)
      continue;
    if (type.hasStaticShape() && type.getNumElements() == 1) {
      unmovedRank = std::max(unmovedRank, type.getRank());
      continue;
    }
    if (type != resultType)
      return false;
    chains.push_back(getMoveChain(input->get(), op, overBroadcasts));
    if (chains.back().empty())
      return false;
    movedInputs.push_back(input);
  }
  if (chains.empty())
    return false;
  size_t depth = chains.front().size();
  for (ArrayRef<Operation *> chain : ArrayRef(chains).drop_front()) {
    depth = std::min(depth, chain.size());
    for (size_t i = 0; i < depth; ++i)
      if (chain[i] != chains.front()[i] &&
          !isSameMove(chains.front()[i], chain[i])) {
        depth = i;
        break;
      }
  }
  if (depth == 0)
    return false;
  for (SmallVector<Operation *> &chain : chains)
    chain.resize(depth);
  ArrayRef<Operation *> first = chains.front();
  llvm::SmallSetVector<Operation *, 4> moves;
  for (ArrayRef<Operation *> chain : chains)
    for (Operation *move : chain)
      moves.insert(move);

  auto rootType = dyn_cast<RankedTensorType>(
      getMovedOperand(first.back())->get().getType());
  if (!rootType || !rootType.hasStaticShape() ||
      rootType.getElementType() != resultType.getElementType())
    return false;
  // The op would run at the rank of the chain's input. Above the rank it has
  // now, that can be more axes than its kernel takes (the conversion packs an
  // elementwise op of more than four axes for that reason), so the chain,
  // which then holds such a pack, stays in front of it.
  constexpr int64_t kElementwiseRank = 4;
  if (rootType.getRank() > kElementwiseRank &&
      rootType.getRank() > resultType.getRank())
    return false;
  // A one-element operand stays as it is. With more axes than the chain's
  // input it would give the op a broadcast shape of its own rank instead of
  // the input's.
  if (unmovedRank > rootType.getRank())
    return false;
  // In front of a chain that returns more elements than it reads, the op
  // runs on fewer elements. In front of a chain that keeps the count, it
  // gains only when two operands came through the chain: one chain is left.
  bool shrinks = rootType.getNumElements() < resultType.getNumElements();
  bool mergesChains =
      rootType.getNumElements() == resultType.getNumElements() &&
      moves.size() > depth;
  if (!shrinks && !mergesChains)
    return false;

  // A set: after CSE the op and the moves can share one tensor.empty.
  llvm::SmallSetVector<Value, 4> deadInits;
  deadInits.insert(dps.getDpsInits().front());
  for (Operation *move : moves)
    if (auto moveDps = dyn_cast<DestinationStyleOpInterface>(move)) {
      ValueRange inits = moveDps.getDpsInits();
      deadInits.insert(inits.begin(), inits.end());
    }

  rewriter.setInsertionPoint(op);
  Type elementType = resultType.getElementType();
  Value init = tensor::EmptyOp::create(rewriter, op->getLoc(),
                                       rootType.getShape(), elementType);
  Operation *hoisted = rewriter.clone(*op);
  for (auto [input, chain] : llvm::zip_equal(movedInputs, chains))
    hoisted->setOperand(input->getOperandNumber(),
                        getMovedOperand(chain.back())->get());
  hoisted->setOperand(dps.getDpsInitsMutable()[0].getOperandNumber(), init);
  hoisted->getResult(0).setType(rootType);
  // The chain again, from the root to the op.
  Value moved = hoisted->getResult(0);
  for (Operation *move : llvm::reverse(first))
    moved = cloneMove(rewriter, move, moved);

  rewriter.replaceOp(op, moved);
  // Each chain was collected from its end, where the op was the only reader,
  // so every move is dead by the time it is reached.
  for (Operation *move : moves)
    rewriter.eraseOp(move);
  for (Value dead : deadInits)
    if (auto empty = dead.getDefiningOp<tensor::EmptyOp>();
        empty && empty->use_empty())
      rewriter.eraseOp(empty);
  return true;
}

struct HoistPointwiseOverUpsamplePass final
    : public impl::HoistPointwiseOverUpsamplePassBase<
          HoistPointwiseOverUpsamplePass> {
  using Base::Base;
  void runOnOperation() override;
};

void HoistPointwiseOverUpsamplePass::runOnOperation() {
  // Program order: an op behind a hoisted one finds the upsample that was
  // rebuilt in front of it. The rewrite erases only the hoisted op and its
  // producers, which precede every candidate still to be visited.
  SmallVector<Operation *> candidates;
  getOperation().walk([&](Operation *op) {
    if (isFusablePointwise(op))
      candidates.push_back(op);
  });
  IRRewriter rewriter(&getContext());
  for (Operation *op : candidates)
    if (hoist(op, rewriter, hoistOverBroadcasts))
      ++NumOpsHoisted;
}

} // namespace
} // namespace mlir::hip

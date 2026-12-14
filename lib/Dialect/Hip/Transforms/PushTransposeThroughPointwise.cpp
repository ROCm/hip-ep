/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Moves a transpose below the pointwise ops that read it. A pointwise op maps
// each element on its own, so with T = transpose(R, perm),
//
//   op(T(R), c) == T(op(R, T^-1(c)))
//
// whenever every other operand c is a constant, a scalar or a transpose with
// the same permutation. The op then runs on R's layout, and one transpose of
// its result serves all of its readers. Between two pointwise ops, a transpose
// stays inside their elementwise module as a strided access; at the module's
// edge, the anchor pass can peel it into a HIP transpose, and the module
// stores its natural layout.
//
// The new transpose is moved in turn, so one transpose travels down a whole
// chain of pointwise ops. Like MIGraphX's find_op_shape_transform_op, the pass
// only fires between two pointwise ops: a pointwise op must produce the
// transpose's input.

#include "KernelOutline.h"
#include "RocMlirFusionPredicates.h"

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Interfaces/DestinationStyleOpInterface.h>

#include <optional>

namespace mlir::hip {
#define GEN_PASS_DEF_PUSHTRANSPOSETHROUGHPOINTWISEPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

SmallVector<int64_t> getPermutation(TransposeOp transpose) {
  SmallVector<int64_t> perm;
  for (Attribute attr : transpose.getPerm())
    perm.push_back(cast<IntegerAttr>(attr).getInt());
  return perm;
}

// The tensor operands of a DPS op. Hip ops also list their `!hip.context`
// operand among the DPS inputs; it is not data and never moves.
SmallVector<OpOperand *> getDataInputs(DestinationStyleOpInterface dps) {
  SmallVector<OpOperand *> inputs;
  for (OpOperand *operand : dps.getDpsInputOperands())
    if (isa<RankedTensorType>(operand->get().getType()))
      inputs.push_back(operand);
  return inputs;
}

// The value that a view reads: its one data input, past a DPS init or an
// operand.
Value getViewSource(Operation *view) {
  if (auto dps = dyn_cast<DestinationStyleOpInterface>(view)) {
    SmallVector<OpOperand *> inputs = getDataInputs(dps);
    return inputs.size() == 1 ? inputs.front()->get() : Value();
  }
  return view->getNumOperands() == 1 ? view->getOperand(0) : Value();
}

// Whether `value` comes through views from an anchor. Such a transpose is the
// anchor's epilogue or input view, which the anchor planning decides.
bool readsAnchor(Value value) {
  while (Operation *def = value.getDefiningOp()) {
    if (isAnchorOp(def))
      return true;
    if (!getFusableViewKind(def))
      return false;
    value = getViewSource(def);
    if (!value)
      return false;
  }
  return false;
}

// The elements of `value`, a constant of the transposed shape, laid out in
// `newType`, the shape the transpose reads: applying `perm` to the result gives
// back `value`. The caller has checked that the ranks match `perm`.
DenseElementsAttr permuteConstant(DenseElementsAttr value,
                                  RankedTensorType newType,
                                  ArrayRef<int64_t> perm) {
  // A splat stays one stored element, however large the tensor is.
  if (value.isSplat())
    return value.resizeSplat(newType);
  ArrayRef<int64_t> dims = cast<ShapedType>(value.getType()).getShape();
  ArrayRef<int64_t> newDims = newType.getShape();
  // Row-major strides of `value`, whose dim i has size dims[i].
  SmallVector<int64_t> strides(dims.size());
  int64_t stride = 1;
  for (int64_t d = static_cast<int64_t>(dims.size()) - 1; d >= 0; --d) {
    strides[d] = stride;
    stride *= dims[d];
  }
  SmallVector<APFloat> source = llvm::to_vector(value.getValues<APFloat>());
  SmallVector<APFloat> permuted;
  permuted.reserve(newType.getNumElements());
  SmallVector<int64_t> index(newDims.size());
  for (int64_t k = 0, n = newType.getNumElements(); k < n; ++k) {
    int64_t rest = k;
    for (int64_t d = static_cast<int64_t>(newDims.size()) - 1; d >= 0; --d) {
      index[d] = rest % newDims[d];
      rest /= newDims[d];
    }
    // The transposed element is at index[perm[i]] along dim i.
    int64_t flat = 0;
    for (size_t i = 0; i < perm.size(); ++i)
      flat += index[perm[i]] * strides[i];
    permuted.push_back(source[flat]);
  }
  return DenseElementsAttr::get(newType, permuted);
}

// A new constant of type `newType` holding the elements of `constant` moved by
// `perm`, placed at the rewriter's insertion point. isPermutable has checked
// that the permutation applies. It is a fresh carrier, like the result of any
// other compile-time fold: cloning `constant` would repeat its
// serialization_order, which the externalizer rejects, and its source_name,
// which names a different tensor.
Value permutedConstant(IRRewriter &rewriter, ConstantOp constant,
                       RankedTensorType newType, ArrayRef<int64_t> perm) {
  auto value = cast<DenseElementsAttr>(constant.getValueAttr());
  return ConstantOp::create(rewriter, constant.getLoc(), newType,
                            permuteConstant(value, newType, perm))
      .getResult();
}

// Whether `operand`, of the pointwise op that reads the transpose, can take its
// layout from the transposed tensor. `inputType` is R's type.
bool isPermutable(Value operand, Value transposed, RankedTensorType resultType,
                  RankedTensorType inputType, ArrayRef<int64_t> perm) {
  if (operand == transposed)
    return true;
  auto type = dyn_cast<RankedTensorType>(operand.getType());
  if (!type || !type.hasStaticShape())
    return false;
  // A scalar broadcasts against either layout.
  if (type.getNumElements() == 1)
    return true;
  if (type != resultType)
    return false;
  if (auto constant = operand.getDefiningOp<ConstantOp>()) {
    // Checked here, not while rewriting, so that a failure leaves the IR alone.
    auto value = dyn_cast_or_null<DenseElementsAttr>(constant.getValueAttr());
    // Only the type is checked: the elements are permuted once, when the op
    // moves, so a reader that fails on another operand costs nothing.
    return value && isa<FloatType>(type.getElementType()) &&
           inputType.getRank() == static_cast<int64_t>(perm.size()) &&
           type.getRank() == inputType.getRank();
  }
  if (auto other = operand.getDefiningOp<TransposeOp>())
    return getPermutation(other) == SmallVector<int64_t>(perm) &&
           other.getInput().getType() == inputType;
  return false;
}

// Whether `user` can move below the transpose: a fusable pointwise op of the
// transposed type, in the top-level block, whose other operands are permutable.
bool canPushThrough(Operation *user, Value transposed,
                    RankedTensorType resultType, RankedTensorType inputType,
                    ArrayRef<int64_t> perm, Block *block) {
  if (user->getBlock() != block || !isFusablePointwise(user) ||
      user->getNumResults() != 1 || user->getResult(0).getType() != resultType)
    return false;
  auto dps = dyn_cast<DestinationStyleOpInterface>(user);
  if (!dps || dps.getNumDpsInits() != 1)
    return false;
  for (OpOperand *operand : getDataInputs(dps))
    if (!isPermutable(operand->get(), transposed, resultType, inputType, perm))
      return false;
  return true;
}

// Erases `op`, its init when that is a now-unused tensor.empty, and the
// constants that only it read. A dead constant would otherwise still be
// externalized into the model artifact.
void eraseWithInit(IRRewriter &rewriter, Operation *op) {
  Value init;
  if (auto dps = dyn_cast<DestinationStyleOpInterface>(op))
    if (dps.getNumDpsInits() == 1)
      init = dps.getDpsInits().front();
  SmallVector<Operation *> constants;
  for (Value operand : op->getOperands())
    if (auto def = operand.getDefiningOp<ConstantOp>())
      if (!llvm::is_contained(constants, def.getOperation()))
        constants.push_back(def);
  rewriter.eraseOp(op);
  if (init && init.use_empty())
    if (auto empty = init.getDefiningOp<tensor::EmptyOp>())
      rewriter.eraseOp(empty);
  for (Operation *constant : constants)
    if (constant->use_empty())
      rewriter.eraseOp(constant);
}

// Rewrites `user` to run on R's layout, then routes its readers through one
// transpose of the result, which it returns (null when nothing read the
// result).
TransposeOp pushThrough(IRRewriter &rewriter, Operation *user, Value transposed,
                        Value input, TransposeOp transpose,
                        RankedTensorType resultType, RankedTensorType inputType,
                        ArrayRef<int64_t> perm) {
  // The new operands and the init are created before the moved op, so that
  // they dominate it.
  rewriter.setInsertionPoint(user);
  Location loc = user->getLoc();
  auto userDps = cast<DestinationStyleOpInterface>(user);
  SmallVector<std::pair<unsigned, Value>> newInputs;
  for (OpOperand *operand : getDataInputs(userDps)) {
    Value value = operand->get();
    Value replacement;
    if (value == transposed) {
      replacement = input;
    } else if (cast<RankedTensorType>(value.getType()).getNumElements() == 1) {
      // A scalar broadcasts against either layout, so it stays as it is.
      continue;
    } else if (auto constant = value.getDefiningOp<ConstantOp>()) {
      replacement = permutedConstant(rewriter, constant, inputType, perm);
    } else if (auto other = value.getDefiningOp<TransposeOp>()) {
      replacement = other.getInput();
    } else {
      continue;
    }
    newInputs.push_back({operand->getOperandNumber(), replacement});
  }
  Value init = tensor::EmptyOp::create(rewriter, loc, inputType.getShape(),
                                       inputType.getElementType());
  Operation *moved = rewriter.clone(*user);
  for (auto [number, replacement] : newInputs)
    moved->setOperand(number, replacement);
  cast<DestinationStyleOpInterface>(moved).getDpsInitsMutable()[0].set(init);
  moved->getResult(0).setType(inputType);

  // All readers of the old result want the same layout, so one copy serves
  // them. Placed right after the moved op, it dominates every reader, since
  // each reader came after `user`.
  TransposeOp result;
  if (!user->use_empty()) {
    Value movedResult = moved->getResult(0);
    rewriter.setInsertionPointAfter(moved);
    Value copyInit = tensor::EmptyOp::create(
        rewriter, loc, resultType.getShape(), resultType.getElementType());
    Operation *copy = rewriter.clone(*transpose);
    auto copyDps = cast<DestinationStyleOpInterface>(copy);
    getDataInputs(copyDps).front()->set(movedResult);
    copyDps.getDpsInitsMutable()[0].set(copyInit);
    copy->getResult(0).setType(resultType);
    rewriter.replaceAllUsesWith(user->getResult(0), copy->getResult(0));
    result = cast<TransposeOp>(copy);
  }
  eraseWithInit(rewriter, user);
  return result;
}

// Whether `value` is produced by a fusable pointwise op, possibly through
// collapse/expand views. MIGraphX's find_op_shape_transform_op only fires for
// pointwise -> shape transform -> pointwise, so a transpose that reads a
// function input, a slice or a reduction is left where it is. The rewrite then
// has no pointwise op to share the layout with, and only relocates the
// transpose.
bool hasPointwiseProducer(Value value, Block *block) {
  while (Operation *def = value.getDefiningOp()) {
    if (def->getBlock() != block)
      return false;
    if (isFusablePointwise(def))
      return true;
    if (!isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp>(def))
      return false;
    value = def->getOperand(0);
  }
  return false;
}

struct PushTransposeThroughPointwisePass
    : public impl::PushTransposeThroughPointwisePassBase<
          PushTransposeThroughPointwisePass> {
  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    if (funcOp.getSymName() != "main_graph" || funcOp.isExternal())
      return;
    Block &block = funcOp.getBody().front();
    IRRewriter rewriter(&getContext());
    // The worklist grows with the transposes the rewrites create, so a
    // transpose keeps moving down a chain of pointwise ops. Only an op that has
    // been popped is ever erased, so every entry that is still queued is live.
    SmallVector<TransposeOp> worklist =
        llvm::to_vector(block.getOps<TransposeOp>());
    for (size_t next = 0; next < worklist.size(); ++next) {
      TransposeOp transpose = worklist[next];
      if (transpose->getNumResults() != 1)
        continue;
      Value transposed = transpose->getResult(0);
      if (transposed.use_empty()) {
        eraseWithInit(rewriter, transpose);
        continue;
      }
      Value input = transpose.getInput();
      auto resultType = dyn_cast<RankedTensorType>(transposed.getType());
      auto inputType = dyn_cast<RankedTensorType>(input.getType());
      if (!resultType || !inputType || !resultType.hasStaticShape() ||
          !inputType.hasStaticShape() ||
          inputType.getElementType() != resultType.getElementType())
        continue;
      if (readsAnchor(input) || !hasPointwiseProducer(input, &block))
        continue;
      SmallVector<int64_t> perm = getPermutation(transpose);
      // The readers are collected first, since the rewrite changes the uses.
      SmallVector<Operation *> readers;
      for (OpOperand &use : transposed.getUses())
        if (!llvm::is_contained(readers, use.getOwner()))
          readers.push_back(use.getOwner());
      for (Operation *user : readers) {
        if (!canPushThrough(user, transposed, resultType, inputType, perm,
                            &block))
          continue;
        TransposeOp copy = pushThrough(rewriter, user, transposed, input,
                                       transpose, resultType, inputType, perm);
        if (copy)
          worklist.push_back(copy);
      }
      if (transposed.use_empty())
        eraseWithInit(rewriter, transpose);
    }
  }
};

} // namespace
} // namespace mlir::hip

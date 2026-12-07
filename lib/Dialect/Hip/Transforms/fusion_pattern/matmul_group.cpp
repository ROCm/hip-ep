/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- matmul_group.cpp - fp16 hip.matmul ops sharing one activation ------===//
//
// Why this exists and when it declines is in the header; what follows is the
// IR it emits.
//
// Projections that share an activation:
//
//   Before:
//     %a = hip.matmul(%ctx) ins(%x, %Wa : tensor<?x?x1024xf16>,
//                                         tensor<1024x16xf16>) outs(%ea)
//     %q = hip.matmul(%ctx) ins(%x, %Wq : ..., tensor<1024x6144xf16>) outs(%eq)
//   After:
//     %a, %q = hip.matmul_group(%ctx) ins(%x) weights(%Wa, %Wq)
//         outs(%ea, %eq) {epilogue = 0}
//
// A gate/up pair whose only consumer is hip.swiglu:
//
//   Before:
//     %g = hip.matmul(%ctx) ins(%x, %Wg) outs(%eg)
//     %u = hip.matmul(%ctx) ins(%x, %Wu) outs(%eu)
//     %y = hip.swiglu(%ctx) ins(%g, %u) outs(%ey)
//   After:
//     %y = hip.matmul_group(%ctx) ins(%x) weights(%Wg, %Wu) outs(%eg)
//         {epilogue = 1}
//
// The group is emitted at the first member; the side-effect-free operands of
// later members are moved up to it.
//===----------------------------------------------------------------------===//

#include "matmul_group.hpp"

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace hip {
namespace fusion_transform {
namespace {

constexpr size_t kMaxGroupSize = 4;
constexpr int64_t kEpilogueConcat = 0;
constexpr int64_t kEpilogueSiluMul = 1;

/// A single-result fp16 projection of an activation [..., M, K] by a rank-2
/// weight [K, N].
bool isGroupable(mlir::hip::MatmulOp op) {
  if (op.getTransA() || op.getTransB() || op->getNumResults() != 1)
    return false;
  auto aType = mlir::dyn_cast<mlir::RankedTensorType>(op.getA().getType());
  auto bType = mlir::dyn_cast<mlir::RankedTensorType>(op.getB().getType());
  auto outType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  return aType && bType && outType && aType.getRank() >= 2 &&
         bType.getRank() == 2 && outType.getRank() == aType.getRank() &&
         aType.getElementType().isF16() && bType.getElementType().isF16() &&
         outType.getElementType().isF16();
}

/// Whether `v` is available at `point`, possibly after moving its
/// side-effect-free producers in `point`'s block up to just before it.
bool canMakeAvailableBefore(mlir::Value v, mlir::Operation *point,
                            unsigned depth = 0) {
  mlir::Operation *def = v.getDefiningOp();
  if (!def || def->getBlock() != point->getBlock() ||
      def->isBeforeInBlock(point))
    return true;
  if (def == point)
    return false;
  // isPure, not just memory-effect free: moveOperationDependencies refuses
  // anything else.
  if (depth > 8 || def->getNumRegions() != 0 || !mlir::isPure(def))
    return false;
  return llvm::all_of(def->getOperands(), [&](mlir::Value operand) {
    return canMakeAvailableBefore(operand, point, depth + 1);
  });
}

/// Every groupable hip.matmul in `op`'s block that reads its activation, `op`
/// included, in program order.
llvm::SmallVector<mlir::hip::MatmulOp> groupCandidates(mlir::hip::MatmulOp op) {
  llvm::SmallVector<mlir::hip::MatmulOp> members;
  mlir::Value a = op.getA();
  for (mlir::Operation *user : a.getUsers()) {
    auto mm = mlir::dyn_cast<mlir::hip::MatmulOp>(user);
    if (!mm || mm.getA() != a || mm->getBlock() != op->getBlock() ||
        llvm::is_contained(members, mm) || !isGroupable(mm))
      continue;
    members.push_back(mm);
  }
  llvm::sort(members, [](mlir::hip::MatmulOp x, mlir::hip::MatmulOp y) {
    return x->isBeforeInBlock(y);
  });
  return members;
}

/// The group `root` forms when it is the first candidate: itself and up to
/// kMaxGroupSize - 1 later candidates whose operands can be made available
/// before it. Only the first candidate forms a group, so the result does not
/// depend on the order the driver visits the members in.
llvm::SmallVector<mlir::hip::MatmulOp> collectGroup(mlir::hip::MatmulOp root) {
  llvm::SmallVector<mlir::hip::MatmulOp> candidates = groupCandidates(root);
  if (candidates.empty() || candidates.front() != root)
    return {};
  llvm::SmallVector<mlir::hip::MatmulOp> group{root};
  for (mlir::hip::MatmulOp mm : llvm::drop_begin(candidates)) {
    if (group.size() == kMaxGroupSize)
      break;
    if (llvm::all_of(mm->getOperands(), [&](mlir::Value v) {
          return canMakeAvailableBefore(v, root);
        }))
      group.push_back(mm);
  }
  return group;
}

/// Users of `v` other than `tensor.dim`, which only read the shape.
llvm::SmallVector<mlir::Operation *> valueUsers(mlir::Value v) {
  llvm::SmallVector<mlir::Operation *> users;
  for (mlir::Operation *user : v.getUsers())
    if (!mlir::isa<mlir::tensor::DimOp>(user) &&
        !llvm::is_contained(users, user))
      users.push_back(user);
  return users;
}

/// The plain hip.swiglu that is the only reader of `gate` and `up`, or null.
/// The promoted and clamped forms compute differently from the epilogue.
mlir::hip::SwigluOp matchSwiglu(mlir::hip::MatmulOp gate,
                                mlir::hip::MatmulOp up) {
  mlir::Value g = gate->getResult(0);
  mlir::Value u = up->getResult(0);
  if (g.getType() != u.getType())
    return nullptr;
  llvm::SmallVector<mlir::Operation *> gUsers = valueUsers(g);
  llvm::SmallVector<mlir::Operation *> uUsers = valueUsers(u);
  if (gUsers.size() != 1 || uUsers.size() != 1 || gUsers[0] != uUsers[0])
    return nullptr;
  auto swiglu = mlir::dyn_cast<mlir::hip::SwigluOp>(gUsers[0]);
  if (!swiglu || swiglu.getGate() != g || swiglu.getUp() != u ||
      swiglu.getPromoteActivation() || swiglu.isClamped() ||
      swiglu->getNumResults() != 1 ||
      swiglu->getResult(0).getType() != g.getType())
    return nullptr;
  return swiglu;
}

struct MatmulGroup final : public mlir::OpRewritePattern<mlir::hip::MatmulOp> {
  using mlir::OpRewritePattern<mlir::hip::MatmulOp>::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::MatmulOp root,
                  mlir::PatternRewriter &rewriter) const override {
    if (!isGroupable(root))
      return rewriter.notifyMatchFailure(root, "not a groupable projection");
    llvm::SmallVector<mlir::hip::MatmulOp> group = collectGroup(root);
    if (group.size() < 2)
      return rewriter.notifyMatchFailure(root, "no sibling projections");

    mlir::hip::SwigluOp swiglu;
    llvm::SmallVector<mlir::hip::MatmulOp> ordered = group;
    if (group.size() == 2) {
      if ((swiglu = matchSwiglu(group[0], group[1])))
        ordered = {group[0], group[1]};
      else if ((swiglu = matchSwiglu(group[1], group[0])))
        ordered = {group[1], group[0]};
    }

    for (mlir::hip::MatmulOp mm : llvm::drop_begin(group))
      if (mlir::failed(mlir::moveOperationDependencies(rewriter, mm, root)))
        return rewriter.notifyMatchFailure(mm, "cannot hoist operands");

    llvm::SmallVector<mlir::Value> weights, outputs;
    llvm::SmallVector<mlir::Type> resultTypes;
    for (mlir::hip::MatmulOp mm : ordered) {
      weights.push_back(mm.getB());
      if (!swiglu || mm == ordered.front()) {
        outputs.push_back(mm.getOutput());
        resultTypes.push_back(mm->getResult(0).getType());
      }
    }

    rewriter.setInsertionPoint(root);
    auto groupOp = mlir::hip::MatmulGroupOp::create(
        rewriter, root.getLoc(), resultTypes, root.getCtx(), root.getA(),
        weights, outputs,
        rewriter.getI64IntegerAttr(swiglu ? kEpilogueSiluMul
                                          : kEpilogueConcat));

    if (!swiglu) {
      for (auto [i, mm] : llvm::enumerate(ordered))
        rewriter.replaceOp(mm, groupOp->getResult(i));
      return mlir::success();
    }
    // Every value in the chain has the gate's shape, so shape queries of the
    // erased ones read the fused result.
    mlir::Value fused = groupOp->getResult(0);
    for (mlir::hip::MatmulOp mm : ordered)
      for (mlir::OpOperand &use :
           llvm::make_early_inc_range(mm->getResult(0).getUses()))
        if (auto dim = mlir::dyn_cast<mlir::tensor::DimOp>(use.getOwner()))
          rewriter.modifyOpInPlace(dim, [&] { use.set(fused); });
    rewriter.replaceOp(swiglu, fused);
    for (mlir::hip::MatmulOp mm : ordered)
      rewriter.eraseOp(mm);
    return mlir::success();
  }
};

} // namespace

void populateMatmulGroupPattern(mlir::RewritePatternSet &patterns,
                                mlir::PatternBenefit benefit) {
  patterns.add<MatmulGroup>(patterns.getContext(), benefit);
}

} // namespace fusion_transform
} // namespace hip

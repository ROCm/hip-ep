/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- DecomposedRotaryEmbeddingFusion.cpp - Primitive RoPE -> RotaryEmbedding
//===//
//
// diffusers' apply_rotary_emb (use_real, unbind dim -1), as FLUX.1 exports
// it, rotates the interleaved pairs of a heads-major [B, N, S, D] tensor with
// primitives:
//
//   r      = Reshape(x, [B, N, S, D/2, 2])
//   re, im = Squeeze(Split(r, axis = -1), -1)       (or two Gathers)
//   rot    = Reshape(Concat(Unsqueeze(Neg(im), -1), Unsqueeze(re, -1),
//                           axis = -1), [B, N, S, D])
//   y      = x * cos + rot * sin                     cos, sin: [B, 1, S, D]
//
// Lowered as written that is about ten passes over x for each of Q and K.
// When cos and sin provably hold each angle twice, at 2i and 2i + 1 (FLUX
// builds them with repeat_interleave), y is the interleaved RotaryEmbedding
// of x with cos[..., 0::2] and sin[..., 0::2] as per-token caches:
//
//   y = RotaryEmbedding(x, Reshape(Slice(cos, step 2), [B, S, D/2]),
//                          Reshape(Slice(sin, step 2), [B, S, D/2]))
//       {interleaved = 1}
//
// which hip.rope runs in one pass. A table that is not provably
// pair-duplicated keeps the primitive form: the rewrite would then change
// the result. Rooted on onnx.Add in the pre-lowering set, while the chain is
// still generic ONNX.
//
//===----------------------------------------------------------------------===//

#include "OnnxToHipUtils.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Support/Debug.h"

#include <optional>

#undef DEBUG_TYPE
#define DEBUG_TYPE "decomposed-rotary-embedding-fusion"

STATISTIC(NumDecomposedRotaryEmbeddingFused,
          "Number of primitive interleaved RoPE chains rewritten to "
          "RotaryEmbedding");

namespace mlir {
namespace hip {

namespace {

// Bounds the walk through a table's producers.
constexpr int kMaxTableDepth = 16;

bool isOnnxOp(mlir::Operation *op, llvm::StringRef name) {
  return op && op->getName().getStringRef() == name;
}

mlir::RankedTensorType staticType(mlir::Value v) {
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  return type && type.hasStaticShape() ? type : nullptr;
}

std::optional<llvm::SmallVector<int64_t>> getIntConstants(mlir::Value v) {
  if (!v || !isOnnxOp(v.getDefiningOp(), "onnx.Constant"))
    return std::nullopt;
  auto attr = mlir::dyn_cast_or_null<mlir::DenseIntElementsAttr>(
      v.getDefiningOp()->getAttr("value"));
  if (!attr)
    return std::nullopt;
  llvm::SmallVector<int64_t> out;
  for (const llvm::APInt &x : attr.getValues<llvm::APInt>())
    out.push_back(x.getSExtValue());
  return out;
}

bool isNoValue(mlir::Value v) {
  return !v || mlir::isa<mlir::NoneType>(v.getType()) ||
         isOnnxOp(v.getDefiningOp(), "onnx.NoValue");
}

int64_t normalizeAxis(int64_t axis, int64_t rank) {
  return axis < 0 ? axis + rank : axis;
}

/// The `axis` attribute of `op`, normalized against `rank`.
std::optional<int64_t> getAxisAttr(mlir::Operation *op, int64_t rank) {
  auto attr = op->getAttrOfType<mlir::IntegerAttr>("axis");
  if (!attr)
    return std::nullopt;
  return normalizeAxis(attr.getValue().getSExtValue(), rank);
}

/// The axes of a Squeeze or Unsqueeze, from its `axes` attribute (opset < 13)
/// or its constant second operand, normalized against `rank`.
std::optional<llvm::SmallVector<int64_t>> getAxes(mlir::Operation *op,
                                                  int64_t rank) {
  llvm::SmallVector<int64_t> axes;
  if (auto array = op->getAttrOfType<mlir::ArrayAttr>("axes")) {
    for (mlir::Attribute a : array) {
      auto i = mlir::dyn_cast<mlir::IntegerAttr>(a);
      if (!i)
        return std::nullopt;
      axes.push_back(i.getValue().getSExtValue());
    }
  } else if (op->getNumOperands() == 2) {
    auto constants = getIntConstants(op->getOperand(1));
    if (!constants)
      return std::nullopt;
    axes = *constants;
  } else {
    return std::nullopt;
  }
  for (int64_t &a : axes)
    a = normalizeAxis(a, rank);
  return axes;
}

bool isValuePreservingUnary(llvm::StringRef name) {
  return name == "onnx.Cast" || name == "onnx.Identity" || name == "onnx.Neg" ||
         name == "onnx.Cos" || name == "onnx.Sin";
}

/// Whether every element of `u`'s last axis, which has size 2, is equal: the
/// unit axis an op doubled.
bool duplicatedAlongPairAxis(mlir::Value u, int depth) {
  auto type = staticType(u);
  mlir::Operation *def = u.getDefiningOp();
  if (!type || !def || depth > kMaxTableDepth ||
      type.getDimSize(type.getRank() - 1) != 2)
    return false;
  llvm::StringRef name = def->getName().getStringRef();
  if (isValuePreservingUnary(name))
    return duplicatedAlongPairAxis(def->getOperand(0), depth + 1);
  auto unitLast = [](mlir::Value v) {
    auto t = staticType(v);
    return t && t.getRank() > 0 && t.getDimSize(t.getRank() - 1) == 1;
  };
  if (name == "onnx.Tile" || name == "onnx.Expand")
    return unitLast(def->getOperand(0));
  if (name == "onnx.Concat")
    return def->getNumOperands() == 2 &&
           def->getOperand(0) == def->getOperand(1) &&
           getAxisAttr(def, type.getRank()) == type.getRank() - 1 &&
           unitLast(def->getOperand(0));
  return false;
}

/// Whether t[..., 2i] == t[..., 2i + 1] for every i, by construction.
bool pairDuplicated(mlir::Value t, int depth) {
  auto type = staticType(t);
  mlir::Operation *def = t.getDefiningOp();
  if (!type || !def || depth > kMaxTableDepth || type.getRank() == 0)
    return false;
  const int64_t rank = type.getRank();
  const int64_t last = type.getDimSize(rank - 1);
  if (last % 2 != 0)
    return false;
  llvm::StringRef name = def->getName().getStringRef();
  if (isValuePreservingUnary(name))
    return pairDuplicated(def->getOperand(0), depth + 1);
  if (name == "onnx.Unsqueeze" || name == "onnx.Squeeze" ||
      name == "onnx.Reshape" || name == "onnx.Flatten") {
    auto in = staticType(def->getOperand(0));
    if (!in || in.getRank() == 0)
      return false;
    const int64_t inLast = in.getDimSize(in.getRank() - 1);
    // Equal last dims: the flat index mod `last` is the last coordinate of
    // both, so only the leading dims are regrouped.
    if (inLast == last)
      return pairDuplicated(def->getOperand(0), depth + 1);
    // [..., k, 2] -> [..., 2k]: the doubled unit axis merged into the last.
    if ((name == "onnx.Reshape" || name == "onnx.Flatten") &&
        in.getRank() >= 2 && inLast == 2 &&
        last == 2 * in.getDimSize(in.getRank() - 2))
      return duplicatedAlongPairAxis(def->getOperand(0), depth + 1);
    return false;
  }
  if (name == "onnx.Concat")
    return getAxisAttr(def, rank) == rank - 1 &&
           llvm::all_of(def->getOperands(), [&](mlir::Value in) {
             return pairDuplicated(in, depth + 1);
           });
  if (name == "onnx.Slice") {
    // Along the last axis, an even start and step 1 keep the pairs aligned.
    auto starts = getIntConstants(def->getOperand(1));
    if (!starts || def->getNumOperands() < 3)
      return false;
    llvm::SmallVector<int64_t> axes;
    if (def->getNumOperands() > 3 && !isNoValue(def->getOperand(3))) {
      auto constants = getIntConstants(def->getOperand(3));
      if (!constants)
        return false;
      axes = *constants;
    } else {
      for (int64_t i : llvm::seq<int64_t>(0, starts->size()))
        axes.push_back(i);
    }
    llvm::SmallVector<int64_t> steps(axes.size(), 1);
    if (def->getNumOperands() > 4 && !isNoValue(def->getOperand(4))) {
      auto constants = getIntConstants(def->getOperand(4));
      if (!constants)
        return false;
      steps = *constants;
    }
    auto in = staticType(def->getOperand(0));
    if (!in || axes.size() != starts->size() || steps.size() != axes.size())
      return false;
    const int64_t inLast = in.getDimSize(in.getRank() - 1);
    for (auto [axis, start, step] : llvm::zip(axes, *starts, steps)) {
      if (normalizeAxis(axis, in.getRank()) != in.getRank() - 1)
        continue;
      const int64_t begin = start < 0 ? start + inLast : start;
      if (step != 1 || begin % 2 != 0)
        return false;
    }
    return pairDuplicated(def->getOperand(0), depth + 1);
  }
  return false;
}

/// The value one of the two unbind forms took apart: Squeeze(Split result
/// `index`, axis 4) or Gather(r, index, axis 4), or null.
mlir::Value unbindSource(mlir::Value v, unsigned index,
                         llvm::SmallVectorImpl<mlir::Operation *> &chain) {
  mlir::Operation *def = v.getDefiningOp();
  if (isOnnxOp(def, "onnx.Squeeze")) {
    auto axes = getAxes(def, 5);
    auto split = mlir::dyn_cast<mlir::OpResult>(def->getOperand(0));
    if (!axes || *axes != llvm::SmallVector<int64_t>{4} || !split ||
        split.getResultNumber() != index)
      return nullptr;
    mlir::Operation *splitOp = split.getOwner();
    if (!isOnnxOp(splitOp, "onnx.Split") || splitOp->getNumResults() != 2 ||
        getAxisAttr(splitOp, 5).value_or(-1) != 4)
      return nullptr;
    for (mlir::Value r : splitOp->getResults()) {
      auto t = staticType(r);
      if (!t || t.getRank() != 5 || t.getDimSize(4) != 1)
        return nullptr;
    }
    chain.push_back(def);
    chain.push_back(splitOp);
    return splitOp->getOperand(0);
  }
  if (isOnnxOp(def, "onnx.Gather")) {
    auto indices = getIntConstants(def->getOperand(1));
    if (!indices || indices->size() != 1 ||
        normalizeAxis((*indices)[0], 2) != static_cast<int64_t>(index) ||
        getAxisAttr(def, 5).value_or(-1) != 4)
      return nullptr;
    chain.push_back(def);
    return def->getOperand(0);
  }
  return nullptr;
}

/// If `rot` is the interleaved rotation of a rank-4 x (the pairs (re, im)
/// turned into (-im, re)), returns x and appends the rotation's ops.
mlir::Value
matchInterleavedRotation(mlir::Value rot,
                         llvm::SmallVectorImpl<mlir::Operation *> &chain) {
  auto rotType = staticType(rot);
  mlir::Operation *merge = rot.getDefiningOp();
  if (!rotType || rotType.getRank() != 4 || !isOnnxOp(merge, "onnx.Reshape"))
    return nullptr;
  mlir::Operation *cat = merge->getOperand(0).getDefiningOp();
  auto pairsType = isOnnxOp(cat, "onnx.Concat") ? staticType(cat->getResult(0))
                                                : mlir::RankedTensorType();
  if (!pairsType || cat->getNumOperands() != 2 || pairsType.getRank() != 5 ||
      getAxisAttr(cat, 5).value_or(-1) != 4 || pairsType.getDimSize(4) != 2 ||
      pairsType.getShape().take_front(3) != rotType.getShape().take_front(3) ||
      2 * pairsType.getDimSize(3) != rotType.getDimSize(3))
    return nullptr;
  mlir::Operation *first = cat->getOperand(0).getDefiningOp();
  mlir::Operation *second = cat->getOperand(1).getDefiningOp();
  for (mlir::Operation *u : {first, second}) {
    auto axes = isOnnxOp(u, "onnx.Unsqueeze") ? getAxes(u, 5) : std::nullopt;
    if (!axes || *axes != llvm::SmallVector<int64_t>{4})
      return nullptr;
  }
  mlir::Operation *neg = first->getOperand(0).getDefiningOp();
  if (!isOnnxOp(neg, "onnx.Neg"))
    return nullptr;
  llvm::SmallVector<mlir::Operation *> local = {merge, cat, first, second, neg};
  mlir::Value pairs = unbindSource(second->getOperand(0), 0, local);
  if (!pairs || unbindSource(neg->getOperand(0), 1, local) != pairs ||
      staticType(pairs) != pairsType)
    return nullptr;
  mlir::Operation *split = pairs.getDefiningOp();
  if (!isOnnxOp(split, "onnx.Reshape") ||
      staticType(split->getOperand(0)) != rotType)
    return nullptr;
  local.push_back(split);
  chain.append(local.begin(), local.end());
  return split->getOperand(0);
}

mlir::IntegerAttr si64Attr(mlir::MLIRContext *ctx, int64_t v) {
  return mlir::IntegerAttr::get(
      mlir::IntegerType::get(ctx, 64, mlir::IntegerType::Signed), v);
}

mlir::Value i64Constant(mlir::PatternRewriter &rewriter, mlir::Location loc,
                        llvm::ArrayRef<int64_t> values) {
  auto type = mlir::RankedTensorType::get({static_cast<int64_t>(values.size())},
                                          rewriter.getI64Type());
  mlir::OperationState state(loc, "onnx.Constant");
  state.addTypes(type);
  state.addAttribute("value", mlir::DenseElementsAttr::get(type, values));
  return rewriter.create(state)->getResult(0);
}

constexpr llvm::StringLiteral kHalfTableAttr = "hipdnn.rope_half_table";

/// table[..., 0::2] of a [B, 1, S, D] table as the [B, S, D/2] per-token
/// cache. Shared between the sites that rotate with one table: the slice is
/// marked, and found again among the table's users.
mlir::Value halfTable(mlir::PatternRewriter &rewriter, mlir::Location loc,
                      mlir::Value table) {
  for (mlir::Operation *user : table.getUsers())
    if (isOnnxOp(user, "onnx.Slice") && user->hasAttr(kHalfTableAttr) &&
        user->getResult(0).hasOneUse())
      return (*user->getResult(0).getUsers().begin())->getResult(0);
  auto type = staticType(table);
  const int64_t b = type.getDimSize(0), s = type.getDimSize(2);
  const int64_t d = type.getDimSize(3);
  mlir::OpBuilder::InsertionGuard guard(rewriter);
  if (mlir::Operation *def = table.getDefiningOp())
    rewriter.setInsertionPointAfter(def);
  else
    rewriter.setInsertionPointToStart(
        mlir::cast<mlir::BlockArgument>(table).getOwner());
  mlir::OperationState slice(loc, "onnx.Slice");
  slice.addOperands(
      {table, i64Constant(rewriter, loc, {0}), i64Constant(rewriter, loc, {d}),
       i64Constant(rewriter, loc, {3}), i64Constant(rewriter, loc, {2})});
  slice.addTypes(
      mlir::RankedTensorType::get({b, 1, s, d / 2}, type.getElementType()));
  slice.addAttribute(kHalfTableAttr, rewriter.getUnitAttr());
  mlir::Value sliced = rewriter.create(slice)->getResult(0);
  mlir::OperationState reshape(loc, "onnx.Reshape");
  reshape.addOperands({sliced, i64Constant(rewriter, loc, {b, s, d / 2})});
  reshape.addTypes(
      mlir::RankedTensorType::get({b, s, d / 2}, type.getElementType()));
  reshape.addAttribute("allowzero", si64Attr(rewriter.getContext(), 0));
  return rewriter.create(reshape)->getResult(0);
}

struct DecomposedRotaryEmbeddingToRotaryEmbedding
    : public mlir::RewritePattern {
  DecomposedRotaryEmbeddingToRotaryEmbedding(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Add", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *add,
                  mlir::PatternRewriter &rewriter) const override {
    if (add->getNumOperands() != 2 || add->getNumResults() != 1)
      return rewriter.notifyMatchFailure(add, "add.arity");
    auto yType = staticType(add->getResult(0));
    if (!yType || yType.getRank() != 4 || !yType.getElementType().isF16())
      return rewriter.notifyMatchFailure(add, "result.not_static_f16_4d");
    // y = Mul(x, cos) + Mul(rot(x), sin), in any operand order.
    for (unsigned i : {0u, 1u}) {
      mlir::Operation *mulCos = add->getOperand(i).getDefiningOp();
      mlir::Operation *mulSin = add->getOperand(1 - i).getDefiningOp();
      if (!isOnnxOp(mulCos, "onnx.Mul") || !isOnnxOp(mulSin, "onnx.Mul") ||
          !add->getOperand(0).hasOneUse() || !add->getOperand(1).hasOneUse())
        continue;
      for (unsigned j : {0u, 1u}) {
        llvm::SmallVector<mlir::Operation *> chain = {add, mulCos, mulSin};
        mlir::Value x = matchInterleavedRotation(mulSin->getOperand(j), chain);
        if (!x)
          continue;
        mlir::Value sin = mulSin->getOperand(1 - j);
        mlir::Value cos;
        if (mulCos->getOperand(0) == x)
          cos = mulCos->getOperand(1);
        else if (mulCos->getOperand(1) == x)
          cos = mulCos->getOperand(0);
        else
          continue;
        auto xType = staticType(x);
        if (xType != yType)
          continue;
        // The per-token form indexes the caches by batch and position.
        auto isTable = [&](mlir::Value t) {
          auto tt = staticType(t);
          return tt && tt.getRank() == 4 &&
                 tt.getElementType() == xType.getElementType() &&
                 tt.getDimSize(0) == xType.getDimSize(0) &&
                 tt.getDimSize(1) == 1 &&
                 tt.getDimSize(2) == xType.getDimSize(2) &&
                 tt.getDimSize(3) == xType.getDimSize(3);
        };
        if (!isTable(cos) || !isTable(sin))
          return rewriter.notifyMatchFailure(add, "tables.shape");
        if (!pairDuplicated(cos, 0) || !pairDuplicated(sin, 0))
          return rewriter.notifyMatchFailure(add, "tables.not_pair_duplicated");
        return rewrite(add, x, cos, sin, chain, rewriter);
      }
    }
    return rewriter.notifyMatchFailure(add, "not.interleaved_rope");
  }

  mlir::LogicalResult rewrite(mlir::Operation *add, mlir::Value x,
                              mlir::Value cos, mlir::Value sin,
                              llvm::SmallVectorImpl<mlir::Operation *> &chain,
                              mlir::PatternRewriter &rewriter) const {
    mlir::Location loc = add->getLoc();
    mlir::MLIRContext *ctx = rewriter.getContext();
    rewriter.setInsertionPoint(add);
    mlir::Value cosHalf = halfTable(rewriter, loc, cos);
    mlir::Value sinHalf = halfTable(rewriter, loc, sin);
    mlir::OperationState none(loc, "onnx.NoValue");
    none.addTypes(mlir::NoneType::get(ctx));
    none.addAttribute("value", rewriter.getUnitAttr());
    mlir::Value noPositions = rewriter.create(none)->getResult(0);
    mlir::OperationState rope(loc, "onnx.RotaryEmbedding");
    rope.addOperands({x, cosHalf, sinHalf, noPositions});
    rope.addTypes(add->getResult(0).getType());
    rope.addAttribute("interleaved", si64Attr(ctx, 1));
    rope.addAttribute("rotary_embedding_dim", si64Attr(ctx, 0));
    // The two unbind halves share the Split.
    llvm::SmallSetVector<mlir::Operation *, 16> dead(chain.begin() + 1,
                                                     chain.end());
    rewriter.replaceOp(add, rewriter.create(rope)->getResults());
    // The chain is dead now. Unregistered ops are never trivially dead, so
    // erase it here, to a fixed point since its ops feed each other.
    llvm::SmallVector<mlir::Operation *> pending(dead.begin(), dead.end());
    bool changed = true;
    while (changed) {
      changed = false;
      for (mlir::Operation *&op : pending) {
        if (op && op->use_empty()) {
          rewriter.eraseOp(op);
          op = nullptr;
          changed = true;
        }
      }
    }
    LLVM_DEBUG(llvm::dbgs()
               << "[" DEBUG_TYPE "] fused " << x.getType() << "\n");
    ++NumDecomposedRotaryEmbeddingFused;
    return mlir::success();
  }
};

} // namespace

void populateDecomposedRotaryEmbeddingFusionPatterns(
    RewritePatternSet &patterns, MLIRContext *ctx) {
  patterns.add<DecomposedRotaryEmbeddingToRotaryEmbedding>(ctx);
}

} // namespace hip
} // namespace mlir

/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- runtime_shape.cpp - prove two tensors share their runtime extents --===//

#include "runtime_shape.hpp"

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/Support/MathExtras.h"

#include <deque>
#include <limits>
#include <optional>

namespace hip {
namespace fusion_transform {
namespace {

// One dynamic axis after projection producers have been followed. The
// runtime extent is `offset` plus the static size, the extent of axis `dim`
// of `value`, or the scalar `value` itself (dim == -1).
struct Extent {
  bool isStatic = false;
  int64_t staticSize = 0;
  mlir::Value value;
  int64_t dim = 0;
  int64_t offset = 0;

  bool operator==(const Extent &other) const {
    if (isStatic || other.isStatic)
      return isStatic && other.isStatic &&
             static_cast<uint64_t>(staticSize) +
                     static_cast<uint64_t>(offset) ==
                 static_cast<uint64_t>(other.staticSize) +
                     static_cast<uint64_t>(other.offset);
    return value == other.value && dim == other.dim && offset == other.offset;
  }
};

// offset += delta, or false when the sum leaves int64_t.
bool addOffset(int64_t &offset, int64_t delta) {
  int64_t sum = 0;
  if (llvm::AddOverflow(offset, delta, sum))
    return false;
  offset = sum;
  return true;
}

// Follow one matmul-like result axis to the operand axis that supplies it.
// A static result is returned directly. std::nullopt means this op does not
// reveal the axis, so the caller keeps the op result as the extent.
std::optional<Extent> stepProjection(mlir::Operation *op, int64_t outDim) {
  if (op->getNumResults() == 0)
    return std::nullopt;
  auto mapMatmul = [&](mlir::Value a, mlir::Value b, int64_t transA,
                       int64_t transB,
                       int64_t resultRank) -> std::optional<Extent> {
    auto aType = mlir::dyn_cast<mlir::RankedTensorType>(a.getType());
    auto bType = mlir::dyn_cast<mlir::RankedTensorType>(b.getType());
    if (!aType || !bType || aType.getRank() < 2 || bType.getRank() < 2)
      return std::nullopt;
    int64_t aRank = aType.getRank();
    int64_t bRank = bType.getRank();
    int64_t batchRank = std::max(aRank - 2, bRank - 2);
    int64_t outRank = batchRank + 2;
    if (outDim < 0 || outDim >= outRank || outRank != resultRank)
      return std::nullopt;

    if (outDim + 2 == outRank) {
      int64_t aDim = transA ? aRank - 1 : aRank - 2;
      return Extent{false, 0, a, aDim};
    }
    if (outDim + 1 == outRank) {
      int64_t bDim = transB ? bRank - 2 : bRank - 1;
      return Extent{false, 0, b, bDim};
    }

    // A batch axis broadcasts: the result takes one operand's extent only
    // when the other operand lacks the axis or is statically 1 there. Two
    // dynamic axes may be 1 and 2 at runtime, so neither one is the result.
    int64_t aPad = batchRank - (aRank - 2);
    int64_t bPad = batchRank - (bRank - 2);
    int64_t aExtent =
        outDim < aPad ? 1
                      : aType.getDimSize(static_cast<unsigned>(outDim - aPad));
    int64_t bExtent =
        outDim < bPad ? 1
                      : bType.getDimSize(static_cast<unsigned>(outDim - bPad));
    for (int64_t extent : {aExtent, bExtent})
      if (!mlir::ShapedType::isDynamic(extent) && extent != 1)
        return Extent{true, extent, {}, 0};
    if (bExtent == 1 && outDim >= aPad)
      return Extent{false, 0, a, outDim - aPad};
    if (aExtent == 1 && outDim >= bPad)
      return Extent{false, 0, b, outDim - bPad};
    return std::nullopt;
  };

  auto resultType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!resultType)
    return std::nullopt;
  int64_t resultRank = resultType.getRank();

  if (auto matmul = mlir::dyn_cast<mlir::hip::MatmulOp>(op))
    return mapMatmul(matmul.getA(), matmul.getB(), matmul.getTransA(),
                     matmul.getTransB(), resultRank);
  if (auto qmatmul = mlir::dyn_cast<mlir::hip::QMatMulOp>(op))
    return mapMatmul(qmatmul.getA(), qmatmul.getB(), qmatmul.getTransA(),
                     qmatmul.getTransB(), resultRank);
  if (auto nbits = mlir::dyn_cast<mlir::hip::MatMulNBitsOp>(op)) {
    auto aType = mlir::dyn_cast<mlir::RankedTensorType>(nbits.getA().getType());
    if (!aType || aType.getRank() != resultRank || outDim < 0 ||
        outDim >= resultRank)
      return std::nullopt;
    // The trailing axis is the N attribute, not A's contraction axis.
    if (outDim + 1 == resultRank)
      return Extent{true, static_cast<int64_t>(nbits.getN()), {}, 0};
    return Extent{false, 0, nbits.getA(), outDim};
  }
  return std::nullopt;
}

// Follow casts, projections and explicit destination extents through the
// gated-normalization graph. Keep the walk bounded; unsupported or cyclic
// provenance must decline rather than assume equal dynamic dimensions.
constexpr int kMaxExtentHops = 32;

// A declared size is a constant, an existing tensor dimension, or a scalar
// SSA value, plus a constant. A padded or windowed result is sized as its
// input extent plus or minus constants, so `x + c`, `c + x`, `x - c` and
// `x / 1` are peeled into the offset. No other arithmetic equivalence is
// assumed.
std::optional<Extent> shapeSizeExtent(mlir::OpFoldResult size) {
  if (auto constant = mlir::getConstantIntValue(size))
    return Extent{true, *constant, {}, 0};
  auto value = mlir::dyn_cast<mlir::Value>(size);
  if (!value)
    return std::nullopt;
  int64_t offset = 0;
  for (int hop = 0; hop < kMaxExtentHops; ++hop) {
    if (auto add = value.getDefiningOp<mlir::arith::AddIOp>()) {
      std::optional<int64_t> rhs = mlir::getConstantIntValue(add.getRhs());
      std::optional<int64_t> lhs = mlir::getConstantIntValue(add.getLhs());
      if ((rhs || lhs) && addOffset(offset, rhs ? *rhs : *lhs)) {
        value = rhs ? add.getLhs() : add.getRhs();
        continue;
      }
    }
    if (auto sub = value.getDefiningOp<mlir::arith::SubIOp>()) {
      std::optional<int64_t> rhs = mlir::getConstantIntValue(sub.getRhs());
      // -INT64_MIN does not exist; that subtraction stays opaque.
      if (rhs && *rhs != std::numeric_limits<int64_t>::min() &&
          addOffset(offset, -*rhs)) {
        value = sub.getLhs();
        continue;
      }
    }
    if (auto div = value.getDefiningOp<mlir::arith::DivSIOp>()) {
      if (mlir::getConstantIntValue(div.getRhs()) == 1) {
        value = div.getLhs();
        continue;
      }
    }
    if (auto cast = value.getDefiningOp<mlir::arith::IndexCastOp>()) {
      // Only peel the 64-bit index/integer bridge used by shape reification.
      // A narrower integer can truncate an extent and is not equivalent.
      auto integer = mlir::dyn_cast<mlir::IntegerType>(
          cast.getIn().getType().isIndex() ? cast.getType()
                                           : cast.getIn().getType());
      if (integer && integer.getWidth() == 64) {
        value = cast.getIn();
        continue;
      }
    }
    if (auto query = value.getDefiningOp<mlir::tensor::DimOp>())
      if (auto index = query.getConstantIndex())
        return Extent{false, 0, query.getSource(), *index, offset};
    return Extent{false, 0, value, -1, offset};
  }
  return std::nullopt;
}

// Keep every proven anchor, so two branches can meet at a local shared input
// without having to reach the beginning of an arbitrarily deep residual graph.
llvm::SmallVector<Extent> traceExtents(mlir::Value value, int64_t dim) {
  llvm::SmallVector<Extent> extents;
  mlir::Value current = value;
  int64_t axis = dim;
  // The traced extent is `offset` plus the extent of `current` on `axis`.
  int64_t offset = 0;
  for (int hop = 0; hop < kMaxExtentHops; ++hop) {
    auto type = mlir::dyn_cast<mlir::RankedTensorType>(current.getType());
    if (!type || axis < 0 || axis >= type.getRank())
      break;
    if (!type.isDynamicDim(static_cast<unsigned>(axis))) {
      extents.push_back(Extent{true, type.getDimSize(axis), {}, 0, offset});
      break;
    }
    extents.push_back(Extent{false, 0, current, axis, offset});
    mlir::Operation *def = current.getDefiningOp();
    if (!def)
      break;
    if (auto cast = mlir::dyn_cast<mlir::tensor::CastOp>(def)) {
      current = cast.getSource();
      continue;
    }
    if (auto cast = mlir::dyn_cast<mlir::hip::CastOp>(def)) {
      current = cast.getInput();
      continue;
    }
    if (std::optional<Extent> stepped = stepProjection(def, axis)) {
      if (stepped->isStatic) {
        stepped->offset = offset;
        extents.push_back(*stepped);
        break;
      }
      current = stepped->value;
      axis = stepped->dim;
      continue;
    }
    if (auto dps = mlir::dyn_cast<mlir::DestinationStyleOpInterface>(def)) {
      if (auto result = mlir::dyn_cast<mlir::OpResult>(current)) {
        current = dps.getTiedOpOperand(result)->get();
        continue;
      }
    }
    if (auto collapse = mlir::dyn_cast<mlir::tensor::CollapseShapeOp>(def)) {
      auto groups = collapse.getReassociationIndices();
      // A singleton reassociation preserves this axis. Merged dynamic axes
      // require a product proof and are deliberately left unsupported.
      if (groups[axis].size() != 1)
        break;
      current = collapse.getSrc();
      axis = groups[axis].front();
      continue;
    }
    std::optional<Extent> sizeExtent;
    if (auto expand = mlir::dyn_cast<mlir::tensor::ExpandShapeOp>(def)) {
      sizeExtent = shapeSizeExtent(expand.getMixedOutputShape()[axis]);
    } else if (auto slice = mlir::dyn_cast<mlir::tensor::ExtractSliceOp>(def)) {
      auto sourceType =
          mlir::dyn_cast<mlir::RankedTensorType>(slice.getSource().getType());
      // Restrict to rank-preserving slices; their explicit sizes describe
      // each output axis directly, independently of offsets and data values.
      if (!sourceType || sourceType.getRank() != type.getRank())
        break;
      sizeExtent = shapeSizeExtent(slice.getMixedSizes()[axis]);
    } else if (auto empty = mlir::dyn_cast<mlir::tensor::EmptyOp>(def)) {
      unsigned dynamicIndex = 0;
      for (int64_t i = 0; i < axis; ++i)
        dynamicIndex += type.isDynamicDim(i);
      sizeExtent = shapeSizeExtent(empty.getDynamicSizes()[dynamicIndex]);
    }
    if (!sizeExtent || !addOffset(offset, sizeExtent->offset))
      break;
    if (sizeExtent->isStatic || sizeExtent->dim == -1) {
      sizeExtent->offset = offset;
      extents.push_back(*sizeExtent);
      break;
    }
    current = sizeExtent->value;
    axis = sizeExtent->dim;
  }
  return extents;
}

// Bounds the nested source proofs of reshapeExtentsMatch.
constexpr int kMaxReshapeDepth = 2;

bool sameShape(mlir::Value lhs, mlir::Value rhs, int depth,
               bool broadcastOperands = false);

// A reshape keeps the element count, so two reshapes of sources with one
// runtime shape to the same type with a single dynamic axis agree on that
// axis whatever arithmetic produced their target shapes.
bool reshapeExtentsMatch(const Extent &l, const Extent &r, int depth) {
  // The proof is about the reshaped axes themselves, so extents that differ by
  // a constant offset are different extents.
  if (depth <= 0 || l.isStatic || r.isStatic || l.dim < 0 || l.dim != r.dim ||
      l.offset != r.offset)
    return false;
  auto lhs = l.value.getDefiningOp<mlir::tensor::ReshapeOp>();
  auto rhs = r.value.getDefiningOp<mlir::tensor::ReshapeOp>();
  if (!lhs || !rhs)
    return false;
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(lhs.getType());
  auto rhsType = mlir::dyn_cast<mlir::RankedTensorType>(rhs.getType());
  if (!type || !rhsType || type.getShape() != rhsType.getShape() ||
      type.getNumDynamicDims() != 1)
    return false;
  return sameShape(lhs.getSource(), rhs.getSource(), depth - 1);
}

// Symbolic index expression of an extent. Leaves are constants and extents no
// rule can follow further (function arguments, opaque producers).
struct Term {
  enum Kind { Const, Atom, Op } kind = Const;
  int64_t constant = 0;
  mlir::Value value;
  int64_t dim = -1;
  llvm::StringRef op;
  llvm::SmallVector<const Term *, 2> operands;
};

bool sameTerm(const Term *a, const Term *b) {
  if (a == b)
    return true;
  if (a->kind != b->kind)
    return false;
  switch (a->kind) {
  case Term::Const:
    return a->constant == b->constant;
  case Term::Atom:
    return a->value == b->value && a->dim == b->dim;
  case Term::Op:
    if (a->op != b->op || a->operands.size() != b->operands.size())
      return false;
    for (auto [x, y] : llvm::zip_equal(a->operands, b->operands))
      if (!sameTerm(x, y))
        return false;
    return true;
  }
  return false;
}

struct Assumption {
  const Term *subject;
  int64_t constant;
  bool equal;
};

// Expands extents into Terms under a set of assumptions about `x == c`
// comparisons. Shape arithmetic from broadcasting and ONNX Reshape guards an
// extent with `select(x == 1, ...)` or `select(x == 0, ...)`; when such a
// comparison is undecided the evaluator stops and names it, and the caller
// proves equality separately under each outcome.
class TermEvaluator {
public:
  TermEvaluator(std::deque<Term> &arena, llvm::ArrayRef<Assumption> assumed)
      : arena(arena), assumed(assumed) {}

  std::optional<Assumption> undecided;

  const Term *extent(mlir::Value value, int64_t dim) {
    if (++steps > kMaxSteps)
      return nullptr;
    auto key = std::make_pair(value, dim);
    if (auto it = extents.find(key); it != extents.end())
      return it->second;
    const Term *term = expandExtent(value, dim);
    if (term)
      extents[key] = term;
    return term;
  }

private:
  static constexpr int kMaxSteps = 20000;

  std::deque<Term> &arena;
  llvm::ArrayRef<Assumption> assumed;
  llvm::DenseMap<std::pair<mlir::Value, int64_t>, const Term *> extents;
  llvm::DenseMap<mlir::Value, const Term *> scalars;
  int steps = 0;

  const Term *constant(int64_t c) {
    Term &t = arena.emplace_back();
    t.kind = Term::Const;
    t.constant = c;
    return &t;
  }

  const Term *substitute(const Term *term) {
    if (term->kind == Term::Const)
      return term;
    for (const Assumption &a : assumed)
      if (a.equal && sameTerm(term, a.subject))
        return constant(a.constant);
    return term;
  }

  const Term *atom(mlir::Value value, int64_t dim) {
    Term &t = arena.emplace_back();
    t.kind = Term::Atom;
    t.value = value;
    t.dim = dim;
    return substitute(&t);
  }

  // `base` plus a constant, spelled like the addi/subi `fold` builds so an
  // extent traced through a pad or window matches the same arithmetic written
  // out as scalars. nullptr when the offset cannot be expressed.
  const Term *withOffset(const Term *base, int64_t offset) {
    if (!base || offset == 0)
      return base;
    if (base->kind == Term::Const) {
      int64_t sum = 0;
      if (llvm::AddOverflow(base->constant, offset, sum))
        return nullptr;
      return constant(sum);
    }
    if (offset == std::numeric_limits<int64_t>::min())
      return nullptr;
    Term &t = arena.emplace_back();
    t.kind = Term::Op;
    t.op = offset > 0 ? "arith.addi" : "arith.subi";
    t.operands = {base, constant(offset > 0 ? offset : -offset)};
    return substitute(&t);
  }

  const Term *expandExtent(mlir::Value value, int64_t dim) {
    llvm::SmallVector<Extent> chain = traceExtents(value, dim);
    if (chain.empty())
      return nullptr;
    const Extent &last = chain.back();
    // traceExtents reports the extent as `offset` plus the anchor, so dropping
    // the offset would equate extents that differ by a constant.
    if (last.isStatic) {
      int64_t size = 0;
      if (llvm::AddOverflow(last.staticSize, last.offset, size))
        return nullptr;
      return constant(size);
    }
    if (last.dim < 0)
      return withOffset(scalar(last.value), last.offset);
    if (auto reshape = last.value.getDefiningOp<mlir::tensor::ReshapeOp>())
      if (auto shape =
              reshape.getShape().getDefiningOp<mlir::tensor::FromElementsOp>())
        return withOffset(scalar(shape.getElements()[last.dim]), last.offset);
    return withOffset(atom(last.value, last.dim), last.offset);
  }

  const Term *scalar(mlir::Value value) {
    if (++steps > kMaxSteps)
      return nullptr;
    if (auto it = scalars.find(value); it != scalars.end())
      return it->second;
    const Term *term = expandScalar(value);
    if (term)
      scalars[value] = term;
    return term;
  }

  const Term *expandScalar(mlir::Value value) {
    if (auto c = mlir::getConstantIntValue(value))
      return constant(*c);
    mlir::Operation *def = value.getDefiningOp();
    if (!def)
      return atom(value, -1);
    if (mlir::isa<mlir::arith::IndexCastOp, mlir::arith::IndexCastUIOp>(def)) {
      mlir::Type in = def->getOperand(0).getType();
      mlir::Type out = value.getType();
      auto integer = mlir::dyn_cast<mlir::IntegerType>(in.isIndex() ? out : in);
      // Shape extents are non-negative, so only the 64-bit index bridge is
      // value-preserving; a narrower integer can truncate.
      if (!integer || integer.getWidth() != 64)
        return atom(value, -1);
      return scalar(def->getOperand(0));
    }
    if (auto query = mlir::dyn_cast<mlir::tensor::DimOp>(def)) {
      if (auto index = query.getConstantIndex())
        return extent(query.getSource(), *index);
      return atom(value, -1);
    }
    if (auto select = mlir::dyn_cast<mlir::arith::SelectOp>(def)) {
      std::optional<bool> cond = decide(select.getCondition());
      if (!cond)
        return nullptr;
      return scalar(*cond ? select.getTrueValue() : select.getFalseValue());
    }
    llvm::StringRef name = def->getName().getStringRef();
    if (!mlir::isa<mlir::arith::MulIOp, mlir::arith::AddIOp,
                   mlir::arith::SubIOp, mlir::arith::DivSIOp,
                   mlir::arith::DivUIOp, mlir::arith::CeilDivSIOp,
                   mlir::arith::FloorDivSIOp, mlir::arith::RemSIOp,
                   mlir::arith::MaxSIOp, mlir::arith::MinSIOp>(def))
      return atom(value, -1);
    const Term *lhs = scalar(def->getOperand(0));
    if (!lhs)
      return nullptr;
    const Term *rhs = scalar(def->getOperand(1));
    if (!rhs)
      return nullptr;
    return fold(def, name, lhs, rhs);
  }

  const Term *fold(mlir::Operation *def, llvm::StringRef name, const Term *lhs,
                   const Term *rhs) {
    bool lc = lhs->kind == Term::Const;
    bool rc = rhs->kind == Term::Const;
    if (lc && rc) {
      int64_t a = lhs->constant;
      int64_t b = rhs->constant;
      // Signed overflow is undefined here, so an overflowing fold stays a
      // symbolic term: it can still match an identical expression but is
      // never treated as a known constant.
      int64_t folded = 0;
      if (mlir::isa<mlir::arith::MulIOp>(def) &&
          !llvm::MulOverflow(a, b, folded))
        return constant(folded);
      if (mlir::isa<mlir::arith::AddIOp>(def) &&
          !llvm::AddOverflow(a, b, folded))
        return constant(folded);
      if (mlir::isa<mlir::arith::SubIOp>(def) &&
          !llvm::SubOverflow(a, b, folded))
        return constant(folded);
      if (mlir::isa<mlir::arith::MaxSIOp>(def))
        return constant(std::max(a, b));
      if (mlir::isa<mlir::arith::MinSIOp>(def))
        return constant(std::min(a, b));
      // INT64_MIN / -1 overflows.
      if (b != 0 && !(a == std::numeric_limits<int64_t>::min() && b == -1) &&
          mlir::isa<mlir::arith::DivSIOp>(def))
        return constant(a / b);
      if (b > 0 && a >= 0 &&
          mlir::isa<mlir::arith::DivUIOp, mlir::arith::CeilDivSIOp,
                    mlir::arith::FloorDivSIOp, mlir::arith::RemSIOp>(def)) {
        if (mlir::isa<mlir::arith::CeilDivSIOp>(def))
          return constant(a / b + (a % b != 0));
        if (mlir::isa<mlir::arith::RemSIOp>(def))
          return constant(a % b);
        return constant(a / b);
      }
    }
    if (mlir::isa<mlir::arith::MulIOp>(def)) {
      if ((lc && lhs->constant == 0) || (rc && rhs->constant == 1))
        return lhs;
      if ((rc && rhs->constant == 0) || (lc && lhs->constant == 1))
        return rhs;
    }
    if (mlir::isa<mlir::arith::AddIOp>(def)) {
      if (lc && lhs->constant == 0)
        return rhs;
      if (rc && rhs->constant == 0)
        return lhs;
    }
    if (rc && rhs->constant != 0 && lc && lhs->constant == 0 &&
        mlir::isa<mlir::arith::DivSIOp, mlir::arith::DivUIOp,
                  mlir::arith::CeilDivSIOp, mlir::arith::FloorDivSIOp>(def))
      return lhs;
    if (rc && rhs->constant == 1 &&
        mlir::isa<mlir::arith::DivSIOp, mlir::arith::DivUIOp,
                  mlir::arith::CeilDivSIOp, mlir::arith::FloorDivSIOp>(def))
      return lhs;
    Term &t = arena.emplace_back();
    t.kind = Term::Op;
    t.op = name;
    t.operands = {lhs, rhs};
    return substitute(&t);
  }

  // Decides `x == c` / `x != c` from constants and assumptions; otherwise
  // records the comparison for the caller to split on.
  std::optional<bool> decide(mlir::Value condition) {
    auto cmp = condition.getDefiningOp<mlir::arith::CmpIOp>();
    if (!cmp || (cmp.getPredicate() != mlir::arith::CmpIPredicate::eq &&
                 cmp.getPredicate() != mlir::arith::CmpIPredicate::ne))
      return std::nullopt;
    bool negate = cmp.getPredicate() == mlir::arith::CmpIPredicate::ne;
    const Term *lhs = scalar(cmp.getLhs());
    if (!lhs)
      return std::nullopt;
    const Term *rhs = scalar(cmp.getRhs());
    if (!rhs)
      return std::nullopt;
    if (lhs->kind == Term::Const && rhs->kind != Term::Const)
      std::swap(lhs, rhs);
    std::optional<bool> equal;
    if (lhs->kind == Term::Const && rhs->kind == Term::Const) {
      equal = lhs->constant == rhs->constant;
    } else if (rhs->kind == Term::Const) {
      for (const Assumption &a : assumed) {
        if (!sameTerm(lhs, a.subject))
          continue;
        if (a.equal)
          equal = a.constant == rhs->constant;
        else if (a.constant == rhs->constant)
          equal = false;
      }
      if (!equal && !undecided)
        undecided = Assumption{lhs, rhs->constant, true};
    } else if (sameTerm(lhs, rhs)) {
      equal = true;
    }
    if (!equal)
      return std::nullopt;
    return *equal != negate;
  }
};

constexpr int kMaxCaseSplits = 4;

// Two extents of operands of one broadcasting op that are distinct constants
// above 1 cannot broadcast against each other, so that case never executes. A
// 0 extent is excluded: the runtime's elementwise op treats an empty operand
// as an identity rather than reporting an error, so the case can run.
bool incompatibleBroadcast(const Term *l, const Term *r) {
  return l->kind == Term::Const && r->kind == Term::Const && l->constant > 1 &&
         r->constant > 1 && l->constant != r->constant;
}

bool symbolicExtentsMatch(std::deque<Term> &arena, mlir::Value lhs,
                          int64_t lhsDim, mlir::Value rhs, int64_t rhsDim,
                          llvm::SmallVectorImpl<Assumption> &assumed,
                          int splits, bool broadcastOperands) {
  TermEvaluator eval(arena, assumed);
  const Term *l = eval.extent(lhs, lhsDim);
  const Term *r = l ? eval.extent(rhs, rhsDim) : nullptr;
  if (l && r)
    return sameTerm(l, r) || (broadcastOperands && incompatibleBroadcast(l, r));
  if (!eval.undecided || splits == 0)
    return false;
  Assumption split = *eval.undecided;
  for (bool equal : {true, false}) {
    split.equal = equal;
    assumed.push_back(split);
    bool proven = symbolicExtentsMatch(arena, lhs, lhsDim, rhs, rhsDim, assumed,
                                       splits - 1, broadcastOperands);
    assumed.pop_back();
    if (!proven)
      return false;
  }
  return true;
}

bool sameExtent(mlir::Value lhs, int64_t lhsDim, mlir::Value rhs,
                int64_t rhsDim, int depth, bool broadcastOperands = false) {
  auto left = traceExtents(lhs, lhsDim);
  auto right = traceExtents(rhs, rhsDim);
  for (const auto &l : left)
    for (const auto &r : right)
      if (l == r)
        return true;
  for (const auto &l : left)
    for (const auto &r : right)
      if (reshapeExtentsMatch(l, r, depth))
        return true;
  std::deque<Term> arena;
  llvm::SmallVector<Assumption> assumed;
  return symbolicExtentsMatch(arena, lhs, lhsDim, rhs, rhsDim, assumed,
                              kMaxCaseSplits, broadcastOperands);
}

// True when each dynamic axis has a common, proven runtime extent. Static
// axes are settled by type equality; equal type spelling alone proves no
// equality between independent dynamic arguments.
bool sameShape(mlir::Value lhs, mlir::Value rhs, int depth,
               bool broadcastOperands) {
  auto lhsType = mlir::dyn_cast<mlir::RankedTensorType>(lhs.getType());
  auto rhsType = mlir::dyn_cast<mlir::RankedTensorType>(rhs.getType());
  if (!lhsType || !rhsType || lhsType.getShape() != rhsType.getShape())
    return false;
  for (int64_t dim : llvm::seq<int64_t>(0, lhsType.getRank()))
    if (lhsType.isDynamicDim(static_cast<unsigned>(dim)) &&
        !sameExtent(lhs, dim, rhs, dim, depth, broadcastOperands))
      return false;
  return true;
}

} // namespace

bool sameRuntimeExtent(mlir::Value lhs, int64_t lhsDim, mlir::Value rhs,
                       int64_t rhsDim) {
  return sameExtent(lhs, lhsDim, rhs, rhsDim, kMaxReshapeDepth);
}

bool sameRuntimeShape(mlir::Value lhs, mlir::Value rhs) {
  if (lhs.getType() != rhs.getType())
    return false;
  return sameShape(lhs, rhs, kMaxReshapeDepth);
}

bool cannotBroadcast(mlir::Value lhs, mlir::Value rhs) {
  if (lhs.getType() != rhs.getType())
    return false;
  return sameShape(lhs, rhs, kMaxReshapeDepth, /*broadcastOperands=*/true);
}

bool sizeIsExtent(mlir::OpFoldResult size, mlir::Value value, int64_t dim) {
  std::optional<Extent> declared = shapeSizeExtent(size);
  if (!declared)
    return false;
  llvm::SmallVector<Extent> lhs =
      declared->isStatic || declared->dim == -1
          ? llvm::SmallVector<Extent>{*declared}
          : traceExtents(declared->value, declared->dim);
  // The traced anchors describe the tensor dimension alone; the declared
  // size is that dimension plus the peeled constant.
  if (!declared->isStatic && declared->dim != -1)
    for (auto &l : lhs)
      if (!addOffset(l.offset, declared->offset))
        return false;
  for (const auto &l : lhs)
    for (const auto &r : traceExtents(value, dim))
      if (l == r)
        return true;
  return false;
}

} // namespace fusion_transform
} // namespace hip

/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- ResolveIfResultDims.cpp - Size dynamic hip.if outputs on the host --===//
//
// `onnx-if-outline` sizes each `?` dimension of a hip.if o_init with a
// `hip.if_result_dim` placeholder, because the branch bodies are still ONNX
// and their output sizes are unknown there. Once the bodies are lowered, each
// dynamic output size is host arithmetic on the branch arguments: DPS results
// take their init's size, `tensor.empty` carries its sizes, and those sizes
// are `tensor.dim` of earlier values plus index math.
//
// This pass replaces every placeholder with that arithmetic. For each branch
// it walks back from the returned value to the branch arguments, rebuilds the
// expression in the caller on the hip.if captures, and selects between the
// then and else sizes on the hip.if condition:
//
//   %d = hip.if_result_dim(%c) captures(%ids, %past : ...)
//            then @then else @else {result_index = 1, dim = 2}
// becomes, when @then returns concat(past, new) and @else returns new:
//   %p    = tensor.dim %past, %c2
//   %s    = tensor.dim %ids, %c1
//   %then = arith.addi %p, %s
//   %d    = arith.select %c, %then, %s
//
// A size that depends on tensor data (e.g. NonZero) has no such expression
// and is reported as an error naming the If output.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipConstantData.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallBitVector.h"

#define DEBUG_TYPE "hip-resolve-if-result-dims"

namespace mlir {
namespace hip {
#define GEN_PASS_DEF_RESOLVEIFRESULTDIMSPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

constexpr unsigned kMaxDepth = 512;
// A Gather with a host-computed index is rebuilt as one select per data
// element, so only shape-sized data takes that path.
constexpr int64_t kMaxSelectedGatherElements = 16;
// Reading a file- or memory-backed carrier interns a copy of its data in the
// context for the rest of the compile, so only shape-sized ones are read.
constexpr int64_t kMaxExternalCarrierElements = 4096;

/// Rebuilds sizes of values in one branch function as caller-side host
/// arithmetic on the hip.if captures. Branch argument 0 is the context;
/// argument i > 0 is capture i - 1.
class BranchDimResolver {
public:
  BranchDimResolver(OpBuilder &callerBuilder, func::FuncOp branch,
                    ValueRange captures, bool allowMemorySources)
      : b(callerBuilder), branch(branch), captures(captures),
        allowMemorySources(allowMemorySources) {}

  FailureOr<Value> dim(Value t, int64_t d, unsigned depth = 0) {
    if (depth > kMaxDepth)
      return failure();
    // Links that pass a size through unchanged are followed in a loop rather
    // than by recursion, so a long shape-preserving chain (e.g. many
    // elementwise ops) does not spend the depth budget.
    while (true) {
      auto ty = dyn_cast<RankedTensorType>(t.getType());
      if (!ty || d < 0 || d >= ty.getRank())
        return failure();
      if (!ty.isDynamicDim(d))
        return constant(ty.getDimSize(d));
      if (!inBranch(t))
        return b.createOrFold<tensor::DimOp>(branch.getLoc(), t, d);
      std::optional<std::pair<Value, int64_t>> next = forwardDim(t, d);
      if (!next)
        break;
      std::tie(t, d) = *next;
    }

    auto key = std::make_pair(t, d);
    if (auto it = dims.find(key); it != dims.end())
      return it->second;
    if (failedBefore(failedDims, key, depth))
      return failure();
    FailureOr<Value> v = computeDim(t, d, depth);
    if (succeeded(v)) {
      dims[key] = *v;
    } else {
      failedDims[key] = depth;
      if (!blocker)
        blocker = t.getDefiningOp();
    }
    return v;
  }

  /// Deepest op whose size could not be rebuilt, for the diagnostic.
  Operation *blocker = nullptr;

private:
  /// The value and dim whose size dim `d` of `t` equals, when the op that
  /// defines `t` passes that size through unchanged: a cast, a DPS result
  /// (its init's size), or a `tensor.empty` sized by a constant-index
  /// `tensor.dim`.
  static std::optional<std::pair<Value, int64_t>> forwardDim(Value t,
                                                             int64_t d) {
    auto res = dyn_cast<OpResult>(t);
    if (!res)
      return std::nullopt;
    Operation *def = res.getOwner();
    if (auto castOp = dyn_cast<tensor::CastOp>(def))
      return std::make_pair(castOp.getSource(), d);
    if (auto dps = dyn_cast<DestinationStyleOpInterface>(def))
      if (dps.hasPureTensorSemantics())
        return std::make_pair(dps.getTiedOpOperand(res)->get(), d);
    if (auto empty = dyn_cast<tensor::EmptyOp>(def))
      if (auto dimOp = empty.getDynamicSize(d).getDefiningOp<tensor::DimOp>())
        if (std::optional<int64_t> idx = dimOp.getConstantIndex())
          return std::make_pair(dimOp.getSource(), *idx);
    return std::nullopt;
  }

  /// Values outside the branch are caller values that dominate the hip.if
  /// (they reach it as captures), so the rebuilt arithmetic uses them as is.
  bool inBranch(Value v) {
    Region *region = v.getParentRegion();
    return region && branch->isAncestor(region->getParentOp());
  }

  /// Resolutions that failed are cached with the depth they failed at, so a
  /// value shared by both operands of an op is not re-traversed per use. A
  /// failure at depth d also holds deeper, where less budget remains; a
  /// shallower visit retries in case the depth limit caused it.
  template <typename Key>
  static bool failedBefore(const llvm::DenseMap<Key, unsigned> &failed,
                           const Key &key, unsigned depth) {
    auto it = failed.find(key);
    return it != failed.end() && it->second <= depth;
  }

  Value constant(int64_t v) {
    return arith::ConstantIndexOp::create(b, branch.getLoc(), v);
  }

  FailureOr<Value> capture(BlockArgument arg) {
    if (arg.getOwner() != &branch.getBody().front() || arg.getArgNumber() == 0)
      return failure();
    unsigned idx = arg.getArgNumber() - 1;
    if (idx >= captures.size())
      return failure();
    return captures[idx];
  }

  FailureOr<Value> computeDim(Value t, int64_t d, unsigned depth) {
    Location loc = branch.getLoc();
    if (auto arg = dyn_cast<BlockArgument>(t)) {
      FailureOr<Value> outer = capture(arg);
      if (failed(outer))
        return failure();
      return b.createOrFold<tensor::DimOp>(loc, *outer, d);
    }

    auto res = cast<OpResult>(t);
    Operation *def = res.getOwner();

    if (auto empty = dyn_cast<tensor::EmptyOp>(def))
      return scalar(empty.getDynamicSize(d), depth + 1);
    if (auto reshape = dyn_cast<tensor::ReshapeOp>(def)) {
      FailureOr<Value> e = element(reshape.getShape(), d, depth + 1);
      if (failed(e))
        return failure();
      return castIndex(*e, b.getIndexType());
    }

    // Upstream tensor ops (expand_shape, collapse_shape, extract_slice, pad,
    // concat, ...) reify their sizes next to the op; rebuild from those.
    if (auto reify = dyn_cast<ReifyRankedShapedTypeOpInterface>(def)) {
      OpBuilder inner(def);
      ReifiedRankedShapedTypeDims reified;
      if (failed(reify.reifyResultShapes(inner, reified)))
        return failure();
      OpFoldResult ofr = reified[res.getResultNumber()][d];
      if (std::optional<int64_t> c = getConstantIntValue(ofr))
        return constant(*c);
      return scalar(cast<Value>(ofr), depth + 1);
    }
    return failure();
  }

  /// Clone the scalar (index / integer) computation of `s` into the caller.
  FailureOr<Value> scalar(Value s, unsigned depth) {
    if (depth > kMaxDepth)
      return failure();
    if (!inBranch(s))
      return s;
    if (auto it = scalars.find(s); it != scalars.end())
      return it->second;
    if (failedBefore(failedScalars, s, depth))
      return failure();
    FailureOr<Value> v = computeScalar(s, depth);
    if (succeeded(v)) {
      scalars[s] = *v;
    } else {
      failedScalars[s] = depth;
      if (!blocker)
        blocker = s.getDefiningOp();
    }
    return v;
  }

  FailureOr<Value> computeScalar(Value s, unsigned depth) {
    if (auto arg = dyn_cast<BlockArgument>(s)) {
      FailureOr<Value> outer = capture(arg);
      if (failed(outer) || outer->getType() != s.getType())
        return failure();
      return outer;
    }

    Operation *def = s.getDefiningOp();
    if (auto dimOp = dyn_cast<tensor::DimOp>(def)) {
      std::optional<int64_t> idx = dimOp.getConstantIndex();
      if (!idx)
        return failure();
      return dim(dimOp.getSource(), *idx, depth + 1);
    }

    // A shape value read from a small integer tensor: an extract with
    // constant indices, or a readback the EP would otherwise sync on.
    if (auto extract = dyn_cast<tensor::ExtractOp>(def)) {
      Value src = extract.getTensor();
      auto srcTy = cast<RankedTensorType>(src.getType());
      if (!srcTy.hasStaticShape())
        return failure();
      int64_t linear = 0;
      for (auto [i, size] : llvm::zip(extract.getIndices(), srcTy.getShape())) {
        std::optional<int64_t> c = getConstantIntValue(i);
        if (!c)
          return failure();
        linear = linear * size + *c;
      }
      FailureOr<Value> e = element(src, linear, depth + 1);
      if (failed(e))
        return failure();
      return castIndex(*e, s.getType());
    }
    if (auto readback = dyn_cast<ReadbackScalarOp>(def)) {
      FailureOr<Value> e = element(readback.getScalar(), 0, depth + 1);
      if (failed(e))
        return failure();
      return castIndex(*e, s.getType());
    }

    Dialect *dialect = def->getDialect();
    bool hostScalarOp = dialect &&
                        (isa<arith::ArithDialect>(dialect) ||
                         dialect->getNamespace() == "affine") &&
                        def->getNumRegions() == 0 && isMemoryEffectFree(def);
    if (!hostScalarOp)
      return failure();

    IRMapping mapping;
    for (Value operand : def->getOperands()) {
      if (!operand.getType().isIntOrIndexOrFloat())
        return failure();
      FailureOr<Value> mapped = scalar(operand, depth + 1);
      if (failed(mapped))
        return failure();
      mapping.map(operand, *mapped);
    }
    // Both branches' sizes are computed whichever branch runs, so a divisor
    // that is zero only on the untaken branch must not trap on the host, and
    // neither may a signed INT_MIN / -1.
    bool isSignedDivision = isa<arith::DivSIOp, arith::CeilDivSIOp,
                                arith::FloorDivSIOp, arith::RemSIOp>(def);
    bool isDivision =
        isSignedDivision ||
        isa<arith::DivUIOp, arith::CeilDivUIOp, arith::RemUIOp>(def);
    Value byMinusOne;
    Value isMinusOne;
    if (isDivision) {
      Value lhs = mapping.lookup(def->getOperand(0));
      Value divisor = mapping.lookup(def->getOperand(1));
      std::optional<int64_t> known = getConstantIntValue(divisor);
      if (!known || *known == 0 || (isSignedDivision && *known == -1)) {
        Location loc = def->getLoc();
        Type ty = divisor.getType();
        Value zero = arith::ConstantOp::create(b, loc, b.getZeroAttr(ty));
        Value one = arith::ConstantOp::create(b, loc, b.getIntegerAttr(ty, 1));
        Value unsafe = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq,
                                             divisor, zero);
        if (isSignedDivision) {
          Value minusOne =
              arith::ConstantOp::create(b, loc, b.getIntegerAttr(ty, -1));
          isMinusOne = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq,
                                             divisor, minusOne);
          unsafe = arith::OrIOp::create(b, loc, unsafe, isMinusOne);
          // x / -1 is -x (wrapping at INT_MIN), and x % -1 is 0.
          byMinusOne =
              isa<arith::RemSIOp>(def)
                  ? zero
                  : arith::SubIOp::create(b, loc, zero, lhs).getResult();
        }
        mapping.map(
            def->getOperand(1),
            arith::SelectOp::create(b, loc, unsafe, one, divisor).getResult());
      }
    }
    Operation *clone = b.clone(*def, mapping);
    Value result = clone->getResult(cast<OpResult>(s).getResultNumber());
    if (isMinusOne)
      result = arith::SelectOp::create(b, def->getLoc(), isMinusOne, byMinusOne,
                                       result)
                   .getResult();
    return result;
  }

  /// 1 if `index` value `v` is non-zero, else 0.
  Value asBool(Value v) {
    Location loc = branch.getLoc();
    Value nonZero =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne, v, constant(0));
    return arith::SelectOp::create(b, loc, nonZero, constant(1), constant(0))
        .getResult();
  }

  /// `index` value `v` as a `hip.cast` to integer type `ty` leaves it:
  /// truncated to the width of `ty`, then sign- or zero-extended back.
  Value wrapToElement(Value v, IntegerType ty) {
    unsigned width = ty.getWidth();
    if (width == 1)
      return asBool(v);
    if (width >= 64)
      return v;
    Location loc = branch.getLoc();
    Value narrow =
        b.createOrFold<arith::IndexCastOp>(loc, b.getIntegerType(width), v);
    if (ty.isUnsigned())
      return b.createOrFold<arith::IndexCastUIOp>(loc, b.getIndexType(),
                                                  narrow);
    return b.createOrFold<arith::IndexCastOp>(loc, b.getIndexType(), narrow);
  }

  /// The integer `v` folds to. Rebuilt scalars are cloned without folding, so
  /// a constant can arrive as arith on constants (a cast chain, a
  /// `from_elements` of `trunci(addi(...))`); each op's own folder evaluates
  /// it at the op's width. Successful folds are memoized so a shared
  /// subexpression is evaluated once rather than once per use.
  std::optional<APInt> foldedConstant(Value v, unsigned depth) {
    APInt c;
    if (matchPattern(v, m_ConstantInt(&c)))
      return c;
    if (auto it = folds.find(v); it != folds.end())
      return it->second;
    std::optional<APInt> result = computeFoldedConstant(v, depth);
    if (result)
      folds[v] = *result;
    return result;
  }

  std::optional<APInt> computeFoldedConstant(Value v, unsigned depth) {
    Operation *def = v.getDefiningOp();
    if (!def || depth > kMaxDepth || def->getNumResults() != 1 ||
        !isa<arith::ArithDialect>(def->getDialect()))
      return std::nullopt;
    SmallVector<Attribute> operands;
    for (Value operand : def->getOperands()) {
      std::optional<APInt> o = foldedConstant(operand, depth + 1);
      if (!o || !operand.getType().isIntOrIndex())
        return std::nullopt;
      operands.push_back(IntegerAttr::get(operand.getType(), *o));
    }
    SmallVector<OpFoldResult> folded;
    if (failed(def->fold(operands, folded)) || folded.size() != 1)
      return std::nullopt;
    if (auto value = dyn_cast<Value>(folded[0]))
      return foldedConstant(value, depth + 1);
    if (auto attr = dyn_cast<IntegerAttr>(cast<Attribute>(folded[0])))
      return attr.getValue();
    return std::nullopt;
  }

  /// `v` relabeled as the same-width integer type `ty`. Folding drops a
  /// cast that undoes another.
  Value bridge(Value v, Type ty) {
    SmallVector<Value, 1> results;
    b.createOrFold<UnrealizedConversionCastOp>(results, branch.getLoc(),
                                               TypeRange{ty}, ValueRange{v});
    return results.front();
  }

  /// `index` value `v` as the integer or index type `ty`. arith takes only
  /// signless integers, so a signed or unsigned scalar (a `ui8` readback of
  /// a reshaped predicate) crosses through a same-width signless value, as
  /// in IfOutline; HipToLLVM reconciles the casts.
  FailureOr<Value> castIndex(Value v, Type ty) {
    if (v.getType() == ty)
      return v;
    Location loc = branch.getLoc();
    if (auto from = dyn_cast<IntegerType>(v.getType());
        from && !from.isSignless()) {
      Value signless = bridge(v, b.getIntegerType(from.getWidth()));
      // An unsigned value keeps its high bit as magnitude.
      Value index = from.isUnsigned() ? b.createOrFold<arith::IndexCastUIOp>(
                                            loc, b.getIndexType(), signless)
                                      : b.createOrFold<arith::IndexCastOp>(
                                            loc, b.getIndexType(), signless);
      return castIndex(index, ty);
    }
    if (auto to = dyn_cast<IntegerType>(ty); to && !to.isSignless()) {
      FailureOr<Value> signless = castIndex(v, b.getIntegerType(to.getWidth()));
      if (failed(signless))
        return failure();
      return bridge(*signless, ty);
    }
    if (!ty.isIndex() && !ty.isSignlessInteger())
      return failure();
    // A bool is 0/1 (as in the dense-constant path), not 0/-1.
    if (v.getType().isInteger(1))
      return b.createOrFold<arith::IndexCastUIOp>(loc, ty, v);
    return b.createOrFold<arith::IndexCastOp>(loc, ty, v);
  }

  /// Element `idx` (row-major) of a small static integer shape tensor, as a
  /// caller-side `index` value. Covers the spellings ONNX shape arithmetic
  /// takes after conversion: constants, `from_elements` of dims, reshapes,
  /// `insert_slice` chains from Concat, and elementwise hip integer ops.
  FailureOr<Value> element(Value t, int64_t idx, unsigned depth) {
    auto ty = dyn_cast<RankedTensorType>(t.getType());
    if (!ty || !ty.hasStaticShape() || !isa<IntegerType>(ty.getElementType()) ||
        idx < 0 || idx >= ty.getNumElements() || depth > kMaxDepth)
      return failure();
    auto key = std::make_pair(t, idx);
    if (auto it = elements.find(key); it != elements.end())
      return it->second;
    if (failedBefore(failedElements, key, depth))
      return failure();
    FailureOr<Value> v = computeElement(t, ty, idx, depth);
    if (succeeded(v)) {
      elements[key] = *v;
    } else {
      failedElements[key] = depth;
      if (!blocker)
        blocker = t.getDefiningOp();
    }
    return v;
  }

  FailureOr<Value> computeElement(Value t, RankedTensorType ty, int64_t idx,
                                  unsigned depth) {
    // A shape tensor computed before the If and captured: evaluate the
    // caller's value instead.
    if (auto arg = dyn_cast<BlockArgument>(t)) {
      FailureOr<Value> outer = capture(arg);
      if (failed(outer) || !inBranch(t))
        return failure();
      return element(*outer, idx, depth + 1);
    }
    Operation *def = t.getDefiningOp();
    Location loc = branch.getLoc();

    DenseElementsAttr dense;
    if (auto cst = dyn_cast<arith::ConstantOp>(def)) {
      dense = dyn_cast<DenseElementsAttr>(cst.getValue());
    } else if (auto carrier = dyn_cast<ConstantOp>(def)) {
      // Inline or file-backed; an external initializer keeps its file range.
      // A memory-backed initializer is read only on the trusted path.
      dense = carrierData(carrier, ty);
      if (!dense)
        return failure();
    }
    if (dense) {
      auto intTy = dyn_cast<IntegerType>(dense.getElementType());
      if (!intTy)
        return failure();
      APInt v = dense.isSplat() ? dense.getSplatValue<APInt>()
                                : *(dense.value_begin<APInt>() + idx);
      // A bool is 0/1, and an unsigned value keeps its high bit as magnitude.
      if (intTy.isUnsigned() || intTy.getWidth() == 1) {
        if (v.getActiveBits() > 63)
          return failure();
        return constant(static_cast<int64_t>(v.getZExtValue()));
      }
      return constant(v.getSExtValue());
    }

    if (auto from = dyn_cast<tensor::FromElementsOp>(def)) {
      Value elem = from.getElements()[idx];
      // A narrower cast truncates; the clone below keeps that.
      if (auto cast = elem.getDefiningOp<arith::IndexCastOp>())
        if (cast.getIn().getType().isIndex() &&
            ty.getElementType().getIntOrFloatBitWidth() >= 64)
          return scalar(cast.getIn(), depth + 1);
      FailureOr<Value> v = scalar(elem, depth + 1);
      if (failed(v))
        return failure();
      return castIndex(*v, b.getIndexType());
    }

    if (isa<tensor::CastOp, tensor::ExpandShapeOp, tensor::CollapseShapeOp,
            tensor::ReshapeOp>(def))
      return element(def->getOperand(0), idx, depth + 1);

    // Concat lowers to insert_slice chains; the element comes from the
    // source when it falls inside the inserted box, else from the dest.
    if (auto insert = dyn_cast<tensor::InsertSliceOp>(def)) {
      SmallVector<int64_t> pos(ty.getRank());
      int64_t rem = idx;
      for (int64_t d = ty.getRank() - 1; d >= 0; --d) {
        pos[d] = rem % ty.getDimSize(d);
        rem /= ty.getDimSize(d);
      }
      auto srcTy = dyn_cast<RankedTensorType>(insert.getSourceType());
      if (!srcTy || !srcTy.hasStaticShape() || srcTy.getRank() != ty.getRank())
        return failure();
      bool inside = true;
      int64_t srcLinear = 0;
      for (int64_t d = 0; d < ty.getRank(); ++d) {
        std::optional<int64_t> off =
            getConstantIntValue(insert.getMixedOffsets()[d]);
        std::optional<int64_t> stride =
            getConstantIntValue(insert.getMixedStrides()[d]);
        if (!off || stride != std::optional<int64_t>(1))
          return failure();
        int64_t rel = pos[d] - *off;
        if (rel < 0 || rel >= srcTy.getDimSize(d))
          inside = false;
        srcLinear = srcLinear * srcTy.getDimSize(d) + rel;
      }
      if (inside)
        return element(insert.getSource(), srcLinear, depth + 1);
      return element(insert.getDest(), idx, depth + 1);
    }

    if (auto slice = dyn_cast<tensor::ExtractSliceOp>(def)) {
      auto srcTy = dyn_cast<RankedTensorType>(slice.getSourceType());
      if (!srcTy || !srcTy.hasStaticShape())
        return failure();
      llvm::SmallBitVector dropped = slice.getDroppedDims();
      SmallVector<int64_t> pos(ty.getRank());
      int64_t rem = idx;
      for (int64_t d = ty.getRank() - 1; d >= 0; --d) {
        pos[d] = rem % ty.getDimSize(d);
        rem /= ty.getDimSize(d);
      }
      int64_t srcLinear = 0;
      unsigned resultDim = 0;
      for (int64_t d = 0; d < srcTy.getRank(); ++d) {
        std::optional<int64_t> off =
            getConstantIntValue(slice.getMixedOffsets()[d]);
        std::optional<int64_t> stride =
            getConstantIntValue(slice.getMixedStrides()[d]);
        if (!off || !stride || *stride < 1)
          return failure();
        int64_t p = *off + (dropped.test(d) ? 0 : pos[resultDim++] * *stride);
        if (p < 0 || p >= srcTy.getDimSize(d))
          return failure();
        srcLinear = srcLinear * srcTy.getDimSize(d) + p;
      }
      return element(slice.getSource(), srcLinear, depth + 1);
    }

    auto dps = dyn_cast<DestinationStyleOpInterface>(def);
    if (!dps || !isa<HipDialect>(def->getDialect()))
      return failure();
    SmallVector<Value> ins;
    for (Value in : dps.getDpsInputs())
      if (isa<RankedTensorType>(in.getType()))
        ins.push_back(in);

    // Operands broadcast to the result shape as in ONNX: right-aligned, with
    // a size-1 dimension repeating its single element.
    auto operandElement = [&](Value operand) -> FailureOr<Value> {
      auto opTy = dyn_cast<RankedTensorType>(operand.getType());
      if (!opTy || !opTy.hasStaticShape() || !ty.hasStaticShape())
        return failure();
      if (opTy.getNumElements() == 1)
        return element(operand, 0, depth + 1);
      if (opTy.getShape() == ty.getShape())
        return element(operand, idx, depth + 1);
      int64_t lead = ty.getRank() - opTy.getRank();
      if (lead < 0)
        return failure();
      SmallVector<int64_t> pos(ty.getRank());
      int64_t rem = idx;
      for (int64_t d = ty.getRank() - 1; d >= 0; --d) {
        pos[d] = rem % ty.getDimSize(d);
        rem /= ty.getDimSize(d);
      }
      int64_t opLinear = 0;
      for (int64_t d = 0; d < opTy.getRank(); ++d) {
        int64_t size = opTy.getDimSize(d);
        if (size != 1 && size != ty.getDimSize(lead + d))
          return failure();
        opLinear = opLinear * size + (size == 1 ? 0 : pos[lead + d]);
      }
      return element(operand, opLinear, depth + 1);
    };

    // Arithmetic is rebuilt at index width; the branch computes it at the
    // element width, so results wrap back to that width as the branch's do.
    auto elemTy = cast<IntegerType>(ty.getElementType());

    if (isa<CastOp, NegOp>(def) && ins.size() == 1) {
      FailureOr<Value> x = operandElement(ins[0]);
      if (failed(x))
        return failure();
      if (isa<NegOp>(def))
        return wrapToElement(
            b.createOrFold<arith::SubIOp>(loc, constant(0), *x), elemTy);
      // A bool source is carried as zero / non-zero; as an integer it is 0/1.
      auto srcTy = cast<RankedTensorType>(ins[0].getType());
      Value v = *x;
      if (srcTy.getElementType().isInteger(1))
        v = asBool(v);
      if (cast<CastOp>(def).getTo() == 9)
        return asBool(v);
      return wrapToElement(v, elemTy);
    }

    if (isa<AddOp, SubOp, MulOp, DivOp, MaxOp, MinOp>(def) && ins.size() == 2) {
      FailureOr<Value> l = operandElement(ins[0]);
      FailureOr<Value> r = operandElement(ins[1]);
      if (failed(l) || failed(r))
        return failure();
      if (isa<AddOp>(def))
        return wrapToElement(b.createOrFold<arith::AddIOp>(loc, *l, *r),
                             elemTy);
      if (isa<SubOp>(def))
        return wrapToElement(b.createOrFold<arith::SubIOp>(loc, *l, *r),
                             elemTy);
      if (isa<MulOp>(def))
        return wrapToElement(b.createOrFold<arith::MulIOp>(loc, *l, *r),
                             elemTy);
      if (isa<DivOp>(def)) {
        // As in computeScalar: the untaken branch's divisor may be zero, and
        // an i64 INT_MIN / -1 must not trap on the host.
        Value divisor = *r;
        std::optional<int64_t> known = getConstantIntValue(divisor);
        if (known && *known != 0 && *known != -1)
          return wrapToElement(b.createOrFold<arith::DivSIOp>(loc, *l, divisor),
                               elemTy);
        Value isZero = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq,
                                             divisor, constant(0));
        Value isMinusOne = arith::CmpIOp::create(
            b, loc, arith::CmpIPredicate::eq, divisor, constant(-1));
        Value unsafe = arith::OrIOp::create(b, loc, isZero, isMinusOne);
        divisor = arith::SelectOp::create(b, loc, unsafe, constant(1), divisor)
                      .getResult();
        // Unsigned operands are already non-negative here, so a signed
        // divide matches; x / -1 is -x, which wraps at INT_MIN as the
        // branch's divide does.
        Value quotient = arith::DivSIOp::create(b, loc, *l, divisor);
        Value negated = arith::SubIOp::create(b, loc, constant(0), *l);
        return wrapToElement(
            arith::SelectOp::create(b, loc, isMinusOne, negated, quotient)
                .getResult(),
            elemTy);
      }
      if (isa<MaxOp>(def))
        return b.createOrFold<arith::MaxSIOp>(loc, *l, *r);
      return b.createOrFold<arith::MinSIOp>(loc, *l, *r);
    }

    // Reshape's "0 copies the input dim": Where(Equal(shape, 0), dims, shape).
    // Booleans are carried as index 0 / non-zero.
    if (isa<EqualOp>(def) && ins.size() == 2) {
      FailureOr<Value> l = operandElement(ins[0]);
      FailureOr<Value> r = operandElement(ins[1]);
      if (failed(l) || failed(r))
        return failure();
      Value eq =
          arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, *l, *r);
      return arith::SelectOp::create(b, loc, eq, constant(1), constant(0))
          .getResult();
    }
    if (isa<WhereOp>(def) && ins.size() == 3) {
      FailureOr<Value> c = operandElement(ins[0]);
      FailureOr<Value> x = operandElement(ins[1]);
      FailureOr<Value> y = operandElement(ins[2]);
      if (failed(c) || failed(x) || failed(y))
        return failure();
      Value pick = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne, *c,
                                         constant(0));
      return arith::SelectOp::create(b, loc, pick, *x, *y).getResult();
    }

    // Gather(Shape(x), k): 1-D data along axis 0. A constant index picks one
    // element; a host-computed one selects among all of them.
    if (isa<GatherOp>(def) && ins.size() == 2) {
      auto dataTy = dyn_cast<RankedTensorType>(ins[0].getType());
      if (!dataTy || dataTy.getRank() != 1 || !dataTy.hasStaticShape())
        return failure();
      if (auto axis = def->getAttrOfType<IntegerAttr>("axis"))
        if (axis.getInt() != 0 && axis.getInt() != -1)
          return failure();
      FailureOr<Value> k = operandElement(ins[1]);
      if (failed(k))
        return failure();
      int64_t n = dataTy.getDimSize(0);
      if (std::optional<APInt> kc = foldedConstant(*k, depth + 1)) {
        if (kc->getSignificantBits() > 64)
          return failure();
        int64_t at = kc->getSExtValue();
        if (at < 0)
          at += n;
        return element(ins[0], at, depth + 1);
      }
      if (n < 1 || n > kMaxSelectedGatherElements)
        return failure();
      Value negative = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt,
                                             *k, constant(0));
      Value at = arith::SelectOp::create(
                     b, loc, negative,
                     b.createOrFold<arith::AddIOp>(loc, *k, constant(n)), *k)
                     .getResult();
      FailureOr<Value> picked = element(ins[0], 0, depth + 1);
      if (failed(picked))
        return failure();
      Value result = *picked;
      for (int64_t i = 1; i < n; ++i) {
        FailureOr<Value> e = element(ins[0], i, depth + 1);
        if (failed(e))
          return failure();
        Value hit = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, at,
                                          constant(i));
        result = arith::SelectOp::create(b, loc, hit, *e, result).getResult();
      }
      return result;
    }
    return failure();
  }

  /// The data of \p carrier, read once per carrier, or null when it cannot be
  /// read or is an external carrier larger than kMaxExternalCarrierElements.
  DenseElementsAttr carrierData(ConstantOp carrier, RankedTensorType ty) {
    auto [it, inserted] = carriers.try_emplace(carrier, DenseElementsAttr());
    if (!inserted)
      return it->second;
    if (carrier.getSourceKind() != ConstantOp::SourceKind::Inline &&
        (!ty.hasStaticShape() ||
         ty.getNumElements() > kMaxExternalCarrierElements))
      return nullptr;
    FailureOr<DenseElementsAttr> data =
        readConstantData(carrier, ty, allowMemorySources);
    if (succeeded(data))
      it->second = *data;
    return it->second;
  }

  OpBuilder &b;
  func::FuncOp branch;
  ValueRange captures;
  bool allowMemorySources;
  llvm::DenseMap<Operation *, DenseElementsAttr> carriers;
  llvm::DenseMap<std::pair<Value, int64_t>, Value> dims;
  llvm::DenseMap<Value, Value> scalars;
  llvm::DenseMap<std::pair<Value, int64_t>, Value> elements;
  llvm::DenseMap<std::pair<Value, int64_t>, unsigned> failedDims;
  llvm::DenseMap<Value, unsigned> failedScalars;
  llvm::DenseMap<std::pair<Value, int64_t>, unsigned> failedElements;
  llvm::DenseMap<Value, APInt> folds;
};

static FailureOr<Value> resolveBranchDim(OpBuilder &b, IfResultDimOp op,
                                         func::FuncOp branch,
                                         bool allowMemorySources) {
  // hip.if_result_dim does not verify that its branch symbols are defined.
  if (branch.isExternal()) {
    op.emitOpError("cannot size If output ")
        << op.getResultIndex() << ": branch " << branch.getName()
        << " is a declaration without a body";
    return failure();
  }
  auto ret = dyn_cast<func::ReturnOp>(branch.getBody().front().getTerminator());
  if (!ret) {
    op.emitOpError("cannot size If output ")
        << op.getResultIndex() << ": branch " << branch.getName()
        << " does not end in func.return";
    return failure();
  }
  unsigned resultIdx = op.getResultIndex();
  if (resultIdx >= ret.getNumOperands()) {
    op.emitOpError("result_index ")
        << resultIdx << " is out of range: branch " << branch.getName()
        << " returns " << ret.getNumOperands() << " values";
    return failure();
  }
  BranchDimResolver resolver(b, branch, op.getCaptures(), allowMemorySources);
  FailureOr<Value> size = resolver.dim(ret.getOperand(resultIdx), op.getDim());
  if (failed(size)) {
    Operation *blocker = resolver.blocker;
    if (blocker && blocker->getName().getDialectNamespace() == "onnx") {
      op.emitOpError("cannot size If output ")
          << op.getResultIndex() << " in " << branch.getName() << ": '"
          << blocker->getName() << "' (" << blocker->getLoc()
          << ") was not converted to the hip dialect";
      return failure();
    }
    std::string stop = "<branch argument>";
    if (blocker) {
      stop.clear();
      llvm::raw_string_ostream os(stop);
      OpPrintingFlags flags;
      flags.elideLargeElementsAttrs(8).skipRegions().useLocalScope();
      blocker->print(os, flags);
      for (Value operand : blocker->getOperands()) {
        if (Operation *producer = operand.getDefiningOp()) {
          os << " <- ";
          producer->print(os, flags);
        }
      }
    }
    op.emitOpError("dim ")
        << op.getDim() << " of If output " << op.getResultIndex()
        << " is not host shape arithmetic on the If inputs in "
        << branch.getName()
        << " (data-dependent output shapes are not supported); size stops "
           "at: "
        << stop;
  }
  return size;
}

struct ResolveIfResultDimsPass
    : public impl::ResolveIfResultDimsPassBase<ResolveIfResultDimsPass> {
  using Base::Base;
  ResolveIfResultDimsPass() = default;
  ResolveIfResultDimsPass(bool allowMemorySources, bool inferShapesFirst)
      : allowMemorySources(allowMemorySources) {
    inferShapes = inferShapesFirst;
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    Base::getDependentDialects(registry);
    createInferShapesPass()->getDependentDialects(registry);
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    bool any = module
                   .walk([](IfResultDimOp) { return WalkResult::interrupt(); })
                   .wasInterrupted();
    if (!any)
      return;
    if (inferShapes) {
      OpPassManager infer(ModuleOp::getOperationName());
      infer.addPass(createInferShapesPass());
      if (failed(runPipeline(infer, module)))
        return signalPassFailure();
    }
    SmallVector<IfResultDimOp> ops;
    module.walk([&](IfResultDimOp op) { ops.push_back(op); });

    bool failedAny = false;
    for (IfResultDimOp op : ops) {
      auto thenFn = module.lookupSymbol<func::FuncOp>(op.getThenFunc());
      auto elseFn = module.lookupSymbol<func::FuncOp>(op.getElseFunc());
      if (!thenFn || !elseFn) {
        op.emitOpError("then/else function not found");
        failedAny = true;
        continue;
      }

      OpBuilder b(op);
      FailureOr<Value> thenSize =
          resolveBranchDim(b, op, thenFn, allowMemorySources);
      FailureOr<Value> elseSize =
          resolveBranchDim(b, op, elseFn, allowMemorySources);
      if (failed(thenSize) || failed(elseSize)) {
        failedAny = true;
        continue;
      }

      Value size = *thenSize == *elseSize
                       ? *thenSize
                       : b.createOrFold<arith::SelectOp>(
                             op.getLoc(), op.getCond(), *thenSize, *elseSize);
      op.replaceAllUsesWith(size);
      op.erase();
    }
    if (failedAny)
      signalPassFailure();
  }

  /// Set only by the in-process production pipeline; see
  /// createResolveIfResultDimsPass(bool).
  bool allowMemorySources = false;
};

} // namespace

std::unique_ptr<Pass> createResolveIfResultDimsPass(bool allowMemorySources,
                                                    bool inferShapes) {
  return std::make_unique<ResolveIfResultDimsPass>(allowMemorySources,
                                                   inferShapes);
}

} // namespace hip
} // namespace mlir

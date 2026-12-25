/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

/// \file
/// Builds dynamic shapes and proves relations between tensor extents.

#include "Conversion/TorchToHip/TorchShape.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/CheckedArithmetic.h"

using namespace mlir;

namespace mlir::hip::pytorch {

namespace {

/// The index value an integer size stands for: the operand of an
/// arith.index_cast(index -> iN), so a size that went through i64 (an
/// aten.size.int) is compared and reused as its tensor.dim. Null if `value` is
/// not such a cast.
Value indexSource(Value value) {
  if (auto cast = value.getDefiningOp<arith::IndexCastOp>())
    if (cast.getIn().getType().isIndex())
      return cast.getIn();
  if (auto cast = value.getDefiningOp<arith::IndexCastUIOp>())
    if (cast.getIn().getType().isIndex())
      return cast.getIn();
  return {};
}

/// A size as proofs compare it: a constant index attribute, an index or
/// integer value, or dim `dim` of a shaped value.
struct SizeRoot {
  OpFoldResult size;
  std::optional<int64_t> dim;

  bool operator==(const SizeRoot &other) const {
    return size == other.size && dim == other.dim;
  }
  std::optional<int64_t> getConstant() const {
    return dim ? std::nullopt : getConstantIntValue(size);
  }
  ValueBoundsConstraintSet::Variable getVariable() const {
    return ValueBoundsConstraintSet::Variable(size, dim);
  }
};

/// One step of chaseRoot: the size `root` passes on, or nullopt if `root` is
/// where it comes from.
std::optional<SizeRoot> chaseStep(const SizeRoot &root) {
  if (root.getConstant())
    return std::nullopt;
  if (!root.dim) {
    auto value = cast<Value>(root.size);
    // A size and its integer or index form are one size: an aten.size.int
    // (index -> i64) and a list element read back as an index (i64 -> index)
    // meet at the same value.
    if (Value source = indexSource(value))
      return SizeRoot{source, std::nullopt};
    if (auto castOp = value.getDefiningOp<arith::IndexCastOp>())
      return SizeRoot{castOp.getIn(), std::nullopt};
    auto dimOp = value.getDefiningOp<tensor::DimOp>();
    std::optional<int64_t> dim =
        dimOp ? dimOp.getConstantIndex() : std::nullopt;
    if (!dim)
      return std::nullopt;
    return SizeRoot{dimOp.getSource(), dim};
  }
  auto shaped = cast<Value>(root.size);
  int64_t dim = *root.dim;
  auto type = cast<ShapedType>(shaped.getType());
  if (!type.isDynamicDim(dim))
    return SizeRoot{
        Builder(shaped.getContext()).getIndexAttr(type.getDimSize(dim)),
        std::nullopt};
  Operation *producer = shaped.getDefiningOp();
  if (!producer)
    return std::nullopt;
  if (auto empty = dyn_cast<tensor::EmptyOp>(producer))
    return SizeRoot{empty.getDynamicSize(dim), std::nullopt};
  if (auto castOp = dyn_cast<tensor::CastOp>(producer))
    return SizeRoot{castOp.getSource(), dim};
  if (auto collapse = dyn_cast<tensor::CollapseShapeOp>(producer)) {
    ReassociationIndices group = collapse.getReassociationIndices()[dim];
    if (group.size() != 1)
      return std::nullopt;
    return SizeRoot{collapse.getSrc(), group.front()};
  }
  if (auto expand = dyn_cast<tensor::ExpandShapeOp>(producer))
    return SizeRoot{expand.getMixedOutputShape()[dim], std::nullopt};
  // A slice dim is its size operand (tensor.dim folds to it, too); a
  // rank-reducing slice is not followed.
  if (auto slice = dyn_cast<tensor::ExtractSliceOp>(producer)) {
    if (slice.getSourceType().getRank() != type.getRank())
      return std::nullopt;
    return SizeRoot{slice.getMixedSizes()[dim], std::nullopt};
  }
  if (auto reshape = dyn_cast<tensor::ReshapeOp>(producer)) {
    auto shape = reshape.getShape().getDefiningOp<tensor::FromElementsOp>();
    if (!shape)
      return std::nullopt;
    return SizeRoot{getAsOpFoldResult(shape.getElements()[dim]), std::nullopt};
  }
  if (auto dps = dyn_cast<DestinationStyleOpInterface>(producer))
    return SizeRoot{dps.getTiedOpOperand(cast<OpResult>(shaped))->get(), dim};
  return std::nullopt;
}

/// A size as a map key: (size, dim or -1).
using RootKey = std::pair<const void *, int64_t>;

RootKey rootKey(const SizeRoot &size) {
  return {static_cast<const void *>(size.size.getOpaqueValue()),
          size.dim.value_or(-1)};
}

/// Roots already found.
using RootCache = DenseMap<RootKey, SizeRoot>;

} // namespace

/// The shape symbols of the active SymbolicShapeScope.
struct SymbolicShapeScope::Facts {
  /// The expression a converted result's origin (chaseRoot without symbols) is
  /// bound to. Every origin is an op result or argument that lives until the
  /// conversion ends, so a key is never reused for another size.
  DenseMap<RootKey, AffineExpr> expressions;
  /// The origin that stands for each expression: the first one looked up.
  DenseMap<AffineExpr, SizeRoot> representatives;
};

namespace {

thread_local SymbolicShapeScope::Facts *activeFacts = nullptr;

/// The expression `origin` is bound to: recorded for a converted result, or
/// kSymbolicShapeArgAttr of a function argument.
std::optional<AffineExpr>
boundExpression(const SymbolicShapeScope::Facts &facts,
                const SizeRoot &origin) {
  if (auto it = facts.expressions.find(rootKey(origin));
      it != facts.expressions.end())
    return it->second;
  if (!origin.dim)
    return std::nullopt;
  auto argument = dyn_cast<BlockArgument>(cast<Value>(origin.size));
  if (!argument || !argument.getOwner()->isEntryBlock())
    return std::nullopt;
  auto function =
      dyn_cast_or_null<FunctionOpInterface>(argument.getOwner()->getParentOp());
  auto type = dyn_cast<RankedTensorType>(argument.getType());
  if (!function || !type)
    return std::nullopt;
  auto shape = function.getArgAttrOfType<AffineMapAttr>(argument.getArgNumber(),
                                                        kSymbolicShapeArgAttr);
  if (!shape || shape.getValue().getNumResults() != type.getRank())
    return std::nullopt;
  return simplifyAffineExpr(shape.getValue().getResult(*origin.dim), 0,
                            shape.getValue().getNumSymbols());
}

/// `origin` with its shape symbol applied: the constant or the representative
/// of the expression it is bound to, or `origin` itself.
SizeRoot applySymbols(const SizeRoot &origin) {
  if (!activeFacts || origin.getConstant())
    return origin;
  std::optional<AffineExpr> expression = boundExpression(*activeFacts, origin);
  if (!expression)
    return origin;
  if (auto constant = dyn_cast<AffineConstantExpr>(*expression))
    return {Builder(origin.size.getContext()).getIndexAttr(constant.getValue()),
            std::nullopt};
  return activeFacts->representatives.try_emplace(*expression, origin)
      .first->second;
}

/// Where a size comes from, following the ops that only pass a size on
/// (chaseStep): tensor.dim, a destination-style result (its init), the
/// tensor.empty that sizes it, tensor.cast, the one-dim groups of
/// collapse_shape and expand_shape, the sizes of tensor.extract_slice, and the
/// shape operand of tensor.reshape (its result dims are those values;
/// ValueBounds has no model for it). Each step is O(1), so sizes chained
/// through a deep graph compare without a ValueBounds walk, whose cost grows
/// with the distance to their common origin. The origin then stands for its
/// shape symbol, if it has one (applySymbols; not with `withSymbols` false).
/// With `cache`, every size on the way is recorded, so repeated chases into
/// the same chain cost O(1).
SizeRoot chaseRoot(SizeRoot root, RootCache *cache = nullptr,
                   bool withSymbols = true) {
  SmallVector<SizeRoot> path;
  while (true) {
    if (cache)
      if (auto it = cache->find(rootKey(root)); it != cache->end()) {
        root = it->second;
        break;
      }
    std::optional<SizeRoot> next = chaseStep(root);
    if (!next)
      break;
    path.push_back(root);
    root = *next;
  }
  if (std::optional<int64_t> constant = root.getConstant())
    root = {Builder(root.size.getContext()).getIndexAttr(*constant),
            std::nullopt};
  else if (withSymbols)
    root = applySymbols(root);
  if (cache) {
    for (const SizeRoot &size : path)
      (*cache)[rootKey(size)] = root;
    (*cache)[rootKey(root)] = root;
  }
  return root;
}

/// chaseRoot of an index or integer size; nullopt for any other value.
std::optional<SizeRoot> rootOf(OpFoldResult size) {
  if (auto value = dyn_cast<Value>(size);
      value && !value.getType().isIntOrIndex())
    return std::nullopt;
  return chaseRoot({size, std::nullopt});
}

/// Values a ValueBounds query may expand. Pass-through chains do not count
/// (boundDelta jumps them with chaseRoot), so this only bounds the size
/// arithmetic itself and keeps an unprovable query from walking the graph.
constexpr int64_t kProofBudget = 64;

/// A constant bound of `lhs - rhs` from a budgeted ValueBounds walk. A value
/// the walk reaches is tied to its chaseRoot by an equality (each hop of the
/// chase is one) instead of being expanded, so arithmetic on sizes that come
/// from deep in the graph stays within the budget.
FailureOr<int64_t> boundDelta(const SizeRoot &lhs, const SizeRoot &rhs,
                              presburger::BoundType type, RootCache &cache,
                              int64_t rhsScale = 1) {
  MLIRContext *context = lhs.size.getContext();
  AffineMap delta = AffineMap::get(2, 0,
                                   getAffineDimExpr(0, context) -
                                       getAffineDimExpr(1, context) * rhsScale);
  ValueBoundsConstraintSet::Variable variable(
      delta, {lhs.getVariable(), rhs.getVariable()});
  int64_t expanded = 0;
  auto stop = [&](Value value, std::optional<int64_t> dim,
                  ValueBoundsConstraintSet &cstr) {
    SizeRoot here{value, dim};
    SizeRoot root = chaseRoot(here, &cache);
    if (!(root == here)) {
      AffineExpr rootExpr = root.dim
                                ? cstr.getExpr(cast<Value>(root.size), root.dim)
                                : cstr.getExpr(root.size);
      if (dim)
        cstr.bound(value)[*dim] == rootExpr;
      else
        cstr.bound(value) == rootExpr;
      return true;
    }
    return ++expanded > kProofBudget;
  };
  ValueBoundsOptions options;
  options.closedUB = true;
  // Roots may be integer sizes (aten.size.int arithmetic); sizes do not
  // overflow.
  options.allowIntegerType = true;
  return ValueBoundsConstraintSet::computeConstantBound(type, variable, stop,
                                                        options);
}

/// Whether `lhs == rhs` (or `lhs <= rhs` with `lessOrEqual`): true or false
/// when decided, failure otherwise.
FailureOr<bool> compareRoots(const SizeRoot &lhs, const SizeRoot &rhs,
                             bool lessOrEqual) {
  if (lhs == rhs)
    return true;
  std::optional<int64_t> lhsConstant = lhs.getConstant();
  std::optional<int64_t> rhsConstant = rhs.getConstant();
  if (lhsConstant && rhsConstant)
    return lessOrEqual ? *lhsConstant <= *rhsConstant
                       : *lhsConstant == *rhsConstant;
  using presburger::BoundType;
  RootCache cache;
  if (!lessOrEqual) {
    FailureOr<int64_t> delta = boundDelta(lhs, rhs, BoundType::EQ, cache);
    if (succeeded(delta))
      return *delta == 0;
  }
  FailureOr<int64_t> upper = boundDelta(lhs, rhs, BoundType::UB, cache);
  if (succeeded(upper) && *upper <= 0)
    return lessOrEqual || *upper < 0 ? FailureOr<bool>(lessOrEqual)
                                     : FailureOr<bool>(failure());
  FailureOr<int64_t> lower = boundDelta(lhs, rhs, BoundType::LB, cache);
  if (succeeded(lower) && *lower > 0)
    return false;
  return failure();
}

/// Why `sizes` cannot size a result of `type`, or an empty string if they can.
std::string validateSizes(RankedTensorType type, ArrayRef<OpFoldResult> sizes) {
  int64_t rank = type.getRank();
  if (!sizes.empty() && static_cast<int64_t>(sizes.size()) != rank)
    return "shape rule gave " + std::to_string(sizes.size()) +
           " sizes for a rank-" + std::to_string(rank) + " result";
  // A constant that contradicts a static extent, or a negative one (an
  // unresolved -1 of a size list), is a broken shape rule, not something to
  // paper over.
  for (auto [dim, size] : llvm::enumerate(sizes)) {
    std::optional<int64_t> constant = getConstantIntValue(size);
    if (!constant)
      continue;
    if (*constant < 0)
      return "result dim " + std::to_string(dim) + " has negative size " +
             std::to_string(*constant);
    if (!type.isDynamicDim(dim) && *constant != type.getDimSize(dim))
      return "result dim " + std::to_string(dim) + " is " +
             std::to_string(type.getDimSize(dim)) +
             " but its shape rule gives " + std::to_string(*constant);
  }
  if (!type.hasStaticShape() && sizes.empty()) {
    int64_t dim = 0;
    while (!type.isDynamicDim(dim))
      ++dim;
    std::string text;
    llvm::raw_string_ostream os(text);
    os << "no shape rule for dynamic result dim " << dim << " of " << type;
    return text;
  }
  return {};
}

} // namespace

//===----------------------------------------------------------------------===//
// Sizes and destinations
//===----------------------------------------------------------------------===//

OpFoldResult toIndexSize(OpBuilder &builder, Location loc, OpFoldResult size) {
  if (std::optional<int64_t> constant = getConstantIntValue(size))
    return builder.getIndexAttr(*constant);
  Value value = cast<Value>(size);
  if (value.getType().isIndex())
    return value;
  if (Value source = indexSource(value))
    return source;
  return arith::IndexCastOp::create(builder, loc, builder.getIndexType(), value)
      .getResult();
}

FailureOr<Value> createEmpty(ConversionPatternRewriter &rewriter, Operation *op,
                             RankedTensorType type,
                             ArrayRef<OpFoldResult> sizes) {
  if (std::string reason = validateSizes(type, sizes); !reason.empty())
    return rewriter.notifyMatchFailure(op, reason);
  Location loc = op->getLoc();
  if (type.hasStaticShape())
    return Value(tensor::EmptyOp::create(rewriter, loc, type.getShape(),
                                         type.getElementType()));
  SmallVector<Value> dynamicSizes;
  for (int64_t dim : llvm::seq<int64_t>(0, type.getRank()))
    if (type.isDynamicDim(dim))
      dynamicSizes.push_back(getValueOrCreateConstantIndexOp(
          rewriter, loc, toIndexSize(rewriter, loc, sizes[dim])));
  return Value(tensor::EmptyOp::create(rewriter, loc, type.getShape(),
                                       type.getElementType(), dynamicSizes));
}

FailureOr<Value> createEmptyLike(ConversionPatternRewriter &rewriter,
                                 Operation *op, RankedTensorType type,
                                 Value source) {
  if (type.hasStaticShape())
    return createEmpty(rewriter, op, type, {});
  auto sourceType = dyn_cast<RankedTensorType>(source.getType());
  if (!sourceType || sourceType.getRank() != type.getRank()) {
    std::string text;
    llvm::raw_string_ostream os(text);
    os << "result " << type << " does not have the shape of its input "
       << source.getType();
    return rewriter.notifyMatchFailure(op, text);
  }
  return createEmpty(rewriter, op, type,
                     tensor::getMixedSizes(rewriter, op->getLoc(), source));
}

Value emptyLike(OpBuilder &builder, Location loc, Value like, Type element) {
  auto type = cast<RankedTensorType>(like.getType());
  if (type.hasStaticShape())
    return tensor::EmptyOp::create(builder, loc, type.getShape(), element);
  return tensor::EmptyOp::create(
      builder, loc, tensor::getMixedSizes(builder, loc, like), element);
}

Value shapeTensor(OpBuilder &builder, Location loc,
                  ArrayRef<OpFoldResult> sizes) {
  Type i64 = builder.getI64Type();
  auto type = RankedTensorType::get({static_cast<int64_t>(sizes.size())}, i64);
  if (std::optional<SmallVector<int64_t>> constants =
          getConstantIntValues(sizes))
    return arith::ConstantOp::create(
        builder, loc, DenseIntElementsAttr::get(type, *constants));
  SmallVector<Value> elements;
  for (OpFoldResult size : sizes) {
    if (std::optional<int64_t> constant = getConstantIntValue(size)) {
      elements.push_back(
          arith::ConstantIntOp::create(builder, loc, *constant, /*width=*/64));
      continue;
    }
    Value value = cast<Value>(size);
    if (!value.getType().isInteger(64))
      value = arith::IndexCastOp::create(builder, loc, i64, value);
    elements.push_back(value);
  }
  return tensor::FromElementsOp::create(builder, loc, type, elements);
}

/// Splits a size that is a product into its constant scale and the remaining
/// factors. Only arith.muli nodes are looked through (and the index casts a
/// size passes through on its way from an aten.size.int).
static void collectFactors(OpFoldResult size, int64_t &scale,
                           SmallVectorImpl<OpFoldResult> &factors,
                           bool &overflow) {
  if (std::optional<int64_t> constant = getConstantIntValue(size)) {
    std::optional<int64_t> product = llvm::checkedMul(scale, *constant);
    overflow |= !product;
    scale = product.value_or(scale);
    return;
  }
  Value value = cast<Value>(size);
  // An index cast either way keeps the size: the product is formed in i64 and
  // read back as an index.
  while (true) {
    if (auto cast = value.getDefiningOp<arith::IndexCastOp>())
      value = cast.getIn();
    else if (auto cast = value.getDefiningOp<arith::IndexCastUIOp>())
      value = cast.getIn();
    else
      break;
  }
  if (auto product = value.getDefiningOp<arith::MulIOp>()) {
    collectFactors(product.getLhs(), scale, factors, overflow);
    collectFactors(product.getRhs(), scale, factors, overflow);
    return;
  }
  factors.push_back(value);
}

/// Whether `size` is shown to be the product of the extents of `dims` of
/// `input`: the static extents multiply into its constant factor, and each
/// dynamic extent is matched by one factor that proveDimEqual shows equal to
/// it. Nothing is created, so a size that cannot be shown stays a plain
/// tensor.reshape.
static bool isProductOfDims(Value input, ArrayRef<int64_t> dims,
                            OpFoldResult size) {
  auto type = cast<RankedTensorType>(input.getType());
  int64_t staticProduct = 1;
  SmallVector<int64_t> dynamicDims;
  for (int64_t dim : dims) {
    if (type.isDynamicDim(dim)) {
      dynamicDims.push_back(dim);
      continue;
    }
    std::optional<int64_t> product =
        llvm::checkedMul(staticProduct, type.getDimSize(dim));
    if (!product)
      return false;
    staticProduct = *product;
  }
  int64_t scale = 1;
  bool overflow = false;
  SmallVector<OpFoldResult> factors;
  collectFactors(size, scale, factors, overflow);
  if (overflow || scale != staticProduct ||
      factors.size() != dynamicDims.size())
    return false;
  SmallVector<bool> matched(dynamicDims.size(), false);
  for (OpFoldResult factor : factors) {
    bool found = false;
    for (auto [index, dim] : llvm::enumerate(dynamicDims)) {
      if (matched[index])
        continue;
      FailureOr<bool> equal = proveDimEqual(input, dim, factor);
      if (succeeded(equal) && *equal) {
        matched[index] = found = true;
        break;
      }
    }
    if (!found)
      return false;
  }
  return true;
}

/// Whether the collapse `groups` of `input` (one group of input dims per
/// result dim) produce exactly the requested `sizes`. The groups come from the
/// tensor types alone, which cannot tell [s0, s1, 4] -> [s1, s0 * 4] from
/// [s0, s1 * 4].
static bool collapseMatchesSizes(Value input,
                                 ArrayRef<ReassociationIndices> groups,
                                 ArrayRef<OpFoldResult> sizes,
                                 std::optional<unsigned> inferredAxis) {
  if (groups.size() != sizes.size())
    return false;
  for (auto [axis, pair] : llvm::enumerate(llvm::zip_equal(groups, sizes))) {
    // The inferred size is what keeps the element count, so it matches once
    // every other size does.
    if (inferredAxis && axis == *inferredAxis)
      continue;
    if (!isProductOfDims(input, std::get<0>(pair), std::get<1>(pair)))
      return false;
  }
  return true;
}

/// Whether the expansion `groups` (the result dims of each input dim) split
/// each input extent into exactly the requested `sizes`. A split into several
/// sizes is shown when at most one of them is dynamic.
static bool expandMatchesSizes(Value input,
                               ArrayRef<ReassociationIndices> groups,
                               ArrayRef<OpFoldResult> sizes,
                               std::optional<unsigned> inferredAxis) {
  auto type = cast<RankedTensorType>(input.getType());
  if (static_cast<int64_t>(groups.size()) != type.getRank())
    return false;
  for (auto [dim, group] : llvm::enumerate(groups)) {
    // A group holding the inferred size takes whatever keeps the count.
    if (inferredAxis &&
        llvm::is_contained(group, static_cast<int64_t>(*inferredAxis)))
      continue;
    if (group.size() == 1) {
      FailureOr<bool> equal =
          proveDimEqual(input, static_cast<int64_t>(dim), sizes[group[0]]);
      if (failed(equal) || !*equal)
        return false;
      continue;
    }
    // The group's sizes multiply to the input extent. With one dynamic size
    // that is a constant multiple of it, which a bound can show.
    int64_t product = 1;
    std::optional<OpFoldResult> dynamic;
    for (int64_t axis : group) {
      std::optional<int64_t> constant = getConstantIntValue(sizes[axis]);
      if (!constant) {
        if (dynamic)
          return false;
        dynamic = sizes[axis];
        continue;
      }
      std::optional<int64_t> next = llvm::checkedMul(product, *constant);
      if (!next)
        return false;
      product = *next;
    }
    if (!dynamic) {
      if (type.isDynamicDim(dim) || type.getDimSize(dim) != product)
        return false;
      continue;
    }
    std::optional<SizeRoot> factor = rootOf(*dynamic);
    if (!factor)
      return false;
    RootCache cache;
    FailureOr<int64_t> delta =
        boundDelta(chaseRoot({input, static_cast<int64_t>(dim)}), *factor,
                   presburger::BoundType::EQ, cache, product);
    if (failed(delta) || *delta != 0)
      return false;
  }
  return true;
}

Value reshapeTo(OpBuilder &builder, Location loc, Value input,
                RankedTensorType type, ArrayRef<OpFoldResult> sizes,
                std::optional<unsigned> inferredAxis) {
  auto inputType = cast<RankedTensorType>(input.getType());
  // Static shapes keep the constant-shape tensor.reshape they always had.
  if (inputType.hasStaticShape() && type.hasStaticShape())
    return tensor::ReshapeOp::create(
        builder, loc, type, input,
        shapeTensor(
            builder, loc,
            getAsIndexOpFoldResult(builder.getContext(), type.getShape())));
  if (inputType.getRank() > type.getRank()) {
    if (std::optional<SmallVector<ReassociationIndices>> reassociation =
            getReassociationIndicesForCollapse(inputType.getShape(),
                                               type.getShape());
        reassociation &&
        collapseMatchesSizes(input, *reassociation, sizes, inferredAxis))
      return tensor::CollapseShapeOp::create(builder, loc, type, input,
                                             *reassociation);
  } else if (inputType.getRank() < type.getRank()) {
    if (std::optional<SmallVector<ReassociationIndices>> reassociation =
            getReassociationIndicesForCollapse(type.getShape(),
                                               inputType.getShape());
        reassociation &&
        expandMatchesSizes(input, *reassociation, sizes, inferredAxis)) {
      SmallVector<OpFoldResult> outputShape;
      for (OpFoldResult size : sizes)
        outputShape.push_back(toIndexSize(builder, loc, size));
      return tensor::ExpandShapeOp::create(builder, loc, type, input,
                                           *reassociation, outputShape);
    }
  }
  return tensor::ReshapeOp::create(builder, loc, type, input,
                                   shapeTensor(builder, loc, sizes));
}

//===----------------------------------------------------------------------===//
// Integer lists
//===----------------------------------------------------------------------===//

bool MixedIntList::isConstant() const {
  return getConstantIntValues(elements).has_value();
}

std::optional<SmallVector<int64_t>> MixedIntList::getConstants() const {
  return getConstantIntValues(elements);
}

FailureOr<MixedIntList> matchMixedIntList(OpBuilder &builder, Location loc,
                                          Value converted) {
  auto type = dyn_cast<RankedTensorType>(converted.getType());
  if (!type || type.getRank() != 1 || !type.getElementType().isInteger(64))
    return failure();
  MixedIntList list;
  DenseIntElementsAttr dense;
  if (matchPattern(converted, m_Constant(&dense))) {
    for (const APInt &element : dense.getValues<APInt>())
      list.elements.push_back(builder.getIndexAttr(element.getSExtValue()));
    return list;
  }
  auto elements = converted.getDefiningOp<tensor::FromElementsOp>();
  if (!elements)
    return failure();
  for (Value element : elements.getElements())
    list.elements.push_back(
        toIndexSize(builder, loc, getAsOpFoldResult(element)));
  return list;
}

//===----------------------------------------------------------------------===//
// Proofs and guards
//===----------------------------------------------------------------------===//

FailureOr<bool> proveEqual(OpFoldResult lhs, OpFoldResult rhs) {
  std::optional<SizeRoot> lhsRoot = rootOf(lhs);
  std::optional<SizeRoot> rhsRoot = rootOf(rhs);
  if (!lhsRoot || !rhsRoot)
    return lhs == rhs ? FailureOr<bool>(true) : FailureOr<bool>(failure());
  return compareRoots(*lhsRoot, *rhsRoot, /*lessOrEqual=*/false);
}

FailureOr<bool> proveDimEqual(Value shaped, int64_t dim, OpFoldResult size) {
  std::optional<SizeRoot> sizeRoot = rootOf(size);
  if (!sizeRoot)
    return failure();
  return compareRoots(chaseRoot({shaped, dim}), *sizeRoot,
                      /*lessOrEqual=*/false);
}

FailureOr<bool> proveDimsEqual(Value lhs, int64_t lhsDim, Value rhs,
                               int64_t rhsDim) {
  return compareRoots(chaseRoot({lhs, lhsDim}), chaseRoot({rhs, rhsDim}),
                      /*lessOrEqual=*/false);
}

bool proveAllEqual(ArrayRef<OpFoldResult> lhs, ArrayRef<OpFoldResult> rhs) {
  if (lhs.size() != rhs.size())
    return false;
  return llvm::all_of(llvm::zip_equal(lhs, rhs), [](auto pair) {
    FailureOr<bool> equal = proveEqual(std::get<0>(pair), std::get<1>(pair));
    return succeeded(equal) && *equal;
  });
}

bool proveLE(OpFoldResult lhs, OpFoldResult rhs) {
  std::optional<SizeRoot> lhsRoot = rootOf(lhs);
  std::optional<SizeRoot> rhsRoot = rootOf(rhs);
  if (!lhsRoot || !rhsRoot)
    return false;
  FailureOr<bool> result =
      compareRoots(*lhsRoot, *rhsRoot, /*lessOrEqual=*/true);
  return succeeded(result) && *result;
}

LogicalResult requireEqualDims(ConversionPatternRewriter &rewriter,
                               Operation *op, OpFoldResult lhs,
                               OpFoldResult rhs, const Twine &what) {
  FailureOr<bool> equal = proveEqual(lhs, rhs);
  if (succeeded(equal) && *equal)
    return success();
  if (succeeded(equal))
    return rewriter.notifyMatchFailure(op, what + ": sizes differ");
  return rewriter.notifyMatchFailure(op, what + ": cannot prove equal sizes");
}

LogicalResult requireStatic(ConversionPatternRewriter &rewriter, Operation *op,
                            Value value, const Twine &what) {
  auto type = dyn_cast<ShapedType>(value.getType());
  if (type && type.hasStaticShape())
    return success();
  std::string text;
  llvm::raw_string_ostream os(text);
  os << what << " requires a static shape, got " << value.getType();
  return rewriter.notifyMatchFailure(op, text);
}

void registerShapeInterfaces(DialectRegistry &registry) {
  arith::registerValueBoundsOpInterfaceExternalModels(registry);
  tensor::registerValueBoundsOpInterfaceExternalModels(registry);
}

//===----------------------------------------------------------------------===//
// torch.export shape symbols
//===----------------------------------------------------------------------===//

SymbolicShapeScope::SymbolicShapeScope()
    : facts(std::make_unique<Facts>()), previous(activeFacts) {
  activeFacts = facts.get();
}

SymbolicShapeScope::~SymbolicShapeScope() { activeFacts = previous; }

void recordSymbolicShape(Value value, AffineMap shape) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!activeFacts || !type || shape.getNumDims() != 0 ||
      type.getRank() != shape.getNumResults())
    return;
  for (int64_t dim : llvm::seq<int64_t>(0, type.getRank())) {
    if (!type.isDynamicDim(dim))
      continue;
    // Keyed by the origin, so every size traced to it shares the fact.
    SizeRoot origin =
        chaseRoot({value, dim}, /*cache=*/nullptr, /*withSymbols=*/false);
    if (origin.getConstant())
      continue;
    activeFacts->expressions.try_emplace(
        rootKey(origin),
        simplifyAffineExpr(shape.getResult(dim), 0, shape.getNumSymbols()));
  }
}

} // namespace mlir::hip::pytorch

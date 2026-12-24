/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "OnnxToHipUtils.h"

#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"
#include "llvm/ADT/SmallBitVector.h"

namespace mlir {
namespace hip {

/// Find an existing host scalar through a small shape tensor's construction.
/// Do not read tensor payloads. Stop at unknown producers or dynamic slices.
///
/// Before: readback(collapse(extract_slice(insert_slice(from_elements(x)))))
/// After:  x
std::optional<OpFoldResult> findHostShapeEntry(Value shape, int64_t index) {
  // Bound the walk independently of the model's graph size.
  for (unsigned depth = 0; depth < 64; ++depth) {
    auto type = dyn_cast<RankedTensorType>(shape.getType());
    if (!type || type.getRank() > 1 || !type.hasStaticShape() || index < 0 ||
        index >= type.getNumElements())
      return std::nullopt;

    DenseElementsAttr dense = getConstantDense(shape);
    if (auto constant = shape.getDefiningOp<hip::ConstantOp>())
      dense = dyn_cast_or_null<DenseElementsAttr>(constant.getValueAttr());
    if (dense)
      return OpFoldResult(dense.getValues<Attribute>()[index]);
    if (auto elements = shape.getDefiningOp<tensor::FromElementsOp>())
      return OpFoldResult(elements.getElements()[index]);
    if (auto cast = shape.getDefiningOp<tensor::CastOp>()) {
      shape = cast.getSource();
      continue;
    }
    if (auto expand = shape.getDefiningOp<tensor::ExpandShapeOp>()) {
      shape = expand.getSrc();
      continue;
    }
    if (auto collapse = shape.getDefiningOp<tensor::CollapseShapeOp>()) {
      shape = collapse.getSrc();
      continue;
    }
    if (auto slice = shape.getDefiningOp<tensor::ExtractSliceOp>()) {
      if (slice.getSourceType().getRank() != 1)
        return std::nullopt;
      auto offset = getConstantIntValue(slice.getMixedOffsets().front());
      auto stride = getConstantIntValue(slice.getMixedStrides().front());
      int64_t size = slice.getSourceType().getDimSize(0);
      // Check the source bound before multiplying the index by the stride.
      if (!offset || !stride || *offset < 0 || *stride <= 0 ||
          ShapedType::isDynamic(size) || *offset >= size ||
          index > (size - 1 - *offset) / *stride)
        return std::nullopt;
      index = *offset + index * *stride;
      shape = slice.getSource();
      continue;
    }
    if (auto gather = shape.getDefiningOp<hip::GatherOp>()) {
      auto dataType = dyn_cast<RankedTensorType>(gather.getData().getType());
      DenseElementsAttr indices = getConstantDense(gather.getIndices());
      if (auto constant = gather.getIndices().getDefiningOp<hip::ConstantOp>())
        indices = dyn_cast_or_null<DenseElementsAttr>(constant.getValueAttr());
      if (!dataType || dataType.getRank() != 1 || !dataType.hasStaticShape() ||
          !indices || !isa<IntegerType>(indices.getElementType()) ||
          index >= indices.getNumElements())
        return std::nullopt;
      // A rank-1 shape vector has one axis. ONNX axis -1 names that axis.
      int64_t axis = gather.getAxis();
      if (axis < 0)
        axis += dataType.getRank();
      if (axis != 0)
        return std::nullopt;
      int64_t source = indices.getValues<APInt>()[index].getSExtValue();
      if (source < 0)
        source += dataType.getDimSize(0);
      if (source < 0 || source >= dataType.getDimSize(0))
        return std::nullopt;
      index = source;
      shape = gather.getData();
      continue;
    }
    if (auto insert = shape.getDefiningOp<tensor::InsertSliceOp>()) {
      if (insert.getType().getRank() != 1)
        return std::nullopt;
      auto offset = getConstantIntValue(insert.getMixedOffsets().front());
      auto size = getConstantIntValue(insert.getMixedSizes().front());
      auto stride = getConstantIntValue(insert.getMixedStrides().front());
      if (!offset || !size || !stride || *offset < 0 || *size < 0 ||
          *stride <= 0)
        return std::nullopt;
      int64_t relative = index - *offset;
      if (relative >= 0 && relative % *stride == 0 &&
          relative / *stride < *size) {
        index = relative / *stride;
        shape = insert.getSource();
      } else {
        shape = insert.getDest();
      }
      continue;
    }
    return std::nullopt;
  }
  return std::nullopt;
}

namespace {

/// Whether \p cast turns an index into an integer at least as wide as the
/// index, so the value it produces is the value it was given.
static bool isNonNarrowingIndexCast(arith::IndexCastOp cast) {
  auto integerType = dyn_cast<IntegerType>(cast.getType());
  return integerType && isa<IndexType>(cast.getIn().getType()) &&
         integerType.getWidth() >= DataLayout::closest(cast).getTypeSizeInBits(
                                       cast.getIn().getType());
}

/// A tensor dimension cannot be the ONNX Reshape sentinel -1.
/// Preserve this fact through non-narrowing index casts and selections only.
static bool isNonnegativeShapeEntry(Value value) {
  SmallVector<Value, 4> worklist{value};
  for (unsigned visited = 0; visited < 64 && !worklist.empty(); ++visited) {
    Value current = worklist.pop_back_val();
    if (auto constant = getConstantIntValue(current)) {
      if (*constant < 0)
        return false;
      continue;
    }
    if (current.getDefiningOp<tensor::DimOp>())
      continue;
    if (auto cast = current.getDefiningOp<arith::IndexCastOp>()) {
      if (!isNonNarrowingIndexCast(cast))
        return false;
      worklist.push_back(cast.getIn());
      continue;
    }
    if (auto select = current.getDefiningOp<arith::SelectOp>()) {
      worklist.push_back(select.getTrueValue());
      worklist.push_back(select.getFalseValue());
      continue;
    }
    return false;
  }
  return worklist.empty();
}

/// Forward host shape values after all ONNX producers have been converted.
struct ForwardHostShapeEntry : OpRewritePattern<ReadbackScalarOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ReadbackScalarOp op,
                                PatternRewriter &rewriter) const override {
    // A rank-0 scalar, or the one-element slice of a shape vector that Resize
    // `sizes` and Tile `repeats` read one axis at a time.
    auto type = dyn_cast<RankedTensorType>(op.getScalar().getType());
    if (!type || type.getRank() > 1 || !type.hasStaticShape() ||
        type.getNumElements() != 1 ||
        !type.getElementType().isSignlessInteger() ||
        type.getElementType() != op.getValue().getType())
      return failure();
    auto entry = findHostShapeEntry(op.getScalar(), 0);
    if (!entry)
      return failure();
    if (auto value = dyn_cast<Value>(*entry))
      rewriter.replaceOp(op, value);
    else
      rewriter.replaceOpWithNewOp<arith::ConstantOp>(
          op, cast<TypedAttr>(cast<Attribute>(*entry)));
    return success();
  }
};

/// Remove a sentinel test when its operand is a known nonnegative extent.
/// Before: cmpi eq, index_cast(tensor.dim), -1
/// After:  false
struct FoldImpossibleReshapeInference : OpRewritePattern<arith::CmpIOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::CmpIOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getPredicate() != arith::CmpIPredicate::eq)
      return failure();
    Value extent;
    if (getConstantIntValue(op.getRhs()) == -1)
      extent = op.getLhs();
    else if (getConstantIntValue(op.getLhs()) == -1)
      extent = op.getRhs();
    if (!extent || !isNonnegativeShapeEntry(extent))
      return failure();
    rewriter.replaceOpWithNewOp<arith::ConstantIntOp>(op, 0, 1);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Shape Operations Helpers (Reshape, Unsqueeze, Squeeze)
//===----------------------------------------------------------------------===//

/// Validate common requirements for Unsqueeze/Squeeze operations.
///
/// Requires only: ranked data + result tensors with matching element type. The
/// `axes` operand's VALUE is intentionally NOT required to be present or
/// constant: both lowerings (Squeeze -> collapse_shape / rank-0 slice,
/// Unsqueeze -> expand_shape) derive the reassociation purely from the
/// input/output SHAPES (getReassociationIndicesForReshape), never from the axes
/// values. Demanding a compile-time-constant axes operand only gate-kept valid
/// zero-cost reshapes: a graph slice can route a folded `axes` constant in as a
/// block-argument graph input (a mid-model part fed a shared `const_1d_*` axes
/// tensor), and opset<13 carries axes as an attribute (1 operand) rather than
/// an operand -- both were wrongly rejected, leaving the op unconverted ->
/// `error: op was not bufferized`. `axes` is still returned (for callers that
/// want it) when present.
mlir::LogicalResult
validateSqueezeUnsqueezeOp(mlir::Operation *op, mlir::PatternRewriter &rewriter,
                           const char *tensorOpName, mlir::Value &data,
                           mlir::Value &axes, mlir::RankedTensorType &inputType,
                           mlir::RankedTensorType &outputType) {
  (void)tensorOpName;
  if (op->getNumOperands() < 1)
    return rewriter.notifyMatchFailure(op,
                                       "expected at least 1 operand (data)");

  data = op->getOperand(0);
  axes = op->getNumOperands() >= 2 ? op->getOperand(1) : mlir::Value();

  inputType = mlir::dyn_cast<mlir::RankedTensorType>(data.getType());
  outputType =
      mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
  if (!inputType || !outputType)
    return rewriter.notifyMatchFailure(op, "expected ranked tensor types");
  if (inputType.getElementType() != outputType.getElementType())
    return rewriter.notifyMatchFailure(op, "element type mismatch");

  return mlir::success();
}

/// Count the dynamic output dims a reassociation group covers.
static int64_t countDynOutDims(mlir::RankedTensorType outputType,
                               const mlir::ReassociationIndices &group) {
  return llvm::count_if(
      group, [&](int64_t idx) { return outputType.isDynamicDim(idx); });
}

/// Return entry \p outDim of a host-visible shape vector (a
/// `tensor.from_elements`, possibly behind `tensor.cast`), or null. Creates no
/// IR, so callers can inspect the shape operand speculatively.
static mlir::Value getShapeOperandElement(mlir::Value shapeOperand,
                                          int64_t outDim, int64_t outputRank) {
  if (!shapeOperand)
    return {};
  // Shape-refining casts do not change the elements.
  while (auto castOp = shapeOperand.getDefiningOp<mlir::tensor::CastOp>())
    shapeOperand = castOp.getSource();

  auto fromElements =
      shapeOperand.getDefiningOp<mlir::tensor::FromElementsOp>();
  if (!fromElements ||
      static_cast<int64_t>(fromElements.getElements().size()) != outputRank)
    return {};
  return fromElements.getElements()[outDim];
}

/// Whether \p reassoc is the only collapse grouping the source and result
/// types admit.
static bool isUniqueCollapseReassociation(mlir::RankedTensorType inputType,
                                          mlir::RankedTensorType outputType) {
  auto nonUnitDims = [](mlir::RankedTensorType type) {
    llvm::SmallVector<int64_t> dims;
    for (int64_t d : type.getShape())
      if (d != 1)
        dims.push_back(d);
    return dims;
  };
  llvm::SmallVector<int64_t> in = nonUnitDims(inputType);
  llvm::SmallVector<int64_t> out = nonUnitDims(outputType);
  int64_t numIn = in.size();
  int64_t numOut = out.size();
  if (numOut == 0)
    return true;

  auto groupFits = [&](int64_t begin, int64_t end, int64_t outDim) {
    if (mlir::ShapedType::isDynamic(out[outDim]))
      return true;
    int64_t product = 1;
    for (int64_t i : llvm::seq<int64_t>(begin, end)) {
      if (mlir::ShapedType::isDynamic(in[i]))
        return false;
      product *= in[i];
      if (product > out[outDim])
        return false;
    }
    return product == out[outDim];
  };

  // ways[i][j]: groupings of in[i:] onto out[j:], saturated at 2.
  llvm::SmallVector<llvm::SmallVector<int64_t>> ways(
      numIn + 1, llvm::SmallVector<int64_t>(numOut + 1, 0));
  ways[numIn][numOut] = 1;
  for (int64_t i : llvm::reverse(llvm::seq<int64_t>(numIn)))
    for (int64_t j : llvm::reverse(llvm::seq<int64_t>(numOut)))
      for (int64_t end : llvm::seq_inclusive<int64_t>(i + 1, numIn))
        if (ways[end][j + 1] && groupFits(i, end, j))
          ways[i][j] = std::min<int64_t>(2, ways[i][j] + ways[end][j + 1]);
  return ways[0][0] == 1;
}

/// Whether the Reshape's shape operand proves that dynamic result dim
/// \p outDim equals the product of \p group's source dims. Only provable
/// without runtime arithmetic: a constant matching an all-static group, or the
/// source's own `tensor.dim` when that is the group's only non-unit dim.
static bool
shapeOperandProvesCollapseGroup(mlir::Value data, mlir::Value shapeOperand,
                                int64_t outDim, int64_t outputRank,
                                const mlir::ReassociationIndices &group) {
  mlir::Value element =
      getShapeOperandElement(shapeOperand, outDim, outputRank);
  if (!element)
    return false;
  if (auto castOp = element.getDefiningOp<mlir::arith::IndexCastOp>())
    element = castOp.getIn();

  auto inputType = mlir::cast<mlir::RankedTensorType>(data.getType());
  int64_t staticProduct = 1;
  llvm::SmallVector<int64_t> dynDims;
  for (int64_t idx : group) {
    if (inputType.isDynamicDim(idx))
      dynDims.push_back(idx);
    else
      staticProduct *= inputType.getDimSize(idx);
  }

  if (std::optional<int64_t> known = mlir::getConstantIntValue(element))
    return dynDims.empty() && *known == staticProduct;

  if (dynDims.size() != 1 || staticProduct != 1)
    return false;
  auto dimOp = element.getDefiningOp<mlir::tensor::DimOp>();
  if (!dimOp || dimOp.getSource() != data)
    return false;
  std::optional<int64_t> dimIdx = mlir::getConstantIntValue(dimOp.getIndex());
  return dimIdx && *dimIdx == dynDims.front();
}

/// Whether a Reshape whose input and result types are equal is provably the
/// identity.
///
/// Equal types only prove it for a fully static shape. A dynamic dim carries no
/// value, so `[1, 8, ?, ?]` reshaped to `[1, 8, ?, ?]` may still move extents
/// between positions, for example `[1, 8, T, 2T]` to `[1, 8, 2T, T]`. Dropping
/// that Reshape makes every consumer read the wrong extents.
///
/// A dynamic dim is proven only by a host-visible shape entry that is the
/// source's own `tensor.dim` at the same axis, read directly or through an
/// index cast that does not narrow it. One `-1` entry is accepted because the
/// element count then forces it to the remaining extent, which is the source
/// dim whenever all other entries are proven.
///
/// Kept:    Reshape(x : [1,8,?,?], [1, 8, -1, dim(x, 2)]) -> [1,8,?,?]
/// Dropped: Reshape(x : [?,?,64], [dim(x, 0), dim(x, 1), 64]) -> [?,?,64]
static bool reshapeProvablyKeepsShape(mlir::Value data,
                                      mlir::Value shapeOperand, bool allowzero,
                                      mlir::RankedTensorType type) {
  if (type.hasStaticShape())
    return true;
  if (!shapeOperand)
    return false;
  int64_t rank = type.getRank();
  int64_t numInferred = 0;
  for (int64_t i : llvm::seq<int64_t>(rank)) {
    std::optional<mlir::OpFoldResult> entry =
        findHostShapeEntry(shapeOperand, i);
    if (!entry)
      return false;
    if (std::optional<int64_t> known = mlir::getConstantIntValue(*entry)) {
      if (*known == -1) {
        ++numInferred;
        continue;
      }
      if (type.isDynamicDim(i))
        return false;
      if (*known == type.getDimSize(i) || (*known == 0 && !allowzero))
        continue;
      return false;
    }
    auto value = llvm::dyn_cast<mlir::Value>(*entry);
    if (!value)
      return false;
    // A narrowing cast can truncate the extent, and the entry is then not the
    // source dim.
    if (auto castOp = value.getDefiningOp<mlir::arith::IndexCastOp>()) {
      if (!isNonNarrowingIndexCast(castOp))
        return false;
      value = castOp.getIn();
    }
    auto dimOp = value.getDefiningOp<mlir::tensor::DimOp>();
    if (!dimOp || dimOp.getSource() != data)
      return false;
    std::optional<int64_t> dimIdx = mlir::getConstantIntValue(dimOp.getIndex());
    if (!dimIdx || *dimIdx != i)
      return false;
  }
  return numInferred <= 1;
}

/// Resolve output dim \p outDim's extent from a Reshape's `shape` operand.
///
/// Only a host-visible shape vector is honoured, i.e. the
/// `tensor.from_elements` that ReshapeShapeFold leaves behind for the
/// `Reshape(_, Shape(x))` idiom, whose elements are already host SSA values. A
/// shape tensor that is still device-resident yields nullopt instead of paying
/// for a readback; the caller then falls back to `tensor.reshape`, which
/// consumes the runtime shape vector directly.
///
/// Resolution is per-dim rather than whole-vector because ONNX's `-1` ("infer")
/// and `0` ("keep the input dim") are not usable as extents but normally sit on
/// the feature dim -- a position the result type already pins as static, so the
/// caller never asks about it. Resolving the whole vector up front would let a
/// `-1` at such a position veto a split that is otherwise fully determined,
/// which is the usual spelling of `[bs*ss, H] -> [bs, ss, -1]`.
static std::optional<mlir::OpFoldResult>
resolveShapeOperandExtent(mlir::PatternRewriter &rewriter, mlir::Location loc,
                          mlir::Value shapeOperand, int64_t outDim,
                          int64_t outputRank) {
  mlir::Value element =
      getShapeOperandElement(shapeOperand, outDim, outputRank);
  if (!element)
    return std::nullopt;
  // ReshapeShapeFold emits `arith.index_cast %tensor.dim`. Reusing the pre-cast
  // index keeps the extent on the same SSA value the rest of the conversion
  // derives dims from, instead of a round trip through i64.
  if (auto castOp = element.getDefiningOp<mlir::arith::IndexCastOp>();
      castOp && mlir::isa<mlir::IndexType>(castOp.getIn().getType()))
    return mlir::OpFoldResult(castOp.getIn());
  if (std::optional<int64_t> known = mlir::getConstantIntValue(element)) {
    if (*known <= 0)
      return std::nullopt;
    return mlir::OpFoldResult(rewriter.getIndexAttr(*known));
  }
  return mlir::OpFoldResult(mlir::arith::IndexCastOp::create(
      rewriter, loc, rewriter.getIndexType(), element));
}

/// Build the `output_shape` operand list for a `tensor.expand_shape`.
/// Used by both Reshape and Unsqueeze when expanding dimensions.
///
/// Extents that follow from the source type are computed by
/// `tensor::ExpandShapeOp::inferOutputShape`: static dims come from
/// \p outputType, and a group's single dynamic dim is the source extent divided
/// by the group's static dims. That upstream helper is called rather than
/// reimplemented because it also *declines* when a group covers more than one
/// dynamic output dim -- the case with no solution in the source type, since
/// the source dim holds only the PRODUCT of those dims. An in-tree copy of the
/// derivation missing that bail-out is what turned
/// `[bs*ss, 2816] -> [bs, ss, 2816]` into `[ss, ss, 2816]` and dispatched every
/// Gemma-4 layer's input norm over ss^2 rows.
///
/// A multi-dynamic group's extents exist only in the Reshape's `shape` operand,
/// so they are read from \p shapeOperand. Returns nullopt when that is not
/// readable, letting the caller fall back to `tensor.reshape` instead of
/// emitting an `output_shape` it cannot justify.
std::optional<llvm::SmallVector<mlir::OpFoldResult>>
buildExpandShapeOutputShape(mlir::PatternRewriter &rewriter, mlir::Location loc,
                            mlir::Value data, mlir::RankedTensorType outputType,
                            llvm::ArrayRef<mlir::ReassociationIndices> reassoc,
                            mlir::Value shapeOperand = {}) {
  auto inputType = mlir::cast<mlir::RankedTensorType>(data.getType());
  bool hasMultiDynGroup =
      llvm::any_of(reassoc, [&](const mlir::ReassociationIndices &group) {
        return countDynOutDims(outputType, group) > 1;
      });

  if (!hasMultiDynGroup) {
    // inferOutputShape reads a group's source extent as an SSA value, which
    // holds whenever a group covering a dynamic output dim has a dynamic source
    // dim. The opposite pairing describes an inconsistent source/result type
    // pair; decline rather than trip the cast inside the helper.
    for (auto [g, group] : llvm::enumerate(reassoc))
      if (countDynOutDims(outputType, group) == 1 && !inputType.isDynamicDim(g))
        return std::nullopt;
    auto inferred = mlir::tensor::ExpandShapeOp::inferOutputShape(
        rewriter, loc, outputType, reassoc,
        mlir::tensor::getMixedSizes(rewriter, loc, data));
    if (mlir::failed(inferred))
      return std::nullopt;
    return *inferred;
  }

  // Some group splits one dynamic source dim into several dynamic output dims.
  // Statics still come from the result type, but every dynamic extent is taken
  // from the shape operand: within such a group the source dim says nothing
  // about the split, and sourcing the whole shape from one operand keeps the
  // dynamic extents mutually consistent instead of mixing two derivations.
  int64_t outputRank = outputType.getRank();
  llvm::SmallVector<mlir::OpFoldResult> outputShape;
  outputShape.reserve(outputRank);
  for (int64_t i : llvm::seq<int64_t>(outputRank)) {
    if (!outputType.isDynamicDim(i)) {
      outputShape.push_back(rewriter.getIndexAttr(outputType.getDimSize(i)));
      continue;
    }
    auto extent =
        resolveShapeOperandExtent(rewriter, loc, shapeOperand, i, outputRank);
    if (!extent)
      return std::nullopt;
    outputShape.push_back(*extent);
  }
  return outputShape;
}

//===----------------------------------------------------------------------===//
// Reshape -> standard tensor ops (zero-cost metadata reinterpretation)
//===----------------------------------------------------------------------===//

/// onnx.Reshape -> tensor.expand_shape / tensor.collapse_shape.
///
/// Reshape is a zero-cost metadata operation: it reinterprets shape/strides
/// without moving data.  We lower to standard MLIR tensor ops which
/// bufferize to memref.expand_shape / memref.collapse_shape (zero-copy
/// alias) and then to LLVM struct manipulation (same data pointer, new
/// sizes/strides).  No HIP kernel is needed.
struct ReshapeToStdTensor : public mlir::RewritePattern {
  ReshapeToStdTensor(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Reshape", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    mlir::Value data = op->getOperand(0);
    auto inputType = mlir::dyn_cast<mlir::RankedTensorType>(data.getType());
    auto outputType =
        mlir::dyn_cast<mlir::RankedTensorType>(op->getResult(0).getType());
    if (!inputType || !outputType)
      return rewriter.notifyMatchFailure(op, "expected ranked tensor types");
    if (inputType.getElementType() != outputType.getElementType())
      return rewriter.notifyMatchFailure(op, "element type mismatch");

    mlir::Location loc = op->getLoc();
    int64_t inputRank = inputType.getRank();
    int64_t outputRank = outputType.getRank();

    // No-op: same type. Equal dynamic types do not prove equal extents, so a
    // dynamic reshape stays unless its shape operand shows it keeps the shape.
    if (inputType == outputType) {
      bool allowzero = false;
      if (auto allowzeroAttr =
              op->getAttrOfType<mlir::IntegerAttr>("allowzero"))
        allowzero = allowzeroAttr.getValue().getSExtValue() != 0;
      mlir::Value shapeOperand =
          op->getNumOperands() >= 2 ? op->getOperand(1) : mlir::Value();
      if (reshapeProvablyKeepsShape(data, shapeOperand, allowzero, inputType)) {
        rewriter.replaceOp(op, data);
        return mlir::success();
      }
    }

    // Rank-0 → rank-N where every output dim is static and the total element
    // count equals 1 (a scalar wrapped into a degenerate-shape tensor). The
    // `tensor.expand_shape` op cannot express a 0→N source-to-result rank
    // change because reassociation groups need at least one source dim per
    // group. `tensor.from_elements` is the canonical lowering: extract the
    // scalar value, then re-emit it as the single element of an N-D tensor.
    //
    // Canonical site: integer shape-arithmetic chains in dynamic-shape vision
    // encoders (Qwen-style image grid arithmetic). A `ReduceMax/Gather/Squeeze`
    // produces a `tensor<i64>` scalar that the model then `Reshape`s to
    // `tensor<1xi64>` so it can be `Concat`-ed into a larger shape vector.
    //
    // The scalar must reach the host to re-emit via tensor.from_elements. For a
    // runtime, GPU-produced scalar a plain tensor.extract races the kernel (see
    // ReadbackScalar.h); we read it back through hip.readback_scalar
    // (D2H + stream sync) instead. Compile-time constants fold.
    //
    // Before:
    //   %r = onnx.Reshape %s : (tensor<i64>, tensor<1xi64>) -> tensor<1xi64>
    // After (runtime scalar):
    //   %v = hip.readback_scalar(%ctx, %s : tensor<i64>) -> i64
    //   %r = tensor.from_elements %v : tensor<1xi64>
    if (inputRank == 0 && outputRank > 0 && outputType.hasStaticShape() &&
        outputType.getNumElements() == 1) {
      mlir::Value scalar =
          readbackScalarToHostOrExtract(rewriter, loc, op, data);
      mlir::Value flat = mlir::tensor::FromElementsOp::create(
          rewriter, loc,
          mlir::RankedTensorType::get({1}, inputType.getElementType()),
          mlir::ValueRange{scalar});
      if (outputRank == 1) {
        rewriter.replaceOp(op, flat);
      } else {
        // Promote 1-element rank-1 to rank-N (all unit dims) via a single
        // expand_shape group covering every output dim.
        mlir::ReassociationIndices all;
        for (int64_t i : llvm::seq<int64_t>(outputRank))
          all.push_back(i);
        llvm::SmallVector<mlir::ReassociationIndices> reassoc = {all};
        llvm::SmallVector<mlir::OpFoldResult> shape;
        for (int64_t i : llvm::seq<int64_t>(outputRank))
          shape.push_back(rewriter.getIndexAttr(outputType.getDimSize(i)));
        auto expanded = mlir::tensor::ExpandShapeOp::create(
            rewriter, loc, outputType, flat, reassoc, shape);
        rewriter.replaceOp(op, expanded.getResult());
      }
      return mlir::success();
    }

    // Different rank: expand or collapse via reassociation when MLIR's helper
    // can prove a clean mapping. Otherwise fall through to the
    // tensor.reshape fallback below — common for fully-dynamic inputs from
    // loop-body block arguments where the helper has no static dim to anchor
    // groups against.
    if (outputRank != inputRank) {
      if (auto reassocOpt =
              mlir::getReassociationIndicesForReshape(inputType, outputType)) {
        if (outputRank > inputRank) {
          // The `shape` operand is the only place a multi-dynamic split's
          // per-dim extents exist; ReshapeShapeFold has already folded
          // `Shape(x)` into a host-visible tensor.from_elements for it.
          mlir::Value shapeOperand =
              op->getNumOperands() >= 2 ? op->getOperand(1) : mlir::Value();
          if (auto outputShape = buildExpandShapeOutputShape(
                  rewriter, loc, data, outputType, *reassocOpt, shapeOperand)) {
            auto expandOp = mlir::tensor::ExpandShapeOp::create(
                rewriter, loc, outputType, data, *reassocOpt, *outputShape);
            rewriter.replaceOp(op, expandOp.getResult());
            return mlir::success();
          }
          // Multi-dynamic split with an unreadable shape operand: fall through
          // to the tensor.reshape fallback, which takes the runtime shape
          // vector verbatim.
        } else {
          bool justified = isUniqueCollapseReassociation(inputType, outputType);
          if (!justified) {
            mlir::Value shapeOperand =
                op->getNumOperands() >= 2 ? op->getOperand(1) : mlir::Value();
            justified = llvm::all_of(
                llvm::enumerate(*reassocOpt), [&](const auto &indexedGroup) {
                  int64_t g = indexedGroup.index();
                  const mlir::ReassociationIndices &group =
                      indexedGroup.value();
                  if (!outputType.isDynamicDim(g)) {
                    int64_t product = 1;
                    for (int64_t idx : group) {
                      if (inputType.isDynamicDim(idx))
                        return false;
                      product *= inputType.getDimSize(idx);
                    }
                    return product == outputType.getDimSize(g);
                  }
                  return shapeOperandProvesCollapseGroup(data, shapeOperand, g,
                                                         outputRank, group);
                });
          }
          if (justified) {
            auto collapseOp = mlir::tensor::CollapseShapeOp::create(
                rewriter, loc, outputType, data, *reassocOpt);
            rewriter.replaceOp(op, collapseOp.getResult());
            return mlir::success();
          }
        }
      }
      // Fall through to tensor.reshape fallback (no structured reassoc).
    }

    // Same rank, dynamic — decompose to expand_shape + collapse_shape when
    // the difference can be explained by ONE static dim splitting a factor K
    // and an adjacent dynamic dim absorbing it. Canonical case (a same-rank
    // dynamic Reshape pair around a per-head norm op):
    //   Reshape_1 (split):   <?x?xH*D> -> <?x?xD>      (last dim shrinks K=H)
    //   Reshape_2 (combine): <?x?xD>   -> <?x?xH*D>    (last dim grows K=H)
    // Both decompose without a kernel; the bufferized expand/collapse are
    // pure descriptor (offset/stride) edits.
    //
    // IR example (split direction, H = 8 absorbed by the leading dyn dim):
    //
    //   Before:
    //     %r = onnx.Reshape %x : tensor<?x?x40xf16> to tensor<?x?x5xf16>
    //
    //   After:
    //     %e = tensor.expand_shape %x [[0], [1], [2, 3]]
    //              : tensor<?x?x40xf16> into tensor<?x?x8x5xf16>
    //     %r = tensor.collapse_shape %e [[0], [1, 2], [3]]
    //              : tensor<?x?x8x5xf16> into tensor<?x?x5xf16>
    //
    // IR example (combine direction, K = 8 reabsorbed back into the static
    // dim — requires an arith.divui in the expand `output_shape`):
    //
    //   Before:
    //     %r = onnx.Reshape %x : tensor<?x?x5xf16> to tensor<?x?x40xf16>
    //
    //   After:
    //     %d   = tensor.dim %x, %c1 : tensor<?x?x5xf16>
    //     %k   = arith.constant 8 : index
    //     %d8  = arith.divui %d, %k : index
    //     %d0  = tensor.dim %x, %c0 : tensor<?x?x5xf16>
    //     %e   = tensor.expand_shape %x [[0], [1, 2], [3]]
    //              output_shape [%d0, %d8, 8, 5]
    //              : tensor<?x?x5xf16> into tensor<?x?x8x5xf16>
    //     %r   = tensor.collapse_shape %e [[0], [1], [2, 3]]
    //              : tensor<?x?x8x5xf16> into tensor<?x?x40xf16>
    //
    // Pattern requirements (otherwise fall through to the 1-D-flatten path
    // which only works for fully-static shapes):
    //   1. Exactly ONE static dim differs between input and output, with
    //      sizes related by an integer factor K (= max/min, exact divide).
    //   2. The factor-bearing static position is adjacent to a position
    //      that is dynamic in BOTH input and output (the "absorber").
    //   3. All other positions match exactly (static==static same size,
    //      dyn==dyn).
    // Same-rank dynamic structured path: scoped in a do-while(0) so that
    // pattern-not-recognised cases `break` out and fall through to the
    // tensor.reshape fallback below, instead of returning a hard failure.
    if (inputRank == outputRank &&
        (!inputType.hasStaticShape() || !outputType.hasStaticShape()))
      do {
        // (a) Locate the unique static-different position and validate the
        // rest.
        int64_t staticIdx = -1;
        bool valid = true;
        for (int64_t i = 0; i < inputRank && valid; ++i) {
          bool inDyn = inputType.isDynamicDim(i);
          bool outDyn = outputType.isDynamicDim(i);
          if (inDyn != outDyn) {
            valid = false; // dyn↔static at the same position — unsupported
            break;
          }
          if (inDyn)
            continue;
          if (inputType.getDimSize(i) == outputType.getDimSize(i))
            continue;
          if (staticIdx >= 0) {
            valid = false; // more than one static-different position
            break;
          }
          staticIdx = i;
        }
        if (!valid || staticIdx < 0)
          break; // fall through to tensor.reshape fallback

        int64_t inStatic = inputType.getDimSize(staticIdx);
        int64_t outStatic = outputType.getDimSize(staticIdx);
        int64_t k = 0;
        bool splitDir = false;
        if (inStatic > outStatic && inStatic % outStatic == 0) {
          k = inStatic / outStatic;
          splitDir = true;
        } else if (outStatic > inStatic && outStatic % inStatic == 0) {
          k = outStatic / inStatic;
          splitDir = false;
        }
        if (k <= 1)
          break; // fall through to tensor.reshape fallback

        // (b) Find the absorber: an adjacent position that is dynamic in both.
        auto isDynBoth = [&](int64_t i) {
          return i >= 0 && i < inputRank && inputType.isDynamicDim(i) &&
                 outputType.isDynamicDim(i);
        };
        int64_t dynIdx = -1;
        if (isDynBoth(staticIdx - 1))
          dynIdx = staticIdx - 1;
        else if (isDynBoth(staticIdx + 1))
          dynIdx = staticIdx + 1;
        if (dynIdx < 0)
          break; // fall through to tensor.reshape fallback

        // (c) Build the rank-(N+1) intermediate shape and the expand
        // reassociation. The "split" position is the input dim that grows from
        // 1 sub-dim to 2:
        //   * split direction:  splitInputDim = staticIdx (K*small -> K, small)
        //   * combine direction: splitInputDim = dynIdx   (dyn   -> dyn/K, K)
        int64_t splitInputDim = splitDir ? staticIdx : dynIdx;
        llvm::SmallVector<int64_t> intShape;
        intShape.reserve(inputRank + 1);
        llvm::SmallVector<mlir::ReassociationIndices> expandReassoc;
        int64_t cursor = 0;
        for (int64_t i = 0; i < inputRank; ++i) {
          if (i == splitInputDim) {
            if (splitDir) {
              intShape.push_back(k);         // outer (K)
              intShape.push_back(outStatic); // inner (smaller static)
            } else {
              intShape.push_back(mlir::ShapedType::kDynamic); // outer (dyn/K)
              intShape.push_back(k);                          // inner (K)
            }
            expandReassoc.push_back({cursor, cursor + 1});
            cursor += 2;
          } else {
            intShape.push_back(inputType.isDynamicDim(i)
                                   ? mlir::ShapedType::kDynamic
                                   : inputType.getDimSize(i));
            expandReassoc.push_back({cursor});
            cursor += 1;
          }
        }
        auto intType =
            mlir::RankedTensorType::get(intShape, inputType.getElementType());

        // (d) Reuse the existing helper to compute output_shape values for the
        // expand. It emits tensor.dim for dynamic dims and an integer division
        // when a dynamic input dim is split into (dyn, static_factor) — exactly
        // the combine direction here. The divisor is a positive constant, so
        // the division is speculatable and --hip-hoist-alloc-size-arith (which
        // gates on mlir::isPure, not an op-name list) can still hoist the
        // resulting dim arithmetic above the allocs --hip-pool-allocs absorbs.
        //
        // Each group here pairs one dynamic extent with the static factor K,
        // so no group is multi-dynamic and the shape operand is never needed.
        auto intOutShape = buildExpandShapeOutputShape(rewriter, loc, data,
                                                       intType, expandReassoc);
        if (!intOutShape)
          break; // fall through to tensor.reshape fallback

        auto expanded = mlir::tensor::ExpandShapeOp::create(
            rewriter, loc, intType, data, expandReassoc, *intOutShape);

        // (e) Collapse: the OUTPUT dim that absorbs the factor pair maps to the
        // two intermediate dims; everything else is identity.
        //   * split direction:  collapse target = dynIdx (absorbs K into dyn)
        //   * combine direction: collapse target = staticIdx (forms K*small)
        int64_t collapseTarget = splitDir ? dynIdx : staticIdx;
        llvm::SmallVector<mlir::ReassociationIndices> collapseReassoc;
        cursor = 0;
        for (int64_t i = 0; i < outputRank; ++i) {
          if (i == collapseTarget) {
            collapseReassoc.push_back({cursor, cursor + 1});
            cursor += 2;
          } else {
            collapseReassoc.push_back({cursor});
            cursor += 1;
          }
        }

        auto collapsed = mlir::tensor::CollapseShapeOp::create(
            rewriter, loc, outputType, expanded.getResult(), collapseReassoc);
        rewriter.replaceOp(op, collapsed.getResult());
        return mlir::success();
      } while (false);

    // Use tensor.reshape when reassociation cannot determine the result shape.
    // Resolve ONNX's zero and -1 entries before constructing the shape tensor.
    if (!inputType.hasStaticShape() || !outputType.hasStaticShape()) {
      mlir::Value shapeOperand = op->getOperand(1);
      auto shapeTy =
          mlir::dyn_cast<mlir::RankedTensorType>(shapeOperand.getType());
      if (shapeTy && shapeTy.getRank() == 1 &&
          shapeTy.getElementType().isInteger() &&
          shapeTy.getDimSize(0) == outputRank) {
        // ONNX permits one -1 entry to infer a dimension from the element
        // count. tensor.reshape and memref.reshape require the resolved extent.
        // A zero entry copies the input dimension at the same axis unless
        // allowzero is set. Apply that rule before computing the divisor.
        //
        // clang-format off
        // Before:
        //   %r = onnx.Reshape %x, %shape :
        //          (tensor<?x1152xf16>, tensor<6xi64>) -> tensor<?x?x2x?x2x?xf16>
        //   // %shape may carry a literal -1 and/or 0 at some index
        // After:
        //   %d[i]   = host_scalar_or_synchronized_readback(%shape, i)
        //   %d[i]   = select(%d[i] == 0, tensor.dim(%x, i), %d[i])  // i < inputRank && !allowzero
        //   // Only where -1 remains possible:
        //   %total  = product of tensor.dim(%x, i) for i in 0..inputRank
        //   %pp     = product of max(%d[i], 1) for i in 0..outRank
        //   %d'[i]  = select(%d[i] == -1, %total / %pp, %d[i])
        //   %newsh  = tensor.from_elements %d'[0..outRank-1] : tensor<Nxi64>
        //   %r      = tensor.reshape %x(%newsh)
        // clang-format on
        mlir::Type elemTy = shapeTy.getElementType();
        unsigned bits = elemTy.getIntOrFloatBitWidth();
        // `allowzero` is emitted as SI64Attr (signed), not a signless/index
        // integer, so IntegerAttr::getInt() asserts. Read via getValue()
        // (APInt) + getSExtValue(), matching every other SI64Attr read in
        // this codebase (e.g. GqaConversion.cpp, TransposeConversion.cpp).
        bool allowzero = false;
        if (auto allowzeroAttr =
                op->getAttrOfType<mlir::IntegerAttr>("allowzero"))
          allowzero = allowzeroAttr.getValue().getSExtValue() != 0;
        mlir::Value cMinusOne = mlir::arith::ConstantOp::create(
            rewriter, loc,
            rewriter.getIntegerAttr(elemTy, mlir::APInt(bits, /*val=*/-1,
                                                        /*isSigned=*/true)));
        mlir::Value cZero = mlir::arith::ConstantOp::create(
            rewriter, loc, rewriter.getIntegerAttr(elemTy, 0));
        mlir::Value cOne = mlir::arith::ConstantOp::create(
            rewriter, loc, rewriter.getIntegerAttr(elemTy, 1));

        // Keep known shape scalars on the host. Unknown payloads still need
        // a synchronized readback before they can size a destination.
        llvm::SmallVector<mlir::Value> dims;
        dims.reserve(outputRank);
        llvm::SmallBitVector mayInfer(outputRank);
        for (int64_t i : llvm::seq<int64_t>(outputRank)) {
          mlir::Value v;
          if (auto known = findHostShapeEntry(shapeOperand, i)) {
            if (auto attr = dyn_cast<Attribute>(*known))
              v = arith::ConstantOp::create(rewriter, loc,
                                            cast<TypedAttr>(attr));
            else
              v = cast<Value>(*known);
          } else {
            v = readbackShapeEntryToHostOrExtract(rewriter, loc, op,
                                                  shapeOperand, i);
          }
          // With allowzero, keep zero as a literal extent. Otherwise, replace
          // it with the input dimension at this axis before -1 inference.
          // A zero beyond the input rank is invalid ONNX.
          if (!allowzero && i < inputRank) {
            mlir::Value isZero = mlir::arith::CmpIOp::create(
                rewriter, loc, mlir::arith::CmpIPredicate::eq, v, cZero);
            mlir::Value inputDimIdx =
                mlir::tensor::DimOp::create(rewriter, loc, data, i);
            mlir::Value inputDimElemTy = mlir::arith::IndexCastOp::create(
                rewriter, loc, elemTy, inputDimIdx);
            v = mlir::arith::SelectOp::create(rewriter, loc, isZero,
                                              inputDimElemTy, v);
          }
          dims.push_back(v);
          mayInfer[i] = !isNonnegativeShapeEntry(v);
        }

        // Do not depend on the data tensor's element count when no entry can
        // be -1. A late division would otherwise prevent pool-size hoisting.
        if (mayInfer.any()) {
          mlir::Value total = cOne;
          for (int64_t i : llvm::seq<int64_t>(inputRank)) {
            mlir::Value dimIdx = tensor::DimOp::create(rewriter, loc, data, i);
            mlir::Value dimI =
                arith::IndexCastOp::create(rewriter, loc, elemTy, dimIdx);
            total = arith::MulIOp::create(rewriter, loc, total, dimI);
          }
          mlir::Value posProduct = cOne;
          for (mlir::Value dim : dims) {
            mlir::Value positive = arith::CmpIOp::create(
                rewriter, loc, arith::CmpIPredicate::sgt, dim, cZero);
            mlir::Value factor =
                arith::SelectOp::create(rewriter, loc, positive, dim, cOne);
            posProduct =
                arith::MulIOp::create(rewriter, loc, posProduct, factor);
          }
          mlir::Value inferred =
              arith::DivSIOp::create(rewriter, loc, total, posProduct);
          for (int64_t i : llvm::seq<int64_t>(outputRank)) {
            if (!mayInfer[i])
              continue;
            mlir::Value isMinusOne = arith::CmpIOp::create(
                rewriter, loc, arith::CmpIPredicate::eq, dims[i], cMinusOne);
            dims[i] = arith::SelectOp::create(rewriter, loc, isMinusOne,
                                              inferred, dims[i]);
          }
        }

        // Build the resolved shape tensor and pass to tensor.reshape.
        auto newShapeTy =
            mlir::RankedTensorType::get({(int64_t)outputRank}, elemTy);
        mlir::Value newShape = mlir::tensor::FromElementsOp::create(
            rewriter, loc, newShapeTy, dims);

        auto reshapeOp = mlir::tensor::ReshapeOp::create(
            rewriter, loc, outputType, data, newShape);
        rewriter.replaceOp(op, reshapeOp.getResult());
        return mlir::success();
      }
      return rewriter.notifyMatchFailure(
          op, "dynamic reshape: shape operand not a rank-1 integer tensor "
              "matching the output rank");
    }

    int64_t numElems = inputType.getNumElements();
    if (numElems != outputType.getNumElements())
      return rewriter.notifyMatchFailure(op, "element count mismatch");

    auto flatType =
        mlir::RankedTensorType::get({numElems}, inputType.getElementType());

    mlir::ReassociationIndices allInputDims;
    for (int64_t i : llvm::seq<int64_t>(inputRank))
      allInputDims.push_back(i);
    llvm::SmallVector<mlir::ReassociationIndices> collapseReassoc = {
        allInputDims};
    auto collapsed = mlir::tensor::CollapseShapeOp::create(
        rewriter, loc, flatType, data, collapseReassoc);

    mlir::ReassociationIndices allOutputDims;
    for (int64_t i : llvm::seq<int64_t>(outputRank))
      allOutputDims.push_back(i);
    llvm::SmallVector<mlir::ReassociationIndices> expandReassoc = {
        allOutputDims};
    llvm::SmallVector<mlir::OpFoldResult> flatOutputShape;
    for (int64_t i : llvm::seq<int64_t>(outputRank))
      flatOutputShape.push_back(
          rewriter.getIndexAttr(outputType.getDimSize(i)));
    auto expanded = mlir::tensor::ExpandShapeOp::create(
        rewriter, loc, outputType, collapsed.getResult(), expandReassoc,
        flatOutputShape);

    rewriter.replaceOp(op, expanded.getResult());
    return mlir::success();
  }
};

//===----------------------------------------------------------------------===//
// Unsqueeze -> standard tensor ops (zero-cost metadata reinterpretation)
//===----------------------------------------------------------------------===//

/// Unsqueeze axes from the opset < 13 attribute or a constant operand.
static std::optional<llvm::SmallVector<int64_t>>
readUnsqueezeAxes(mlir::Operation *op, mlir::Value axes) {
  llvm::SmallVector<int64_t> values;
  if (auto attr = op->getAttrOfType<mlir::ArrayAttr>("axes")) {
    for (mlir::Attribute element : attr) {
      auto intAttr = mlir::dyn_cast<mlir::IntegerAttr>(element);
      if (!intAttr)
        return std::nullopt;
      values.push_back(intAttr.getValue().getSExtValue());
    }
    return values;
  }
  if (!axes || !axes.getDefiningOp())
    return std::nullopt;
  auto dense = mlir::dyn_cast_or_null<mlir::DenseIntElementsAttr>(
      axes.getDefiningOp()->getAttr("value"));
  if (!dense)
    return std::nullopt;
  for (const mlir::APInt &entry : dense.getValues<mlir::APInt>())
    values.push_back(entry.getSExtValue());
  return values;
}

/// Unsqueeze copies every non-inserted dim, so a static output extent is also
/// the input extent. Returns the input type with those extents filled in, or
/// null when nothing refines.
static mlir::RankedTensorType
refineUnsqueezeInput(mlir::RankedTensorType inputType,
                     mlir::RankedTensorType outputType,
                     llvm::ArrayRef<int64_t> axes) {
  int64_t outRank = outputType.getRank();
  if (static_cast<int64_t>(axes.size()) != outRank - inputType.getRank())
    return {};
  llvm::SmallVector<bool> inserted(outRank, false);
  for (int64_t axis : axes) {
    if (axis < 0)
      axis += outRank;
    if (axis < 0 || axis >= outRank || inserted[axis])
      return {};
    inserted[axis] = true;
  }
  llvm::SmallVector<int64_t> shape(inputType.getShape());
  bool changed = false;
  int64_t src = 0;
  for (int64_t i = 0; i < outRank; ++i) {
    if (inserted[i])
      continue;
    int64_t in = shape[src];
    int64_t out = outputType.getDimSize(i);
    if (mlir::ShapedType::isDynamic(in) && !mlir::ShapedType::isDynamic(out)) {
      shape[src] = out;
      changed = true;
    } else if (!mlir::ShapedType::isDynamic(in) &&
               !mlir::ShapedType::isDynamic(out) && in != out) {
      return {};
    }
    ++src;
  }
  if (!changed)
    return {};
  return mlir::RankedTensorType::get(shape, inputType.getElementType());
}

/// onnx.Unsqueeze -> tensor.expand_shape (zero-cost metadata operation).
///
/// The reassociation is computed from the input/output SHAPES, so the `axes`
/// operand is not required (it may even be a block-argument graph input after
/// a graph slice routes a folded `const_1d_*` axes tensor across a part
/// boundary). When the axes are known, static output extents over dynamic
/// input dims are first applied to the input with a `tensor.cast`:
/// `tensor<?x?x?xf32> -> tensor<?x1x28x28xf32>` has no expand_shape
/// reassociation until the input is `tensor<?x28x28xf32>`.
///
/// Before:
///   %r = onnx.Unsqueeze %x, %axes
///          : (tensor<?x?x128xf16>, tensor<1xi64>) -> tensor<?x?x128x1xf16>
/// After:
///   %r = tensor.expand_shape %x [[0], [1], [2, 3]]
///          output_shape [%b, %s, 128, 1]
///          : tensor<?x?x128xf16> into tensor<?x?x128x1xf16>
struct UnsqueezeToStdTensor : public mlir::RewritePattern {
  UnsqueezeToStdTensor(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Unsqueeze", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    mlir::Value data, axes;
    mlir::RankedTensorType inputType, outputType;
    if (auto result = validateSqueezeUnsqueezeOp(
            op, rewriter, "expand_shape", data, axes, inputType, outputType);
        failed(result))
      return result;

    mlir::RankedTensorType refinedType;
    if (auto axisValues = readUnsqueezeAxes(op, axes))
      refinedType = refineUnsqueezeInput(inputType, outputType, *axisValues);

    auto reassocOpt = mlir::getReassociationIndicesForReshape(
        refinedType ? refinedType : inputType, outputType);
    if (!reassocOpt)
      return rewriter.notifyMatchFailure(
          op, "cannot compute unsqueeze reassociation");
    // The output-shape builder declines these groups; reject them before the
    // refining cast so a failed rewrite leaves the IR unchanged.
    mlir::RankedTensorType sourceType = refinedType ? refinedType : inputType;
    for (auto [g, group] : llvm::enumerate(*reassocOpt)) {
      int64_t dynOut = countDynOutDims(outputType, group);
      if (dynOut > 1 || (dynOut == 1 && !sourceType.isDynamicDim(g)))
        return rewriter.notifyMatchFailure(
            op, "unsqueeze: group has no derivable output extent");
    }

    mlir::Location loc = op->getLoc();
    if (refinedType)
      data = mlir::tensor::CastOp::create(rewriter, loc, refinedType, data);
    // Unsqueeze only inserts unit dims, so every group keeps at most one
    // dynamic dim and no shape operand is needed.
    auto outputShape = buildExpandShapeOutputShape(rewriter, loc, data,
                                                   outputType, *reassocOpt);
    if (!outputShape)
      return rewriter.notifyMatchFailure(
          op, "unsqueeze: multi-dynamic reassociation group");
    auto expandOp = mlir::tensor::ExpandShapeOp::create(
        rewriter, loc, outputType, data, *reassocOpt, *outputShape);
    rewriter.replaceOp(op, expandOp.getResult());
    return mlir::success();
  }
};

//===----------------------------------------------------------------------===//
// Squeeze -> standard tensor ops (zero-cost metadata reinterpretation)
//===----------------------------------------------------------------------===//

/// Axes to drop, from the attribute or a constant operand. Negative axes are
/// normalized against `rank`. An unknown, out-of-range, or repeated axis
/// returns nullopt. A repeated axis is rejected, not merged.
static std::optional<llvm::SmallVector<int64_t>>
readSqueezeAxes(mlir::Operation *op, mlir::Value axesValue, int64_t rank) {
  llvm::SmallVector<int64_t> axes;
  if (auto dense = op->getAttrOfType<mlir::DenseI64ArrayAttr>("axes")) {
    axes.assign(dense.asArrayRef().begin(), dense.asArrayRef().end());
  } else if (auto array = op->getAttrOfType<mlir::ArrayAttr>("axes")) {
    for (mlir::Attribute attr : array) {
      auto intAttr = mlir::dyn_cast<mlir::IntegerAttr>(attr);
      if (!intAttr)
        return std::nullopt;
      axes.push_back(intAttr.getValue().getSExtValue());
    }
  } else if (axesValue) {
    mlir::DenseElementsAttr dense = getConstantDense(axesValue);
    // `lowerOnnxConstants` rewrites `onnx.Constant` to `hip.constant` before
    // this pattern runs. `getConstantDense` does not look at that carrier.
    if (!dense)
      if (auto constant = axesValue.getDefiningOp<ConstantOp>())
        dense = mlir::dyn_cast_or_null<mlir::DenseElementsAttr>(
            constant.getValueAttr());
    if (!dense || !dense.getElementType().isIntOrIndex())
      return std::nullopt;
    for (llvm::APInt element : dense.getValues<llvm::APInt>())
      axes.push_back(element.getSExtValue());
  } else {
    return std::nullopt;
  }
  if (axes.empty())
    return std::nullopt;
  llvm::SmallBitVector seen(rank);
  for (int64_t &axis : axes) {
    if (axis < 0)
      axis += rank;
    if (axis < 0 || axis >= rank || seen.test(axis))
      return std::nullopt;
    seen.set(axis);
  }
  return axes;
}

/// onnx.Squeeze -> tensor.collapse_shape (zero-cost metadata operation).
struct SqueezeToStdTensor : public mlir::RewritePattern {
  SqueezeToStdTensor(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Squeeze", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    mlir::Value data, axes;
    mlir::RankedTensorType inputType, outputType;
    if (auto result = validateSqueezeUnsqueezeOp(
            op, rewriter, "collapse_shape", data, axes, inputType, outputType);
        failed(result))
      return result;

    mlir::Location loc = op->getLoc();

    // Squeeze to a rank-0 scalar (typical case: a pooler reduces a [B,1]
    // statistic to a single value that is then consumed as a scalar
    // depth/index). A `tensor.collapse_shape` into rank-0 is only legal when
    // every collapsed input dim is a STATIC 1; an input with a dynamic or
    // non-unit dim (e.g. tensor<?x1xf16>) makes the verifier reject with "rank
    // 0 memrefs can only be extended/collapsed with/from ones". Squeeze
    // semantics guarantee every squeezed axis is size 1 at runtime, so slice
    // out the leading unit corner to a fully-static all-ones shape first
    // (zero-copy tensor.extract_slice), then collapse that to rank-0. The
    // full-extent slice folds away for an already-static all-ones input.
    //
    // Before:
    //   %r = onnx.Squeeze %x, %axes : (tensor<?x1xf16>, tensor<2xi64>)
    //          -> tensor<f16>
    // After:
    //   %s = tensor.extract_slice %x[0, 0] [1, 1] [1, 1]
    //          : tensor<?x1xf16> to tensor<1x1xf16>
    //   %r = tensor.collapse_shape %s [] : tensor<1x1xf16> into tensor<f16>
    if (outputType.getRank() == 0) {
      int64_t inputRank = inputType.getRank();
      llvm::SmallVector<mlir::OpFoldResult> offsets(inputRank,
                                                    rewriter.getIndexAttr(0));
      llvm::SmallVector<mlir::OpFoldResult> sizes(inputRank,
                                                  rewriter.getIndexAttr(1));
      llvm::SmallVector<mlir::OpFoldResult> strides(inputRank,
                                                    rewriter.getIndexAttr(1));
      llvm::SmallVector<int64_t> onesShape(inputRank, 1);
      auto onesType =
          mlir::RankedTensorType::get(onesShape, inputType.getElementType());
      mlir::Value unitCorner = mlir::tensor::ExtractSliceOp::create(
          rewriter, loc, onesType, data, offsets, sizes, strides);
      auto collapseOp = mlir::tensor::CollapseShapeOp::create(
          rewriter, loc, outputType, unitCorner,
          llvm::ArrayRef<mlir::ReassociationIndices>{});
      rewriter.replaceOp(op, collapseOp.getResult());
      return mlir::success();
    }

    mlir::Value collapseInput = data;
    mlir::RankedTensorType collapseType = inputType;
    auto reassocOpt =
        mlir::getReassociationIndicesForReshape(inputType, outputType);
    // A dynamic squeezed axis is not a static 1, so collapse_shape cannot
    // drop it directly. ONNX guarantees that axis is 1 at runtime. Slice it
    // to a unit extent, then collapse. A kept axis that is dynamic in the
    // input but static in the inferred result takes the result extent.
    if (!reassocOpt) {
      auto axesToDrop = readSqueezeAxes(op, axes, inputType.getRank());
      if (!axesToDrop || (int64_t)axesToDrop->size() !=
                             inputType.getRank() - outputType.getRank())
        return rewriter.notifyMatchFailure(
            op, "cannot compute squeeze reassociation");
      int64_t inputRank = inputType.getRank();
      llvm::SmallBitVector drop(inputRank);
      for (int64_t axis : *axesToDrop)
        drop.set(axis);
      // Decide the sliced shape before creating any op. A mismatch must
      // return failure with the IR unchanged: a tensor.dim created on the
      // way to that failure would survive the rejected match.
      llvm::SmallVector<int64_t> slicedShape;
      // Extent of each slice dimension. kDynamic is replaced by tensor.dim
      // only after the shape and its reassociation are both accepted.
      llvm::SmallVector<int64_t> sliceExtents;
      slicedShape.reserve(inputRank);
      sliceExtents.reserve(inputRank);
      int64_t outputAxis = 0;
      for (int64_t i = 0; i < inputRank; ++i) {
        int64_t dim = inputType.getDimSize(i);
        if (drop.test(i)) {
          if (!mlir::ShapedType::isDynamic(dim) && dim != 1)
            return rewriter.notifyMatchFailure(op, "squeezed axis is not 1");
          slicedShape.push_back(1);
          sliceExtents.push_back(1);
          continue;
        }
        int64_t outputDim = outputType.getDimSize(outputAxis++);
        if (mlir::ShapedType::isDynamic(dim))
          dim = outputDim;
        else if (!mlir::ShapedType::isDynamic(outputDim) && outputDim != dim)
          return rewriter.notifyMatchFailure(op, "kept axis extent mismatch");
        slicedShape.push_back(dim);
        sliceExtents.push_back(dim);
      }
      collapseType =
          mlir::RankedTensorType::get(slicedShape, inputType.getElementType());
      reassocOpt =
          mlir::getReassociationIndicesForReshape(collapseType, outputType);
      if (!reassocOpt)
        return rewriter.notifyMatchFailure(
            op, "cannot compute squeeze reassociation");

      llvm::SmallVector<mlir::OpFoldResult> offsets(inputRank,
                                                    rewriter.getIndexAttr(0));
      llvm::SmallVector<mlir::OpFoldResult> sizes;
      llvm::SmallVector<mlir::OpFoldResult> strides(inputRank,
                                                    rewriter.getIndexAttr(1));
      sizes.reserve(inputRank);
      for (int64_t i = 0; i < inputRank; ++i) {
        if (mlir::ShapedType::isDynamic(sliceExtents[i]))
          sizes.push_back(
              mlir::tensor::DimOp::create(rewriter, loc, data, i).getResult());
        else
          sizes.push_back(rewriter.getIndexAttr(sliceExtents[i]));
      }
      collapseInput = mlir::tensor::ExtractSliceOp::create(
          rewriter, loc, collapseType, data, offsets, sizes, strides);
    }

    auto collapseOp = mlir::tensor::CollapseShapeOp::create(
        rewriter, loc, outputType, collapseInput, *reassocOpt);
    rewriter.replaceOp(op, collapseOp.getResult());
    return mlir::success();
  }
};

//===----------------------------------------------------------------------===//
// Split -> standard tensor ops (zero-cost slice views)
//===----------------------------------------------------------------------===//

/// onnx.Split -> tensor.extract_slice operations (zero-cost metadata
/// operation).
///
/// Split divides a tensor into multiple chunks along a specified axis.
/// This is a zero-cost operation: it creates views into the input tensor
/// without copying data. We lower to standard MLIR tensor.extract_slice ops
/// which bufferize to memref.subview (zero-copy alias) and then to LLVM
/// pointer arithmetic. No HIP kernel is needed.
struct SplitToStdTensor : public mlir::RewritePattern {
  SplitToStdTensor(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Split", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    mlir::Value input = op->getOperand(0);
    auto inputType = mlir::dyn_cast<mlir::RankedTensorType>(input.getType());
    if (!inputType)
      return rewriter.notifyMatchFailure(op, "expected ranked tensor type");

    mlir::Location loc = op->getLoc();
    int64_t inputRank = inputType.getRank();
    unsigned numOutputs = op->getNumResults();

    // Every result is classified before the rewrite starts creating ops. A
    // pattern that gives up midway leaves those ops behind, so the greedy
    // driver re-runs it on every iteration and never converges -- the pass
    // then fails with no diagnostic at all.
    //
    // An exporter names an output it does not use with the empty string, and
    // the importer types that result `none`. Such a result has no shape to
    // slice; it becomes the `onnx.NoValue` placeholder the rest of the
    // lowering already reads as an omitted value.
    for (mlir::Value result : op->getResults())
      if (!mlir::isa<mlir::RankedTensorType, mlir::NoneType>(result.getType()))
        return rewriter.notifyMatchFailure(
            op, "expected ranked tensor or none result types");

    // Edge case: single output is identity operation
    if (numOutputs == 1 &&
        mlir::isa<mlir::RankedTensorType>(op->getResult(0).getType())) {
      rewriter.replaceOp(op, input);
      return mlir::success();
    }

    // Extract axis attribute (default 0)
    int64_t axis = 0;
    if (auto axisAttr = op->getAttrOfType<mlir::IntegerAttr>("axis"))
      axis = axisAttr.getSInt();

    // Normalize negative axis
    if (axis < 0)
      axis += inputRank;
    if (axis < 0 || axis >= inputRank)
      return rewriter.notifyMatchFailure(op, "axis out of range");

    // Determine split mode: equal splits or custom splits
    llvm::SmallVector<mlir::OpFoldResult> splitLengths;
    bool isEqualSplit = true;

    if (op->getNumOperands() == 2) {
      // Check if second operand is onnx.NoValue (representing none/optional)
      mlir::Value splitInput = op->getOperand(1);
      auto splitDefOp = splitInput.getDefiningOp();

      // Handle onnx.NoValue: treat as equal split
      if (splitDefOp &&
          splitDefOp->getName().getStringRef() == "onnx.NoValue") {
        isEqualSplit = true;
      } else {
        // Custom splits: prefer inspectable compile-time constants/carriers
        // when available, but also support runtime split-length tensors.
        mlir::DenseElementsAttr splitAttr;
        if (splitDefOp && mlir::isa<mlir::arith::ConstantOp>(splitDefOp))
          if (auto constOp =
                  mlir::dyn_cast<mlir::arith::ConstantOp>(splitDefOp))
            splitAttr =
                mlir::dyn_cast<mlir::DenseElementsAttr>(constOp.getValue());
        if (!splitAttr && splitDefOp && splitDefOp->hasAttr("value"))
          splitAttr = mlir::dyn_cast<mlir::DenseElementsAttr>(
              splitDefOp->getAttr("value"));

        if (splitAttr) {
          // Extract split lengths as index attributes
          for (auto val : splitAttr.getValues<mlir::APInt>())
            splitLengths.push_back(rewriter.getIndexAttr(val.getSExtValue()));

          if (splitLengths.size() != numOutputs)
            return rewriter.notifyMatchFailure(
                op, "split lengths count must match number of outputs");

          // Validate sum of splits equals axis dimension (if axis is static)
          if (!inputType.isDynamicDim(axis)) {
            int64_t axisDimSize = inputType.getDimSize(axis);
            int64_t splitSum = 0;
            for (const auto &length : splitLengths) {
              if (auto attr =
                      llvm::dyn_cast_if_present<mlir::Attribute>(length)) {
                auto intAttr = mlir::dyn_cast<mlir::IntegerAttr>(attr);
                if (intAttr) {
                  splitSum += intAttr.getInt();
                } else {
                  splitSum = -1;
                  break;
                }
              } else {
                splitSum = -1;
                break;
              }
            }
            if (splitSum >= 0 && splitSum != axisDimSize) {
              return rewriter.notifyMatchFailure(
                  op, "sum of split lengths must equal axis dimension size");
            }
          }
        } else {
          // Runtime path: read split lengths element-by-element.
          auto splitType =
              mlir::dyn_cast<mlir::RankedTensorType>(splitInput.getType());
          if (!splitType || splitType.getRank() != 1)
            return rewriter.notifyMatchFailure(
                op, "split input must be a rank-1 tensor");
          if (!splitType.getElementType().isIntOrIndex())
            return rewriter.notifyMatchFailure(
                op, "split input element type must be integer or index");
          if (!splitType.isDynamicDim(0) &&
              splitType.getDimSize(0) != static_cast<int64_t>(numOutputs))
            return rewriter.notifyMatchFailure(
                op, "split lengths count must match number of outputs");

          auto indexType = rewriter.getIndexType();
          for (unsigned i = 0; i < numOutputs; ++i) {
            mlir::Value idx =
                rewriter.create<mlir::arith::ConstantIndexOp>(loc, i);
            mlir::Value len = rewriter.create<mlir::tensor::ExtractOp>(
                loc, splitInput, mlir::ValueRange{idx});
            if (len.getType() != indexType)
              len = rewriter.create<mlir::arith::IndexCastOp>(loc, indexType,
                                                              len);
            splitLengths.push_back(len);
          }
        }

        isEqualSplit = false;
      }
    }

    // Handle equal splits
    if (isEqualSplit && !inputType.isDynamicDim(axis)) {
      // A static axis needs no index arithmetic. ONNX sizes every chunk but
      // the last at ceil(extent / outputs), and gives the last the remainder,
      // so these lengths agree with the result types the importer declared --
      // which matters for a `none` result, the one case below with no result
      // type of its own to measure.
      int64_t axisDimSize = inputType.getDimSize(axis);
      int64_t chunkSize = llvm::divideCeil(axisDimSize, numOutputs);
      int64_t lastChunkSize =
          axisDimSize - chunkSize * static_cast<int64_t>(numOutputs - 1);
      if (lastChunkSize <= 0)
        return rewriter.notifyMatchFailure(
            op, "more outputs than the axis extent can be split into");
      splitLengths.append(numOutputs - 1, rewriter.getIndexAttr(chunkSize));
      splitLengths.push_back(rewriter.getIndexAttr(lastChunkSize));
    } else if (isEqualSplit) {
      mlir::Value axisDim =
          rewriter.create<mlir::tensor::DimOp>(loc, input, axis);
      mlir::Value numOutputsVal =
          rewriter.create<mlir::arith::ConstantIndexOp>(loc, numOutputs);
      mlir::Value chunkSize =
          rewriter.create<mlir::arith::DivUIOp>(loc, axisDim, numOutputsVal);

      // For equal splits: all outputs except possibly the last have size
      // chunkSize The last output gets the remainder: axis_size -
      // (num_outputs-1) * chunkSize
      for (unsigned i = 0; i < numOutputs - 1; ++i)
        splitLengths.push_back(chunkSize);

      // Last chunk size = axis_size - sum(previous chunks)
      // = axis_size - (num_outputs - 1) * chunkSize
      // Note: numOutputs is always >= 2 here (single output case returns early)
      mlir::Value numPrevChunks =
          rewriter.create<mlir::arith::ConstantIndexOp>(loc, numOutputs - 1);
      mlir::Value prevTotal =
          rewriter.create<mlir::arith::MulIOp>(loc, chunkSize, numPrevChunks);
      mlir::Value lastChunkSize =
          rewriter.create<mlir::arith::SubIOp>(loc, axisDim, prevTotal);
      splitLengths.push_back(lastChunkSize);
    }

    // Generate extract_slice for each output
    llvm::SmallVector<mlir::Value> replacements;
    mlir::OpFoldResult currentOffset = rewriter.getIndexAttr(0);

    // IMPORTANT: Use the actual slice size (which may differ from
    // splitLengths[i] when output type has static dimension). This ensures
    // correct offset calculation.
    auto advanceOffset = [&](mlir::OpFoldResult actualSliceSize) {
      // Keep a static split static: a running offset built from index ops
      // would leave this "zero-cost view" carrying index arithmetic.
      std::optional<int64_t> offsetConst =
          mlir::getConstantIntValue(currentOffset);
      std::optional<int64_t> sizeConst =
          mlir::getConstantIntValue(actualSliceSize);
      if (offsetConst && sizeConst) {
        currentOffset = rewriter.getIndexAttr(*offsetConst + *sizeConst);
        return;
      }
      mlir::Value offsetVal =
          mlir::getValueOrCreateConstantIndexOp(rewriter, loc, currentOffset);
      mlir::Value lengthVal =
          mlir::getValueOrCreateConstantIndexOp(rewriter, loc, actualSliceSize);
      currentOffset =
          rewriter.create<mlir::arith::AddIOp>(loc, offsetVal, lengthVal)
              .getResult();
    };

    for (unsigned i = 0; i < numOutputs; ++i) {
      mlir::Type resultType = op->getResult(i).getType();
      auto outputType = mlir::dyn_cast<mlir::RankedTensorType>(resultType);

      // A `none` result is not sliced, but the chunk it stands for still
      // shifts the offset of every result after it.
      if (!outputType) {
        mlir::OperationState noValue(loc, "onnx.NoValue");
        noValue.addTypes(resultType);
        noValue.addAttribute("value", rewriter.getUnitAttr());
        replacements.push_back(rewriter.create(noValue)->getResult(0));
        if (i < numOutputs - 1)
          advanceOffset(splitLengths[i]);
        continue;
      }

      // Track the actual slice size used for this output (for offset
      // calculation)
      mlir::OpFoldResult actualSliceSize;

      // Build offsets, sizes, strides arrays
      llvm::SmallVector<mlir::OpFoldResult> offsets, sizes, strides;
      for (int64_t dim = 0; dim < inputRank; ++dim) {
        if (dim == axis) {
          // Axis dimension: use computed offset and split length
          offsets.push_back(currentOffset);

          // For the size: if the output dimension is static, use static attr;
          // otherwise use the dynamic value
          if (!outputType.isDynamicDim(dim)) {
            int64_t staticSize = outputType.getDimSize(dim);
            sizes.push_back(rewriter.getIndexAttr(staticSize));
            actualSliceSize = rewriter.getIndexAttr(staticSize);

            // Validate consistency: static output size must match split length
            if (!isEqualSplit) {
              // For custom splits, verify the split length matches
              if (auto attr = llvm::dyn_cast_if_present<mlir::Attribute>(
                      splitLengths[i])) {
                if (auto intAttr = mlir::dyn_cast<mlir::IntegerAttr>(attr)) {
                  if (intAttr.getInt() != staticSize) {
                    return rewriter.notifyMatchFailure(
                        op, "custom split length does not match static output "
                            "dimension");
                  }
                }
              }
            }
          } else {
            sizes.push_back(splitLengths[i]);
            actualSliceSize = splitLengths[i];
          }
        } else {
          // Other dimensions: identity (offset=0, size=dim_size, stride=1)
          offsets.push_back(rewriter.getIndexAttr(0));
          if (outputType.isDynamicDim(dim)) {
            mlir::Value dimSize =
                rewriter.create<mlir::tensor::DimOp>(loc, input, dim);
            sizes.push_back(dimSize);
          } else {
            sizes.push_back(rewriter.getIndexAttr(outputType.getDimSize(dim)));
          }
        }
        strides.push_back(rewriter.getIndexAttr(1));
      }

      // An equal split of a static axis has a constant chunk size. Write
      // that size into the extract_slice result when the declared axis is
      // still dynamic, then cast back so users keep the original type.
      mlir::RankedTensorType sliceType = outputType;
      if (auto chunk = mlir::getConstantIntValue(actualSliceSize)) {
        if (outputType.isDynamicDim(axis)) {
          llvm::SmallVector<int64_t> refined(outputType.getShape());
          refined[axis] = *chunk;
          sliceType =
              mlir::RankedTensorType::get(refined, outputType.getElementType());
        }
      }

      // Create extract_slice operation using OpBuilder
      // This will properly decompose OpFoldResults into static attrs and
      // dynamic operands
      mlir::OperationState state(
          loc, mlir::tensor::ExtractSliceOp::getOperationName());
      mlir::tensor::ExtractSliceOp::build(rewriter, state, sliceType, input,
                                          offsets, sizes, strides);
      auto sliceOp = rewriter.create(state);
      mlir::Value result = sliceOp->getResult(0);
      if (sliceType != outputType)
        result =
            mlir::tensor::CastOp::create(rewriter, loc, outputType, result);
      replacements.push_back(result);

      // Update offset for next slice
      if (i < numOutputs - 1)
        advanceOffset(actualSliceSize);
    }

    rewriter.replaceOp(op, replacements);
    return mlir::success();
  }
};

} // namespace

void populateReshapeConversionPatterns(RewritePatternSet &patterns,
                                       MLIRContext *ctx) {
  patterns.add<ReshapeToStdTensor, UnsqueezeToStdTensor, SqueezeToStdTensor,
               SplitToStdTensor>(ctx);
}

void simplifyReshapeShapeComputations(func::FuncOp funcOp) {
  RewritePatternSet patterns(funcOp.getContext());
  patterns.add<ForwardHostShapeEntry, FoldImpossibleReshapeInference>(
      funcOp.getContext());
  // Visit definitions before their users. Do not run general folding here.
  // The normal canonicalizer removes dead inference arithmetic later.
  walkAndApplyPatterns(funcOp, std::move(patterns));
}

} // namespace hip
} // namespace mlir

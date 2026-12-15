#include "HipToXIRUtils.h"
#include "llvm/Support/raw_ostream.h"

#include <limits>

namespace mlir::hip {
using namespace mlir;
namespace {
FailureOr<Value> convertSpatialRearrangement(Operation *operation,
                                             PatternRewriter &rewriter,
                                             ConversionState &state) {
  auto resultType = cast<RankedTensorType>(operation->getResult(0).getType());
  auto transpose = operation->getOperand(0).getDefiningOp<xmc::TransposeOp>();
  if (!transpose || resultType.getRank() != 4)
    return failure();
  auto reshape = transpose.getInput().getDefiningOp<xmc::ReshapeOp>();
  if (!reshape || reshape->getNumOperands() != 1 ||
      failed(checkAttributes(reshape, {"shape"})) ||
      failed(checkAttributes(transpose, {"perms"})))
    return failure();
  auto inputType = dyn_cast<RankedTensorType>(reshape.getInput().getType());
  auto expandedType = cast<RankedTensorType>(reshape.getType());
  if (!inputType || !inputType.hasStaticShape() || inputType.getRank() != 4 ||
      !expandedType.hasStaticShape() || expandedType.getRank() != 6 ||
      inputType.getElementType() != resultType.getElementType())
    return failure();
  SmallVector<int64_t> permutation;
  for (Attribute attribute : transpose.getPerms())
    permutation.push_back(cast<IntegerAttr>(attribute).getInt());
  bool spaceToDepth = permutation == SmallVector<int64_t>({0, 3, 5, 1, 2, 4});
  bool dcr = permutation == SmallVector<int64_t>({0, 3, 4, 1, 5, 2});
  bool crd = permutation == SmallVector<int64_t>({0, 1, 4, 2, 5, 3});
  if (!spaceToDepth && !dcr && !crd)
    return failure();
  auto input = inputType.getShape();
  auto output = resultType.getShape();
  auto expanded = expandedType.getShape();
  int64_t block = expanded[spaceToDepth ? 3 : dcr ? 1 : 2];
  if (block <= 1 || block > std::numeric_limits<int32_t>::max() ||
      output[0] != input[0])
    return failure();
  int64_t square = block * block;
  SmallVector<int64_t> expected;
  if (spaceToDepth) {
    if (input[2] % block || input[3] % block || output[1] % square ||
        output[1] / square != input[1] || output[2] != input[2] / block ||
        output[3] != input[3] / block)
      return failure();
    expected = {input[0], input[1], output[2], block, output[3], block};
  } else {
    if (input[1] % square || input[1] / square != output[1] ||
        output[2] % block || output[3] % block ||
        output[2] / block != input[2] || output[3] / block != input[3])
      return failure();
    expected = dcr ? SmallVector<int64_t>{input[0], block, block, output[1], input[2], input[3]}
                   : SmallVector<int64_t>{input[0], output[1], block, block, input[2], input[3]};
  }
  if (expanded != ArrayRef<int64_t>(expected))
    return failure();
  XIRBuilder builder(operation, rewriter, state);
  Value nativeInput = builder.transpose(reshape.getInput(), {0, 2, 3, 1},
                                         operation->getLoc());
  auto nativeType = RankedTensorType::get({output[0], output[2], output[3], output[1]},
                                          resultType.getElementType());
  SmallVector<NamedAttribute> attributes{
      rewriter.getNamedAttr("block_size", rewriter.getI64IntegerAttr(block))};
  if (!spaceToDepth)
    attributes.push_back(rewriter.getNamedAttr("mode", rewriter.getStringAttr(dcr ? "DCR" : "CRD")));
  auto spatial = builder.create(spaceToDepth ? "xir.space_to_depth" : "xir.gstiling",
                                 nativeType, nativeInput, attributes,
                                 operation->getLoc());
  propagateTransposeResultNames(operation->getResult(0), spatial, {0, 2, 3, 1});
  return builder.transpose(spatial->getResult(0), {0, 3, 1, 2}, operation->getLoc());
}

struct ExpandToXIR : XIRConversionPattern {
  ExpandToXIR(MLIRContext *context, ConversionState &state)
      : XIRConversionPattern("hip.expand", context, state) {}

  LogicalResult convert(Operation *operation,
                        PatternRewriter &rewriter) const override {
    if (operation->getNumOperands() != 4 ||
        failed(validateHipOperation(operation)) ||
        failed(checkAttributes(operation, {})))
      return failure();
    Value input = operation->getOperand(1);
    Value shape = operation->getOperand(2);
    auto inputType = cast<RankedTensorType>(input.getType());
    auto shapeType = cast<RankedTensorType>(shape.getType());
    auto resultType = cast<RankedTensorType>(operation->getResult(0).getType());
    auto constant = shape.getDefiningOp<xmc::ConstOp>();
    auto values = constant ? dyn_cast<DenseIntElementsAttr>(constant.getValueAttr())
                           : DenseIntElementsAttr{};
    if (!values || shapeType.getRank() != 1 ||
        !shapeType.getElementType().isSignlessInteger(64) ||
        inputType.getElementType() != resultType.getElementType())
      return failure();
    SmallVector<int64_t> requested;
    for (const APInt &value : values.getValues<APInt>()) {
      if (value.getSExtValue() <= 0)
        return failure();
      requested.push_back(value.getSExtValue());
    }
    int64_t rank = std::max<int64_t>(inputType.getRank(), requested.size());
    if (resultType.getRank() != rank)
      return failure();
    for (int64_t offset = 0; offset < rank; ++offset) {
      int64_t inputExtent = offset < inputType.getRank()
                                ? inputType.getDimSize(inputType.getRank() - 1 - offset) : 1;
      int64_t targetExtent = offset < static_cast<int64_t>(requested.size())
                                 ? requested[requested.size() - 1 - offset] : 1;
      if ((inputExtent != targetExtent && inputExtent != 1 && targetExtent != 1) ||
          resultType.getDimSize(rank - 1 - offset) != std::max(inputExtent, targetExtent))
        return failure();
    }
    XIRBuilder builder(operation, rewriter, state);
    auto *replacement = builder.create("xir.expand", resultType,
        ValueRange{input, shape}, {}, operation->getLoc());
    if (auto names = operation->getAttr("ResultNames"))
      replacement->setAttr("ResultNames", names);
    rewriter.replaceOp(operation, replacement->getResults());
    return success();
  }
};

struct CastToXIR : XIRConversionPattern {
  CastToXIR(MLIRContext *context, ConversionState &state)
      : XIRConversionPattern("hip.cast", context, state) {}

  LogicalResult convert(Operation *operation,
                        PatternRewriter &rewriter) const override {
    if (failed(validateHipOperation(operation)) ||
        failed(checkAttributes(operation, {"to"})) ||
        operation->getNumOperands() != 3)
      return failure();
    auto input = operation->getOperand(1);
    auto inputType = cast<RankedTensorType>(input.getType());
    auto resultType = cast<RankedTensorType>(operation->getResult(0).getType());
    auto target = operation->getAttrOfType<IntegerAttr>("to");
    if (!target || inputType.getShape() != resultType.getShape())
      return failure();
    Type element = resultType.getElementType();
    auto integer = dyn_cast<IntegerType>(element);
    bool compatible = false;
    switch (target.getInt()) {
    case 1: compatible = element.isF32(); break;
    case 10: compatible = element.isF16(); break;
    case 16: compatible = element.isBF16(); break;
    case 2:
    case 3: compatible = integer && integer.getWidth() == 8; break;
    case 4:
    case 5: compatible = integer && integer.getWidth() == 16; break;
    case 6:
    case 12: compatible = integer && integer.getWidth() == 32; break;
    case 7:
    case 13: compatible = integer && integer.getWidth() == 64; break;
    default: return failure();
    }
    if (!compatible)
      return failure();
    std::string dataType;
    llvm::raw_string_ostream stream(dataType);
    element.print(stream);
    stream.flush();
    XIRBuilder builder(operation, rewriter, state);
    auto *replacement = builder.create("xir.cast", resultType, input,
        {rewriter.getNamedAttr("data_type", rewriter.getStringAttr(dataType))},
        operation->getLoc());
    if (auto names = operation->getAttr("ResultNames"))
      replacement->setAttr("ResultNames", names);
    rewriter.replaceOp(operation, replacement->getResults());
    return success();
  }
};

struct ShapeToXIR : XIRConversionPattern {
  ShapeToXIR(StringRef name, MLIRContext *context, ConversionState &state)
      : XIRConversionPattern(name, context, state) {}

  LogicalResult convert(Operation *operation,
                        PatternRewriter &rewriter) const override {
    if (failed(checkAttributes(operation, {"reassociation", "static_output_shape"})) ||
        operation->getNumOperands() != 1)
      return failure();
    auto inputType = cast<RankedTensorType>(operation->getOperand(0).getType());
    auto resultType = cast<RankedTensorType>(operation->getResult(0).getType());
    if (inputType.getElementType() != resultType.getElementType() ||
        inputType.getNumElements() != resultType.getNumElements())
      return failure();
    if (operation->getOperand(0).getDefiningOp<tensor::EmptyOp>()) {
      auto replacement = rewriter.create<tensor::EmptyOp>(
          operation->getLoc(), resultType.getShape(), resultType.getElementType());
      rewriter.replaceOp(operation, replacement.getResult());
      return success();
    }
    SmallVector<int32_t> shape;
    for (int64_t extent : resultType.getShape()) {
      if (extent > std::numeric_limits<int32_t>::max())
        return failure();
      shape.push_back(extent);
    }
    XIRBuilder builder(operation, rewriter, state);
    Operation *result = nullptr;
    auto rearrangement = convertSpatialRearrangement(operation, rewriter, state);
    if (succeeded(rearrangement))
      result = rearrangement->getDefiningOp();
    else
      result = builder.create("xir.reshape", resultType,
                                  operation->getOperand(0),
                                  {rewriter.getNamedAttr("shape",
                                                         rewriter.getI32ArrayAttr(shape))},
                                  operation->getLoc());
    if (auto names = operation->getAttrOfType<ArrayAttr>("ResultNames"))
      result->setAttr("ResultNames", names);
    rewriter.replaceOp(operation, result->getResults());
    return success();
  }
};

struct GatherToXIR : XIRConversionPattern {
  GatherToXIR(StringRef name, MLIRContext *context, ConversionState &state)
      : XIRConversionPattern(name, context, state) {}

  LogicalResult convert(Operation *operation,
                        PatternRewriter &rewriter) const override {
    if (failed(validateHipOperation(operation)) ||
        failed(checkAttributes(operation, {"axis"})) ||
        operation->getNumOperands() != 4)
      return failure();
    Value data = operation->getOperand(1);
    Value indices = operation->getOperand(2);
    auto inputType = cast<RankedTensorType>(data.getType());
    auto indicesType = cast<RankedTensorType>(indices.getType());
    auto resultType = cast<RankedTensorType>(operation->getResult(0).getType());
    auto indexElement = dyn_cast<IntegerType>(indicesType.getElementType());
    if (!indexElement || !indexElement.isSignless() ||
        (indexElement.getWidth() != 32 && indexElement.getWidth() != 64) ||
        inputType.getElementType() != resultType.getElementType())
      return failure();
    auto axisAttr = operation->getAttrOfType<IntegerAttr>("axis");
    int64_t axis = axisAttr ? axisAttr.getInt() : 0;
    if (axis < 0)
      axis += inputType.getRank();
    if (axis < 0 || axis >= inputType.getRank() ||
        axis > std::numeric_limits<int32_t>::max())
      return failure();
    bool elements = operation->getName().getStringRef() == "hip.gather_elements";
    if (elements && indexElement.getWidth() != 32)
      return failure();
    SmallVector<int64_t> shape;
    if (elements) {
      if (indicesType.getRank() != inputType.getRank())
        return failure();
      for (int64_t dimension = 0; dimension < inputType.getRank(); ++dimension)
        if (dimension != axis &&
            indicesType.getDimSize(dimension) > inputType.getDimSize(dimension))
          return failure();
      llvm::append_range(shape, indicesType.getShape());
    } else {
      llvm::append_range(shape, inputType.getShape().take_front(axis));
      llvm::append_range(shape, indicesType.getShape());
      llvm::append_range(shape, inputType.getShape().drop_front(axis + 1));
    }
    if (ArrayRef<int64_t>(shape) != resultType.getShape())
      return failure();
    if (auto constant = indices.getDefiningOp<xmc::ConstOp>()) {
      auto values = dyn_cast<DenseIntElementsAttr>(constant.getValueAttr());
      if (!values)
        return failure();
      for (APInt value : values.getValues<APInt>()) {
        int64_t index = value.getSExtValue();
        if (index < -inputType.getDimSize(axis) || index >= inputType.getDimSize(axis))
          return failure();
      }
      if (!elements && indicesType.getRank() == 0 &&
          llvm::all_of(inputType.getShape(), [](int64_t extent) {
            return extent <= std::numeric_limits<int32_t>::max();
          })) {
        int64_t index = (*values.getValues<APInt>().begin()).getSExtValue();
        if (index < 0)
          index += inputType.getDimSize(axis);
        SmallVector<int32_t> begin(inputType.getRank(), 0);
        SmallVector<int32_t> end(inputType.getShape().begin(), inputType.getShape().end());
        SmallVector<int32_t> strides(inputType.getRank(), 1);
        SmallVector<int64_t> slicedShape(inputType.getShape());
        begin[axis] = index;
        end[axis] = index + 1;
        slicedShape[axis] = 1;
        auto slicedType = RankedTensorType::get(slicedShape, inputType.getElementType());
        XIRBuilder builder(operation, rewriter, state);
        auto *slice = builder.create("xir.strided_slice", slicedType, data,
            {rewriter.getNamedAttr("begin", rewriter.getI32ArrayAttr(begin)),
             rewriter.getNamedAttr("end", rewriter.getI32ArrayAttr(end)),
             rewriter.getNamedAttr("strides", rewriter.getI32ArrayAttr(strides))},
            operation->getLoc());
        if (auto names = operation->getAttrOfType<ArrayAttr>("ResultNames")) {
          if (names.size() == 1) {
            SmallVector<Attribute> lineage;
            if (auto chain = dyn_cast<ArrayAttr>(names[0]))
              llvm::append_range(lineage, chain);
            else if (isa<StringAttr>(names[0]))
              lineage.push_back(names[0]);
            if (!lineage.empty() && isa<StringAttr>(lineage.front())) {
              lineage.push_back(rewriter.getArrayAttr({
                  rewriter.getStringAttr("Reshape"),
                  rewriter.getI64ArrayAttr(resultType.getShape()),
                  rewriter.getI64ArrayAttr(slicedShape)}));
              slice->setAttr("ResultNames", rewriter.getArrayAttr({rewriter.getArrayAttr(lineage)}));
            }
          }
        }
        SmallVector<int32_t> resultShape(resultType.getShape().begin(), resultType.getShape().end());
        auto *result = builder.create("xir.reshape", resultType, slice->getResult(0),
            {rewriter.getNamedAttr("shape", rewriter.getI32ArrayAttr(resultShape))},
            operation->getLoc());
        if (auto names = operation->getAttr("ResultNames"))
          result->setAttr("ResultNames", names);
        rewriter.replaceOp(operation, result->getResults());
        return success();
      }
    }
    SmallVector<NamedAttribute> attributes{rewriter.getNamedAttr(
        "axis", elements ? rewriter.getIntegerAttr(
                              IntegerType::get(rewriter.getContext(), 64, IntegerType::Signed), axis)
                          : rewriter.getI32IntegerAttr(axis))};
    if (!elements && indicesType.getRank() == 0)
      attributes.push_back(rewriter.getNamedAttr("scalar_index", rewriter.getBoolAttr(true)));
    XIRBuilder builder(operation, rewriter, state);
    auto *replacement = builder.create(elements ? "xir.gather_elements" : "xir.gather",
        resultType, {data, indices}, attributes, operation->getLoc());
    if (auto names = operation->getAttr("ResultNames"))
      replacement->setAttr("ResultNames", names);
    rewriter.replaceOp(operation, replacement->getResults());
    return success();
  }
};

struct SliceToXIR : XIRConversionPattern {
  SliceToXIR(MLIRContext *context, ConversionState &state)
      : XIRConversionPattern("tensor.extract_slice", context, state) {}

  LogicalResult convert(Operation *operation,
                        PatternRewriter &rewriter) const override {
    auto slice = cast<tensor::ExtractSliceOp>(operation);
    if (operation->getNumOperands() != 1 ||
        failed(checkAttributes(operation, {"static_offsets", "static_sizes",
                                            "static_strides", "operandSegmentSizes"})))
      return failure();
    auto inputType = cast<RankedTensorType>(slice.getSource().getType());
    auto resultType = cast<RankedTensorType>(slice.getType());
    SmallVector<int32_t> begin, end, strides, shape;
    for (int64_t axis = 0; axis < inputType.getRank(); ++axis) {
      int64_t offset = slice.getStaticOffsets()[axis];
      int64_t size = slice.getStaticSizes()[axis];
      int64_t stride = slice.getStaticStrides()[axis];
      __int128 last = static_cast<__int128>(offset) +
                      static_cast<__int128>(size - 1) * stride;
      if (offset < 0 || size <= 0 || stride <= 0 ||
          last >= inputType.getDimSize(axis) ||
          inputType.getDimSize(axis) > std::numeric_limits<int32_t>::max() ||
          stride > std::numeric_limits<int32_t>::max())
        return failure();
      begin.push_back(offset);
      end.push_back(static_cast<int64_t>(std::min<__int128>(
          last + stride, inputType.getDimSize(axis))));
      strides.push_back(stride);
    }
    for (int64_t extent : resultType.getShape()) {
      if (extent > std::numeric_limits<int32_t>::max())
        return failure();
      shape.push_back(extent);
    }
    auto slicedType = RankedTensorType::get(slice.getStaticSizes(),
                                            inputType.getElementType());
    XIRBuilder builder(operation, rewriter, state);
    Operation *result = builder.create(
        "xir.strided_slice", slicedType, slice.getSource(),
        {rewriter.getNamedAttr("begin", rewriter.getI32ArrayAttr(begin)),
         rewriter.getNamedAttr("end", rewriter.getI32ArrayAttr(end)),
         rewriter.getNamedAttr("strides", rewriter.getI32ArrayAttr(strides))},
        operation->getLoc());
    if (slicedType != resultType)
      result = builder.create("xir.reshape", resultType, result->getResult(0),
                              {rewriter.getNamedAttr("shape", rewriter.getI32ArrayAttr(shape))},
                              operation->getLoc());
    if (auto names = operation->getAttrOfType<ArrayAttr>("ResultNames"))
      result->setAttr("ResultNames", names);
    rewriter.replaceOp(operation, result->getResults());
    return success();
  }
};
}

void populateShapeConversionPatterns(RewritePatternSet &patterns,
                                     ConversionState &state) {
  patterns.add<CastToXIR>(patterns.getContext(), state);
  patterns.add<ExpandToXIR>(patterns.getContext(), state);
  patterns.add<ShapeToXIR>("tensor.collapse_shape", patterns.getContext(), state);
  patterns.add<ShapeToXIR>("tensor.expand_shape", patterns.getContext(), state);
  patterns.add<SliceToXIR>(patterns.getContext(), state);
  patterns.add<GatherToXIR>("hip.gather", patterns.getContext(), state);
  patterns.add<GatherToXIR>("hip.gather_elements", patterns.getContext(), state);
}

}

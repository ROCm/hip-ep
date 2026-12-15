#include "HipToXIRUtils.h"

#include <cstring>

namespace mlir::hip {
using namespace mlir;

FailureOr<Value> XIRBuilder::convertConv(Operation *operation,
                                         ValueRange inputs,
                                         RankedTensorType resultType) {
  bool transposed = operation->getName().getStringRef() == "hip.conv_transpose";
  SmallVector<StringRef> supported{"kernel_shape", "strides", "pads",
                                    "dilations", "group"};
  if (transposed)
    supported.push_back("output_padding");
  if (failed(checkAttributes(operation, supported)))
    return failure();
  if (inputs.size() < 2 || inputs.size() > 3) {
    operation->emitError(
        "HipToXIR convolution requires input, weights, and optional bias");
    return failure();
  }
  auto inputType = cast<RankedTensorType>(inputs[0].getType());
  auto weightType = cast<RankedTensorType>(inputs[1].getType());
  if (inputType.getRank() != 4 || weightType.getRank() != 4 ||
      resultType.getRank() != 4 ||
      !isa<FloatType>(inputType.getElementType()) ||
      inputType.getElementType() != weightType.getElementType() ||
      inputType.getElementType() != resultType.getElementType()) {
    operation->emitError("HipToXIR convolution requires rank-4 NCHW/OIHW "
                         "tensors of one floating type");
    return failure();
  }
  auto kernel = getArray(operation, "kernel_shape", 2);
  auto strides = getArray(operation, "strides", 2);
  auto pads = getArray(operation, "pads", 4);
  auto dilations = getArray(operation, "dilations", 2);
  auto groupAttr = operation->getAttrOfType<IntegerAttr>("group");
  if (failed(kernel) || failed(strides) || failed(pads) || failed(dilations) ||
      !groupAttr)
    return failure();
  int64_t group = groupAttr.getInt();
  int64_t channels = inputType.getDimSize(1);
  int64_t outputChannels = weightType.getDimSize(transposed ? 1 : 0);
  bool depthwise = !transposed && group == channels &&
                   group == outputChannels && group > 1;
  if (group != 1 && !depthwise) {
    operation->emitError(
        "HipToXIR supports group=1 or depthwise convolution with multiplier=1");
    return failure();
  }
  if (weightType.getDimSize(transposed ? 0 : 1) != channels / group ||
      resultType.getDimSize(0) != inputType.getDimSize(0) ||
      resultType.getDimSize(1) != outputChannels) {
    operation->emitError(
        "HipToXIR convolution channel or batch dimensions disagree");
    return failure();
  }
  SmallVector<int64_t> outputPadding{0, 0};
  if (transposed) {
    auto padding = getArray(operation, "output_padding", 2);
    if (failed(padding))
      return failure();
    outputPadding = *padding;
  }
  for (unsigned axis = 0; axis < 2; ++axis) {
    if ((*kernel)[axis] != weightType.getDimSize(axis + 2) ||
        (*strides)[axis] <= 0 || (*dilations)[axis] <= 0 || (*pads)[axis] < 0 ||
        (*pads)[axis + 2] < 0) {
      operation->emitError("HipToXIR convolution has invalid kernel, stride, "
                           "dilation, or padding");
      return failure();
    }
    if (transposed) {
      __int128 extent =
          static_cast<__int128>(inputType.getDimSize(axis + 2) - 1) *
              (*strides)[axis] +
          static_cast<__int128>((*dilations)[axis]) * ((*kernel)[axis] - 1) +
          1 + outputPadding[axis] - (*pads)[axis] - (*pads)[axis + 2];
      if (outputPadding[axis] < 0 ||
          (outputPadding[axis] >= (*strides)[axis] &&
           outputPadding[axis] >= (*dilations)[axis]) ||
          extent != resultType.getDimSize(axis + 2))
        return failure();
      continue;
    }
    __int128 numerator =
        static_cast<__int128>(inputType.getDimSize(axis + 2)) + (*pads)[axis] +
        (*pads)[axis + 2] -
        static_cast<__int128>((*dilations)[axis]) * ((*kernel)[axis] - 1) - 1;
    if (numerator < 0 ||
        numerator / (*strides)[axis] + 1 != resultType.getDimSize(axis + 2)) {
      operation->emitError("HipToXIR convolution output spatial shape "
                           "disagrees with attributes");
      return failure();
    }
  }
  if (inputs.size() == 3) {
    auto biasType = cast<RankedTensorType>(inputs[2].getType());
    if (biasType.getRank() != 1 || biasType.getDimSize(0) != outputChannels ||
        biasType.getElementType() != resultType.getElementType()) {
      operation->emitError("HipToXIR convolution bias must match output "
                           "channels and element type");
      return failure();
    }
  }
  Location location = operation->getLoc();
  Value weightInput = inputs[1];
  xmc::DequantizeLinearOp weightDequantize;
  DenseElementsAttr rawWeight;
  if (transposed) {
    weightDequantize = weightInput.getDefiningOp<xmc::DequantizeLinearOp>();
    if (weightDequantize) {
      if (weightDequantize->getNumOperands() != 3)
        return failure();
      auto constant = weightDequantize->getOperand(0).getDefiningOp<xmc::ConstOp>();
      rawWeight = constant
                      ? dyn_cast<DenseElementsAttr>(constant.getValueAttr())
                      : DenseElementsAttr();
      auto axisAttr = weightDequantize->getAttrOfType<IntegerAttr>("axis");
      int64_t axis = axisAttr ? axisAttr.getValue().getSExtValue() : 1;
      if (axis < 0)
        axis += 4;
      auto scaleType = cast<RankedTensorType>(
          weightDequantize->getOperand(1).getType());
      if (!rawWeight || !isa<IntegerType>(rawWeight.getElementType()) ||
          rawWeight.getElementType().getIntOrFloatBitWidth() % 8 != 0 ||
          (scaleType.getNumElements() != 1 && axis != 0 && axis != 1))
        return failure();
    }
  }
  if (rawWeight) {
    DenseElementsAttr flipped = rawWeight;
    if (!rawWeight.isSplat()) {
      auto data = rawWeight.getRawData();
      size_t elementBytes = rawWeight.getElementType().getIntOrFloatBitWidth() / 8;
      size_t spatial = weightType.getDimSize(2) * weightType.getDimSize(3);
      SmallVector<char> bytes(data.size());
      for (size_t index = 0; index < rawWeight.getNumElements(); ++index) {
        size_t sourceIndex = index / spatial * spatial + spatial - 1 - index % spatial;
        std::memcpy(bytes.data() + index * elementBytes,
                    data.data() + sourceIndex * elementBytes, elementBytes);
      }
      flipped = DenseElementsAttr::getFromRawBuffer(rawWeight.getType(), bytes);
    }
    auto constant = create("xir.const", flipped.getType(), {},
                           {builder.getNamedAttr("value", flipped)}, location);
    SmallVector<Value> operands(weightDequantize->getOperands());
    operands[0] = constant->getResult(0);
    auto axis = weightDequantize->getAttr("axis");
    weightInput = create("xir.dequantize_linear", weightType, operands,
                         {builder.getNamedAttr("axis", axis)}, location)->getResult(0);
  }
  Value input = transpose(inputs[0], {0, 2, 3, 1}, location);
  Value weights = depthwise || transposed
                      ? transpose(weightInput, {1, 2, 3, 0}, location)
                      : transpose(weightInput, {0, 2, 3, 1}, location);
  SmallVector<Value> operands{input, weights};
  if (inputs.size() == 3)
    operands.push_back(inputs[2]);
  SmallVector<NamedAttribute> attributes{
      builder.getNamedAttr("kernel", builder.getI64ArrayAttr(*kernel)),
      builder.getNamedAttr(depthwise ? "stride" : "strides",
                           builder.getI64ArrayAttr(*strides)),
      builder.getNamedAttr(depthwise ? "pad" : "pads",
                           builder.getI64ArrayAttr(*pads)),
      builder.getNamedAttr(depthwise ? "dilation" : "dilations",
                           builder.getI64ArrayAttr(*dilations)),
      builder.getNamedAttr("pad_mode", builder.getStringAttr("FLOOR"))};
  if (!depthwise)
    attributes.push_back(
        builder.getNamedAttr("group", builder.getI64IntegerAttr(group)));
  if (transposed)
    attributes.push_back(builder.getNamedAttr(
        "output_padding", builder.getI64ArrayAttr(outputPadding)));
  auto nativeType = RankedTensorType::get(
      {resultType.getDimSize(0), resultType.getDimSize(2),
       resultType.getDimSize(3), resultType.getDimSize(1)},
      resultType.getElementType());
  StringRef target = transposed ? "xir.transposed_conv2d"
                                : depthwise ? "xir.depthwise_conv2d" : "xir.conv2d";
  Value convolution = create(target,
                             nativeType, operands, attributes, location)
                          ->getResult(0);
  propagateTransposeResultNames(operation->getResult(0),
                                 convolution.getDefiningOp(), {0, 2, 3, 1});
  return transpose(convolution, {0, 3, 1, 2}, location);
}

namespace {
struct ConvToXIR : XIRConversionPattern {
  ConvToXIR(StringRef operation, MLIRContext *context, ConversionState &state)
      : XIRConversionPattern(operation, context, state) {}
  LogicalResult convert(Operation *operation,
                        PatternRewriter &rewriter) const override {
    return rewriteHipOperation(operation, rewriter, state,
                               &XIRBuilder::convertConv);
  }
};
}

void populateConvConversionPatterns(RewritePatternSet &patterns,
                                    ConversionState &state) {
  patterns.add<ConvToXIR>("hip.conv", patterns.getContext(), state);
  patterns.add<ConvToXIR>("hip.conv_transpose", patterns.getContext(), state);
}

}

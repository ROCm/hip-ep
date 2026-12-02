#include "HipToXIRUtils.h"

namespace mlir::hip {
using namespace mlir;

FailureOr<Value> XIRBuilder::convertConv(Operation *operation,
                                         ValueRange inputs,
                                         RankedTensorType resultType) {
  if (failed(checkAttributes(operation, {"kernel_shape", "strides", "pads",
                                         "dilations", "group"})))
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
  int64_t outputChannels = weightType.getDimSize(0);
  bool depthwise = group == channels && group == outputChannels && group > 1;
  if (group != 1 && !depthwise) {
    operation->emitError(
        "HipToXIR supports group=1 or depthwise convolution with multiplier=1");
    return failure();
  }
  if (weightType.getDimSize(1) != channels / group ||
      resultType.getDimSize(0) != inputType.getDimSize(0) ||
      resultType.getDimSize(1) != outputChannels) {
    operation->emitError(
        "HipToXIR convolution channel or batch dimensions disagree");
    return failure();
  }
  for (unsigned axis = 0; axis < 2; ++axis) {
    if ((*kernel)[axis] != weightType.getDimSize(axis + 2) ||
        (*strides)[axis] <= 0 || (*dilations)[axis] <= 0 || (*pads)[axis] < 0 ||
        (*pads)[axis + 2] < 0) {
      operation->emitError("HipToXIR convolution has invalid kernel, stride, "
                           "dilation, or padding");
      return failure();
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
  Value input = transpose(inputs[0], {0, 2, 3, 1}, location);
  Value weights = depthwise ? transpose(inputs[1], {1, 2, 3, 0}, location)
                            : transpose(inputs[1], {0, 2, 3, 1}, location);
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
  auto nativeType = RankedTensorType::get(
      {resultType.getDimSize(0), resultType.getDimSize(2),
       resultType.getDimSize(3), resultType.getDimSize(1)},
      resultType.getElementType());
  Value convolution = create(depthwise ? "xir.depthwise_conv2d" : "xir.conv2d",
                             nativeType, operands, attributes, location)
                          ->getResult(0);
  return transpose(convolution, {0, 3, 1, 2}, location);
}

namespace {
struct ConvToXIR : RewritePattern {
  ConvToXIR(StringRef operation, MLIRContext *context, ConversionState &state)
      : RewritePattern(operation, 1, context), state(state) {}
  LogicalResult matchAndRewrite(Operation *operation,
                                PatternRewriter &rewriter) const override {
    return rewriteHipOperation(operation, rewriter, state,
                               &XIRBuilder::convertConv);
  }
  ConversionState &state;
};
}

void populateConvConversionPatterns(RewritePatternSet &patterns,
                                    ConversionState &state) {
  patterns.add<ConvToXIR>("hip.conv", patterns.getContext(), state);
}

}

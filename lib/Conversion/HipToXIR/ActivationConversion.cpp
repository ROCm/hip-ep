#include "HipToXIRUtils.h"

#include <cmath>

namespace mlir::hip {
using namespace mlir;

FailureOr<Value> XIRBuilder::convertActivation(Operation *operation,
                                               ValueRange inputs,
                                               RankedTensorType resultType) {
  StringRef name = operation->getName().getStringRef();
  bool leakyRelu = name == "hip.leaky_relu";
  bool gelu = name == "hip.gelu";
  if (failed(checkAttributes(operation, leakyRelu ? ArrayRef<StringRef>{"alpha"}
                                  : gelu ? ArrayRef<StringRef>{"approximate"}
                                         : ArrayRef<StringRef>{})) ||
      inputs.size() != 1 || inputs[0].getType() != resultType ||
      !isa<FloatType>(resultType.getElementType()))
    return failure();
  SmallVector<NamedAttribute> attributes;
  if (gelu) {
    auto approximate = operation->getAttrOfType<StringAttr>("approximate");
    StringRef mode = approximate ? approximate.getValue() : "none";
    if (mode != "none" && mode != "tanh")
      return failure();
    attributes.push_back(builder.getNamedAttr("approximate", builder.getStringAttr(mode)));
  }
  if (name == "hip.miopen.softmax") {
    auto elementType = resultType.getElementType();
    if (resultType.getRank() < 1 ||
        !(elementType.isF32() || elementType.isF16() || elementType.isBF16()))
      return failure();
    attributes.push_back(builder.getNamedAttr(
        "axis", IntegerAttr::get(builder.getIntegerType(64, true),
                                 resultType.getRank() - 1)));
    return create("xir.softmax", resultType, inputs, attributes,
                  operation->getLoc())
        ->getResult(0);
  }
  if (leakyRelu) {
    auto alpha = operation->getAttrOfType<FloatAttr>("alpha");
    double value = alpha ? alpha.getValueAsDouble() : 0.01;
    if (!std::isfinite(value) || !std::isfinite(static_cast<float>(value)))
      return failure();
    attributes.push_back(
        builder.getNamedAttr("alpha", builder.getF32FloatAttr(value)));
  }
  return create("xir." + name.drop_front(4).str(), resultType, inputs,
                attributes, operation->getLoc())
      ->getResult(0);
}

namespace {
struct ActivationToXIR : XIRConversionPattern {
  ActivationToXIR(StringRef operation, MLIRContext *context,
                  ConversionState &state)
      : XIRConversionPattern(operation, context, state) {}
  LogicalResult convert(Operation *operation,
                        PatternRewriter &rewriter) const override {
    return rewriteHipOperation(operation, rewriter, state,
                               &XIRBuilder::convertActivation);
  }
};
}

void populateActivationConversionPatterns(RewritePatternSet &patterns,
                                          ConversionState &state) {
  for (StringRef name : {"hip.sigmoid", "hip.tanh", "hip.leaky_relu",
                         "hip.reciprocal", "hip.miopen.softmax", "hip.sin",
                         "hip.cos", "hip.sqrt", "hip.gelu"})
    patterns.add<ActivationToXIR>(name, patterns.getContext(), state);
}

}

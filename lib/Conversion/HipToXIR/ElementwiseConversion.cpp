#include "HipToXIRUtils.h"

#include <limits>

namespace mlir::hip {
using namespace mlir;

FailureOr<Value> XIRBuilder::convertBinary(Operation *operation,
                                           ValueRange inputs,
                                           RankedTensorType resultType) {
  if (failed(checkAttributes(operation, {})))
    return failure();
  if (inputs.size() != 2) {
    operation->emitError("HipToXIR binary operation requires two inputs");
    return failure();
  }
  auto leftType = cast<RankedTensorType>(inputs[0].getType());
  auto rightType = cast<RankedTensorType>(inputs[1].getType());
  SmallVector<int64_t> broadcastShape;
  if (leftType.getElementType() != rightType.getElementType() ||
      leftType.getElementType() != resultType.getElementType() ||
      !OpTrait::util::getBroadcastedShape(
          leftType.getShape(), rightType.getShape(), broadcastShape) ||
      ArrayRef<int64_t>(broadcastShape) != resultType.getShape()) {
    operation->emitError("HipToXIR binary result must match the broadcast "
                         "shape and element type");
    return failure();
  }
  StringRef sourceName = operation->getName().getStringRef();
  if (sourceName == "hip.min" && resultType.getElementType().isF32()) {
    for (unsigned index = 0; index < 2; ++index) {
      auto constant = inputs[index].getDefiningOp<xmc::ConstOp>();
      auto relu = inputs[1 - index].getDefiningOp<xmc::ReluOp>();
      auto value =
          constant
              ? dyn_cast_or_null<DenseFPElementsAttr>(constant.getValueAttr())
              : DenseFPElementsAttr();
      if (!value || value.getNumElements() != 1)
        continue;
      APFloat maximum = *value.getValues<APFloat>().begin();
      APFloat minimum(0.0f);
      Value input;
      if (relu) {
        input = relu.getInput();
      } else if (auto lower = inputs[1 - index].getDefiningOp<xmc::MaxOp>()) {
        for (unsigned boundIndex = 0; boundIndex < 2; ++boundIndex) {
          auto bound =
              lower->getOperand(boundIndex).getDefiningOp<xmc::ConstOp>();
          auto lowerValue =
              bound
                  ? dyn_cast_or_null<DenseFPElementsAttr>(bound.getValueAttr())
                  : DenseFPElementsAttr();
          if (lowerValue && lowerValue.getNumElements() == 1 &&
              lower->getOperand(1 - boundIndex).getType() == resultType) {
            minimum = *lowerValue.getValues<APFloat>().begin();
            input = lower->getOperand(1 - boundIndex);
            break;
          }
        }
      }
      if (!input || input.getType() != resultType || !minimum.isFinite() ||
          !maximum.isFinite() ||
          maximum.compare(minimum) == APFloat::cmpLessThan)
        continue;
      return create(
                 "xir.clamp", resultType, input,
                 {builder.getNamedAttr(
                      "min_int", builder.getI64IntegerAttr(
                                     std::numeric_limits<int64_t>::min())),
                  builder.getNamedAttr(
                      "max_int", builder.getI64IntegerAttr(
                                     std::numeric_limits<int64_t>::max())),
                  builder.getNamedAttr(
                      "min", builder.getF32FloatAttr(minimum.convertToFloat())),
                  builder.getNamedAttr("max", builder.getF32FloatAttr(
                                                  maximum.convertToFloat()))},
                 operation->getLoc())
          ->getResult(0);
    }
  }
  if (sourceName == "hip.max" && isa<FloatType>(resultType.getElementType())) {
    for (unsigned index = 0; index < 2; ++index) {
      auto constant = inputs[index].getDefiningOp<xmc::ConstOp>();
      auto value =
          constant
              ? dyn_cast_or_null<DenseFPElementsAttr>(constant.getValueAttr())
              : DenseFPElementsAttr();
      if (value && value.getNumElements() == 1 &&
          (*value.getValues<APFloat>().begin()).isZero() &&
          inputs[1 - index].getType() == resultType)
        return create("xir.relu", resultType, inputs[1 - index], {},
                      operation->getLoc())
            ->getResult(0);
    }
  }
  std::string targetName = "xir." + sourceName.drop_front(4).str();
  return create(targetName, resultType, inputs, {}, operation->getLoc())
      ->getResult(0);
}

namespace {
struct ElementwiseToXIR : XIRConversionPattern {
  ElementwiseToXIR(StringRef operation, MLIRContext *context,
                   ConversionState &state)
      : XIRConversionPattern(operation, context, state) {}
  LogicalResult convert(Operation *operation,
                        PatternRewriter &rewriter) const override {
    return rewriteHipOperation(operation, rewriter, state,
                               &XIRBuilder::convertBinary);
  }
};
}

void populateElementwiseConversionPatterns(RewritePatternSet &patterns,
                                           ConversionState &state) {
  patterns.add<ElementwiseToXIR>("hip.add", patterns.getContext(), state);
  patterns.add<ElementwiseToXIR>("hip.mul", patterns.getContext(), state);
  patterns.add<ElementwiseToXIR>("hip.max", patterns.getContext(), state);
  patterns.add<ElementwiseToXIR>("hip.min", patterns.getContext(), state);
  patterns.add<ElementwiseToXIR>("hip.sub", patterns.getContext(), state);
}

}

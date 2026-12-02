#include "HipToXIRUtils.h"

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
struct ElementwiseToXIR : RewritePattern {
  ElementwiseToXIR(StringRef operation, MLIRContext *context,
                   ConversionState &state)
      : RewritePattern(operation, 1, context), state(state) {}
  LogicalResult matchAndRewrite(Operation *operation,
                                PatternRewriter &rewriter) const override {
    return rewriteHipOperation(operation, rewriter, state,
                               &XIRBuilder::convertBinary);
  }
  ConversionState &state;
};
}

void populateElementwiseConversionPatterns(RewritePatternSet &patterns,
                                           ConversionState &state) {
  patterns.add<ElementwiseToXIR>("hip.add", patterns.getContext(), state);
  patterns.add<ElementwiseToXIR>("hip.mul", patterns.getContext(), state);
  patterns.add<ElementwiseToXIR>("hip.max", patterns.getContext(), state);
}

}

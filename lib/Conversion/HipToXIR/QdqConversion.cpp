#include "HipToXIRUtils.h"

namespace mlir::hip {
using namespace mlir;

FailureOr<Value> XIRBuilder::convertQuantization(Operation *operation,
                                                 ValueRange inputs,
                                                 RankedTensorType resultType) {
  if (failed(checkAttributes(operation, {"axis", "block_size", "precision",
                                         "saturate", "packed_int4"})))
    return failure();
  auto blockSize = operation->getAttrOfType<IntegerAttr>("block_size");
  auto precision = operation->getAttrOfType<IntegerAttr>("precision");
  auto saturation = operation->getAttrOfType<IntegerAttr>("saturate");
  if ((blockSize && blockSize.getInt() != 0) ||
      (precision && precision.getInt() != 0) ||
      (saturation && saturation.getInt() != 1) ||
      operation->hasAttr("packed_int4")) {
    operation->emitError("HipToXIR does not support blocked/packed "
                         "quantization or nondefault precision/saturation");
    return failure();
  }
  if (inputs.size() != 3) {
    operation->emitError(
        "HipToXIR Q/DQ currently requires an explicit zero point");
    return failure();
  }
  auto inputType = cast<RankedTensorType>(inputs[0].getType());
  auto scaleType = cast<RankedTensorType>(inputs[1].getType());
  auto zeroType = cast<RankedTensorType>(inputs[2].getType());
  bool quantize = operation->getName().getStringRef() == "hip.quantize_linear";
  Type floatingType =
      quantize ? inputType.getElementType() : resultType.getElementType();
  Type storageType =
      quantize ? resultType.getElementType() : inputType.getElementType();
  auto storage = dyn_cast<IntegerType>(storageType);
  bool scalarParameters =
      scaleType.getNumElements() == 1 && zeroType.getNumElements() == 1;
  if (inputType.getShape() != resultType.getShape() ||
      !isa<FloatType>(floatingType) ||
      scaleType.getElementType() != floatingType ||
      zeroType.getElementType() != storageType ||
      (scaleType.getShape() != zeroType.getShape() && !scalarParameters) ||
      !storage ||
      (storage.getWidth() != 8 && storage.getWidth() != 16 &&
       (quantize || storage.getWidth() != 32 || !storage.isSignless()))) {
    operation->emitError("HipToXIR Q/DQ requires matching shapes, float scale, "
                         "and 8/16-bit storage (or int32 dequantization)");
    return failure();
  }
  auto scaleOp = inputs[1].getDefiningOp<xmc::ConstOp>();
  auto scale =
      scaleOp ? dyn_cast_or_null<DenseFPElementsAttr>(scaleOp.getValueAttr())
              : DenseFPElementsAttr();
  if (!scale || llvm::any_of(scale.getValues<APFloat>(), [](APFloat value) {
        return !value.isFinite() || value.isNegative() || value.isZero();
      })) {
    operation->emitError(
        "HipToXIR Q/DQ requires a positive finite constant scale");
    return failure();
  }
  if (!inputs[2].getDefiningOp<xmc::ConstOp>()) {
    operation->emitError("HipToXIR Q/DQ requires a constant zero point");
    return failure();
  }
  auto axisAttr = operation->getAttrOfType<IntegerAttr>("axis");
  int64_t axis = axisAttr ? axisAttr.getInt() : 1;
  if (scaleType.getRank() > 1) {
    operation->emitError(
        "HipToXIR Q/DQ supports only scalar or one-dimensional scales");
    return failure();
  }
  if (scaleType.getNumElements() > 1) {
    if (axis < 0)
      axis += inputType.getRank();
    if (axis < 0 || axis >= inputType.getRank() ||
        scaleType.getNumElements() != inputType.getDimSize(axis)) {
      operation->emitError(
          "HipToXIR per-axis scale length disagrees with input axis");
      return failure();
    }
  }
  SmallVector<NamedAttribute> attributes{builder.getNamedAttr(
      "axis", IntegerAttr::get(builder.getIntegerType(64, true), axis))};
  if (quantize)
    attributes.push_back(builder.getNamedAttr(
        "saturate", IntegerAttr::get(builder.getIntegerType(64, true), 1)));
  SmallVector<Value> operands(inputs);
  if (scalarParameters) {
    for (unsigned index = 1; index < 3; ++index) {
      auto type = cast<RankedTensorType>(inputs[index].getType());
      if (type.getRank() == 0)
        continue;
      auto value = cast<DenseElementsAttr>(
          inputs[index].getDefiningOp<xmc::ConstOp>().getValueAttr());
      auto scalarType = RankedTensorType::get({}, type.getElementType());
      operands[index] =
          create("xir.const", scalarType, {},
                 {builder.getNamedAttr("value", value.reshape(scalarType))},
                 operation->getLoc())
              ->getResult(0);
    }
  }
  return create(quantize ? "xir.quantize_linear" : "xir.dequantize_linear",
                resultType, operands, attributes, operation->getLoc())
      ->getResult(0);
}

namespace {
struct QdqToXIR : RewritePattern {
  QdqToXIR(StringRef operation, MLIRContext *context, ConversionState &state)
      : RewritePattern(operation, 1, context), state(state) {}
  LogicalResult matchAndRewrite(Operation *operation,
                                PatternRewriter &rewriter) const override {
    return rewriteHipOperation(operation, rewriter, state,
                               &XIRBuilder::convertQuantization);
  }
  ConversionState &state;
};
}

void populateQdqConversionPatterns(RewritePatternSet &patterns,
                                   ConversionState &state) {
  patterns.add<QdqToXIR>("hip.quantize_linear", patterns.getContext(), state);
  patterns.add<QdqToXIR>("hip.dequantize_linear", patterns.getContext(), state);
}

}

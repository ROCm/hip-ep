#include "HipToXIRUtils.h"
#include "llvm/Support/MathExtras.h"

#include <cmath>
#include <limits>

namespace mlir::hip {
using namespace mlir;

namespace {
struct L2Quantization {
  float inverseScale;
  int32_t zeroPoint;
};

FailureOr<L2Quantization> readL2Quantization(Value scale, Value zeroPoint) {
  auto scaleType = dyn_cast<RankedTensorType>(scale.getType());
  auto zeroType = dyn_cast<RankedTensorType>(zeroPoint.getType());
  if (!scaleType || !zeroType || !scaleType.hasStaticShape() ||
      !zeroType.hasStaticShape() || scaleType.getRank() > 1 ||
      zeroType.getRank() > 1 || scaleType.getNumElements() != 1 ||
      zeroType.getNumElements() != 1 || !scaleType.getElementType().isF32())
    return failure();
  auto storage = dyn_cast<IntegerType>(zeroType.getElementType());
  if (!storage || (storage.getWidth() != 8 && storage.getWidth() != 16))
    return failure();
  auto readConstant = [](Value value) -> DenseElementsAttr {
    auto *constant = value.getDefiningOp();
    if (!constant ||
        (constant->getName().getStringRef() != "hip.constant" &&
         !isa<xmc::ConstOp, arith::ConstantOp>(constant)) ||
        failed(checkAttributes(constant, {"value", "source_name",
                                          "serialization_order",
                                          "symbol_name_hint"})))
      return {};
    return constant->getAttrOfType<DenseElementsAttr>("value");
  };
  auto scaleData = dyn_cast_if_present<DenseFPElementsAttr>(readConstant(scale));
  auto zeroData = dyn_cast_if_present<DenseIntElementsAttr>(readConstant(zeroPoint));
  if (!scaleData || !zeroData || scaleData.getType() != scaleType ||
      zeroData.getType() != zeroType)
    return failure();
  float scaleValue = scaleData.getSplatValue<APFloat>().convertToFloat();
  if (!std::isfinite(scaleValue) || scaleValue <= 0)
    return failure();
  float inverseScale = 1.0f / scaleValue;
  if (!std::isfinite(inverseScale) || inverseScale <= 0)
    return failure();
  APInt zeroValue = zeroData.getSplatValue<APInt>();
  int32_t zero = storage.isUnsigned() ? zeroValue.getZExtValue()
                                    : zeroValue.getSExtValue();
  return L2Quantization{inverseScale, zero};
}
}

FailureOr<Value>
XIRBuilder::convertInstanceNorm(Operation *operation, ValueRange inputs,
                                RankedTensorType resultType) {
  bool batchNorm = operation->getName().getStringRef() == "hip.batch_norm";
  if (failed(checkAttributes(operation, {"epsilon"})) ||
      inputs.size() != (batchNorm ? 5u : 3u) ||
      resultType.getRank() < (batchNorm ? 2 : 3) ||
      inputs[0].getType() != resultType ||
      !isa<FloatType>(resultType.getElementType()))
    return failure();
  for (Value parameter : inputs.drop_front()) {
    auto type = cast<RankedTensorType>(parameter.getType());
    if (type.getRank() != 1 || type.getDimSize(0) != resultType.getDimSize(1) ||
        type.getElementType() != resultType.getElementType())
      return failure();
  }
  auto epsilon = operation->getAttrOfType<FloatAttr>("epsilon");
  double value = epsilon ? epsilon.getValueAsDouble() : 1.0e-5;
  if (!std::isfinite(value) || value < 0)
    return failure();
  SmallVector<Value> operands(inputs);
  SmallVector<int32_t> order{0};
  SmallVector<int32_t> inverse(resultType.getRank());
  if (batchNorm && resultType.getRank() > 2) {
    for (int32_t axis = 2; axis < resultType.getRank(); ++axis)
      order.push_back(axis);
    order.push_back(1);
    for (int32_t axis = 0; axis < resultType.getRank(); ++axis)
      inverse[order[axis]] = axis;
    operands[0] = transpose(inputs[0], order, operation->getLoc());
  }
  auto nativeType = cast<RankedTensorType>(operands[0].getType());
  Value result = create(batchNorm ? "xir.batchnorm" : "xir.instancenorm",
                nativeType, operands,
                {builder.getNamedAttr("epsilon", builder.getF32FloatAttr(value))},
                operation->getLoc())
      ->getResult(0);
  if (batchNorm && resultType.getRank() > 2) {
    propagateTransposeResultNames(operation->getResult(0), result.getDefiningOp(),
                                   order);
    result = transpose(result, inverse, operation->getLoc());
  }
  return result;
}

FailureOr<Value>
XIRBuilder::convertLayerNorm(Operation *operation, ValueRange inputs,
                             RankedTensorType resultType) {
  if (failed(checkAttributes(operation, {"axis", "epsilon", "stash_type",
                                         "operandSegmentSizes"})) ||
      (inputs.size() != 2 && inputs.size() != 3) ||
      inputs[0].getType() != resultType || !resultType.getElementType().isF32() ||
      resultType.getRank() < 1 ||
      resultType.getRank() > std::numeric_limits<int32_t>::max())
    return failure();
  auto normalize = cast<hip::LayerNormOp>(operation);
  if (normalize.getStashType() != 1)
    return failure();
  int64_t axis = normalize.getAxis();
  if (axis < 0)
    axis += resultType.getRank();
  if (axis != resultType.getRank() - 1)
    return failure();
  for (Value parameter : inputs.drop_front()) {
    auto type = cast<RankedTensorType>(parameter.getType());
    if (type.getRank() != 1 || type.getDimSize(0) != resultType.getDimSize(axis) ||
        !type.getElementType().isF32())
      return failure();
  }
  float epsilon = normalize.getEpsilon().convertToFloat();
  if (!std::isfinite(epsilon) || epsilon < 0)
    return failure();
  return create("xir.layernorm", resultType, inputs,
                {builder.getNamedAttr("axis", builder.getI32IntegerAttr(axis)),
                 builder.getNamedAttr("epsilon", builder.getF32FloatAttr(epsilon))},
                operation->getLoc())->getResult(0);
}

FailureOr<Value>
XIRBuilder::convertL2RmsNorm(Operation *operation, ValueRange inputs,
                            RankedTensorType resultType) {
  if (failed(checkAttributes(operation, {"axis", "epsilon", "stash_type"})) ||
      inputs.size() != 2 || inputs[0].getType() != resultType ||
      !resultType.getElementType().isF32() || resultType.getRank() < 1 ||
      resultType.getRank() > std::numeric_limits<int32_t>::max())
    return failure();
  auto axisAttr = operation->getAttrOfType<IntegerAttr>("axis");
  auto epsilon = operation->getAttrOfType<FloatAttr>("epsilon");
  auto stash = operation->getAttrOfType<IntegerAttr>("stash_type");
  if (!axisAttr || !epsilon || !epsilon.getValue().isZero() || !stash ||
      stash.getValue().getSExtValue() != 1)
    return failure();
  int64_t axis = axisAttr.getValue().getSExtValue();
  if (axis < 0)
    axis += resultType.getRank();
  if (axis != resultType.getRank() - 1)
    return failure();
  int64_t width = resultType.getDimSize(axis);
  if (!llvm::isPowerOf2_64(width) || llvm::Log2_64(width) % 2 != 0)
    return failure();
  auto scaleType = cast<RankedTensorType>(inputs[1].getType());
  if (scaleType.getRank() != 1 || scaleType.getDimSize(0) != width ||
      scaleType.getElementType() != resultType.getElementType())
    return failure();
  auto constant = inputs[1].getDefiningOp<xmc::ConstOp>();
  auto scale = constant
                   ? dyn_cast<DenseFPElementsAttr>(constant.getValueAttr())
                   : DenseFPElementsAttr{};
  float expectedScale = 1.0 / std::sqrt(static_cast<double>(width));
  if (!scale || !scale.isSplat() ||
      !scale.getSplatValue<APFloat>().bitwiseIsEqual(APFloat(expectedScale)))
    return failure();
  if (operation->hasOneUse()) {
    auto dequantize = inputs[0].getDefiningOp<xmc::DequantizeLinearOp>();
    Operation *user = *operation->user_begin();
    bool hipQuantize = user->getName().getStringRef() == "hip.quantize_linear";
    if (dequantize && (hipQuantize || isa<xmc::QuantizeLinearOp>(user))) {
      unsigned scaleIndex = hipQuantize ? 2 : 1;
      if (dequantize->getNumOperands() != 3 ||
          user->getNumOperands() != (hipQuantize ? 5u : 3u) ||
          failed(readL2Quantization(dequantize->getOperand(1),
                                    dequantize->getOperand(2))) ||
          failed(readL2Quantization(user->getOperand(scaleIndex),
                                    user->getOperand(scaleIndex + 1))))
        return failure();
    }
  }
  return create("xir.l2_normalize", resultType, inputs[0],
                {builder.getNamedAttr("axis", builder.getI32IntegerAttr(axis)),
                 builder.getNamedAttr("epsilon", builder.getF64FloatAttr(0.0))},
                operation->getLoc())
      ->getResult(0);
}

FailureOr<Value>
XIRBuilder::convertQuantizedL2(Operation *operation, ValueRange inputs,
                              RankedTensorType resultType) {
  if (inputs.size() != 3 ||
      failed(checkAttributes(operation, {"axis", "saturate"})))
    return failure();
  auto saturate = operation->getAttrOfType<IntegerAttr>("saturate");
  auto outputZeroType = cast<RankedTensorType>(inputs[2].getType());
  if ((saturate && saturate.getValue().getSExtValue() != 1) ||
      resultType.getElementType() != outputZeroType.getElementType())
    return failure();
  auto normalize = inputs[0].getDefiningOp<xmc::L2NormalizeOp>();
  if (!normalize || !normalize->hasOneUse() ||
      failed(checkAttributes(normalize, {"axis", "epsilon"})))
    return failure();
  auto normalizedType = cast<RankedTensorType>(normalize.getType());
  if (!normalizedType.getElementType().isF32() ||
      normalizedType.getShape() != resultType.getShape())
    return failure();
  auto dequantize = normalize.getInput().getDefiningOp<xmc::DequantizeLinearOp>();
  if (!dequantize || dequantize->getNumOperands() != 3 ||
      failed(checkAttributes(dequantize, {"axis"})))
    return failure();
  auto inputType = cast<RankedTensorType>(dequantize->getOperand(0).getType());
  auto zeroType = cast<RankedTensorType>(dequantize->getOperand(2).getType());
  if (inputType.getElementType() != zeroType.getElementType() ||
      inputType.getShape() != normalizedType.getShape())
    return failure();
  auto inputQuant = readL2Quantization(dequantize->getOperand(1),
                                      dequantize->getOperand(2));
  auto outputQuant = readL2Quantization(inputs[1], inputs[2]);
  auto epsilon = normalize.getEpsilonAttr();
  if (failed(inputQuant) || failed(outputQuant) || !epsilon)
    return failure();
  SmallVector<NamedAttribute> attributes{
      builder.getNamedAttr("axis", builder.getI32ArrayAttr(
                                      {static_cast<int32_t>(normalize.getAxis())})),
      builder.getNamedAttr("epsilon", epsilon),
      builder.getNamedAttr("x_scale",
                           builder.getF32ArrayAttr({inputQuant->inverseScale})),
      builder.getNamedAttr("x_zero_point",
                           builder.getI32ArrayAttr({inputQuant->zeroPoint})),
      builder.getNamedAttr("y_scale",
                           builder.getF32ArrayAttr({outputQuant->inverseScale})),
      builder.getNamedAttr("y_zero_point",
                           builder.getI32ArrayAttr({outputQuant->zeroPoint}))};
  return create("xir.qlinear_l2_normalize", resultType,
                dequantize->getOperand(0), attributes, operation->getLoc())
      ->getResult(0);
}

namespace {
struct InstanceNormToXIR : XIRConversionPattern {
  InstanceNormToXIR(StringRef operation, MLIRContext *context,
                    ConversionState &state)
      : XIRConversionPattern(operation, context, state) {}
  LogicalResult convert(Operation *operation,
                        PatternRewriter &rewriter) const override {
    return rewriteHipOperation(operation, rewriter, state,
                               &XIRBuilder::convertInstanceNorm);
  }
};

struct LayerNormToXIR : XIRConversionPattern {
  LayerNormToXIR(MLIRContext *context, ConversionState &state)
      : XIRConversionPattern("hip.layer_norm", context, state) {}
  LogicalResult convert(Operation *operation,
                        PatternRewriter &rewriter) const override {
    return rewriteHipOperation(operation, rewriter, state,
                               &XIRBuilder::convertLayerNorm);
  }
};

struct L2RmsNormToXIR : XIRConversionPattern {
  L2RmsNormToXIR(MLIRContext *context, ConversionState &state)
      : XIRConversionPattern("hip.rms_norm", context, state) {}
  LogicalResult convert(Operation *operation,
                        PatternRewriter &rewriter) const override {
    return rewriteHipOperation(operation, rewriter, state,
                               &XIRBuilder::convertL2RmsNorm);
  }
};

struct L2QuantizeToXIR : XIRConversionPattern {
  L2QuantizeToXIR(MLIRContext *context, ConversionState &state)
      : XIRConversionPattern("xir.quantize_linear", context, state) {}
  LogicalResult convert(Operation *operation,
                        PatternRewriter &rewriter) const override {
    XIRBuilder builder(operation, rewriter, state);
    auto converted = builder.convertQuantizedL2(
        operation, operation->getOperands(),
        cast<RankedTensorType>(operation->getResult(0).getType()));
    if (failed(converted))
      return failure();
    if (auto names = operation->getAttrOfType<ArrayAttr>("ResultNames"))
      converted->getDefiningOp()->setAttr("ResultNames", names);
    rewriter.replaceOp(operation, *converted);
    return success();
  }
};
}

void populateNormalizationConversionPatterns(RewritePatternSet &patterns,
                                             ConversionState &state) {
  patterns.add<InstanceNormToXIR>("hip.instance_norm", patterns.getContext(), state);
  patterns.add<InstanceNormToXIR>("hip.batch_norm", patterns.getContext(), state);
  patterns.add<LayerNormToXIR>(patterns.getContext(), state);
  patterns.add<L2RmsNormToXIR>(patterns.getContext(), state);
  patterns.add<L2QuantizeToXIR>(patterns.getContext(), state);
}

}

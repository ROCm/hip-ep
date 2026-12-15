#include "HipToXIRUtils.h"

#include <cmath>
#include <limits>
#include <numeric>

namespace mlir::hip {
using namespace mlir;
namespace {
DenseElementsAttr constant(Value value) {
  auto operation = value.getDefiningOp<xmc::ConstOp>();
  return operation ? dyn_cast<DenseElementsAttr>(operation.getValueAttr())
                   : DenseElementsAttr();
}

FailureOr<float> scalarFloat(Value value) {
  auto data = constant(value);
  if (data && data.getNumElements() == 1 &&
      isa<FloatType>(data.getElementType()))
    return (*data.getValues<APFloat>().begin()).convertToFloat();
  auto dequantize = value.getDefiningOp<xmc::DequantizeLinearOp>();
  if (!dequantize || dequantize->getNumOperands() != 3 ||
      !cast<RankedTensorType>(value.getType()).getElementType().isF32())
    return failure();
  auto raw = constant(dequantize->getOperand(0));
  auto scale = constant(dequantize->getOperand(1));
  auto zero = constant(dequantize->getOperand(2));
  if (!raw || !scale || !zero || raw.getNumElements() != 1 ||
      scale.getNumElements() != 1 || zero.getNumElements() != 1 ||
      !isa<IntegerType>(raw.getElementType()) ||
      !isa<FloatType>(scale.getElementType()) ||
      raw.getElementType() != zero.getElementType())
    return failure();
  auto type = cast<IntegerType>(raw.getElementType());
  if (type.getWidth() > 16)
    return failure();
  auto integer = [&](DenseElementsAttr attribute) -> int64_t {
    auto number = *attribute.getValues<APInt>().begin();
    return type.isUnsigned() ? number.getZExtValue() : number.getSExtValue();
  };
  return static_cast<float>(integer(raw) - integer(zero)) *
         (*scale.getValues<APFloat>().begin()).convertToFloat();
}
}

FailureOr<Value> XIRBuilder::convertPad(Operation *operation, ValueRange inputs,
                                       RankedTensorType resultType) {
  auto pad = cast<hip::PadOp>(operation);
  if (failed(checkAttributes(operation, {"mode", "operandSegmentSizes",
                                         "static_lower_pads",
                                         "static_constant_value"})) ||
      !isa<FloatType>(resultType.getElementType()))
    return failure();
  auto inputType = cast<RankedTensorType>(inputs[0].getType());
  if (inputType.getRank() != resultType.getRank() ||
      inputType.getElementType() != resultType.getElementType())
    return failure();
  auto modeAttr = operation->getAttrOfType<StringAttr>("mode");
  StringRef mode = modeAttr ? modeAttr.getValue() : "constant";
  if (mode != "constant" && mode != "reflect" && mode != "edge")
    return failure();
  SmallVector<int64_t> axes(inputType.getRank());
  std::iota(axes.begin(), axes.end(), 0);
  if (Value selected = pad.getAxes()) {
    auto values = constant(selected);
    if (!values || !values.getElementType().isInteger(64) ||
        values.getType().getRank() != 1)
      return failure();
    axes.clear();
    llvm::DenseSet<int64_t> seen;
    for (auto number : values.getValues<APInt>()) {
      int64_t axis = number.getSExtValue();
      if (axis < 0)
        axis += inputType.getRank();
      if (axis < 0 || axis >= inputType.getRank() || !seen.insert(axis).second)
        return failure();
      axes.push_back(axis);
    }
  }
  auto values = constant(pad.getPads());
  if (!values || !values.getElementType().isInteger(64) ||
      values.getType().getRank() != 1 ||
      values.getNumElements() != static_cast<int64_t>(2 * axes.size()))
    return failure();
  SmallVector<int64_t> pads;
  for (auto number : values.getValues<APInt>()) {
    int64_t value = number.getSExtValue();
    if (value < 0 || value > std::numeric_limits<int32_t>::max())
      return failure();
    pads.push_back(value);
  }
  SmallVector<int32_t> paddings(2 * inputType.getRank(), 0);
  for (size_t index = 0; index < axes.size(); ++index) {
    paddings[2 * axes[index]] = pads[index];
    paddings[2 * axes[index] + 1] = pads[index + axes.size()];
  }
  for (int64_t axis = 0; axis < inputType.getRank(); ++axis) {
    if (static_cast<__int128>(inputType.getDimSize(axis)) + paddings[2 * axis] +
            paddings[2 * axis + 1] != resultType.getDimSize(axis) ||
        (mode == "reflect" &&
         (paddings[2 * axis] >= inputType.getDimSize(axis) ||
          paddings[2 * axis + 1] >= inputType.getDimSize(axis))))
      return failure();
  }
  if (auto lower = pad.getStaticLowerPadsAttr()) {
    if (lower.size() != inputType.getRank())
      return failure();
    for (int64_t axis = 0; axis < inputType.getRank(); ++axis)
      if (lower[axis] != paddings[2 * axis])
        return failure();
  }
  float fill = 0.0f;
  if (mode == "constant") {
    if (Value operand = pad.getConstantValue()) {
      auto value = scalarFloat(operand);
      if (failed(value))
        return failure();
      fill = *value;
    }
    if (auto attribute = operation->getAttr("static_constant_value")) {
      auto value = dyn_cast<FloatAttr>(attribute);
      if (!value || value.getValueAsDouble() != fill)
        return failure();
    }
    if (!std::isfinite(fill))
      return failure();
  }
  return create("xir.pad", resultType, inputs[0],
                {builder.getNamedAttr("mode", builder.getStringAttr(mode)),
                 builder.getNamedAttr("paddings", builder.getI32ArrayAttr(paddings)),
                 builder.getNamedAttr("constant_values",
                                       builder.getF32ArrayAttr({fill}))},
                operation->getLoc())->getResult(0);
}

namespace {
struct PadToXIR : XIRConversionPattern {
  PadToXIR(MLIRContext *context, ConversionState &state)
      : XIRConversionPattern("hip.pad", context, state) {}
  LogicalResult convert(Operation *operation,
                        PatternRewriter &rewriter) const override {
    return rewriteHipOperation(operation, rewriter, state,
                               &XIRBuilder::convertPad);
  }
};
}

void populatePadConversionPatterns(RewritePatternSet &patterns,
                                   ConversionState &state) {
  patterns.add<PadToXIR>(patterns.getContext(), state);
}

}

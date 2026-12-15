#include "HipToXIRUtils.h"

namespace mlir::hip {
using namespace mlir;

FailureOr<Value> XIRBuilder::convertResize(Operation *operation,
                                           ValueRange inputs,
                                           RankedTensorType resultType) {
  if (failed(checkAttributes(operation,
                             {"mode", "coord_transform", "nearest_mode"})) ||
      inputs.size() != 1)
    return failure();
  auto inputType = cast<RankedTensorType>(inputs[0].getType());
  if (inputType.getRank() != 4 || resultType.getRank() != 4 ||
      !isa<FloatType>(inputType.getElementType()) ||
      inputType.getElementType() != resultType.getElementType() ||
      inputType.getDimSize(0) != resultType.getDimSize(0) ||
      inputType.getDimSize(1) != resultType.getDimSize(1))
    return failure();
  auto mode = operation->getAttrOfType<IntegerAttr>("mode");
  auto coordinate = operation->getAttrOfType<IntegerAttr>("coord_transform");
  auto nearest = operation->getAttrOfType<IntegerAttr>("nearest_mode");
  if (!mode || mode.getInt() < 0 || mode.getInt() > 1 || !coordinate ||
      coordinate.getInt() < 0 || coordinate.getInt() > 3 || !nearest ||
      nearest.getInt() < 0 || nearest.getInt() > 3)
    return failure();
  const StringRef coordinateModes[] = {"half_pixel", "asymmetric",
                                       "align_corners", "pytorch_half_pixel"};
  const StringRef nearestModes[] = {"round_prefer_floor", "round_prefer_ceil",
                                    "floor", "ceil"};
  auto sizesType = RankedTensorType::get({2}, builder.getI64Type());
  SmallVector<int64_t> sizes{resultType.getDimSize(2),
                             resultType.getDimSize(3)};
  Location location = operation->getLoc();
  Value sizesValue =
      create("xir.const", sizesType, {},
             {builder.getNamedAttr(
                 "value", DenseIntElementsAttr::get(sizesType, sizes))},
             location)
          ->getResult(0);
  auto signedZero = builder.getIntegerAttr(builder.getIntegerType(64, true), 0);
  SmallVector<NamedAttribute> attributes{
      builder.getNamedAttr("operandSegmentSizes",
                           builder.getDenseI32ArrayAttr({1, 0, 0, 1})),
      builder.getNamedAttr("antialias", signedZero),
      builder.getNamedAttr(
          "coordinate_transformation_mode",
          builder.getStringAttr(coordinateModes[coordinate.getInt()])),
      builder.getNamedAttr("cubic_coeff_a", builder.getF32FloatAttr(-0.75)),
      builder.getNamedAttr("exclude_outside", signedZero),
      builder.getNamedAttr("extrapolation_value", builder.getF32FloatAttr(0.0)),
      builder.getNamedAttr("keep_aspect_ratio_policy",
                           builder.getStringAttr("stretch")),
      builder.getNamedAttr(
          "mode",
          builder.getStringAttr(mode.getInt() == 0 ? "NEAREST" : "BILINEAR")),
      builder.getNamedAttr(
          "nearest_mode",
          builder.getStringAttr(nearestModes[nearest.getInt()]))};
  Value input = transpose(inputs[0], {0, 2, 3, 1}, location);
  auto nativeType = RankedTensorType::get(
      {resultType.getDimSize(0), resultType.getDimSize(2),
       resultType.getDimSize(3), resultType.getDimSize(1)},
      resultType.getElementType());
  Value resized = create("xir.resize", nativeType, {input, sizesValue},
                         attributes, location)
                      ->getResult(0);
  propagateTransposeResultNames(operation->getResult(0), resized.getDefiningOp(),
                                 {0, 2, 3, 1});
  return transpose(resized, {0, 3, 1, 2}, location);
}

namespace {
struct ResizeToXIR : XIRConversionPattern {
  ResizeToXIR(MLIRContext *context, ConversionState &state)
      : XIRConversionPattern("hip.resize", context, state) {}
  LogicalResult convert(Operation *operation,
                        PatternRewriter &rewriter) const override {
    return rewriteHipOperation(operation, rewriter, state,
                               &XIRBuilder::convertResize);
  }
};
}

void populateResizeConversionPatterns(RewritePatternSet &patterns,
                                      ConversionState &state) {
  patterns.add<ResizeToXIR>(patterns.getContext(), state);
}

}

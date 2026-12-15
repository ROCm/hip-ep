#include "HipToXIRUtils.h"

namespace mlir::hip {
using namespace mlir;

FailureOr<Value> XIRBuilder::convertPool(Operation *operation,
                                         ValueRange inputs,
                                         RankedTensorType resultType) {
  bool global = operation->getName().getStringRef() == "hip.global_pool";
  if (failed(global
                 ? checkAttributes(operation, {"mode", "p"})
                 : checkAttributes(operation, {"pool_mode", "kernel_shape",
                                               "strides", "pads", "dilations",
                                               "ceil_mode", "storage_order",
                                               "count_include_pad", "p"})))
    return failure();
  if (inputs.size() != 1)
    return failure();
  auto inputType = cast<RankedTensorType>(inputs[0].getType());
  if (inputType.getRank() != 4 || resultType.getRank() != 4 ||
      !isa<FloatType>(inputType.getElementType()) ||
      inputType.getElementType() != resultType.getElementType() ||
      inputType.getDimSize(0) != resultType.getDimSize(0) ||
      inputType.getDimSize(1) != resultType.getDimSize(1))
    return failure();
  auto mode =
      operation->getAttrOfType<IntegerAttr>(global ? "mode" : "pool_mode");
  if (!mode || (mode.getInt() != 0 && mode.getInt() != 1))
    return failure();
  bool average = mode.getInt() == 0;
  bool includePad = false;
  SmallVector<int64_t> kernel{inputType.getDimSize(2), inputType.getDimSize(3)};
  SmallVector<int64_t> strides{1, 1};
  SmallVector<int64_t> pads{0, 0, 0, 0};
  if (!global) {
    auto kernelAttr = getArray(operation, "kernel_shape", 2);
    auto stridesAttr = getArray(operation, "strides", 2);
    auto padsAttr = getArray(operation, "pads", 4);
    auto dilations = getArray(operation, "dilations", 2);
    auto ceilMode = operation->getAttrOfType<IntegerAttr>("ceil_mode");
    auto storageOrder = operation->getAttrOfType<IntegerAttr>("storage_order");
    auto countIncludePad =
        operation->getAttrOfType<IntegerAttr>("count_include_pad");
    if (failed(kernelAttr) || failed(stridesAttr) || failed(padsAttr) ||
        failed(dilations) || !ceilMode || ceilMode.getInt() != 0 ||
        !storageOrder || storageOrder.getInt() != 0 || !countIncludePad ||
        (countIncludePad.getInt() != 0 && countIncludePad.getInt() != 1) ||
        llvm::any_of(*dilations, [](int64_t value) { return value != 1; }))
      return failure();
    kernel = *kernelAttr;
    strides = *stridesAttr;
    pads = *padsAttr;
    includePad = countIncludePad.getInt() != 0;
  }
  for (unsigned axis = 0; axis < 2; ++axis) {
    if (kernel[axis] <= 0 || strides[axis] <= 0 || pads[axis] < 0 ||
        pads[axis + 2] < 0 || pads[axis] >= kernel[axis] ||
        pads[axis + 2] >= kernel[axis])
      return failure();
    __int128 numerator = static_cast<__int128>(inputType.getDimSize(axis + 2)) +
                         pads[axis] + pads[axis + 2] - kernel[axis];
    if (numerator < 0 ||
        numerator / strides[axis] + 1 != resultType.getDimSize(axis + 2))
      return failure();
  }
  SmallVector<NamedAttribute> attributes{
      builder.getNamedAttr("kernel", builder.getI64ArrayAttr(kernel)),
      builder.getNamedAttr("stride", builder.getI64ArrayAttr(strides)),
      builder.getNamedAttr("pad", builder.getI64ArrayAttr(pads)),
      builder.getNamedAttr("pad_mode", builder.getStringAttr("FLOOR")),
      builder.getNamedAttr("global", builder.getBoolAttr(global))};
  if (average && !global)
    attributes.push_back(builder.getNamedAttr("count_include_pad",
                                              builder.getBoolAttr(includePad)));
  auto nativeType = RankedTensorType::get(
      {resultType.getDimSize(0), resultType.getDimSize(2),
       resultType.getDimSize(3), resultType.getDimSize(1)},
      resultType.getElementType());
  Location location = operation->getLoc();
  Value input = transpose(inputs[0], {0, 2, 3, 1}, location);
  Value pool = create(average ? "xir.avgpool2d" : "xir.maxpool2d", nativeType,
                      input, attributes, location)
                   ->getResult(0);
  propagateTransposeResultNames(operation->getResult(0), pool.getDefiningOp(),
                                 {0, 2, 3, 1});
  return transpose(pool, {0, 3, 1, 2}, location);
}

namespace {
struct PoolToXIR : XIRConversionPattern {
  PoolToXIR(StringRef operation, MLIRContext *context, ConversionState &state)
      : XIRConversionPattern(operation, context, state) {}
  LogicalResult convert(Operation *operation,
                        PatternRewriter &rewriter) const override {
    return rewriteHipOperation(operation, rewriter, state,
                               &XIRBuilder::convertPool);
  }
};
}

void populatePoolConversionPatterns(RewritePatternSet &patterns,
                                    ConversionState &state) {
  patterns.add<PoolToXIR>("hip.pool", patterns.getContext(), state);
  patterns.add<PoolToXIR>("hip.global_pool", patterns.getContext(), state);
}

}

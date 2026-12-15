#include "HipToXIRUtils.h"

#include <cmath>

namespace mlir::hip {
using namespace mlir;

FailureOr<Value> XIRBuilder::convertMatmul(Operation *operation, ValueRange inputs,
                                          RankedTensorType resultType) {
  bool gemm = operation->getName().getStringRef() == "hip.gemm";
  if (failed(checkAttributes(operation,
                             gemm ? ArrayRef<StringRef>{"transA", "transB",
                                                        "alpha", "beta"}
                                  : ArrayRef<StringRef>{"transA", "transB"})) ||
      inputs.size() < 2 || inputs.size() > (gemm ? 3u : 2u) ||
      !isa<FloatType>(resultType.getElementType()))
    return failure();
  auto leftType = cast<RankedTensorType>(inputs[0].getType());
  auto rightType = cast<RankedTensorType>(inputs[1].getType());
  if (leftType.getRank() < 2 || rightType.getRank() < 2 ||
      (gemm && (leftType.getRank() != 2 || rightType.getRank() != 2)))
    return failure();
  for (Value input : inputs)
    if (cast<RankedTensorType>(input.getType()).getElementType() !=
        resultType.getElementType())
      return failure();
  auto readTranspose = [&](StringRef name) -> int64_t {
    auto attribute = operation->getAttrOfType<IntegerAttr>(name);
    return attribute ? attribute.getValue().getSExtValue() : 0;
  };
  int64_t transposeLeft = readTranspose("transA");
  int64_t transposeRight = readTranspose("transB");
  if ((transposeLeft != 0 && transposeLeft != 1) ||
      (transposeRight != 0 && transposeRight != 1))
    return failure();
  auto leftShape = leftType.getShape();
  auto rightShape = rightType.getShape();
  int64_t rows = leftShape[leftShape.size() - (transposeLeft ? 1 : 2)];
  int64_t innerLeft = leftShape[leftShape.size() - (transposeLeft ? 2 : 1)];
  int64_t innerRight = rightShape[rightShape.size() - (transposeRight ? 1 : 2)];
  int64_t columns = rightShape[rightShape.size() - (transposeRight ? 2 : 1)];
  SmallVector<int64_t> shape;
  if (innerLeft != innerRight ||
      !OpTrait::util::getBroadcastedShape(leftShape.drop_back(2),
                                          rightShape.drop_back(2), shape))
    return failure();
  shape.append({rows, columns});
  if (ArrayRef<int64_t>(shape) != resultType.getShape())
    return failure();
  if (inputs.size() == 3) {
    SmallVector<int64_t> biasShape;
    if (!OpTrait::util::getBroadcastedShape(
            cast<RankedTensorType>(inputs[2].getType()).getShape(), shape,
            biasShape) ||
        ArrayRef<int64_t>(biasShape) != resultType.getShape())
      return failure();
  }
  auto readScale = [&](StringRef name) {
    auto attribute = operation->getAttrOfType<FloatAttr>(name);
    return attribute ? attribute.getValueAsDouble() : 1.0;
  };
  double alpha = readScale("alpha");
  double beta = readScale("beta");
  if (!std::isfinite(alpha) || !std::isfinite(beta))
    return failure();
  auto scale = [&](Value input, double factor) -> Value {
    if (factor == 1.0)
      return input;
    auto type = RankedTensorType::get({}, resultType.getElementType());
    auto value = DenseElementsAttr::get(
        type, builder.getFloatAttr(resultType.getElementType(), factor));
    auto constant = create("xir.const", type, {},
                           {builder.getNamedAttr("value", value)},
                           operation->getLoc())->getResult(0);
    return create("xir.mul", input.getType(), {input, constant}, {},
                  operation->getLoc())->getResult(0);
  };
  SmallVector<Value> operands{scale(inputs[0], alpha), inputs[1]};
  if (inputs.size() == 3)
    operands.push_back(scale(inputs[2], beta));
  return create("xir.matmul", resultType, operands,
                {builder.getNamedAttr("transpose_a",
                                       builder.getBoolAttr(transposeLeft)),
                 builder.getNamedAttr("transpose_b",
                                       builder.getBoolAttr(transposeRight))},
                operation->getLoc())->getResult(0);
}

namespace {
struct MatmulToXIR : XIRConversionPattern {
  MatmulToXIR(StringRef operation, MLIRContext *context, ConversionState &state)
      : XIRConversionPattern(operation, context, state) {}
  LogicalResult convert(Operation *operation,
                        PatternRewriter &rewriter) const override {
    return rewriteHipOperation(operation, rewriter, state,
                               &XIRBuilder::convertMatmul);
  }
};
}

void populateMatmulConversionPatterns(RewritePatternSet &patterns,
                                      ConversionState &state) {
  patterns.add<MatmulToXIR>("hip.matmul", patterns.getContext(), state);
  patterns.add<MatmulToXIR>("hip.gemm", patterns.getContext(), state);
}

}

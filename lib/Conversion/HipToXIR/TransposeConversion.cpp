#include "HipToXIRUtils.h"

namespace mlir::hip {
using namespace mlir;

FailureOr<Value> XIRBuilder::convertTranspose(Operation *operation,
                                              ValueRange inputs,
                                              RankedTensorType resultType) {
  if (failed(checkAttributes(operation, {"perm"})))
    return failure();
  if (inputs.size() != 1) {
    operation->emitError("HipToXIR transpose requires one input");
    return failure();
  }
  auto inputType = cast<RankedTensorType>(inputs[0].getType());
  auto permutation = getArray(operation, "perm", inputType.getRank());
  if (failed(permutation))
    return failure();
  SmallVector<int32_t> permutations;
  SmallVector<int64_t> shape;
  llvm::SmallDenseSet<int64_t> seen;
  for (int64_t axis : *permutation) {
    if (axis < 0 || axis >= inputType.getRank() || !seen.insert(axis).second) {
      operation->emitError("HipToXIR transpose requires a valid permutation");
      return failure();
    }
    permutations.push_back(axis);
    shape.push_back(inputType.getDimSize(axis));
  }
  if (resultType.getShape() != ArrayRef<int64_t>(shape) ||
      resultType.getElementType() != inputType.getElementType()) {
    operation->emitError(
        "HipToXIR transpose result disagrees with permutation");
    return failure();
  }
  return transpose(inputs[0], permutations, operation->getLoc());
}

namespace {
struct TransposeToXIR : RewritePattern {
  TransposeToXIR(StringRef operation, MLIRContext *context,
                 ConversionState &state)
      : RewritePattern(operation, 1, context), state(state) {}
  LogicalResult matchAndRewrite(Operation *operation,
                                PatternRewriter &rewriter) const override {
    return rewriteHipOperation(operation, rewriter, state,
                               &XIRBuilder::convertTranspose);
  }
  ConversionState &state;
};
}

void populateTransposeConversionPatterns(RewritePatternSet &patterns,
                                         ConversionState &state) {
  patterns.add<TransposeToXIR>("hip.transpose", patterns.getContext(), state);
}

}

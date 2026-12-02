#include "HipToXIRUtils.h"

namespace mlir::hip {
using namespace mlir;
namespace {

struct ConstantToXIR : RewritePattern {
  ConstantToXIR(StringRef operation, MLIRContext *context,
                ConversionState &state)
      : RewritePattern(operation, 1, context), state(state) {}
  LogicalResult matchAndRewrite(Operation *operation,
                                PatternRewriter &rewriter) const override {
    auto value = operation->getAttrOfType<DenseElementsAttr>("value");
    auto resultType = cast<RankedTensorType>(operation->getResult(0).getType());
    if (!value || value.getType() != resultType)
      return operation->emitError(
          "HipToXIR requires inline dense constants with matching types; "
          "external and memory-backed constants are unsupported");
    if (failed(checkAttributes(operation,
                               {"value", "source_name", "serialization_order",
                                "symbol_name_hint"})))
      return failure();
    XIRBuilder builder(operation, rewriter, state);
    Operation *constant = builder.create(
        "xir.const", resultType, {}, {rewriter.getNamedAttr("value", value)},
        operation->getLoc());
    if (auto names = operation->getAttrOfType<ArrayAttr>("ResultNames"))
      constant->setAttr("ResultNames", names);
    rewriter.replaceOp(operation, constant->getResults());
    return success();
  }
  ConversionState &state;
};
}

void populateConstantConversionPatterns(RewritePatternSet &patterns,
                                        ConversionState &state) {
  patterns.add<ConstantToXIR>("hip.constant", patterns.getContext(), state);
  patterns.add<ConstantToXIR>("arith.constant", patterns.getContext(), state);
}

}

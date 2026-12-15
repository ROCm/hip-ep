#include "HipToXIRUtils.h"

#include <limits>

namespace mlir::hip {
using namespace mlir;

FailureOr<Value> XIRBuilder::convertReduction(Operation *operation,
                                             ValueRange inputs,
                                             RankedTensorType resultType) {
  if (failed(checkAttributes(operation, {"keepdims", "noop_with_empty_axes",
                                         "reduced_axes"})) ||
      inputs.size() != 2)
    return failure();
  auto inputType = cast<RankedTensorType>(inputs[0].getType());
  auto axesType = cast<RankedTensorType>(inputs[1].getType());
  bool mean = operation->getName().getStringRef() == "hip.reduce_mean";
  if (inputType.getElementType() != resultType.getElementType() ||
      (mean && !isa<FloatType>(inputType.getElementType())) ||
      inputType.getRank() > std::numeric_limits<int32_t>::max() ||
      axesType.getRank() != 1 || !axesType.getElementType().isSignlessInteger(64))
    return failure();
  auto constant = inputs[1].getDefiningOp<xmc::ConstOp>();
  auto values = constant
                    ? dyn_cast<DenseIntElementsAttr>(constant.getValueAttr())
                    : DenseIntElementsAttr{};
  if (!values || values.empty())
    return failure();
  auto keep = operation->getAttrOfType<IntegerAttr>("keepdims");
  auto noop = operation->getAttrOfType<IntegerAttr>("noop_with_empty_axes");
  int64_t keepValue = keep ? keep.getValue().getSExtValue() : 1;
  int64_t noopValue = noop ? noop.getValue().getSExtValue() : 0;
  if ((keepValue != 0 && keepValue != 1) ||
      (noopValue != 0 && noopValue != 1))
    return failure();
  SmallVector<int64_t> axes;
  for (const APInt &value : values.getValues<APInt>()) {
    int64_t axis = value.getSExtValue();
    if (axis < 0)
      axis += inputType.getRank();
    if (axis < 0 || axis >= inputType.getRank() || llvm::is_contained(axes, axis))
      return failure();
    axes.push_back(axis);
  }
  llvm::sort(axes);
  if (auto cached = operation->getAttrOfType<DenseI64ArrayAttr>("reduced_axes"))
    if (cached.asArrayRef() != ArrayRef<int64_t>(axes))
      return failure();
  SmallVector<int64_t> shape;
  for (int64_t axis = 0; axis < inputType.getRank(); ++axis) {
    if (!llvm::is_contained(axes, axis))
      shape.push_back(inputType.getDimSize(axis));
    else if (keepValue)
      shape.push_back(1);
  }
  if (ArrayRef<int64_t>(shape) != resultType.getShape())
    return failure();
  SmallVector<int32_t> xirAxes(axes.begin(), axes.end());
  StringRef target = mean ? "xir.reduction_mean"
                         : operation->getName().getStringRef() == "hip.reduce_max"
                               ? "xir.reduction_max" : "xir.reduction_sum";
  return create(target, resultType,
                inputs[0],
                {builder.getNamedAttr("axis", builder.getI32ArrayAttr(xirAxes)),
                 builder.getNamedAttr("keep_dims", builder.getBoolAttr(keepValue))},
                operation->getLoc())
      ->getResult(0);
}

namespace {
struct ArgMaxToXIR : XIRConversionPattern {
  ArgMaxToXIR(MLIRContext *context, ConversionState &state)
      : XIRConversionPattern("hip.arg_max", context, state) {}

  LogicalResult convert(Operation *operation,
                        PatternRewriter &rewriter) const override {
    if (operation->getNumOperands() != 3 ||
        failed(validateHipOperation(operation)) ||
        failed(checkAttributes(operation, {"axis", "keepdims", "select_last_index"})))
      return failure();
    Value input = operation->getOperand(1);
    auto inputType = cast<RankedTensorType>(input.getType());
    auto resultType = cast<RankedTensorType>(operation->getResult(0).getType());
    auto axisAttr = operation->getAttrOfType<IntegerAttr>("axis");
    auto keepAttr = operation->getAttrOfType<IntegerAttr>("keepdims");
    auto lastAttr = operation->getAttrOfType<IntegerAttr>("select_last_index");
    if (!axisAttr || !keepAttr || !lastAttr || lastAttr.getInt() != 0 ||
        (keepAttr.getInt() != 0 && keepAttr.getInt() != 1) ||
        !inputType.getElementType().isF32() ||
        !resultType.getElementType().isSignlessInteger(64) ||
        inputType.getRank() < 1 || inputType.getRank() > 8)
      return failure();
    int64_t axis = axisAttr.getInt();
    if (axis < 0)
      axis += inputType.getRank();
    if (axis < 0 || axis >= inputType.getRank())
      return failure();
    SmallVector<int64_t> keptShape(inputType.getShape());
    keptShape[axis] = 1;
    SmallVector<int64_t> expectedShape(keptShape);
    if (!keepAttr.getInt())
      expectedShape.erase(expectedShape.begin() + axis);
    if (ArrayRef<int64_t>(expectedShape) != resultType.getShape() ||
        llvm::any_of(expectedShape, [](int64_t extent) {
          return extent > std::numeric_limits<int32_t>::max();
        }))
      return failure();
    XIRBuilder builder(operation, rewriter, state);
    auto *replacement = builder.create("xir.argmax",
        RankedTensorType::get(keptShape, resultType.getElementType()), input,
        {rewriter.getNamedAttr("axis", rewriter.getI32IntegerAttr(axis))},
        operation->getLoc());
    if (!keepAttr.getInt()) {
      if (auto names = operation->getAttrOfType<ArrayAttr>("ResultNames")) {
        if (names.size() == 1) {
          SmallVector<Attribute> lineage;
          if (auto chain = dyn_cast<ArrayAttr>(names[0]))
            llvm::append_range(lineage, chain);
          else if (isa<StringAttr>(names[0]))
            lineage.push_back(names[0]);
          if (!lineage.empty() && isa<StringAttr>(lineage.front())) {
            lineage.push_back(rewriter.getArrayAttr({rewriter.getStringAttr("Reshape"),
                rewriter.getI64ArrayAttr(resultType.getShape()), rewriter.getI64ArrayAttr(keptShape)}));
            replacement->setAttr("ResultNames",
                rewriter.getArrayAttr({rewriter.getArrayAttr(lineage)}));
          }
        }
      }
      SmallVector<int32_t> shape(expectedShape.begin(), expectedShape.end());
      replacement = builder.create("xir.reshape", resultType,
          replacement->getResult(0),
          {rewriter.getNamedAttr("shape", rewriter.getI32ArrayAttr(shape))},
          operation->getLoc());
    }
    if (auto names = operation->getAttr("ResultNames"))
      replacement->setAttr("ResultNames", names);
    rewriter.replaceOp(operation, replacement->getResults());
    return success();
  }
};

struct ReductionToXIR : XIRConversionPattern {
  ReductionToXIR(StringRef operation, MLIRContext *context,
                 ConversionState &state)
      : XIRConversionPattern(operation, context, state) {}
  LogicalResult convert(Operation *operation,
                        PatternRewriter &rewriter) const override {
    return rewriteHipOperation(operation, rewriter, state,
                               &XIRBuilder::convertReduction);
  }
};
}

void populateReductionConversionPatterns(RewritePatternSet &patterns,
                                         ConversionState &state) {
  patterns.add<ReductionToXIR>("hip.reduce_sum", patterns.getContext(), state);
  patterns.add<ReductionToXIR>("hip.reduce_mean", patterns.getContext(), state);
  patterns.add<ReductionToXIR>("hip.reduce_max", patterns.getContext(), state);
  patterns.add<ArgMaxToXIR>(patterns.getContext(), state);
}

}

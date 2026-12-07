#include "HipToXIRUtils.h"

namespace mlir::hip {
using namespace mlir;

FailureOr<Value> XIRBuilder::convertConcat(Operation *operation,
                                           ValueRange inputs,
                                           RankedTensorType resultType) {
  if (failed(checkAttributes(operation, {"axis"})))
    return failure();
  auto axisAttr = operation->getAttrOfType<IntegerAttr>("axis");
  if (inputs.empty() || !axisAttr) {
    operation->emitError("HipToXIR concat requires inputs and axis");
    return failure();
  }
  int64_t axis = axisAttr.getInt();
  if (axis < 0)
    axis += resultType.getRank();
  if (axis < 0 || axis >= resultType.getRank()) {
    operation->emitError("HipToXIR concat axis is out of range");
    return failure();
  }
  __int128 concatenatedSize = 0;
  for (Value input : inputs) {
    auto inputType = cast<RankedTensorType>(input.getType());
    if (inputType.getRank() != resultType.getRank() ||
        inputType.getElementType() != resultType.getElementType()) {
      operation->emitError("HipToXIR concat rank or element type mismatch");
      return failure();
    }
    for (int64_t dimension = 0; dimension < inputType.getRank(); ++dimension)
      if (dimension != axis &&
          inputType.getDimSize(dimension) != resultType.getDimSize(dimension)) {
        operation->emitError("HipToXIR concat non-axis dimensions disagree");
        return failure();
      }
    concatenatedSize += inputType.getDimSize(axis);
  }
  if (concatenatedSize != resultType.getDimSize(axis)) {
    operation->emitError("HipToXIR concat output axis size disagrees");
    return failure();
  }
  return create("xir.concat", resultType, inputs,
                {builder.getNamedAttr(
                    "axis",
                    IntegerAttr::get(builder.getIntegerType(64, true), axis))},
                operation->getLoc())
      ->getResult(0);
}

namespace {
struct InsertSliceToXIR : XIRConversionPattern {
  InsertSliceToXIR(MLIRContext *context, ConversionState &state)
      : XIRConversionPattern(tensor::InsertSliceOp::getOperationName(), context,
                             state) {}
  LogicalResult convert(Operation *source,
                        PatternRewriter &rewriter) const override {
    auto operation = cast<tensor::InsertSliceOp>(source);
    XIRBuilder converter(operation, rewriter, state);
    if (operation->getResult(0).hasOneUse()) {
      OpOperand &use = *operation->getResult(0).getUses().begin();
      if (isa<tensor::InsertSliceOp>(use.getOwner()) &&
          use.getOperandNumber() == 1)
        return failure();
    }
    SmallVector<tensor::InsertSliceOp> slices;
    Value destination = operation.getResult();
    while (auto insert = destination.getDefiningOp<tensor::InsertSliceOp>()) {
      if (insert != operation && !insert.getResult().hasOneUse())
        return operation.emitError("HipToXIR cannot expose a partially "
                                   "initialized insert_slice chain");
      slices.push_back(insert);
      destination = insert.getDest();
    }
    if (!destination.getDefiningOp<tensor::EmptyOp>())
      return operation.emitError(
          "HipToXIR insert_slice concat must start from tensor.empty");
    std::reverse(slices.begin(), slices.end());
    auto resultType = cast<RankedTensorType>(operation.getResult().getType());
    auto firstType =
        cast<RankedTensorType>(slices.front().getSource().getType());
    if (firstType.getRank() != resultType.getRank())
      return operation.emitError(
          "HipToXIR does not support rank-reducing insert_slice");
    int64_t concatAxis = -1;
    for (int64_t axis = 0; axis < resultType.getRank(); ++axis) {
      if (firstType.getDimSize(axis) != resultType.getDimSize(axis)) {
        if (concatAxis != -1)
          return operation.emitError("HipToXIR insert_slice chain must "
                                     "concatenate along exactly one axis");
        concatAxis = axis;
      }
    }
    SmallVector<Value> inputs;
    __int128 offset = 0;
    for (tensor::InsertSliceOp insert : slices) {
      if (failed(checkAttributes(insert,
                                 {"static_offsets", "static_sizes",
                                  "static_strides", "operandSegmentSizes"})))
        return failure();
      auto inputType = cast<RankedTensorType>(insert.getSource().getType());
      Value input = insert.getSource();
      if (!input || inputType.getRank() != resultType.getRank() ||
          inputType.getElementType() != resultType.getElementType())
        return operation.emitError("HipToXIR insert_slice concat has an "
                                   "unconverted or incompatible input");
      for (int64_t axis = 0; axis < resultType.getRank(); ++axis) {
        int64_t expectedOffset =
            axis == concatAxis ? static_cast<int64_t>(offset) : 0;
        if (insert.getStaticOffsets()[axis] != expectedOffset ||
            insert.getStaticSizes()[axis] != inputType.getDimSize(axis) ||
            insert.getStaticStrides()[axis] != 1 ||
            (axis != concatAxis &&
             inputType.getDimSize(axis) != resultType.getDimSize(axis)))
          return operation.emitError("HipToXIR insert_slice concat requires "
                                     "contiguous, non-overlapping full slices");
      }
      inputs.push_back(input);
      if (concatAxis >= 0) {
        offset += inputType.getDimSize(concatAxis);
        if (offset > resultType.getDimSize(concatAxis))
          return operation.emitError(
              "HipToXIR insert_slice concat exceeds the destination");
      }
    }
    if (concatAxis == -1) {
      if (inputs.size() != 1)
        return operation.emitError(
            "HipToXIR does not support overwriting insert_slice chains");
      rewriter.replaceOp(operation, inputs.front());
      return success();
    }
    if (offset != resultType.getDimSize(concatAxis))
      return operation.emitError("HipToXIR insert_slice concat must initialize "
                                 "the entire destination");
    auto axis = IntegerAttr::get(rewriter.getIntegerType(64, true), concatAxis);
    Value result =
        converter
            .create("xir.concat", resultType, inputs,
                    {rewriter.getNamedAttr("axis", axis)}, operation.getLoc())
            ->getResult(0);
    if (auto names = operation->getAttrOfType<ArrayAttr>("ResultNames"))
      result.getDefiningOp()->setAttr("ResultNames", names);
    rewriter.replaceOp(operation, result);
    for (tensor::InsertSliceOp insert : llvm::reverse(llvm::drop_end(slices)))
      rewriter.eraseOp(insert);
    return success();
  }
};
}

namespace {
struct ConcatToXIR : XIRConversionPattern {
  ConcatToXIR(StringRef operation, MLIRContext *context, ConversionState &state)
      : XIRConversionPattern(operation, context, state) {}
  LogicalResult convert(Operation *operation,
                        PatternRewriter &rewriter) const override {
    return rewriteHipOperation(operation, rewriter, state,
                               &XIRBuilder::convertConcat);
  }
};
}

void populateConcatConversionPatterns(RewritePatternSet &patterns,
                                      ConversionState &state) {
  patterns.add<ConcatToXIR>("hip.concat", patterns.getContext(), state);
  patterns.add<InsertSliceToXIR>(patterns.getContext(), state);
}

}

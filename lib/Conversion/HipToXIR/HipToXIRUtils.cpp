#include "HipToXIRUtils.h"
#include "mlir/IR/Diagnostics.h"

namespace mlir::hip {
using namespace mlir;

LogicalResult
XIRConversionPattern::matchAndRewrite(Operation *operation,
                                      PatternRewriter &rewriter) const {
  ScopedDiagnosticHandler diagnostics(operation->getContext(),
                                      [](Diagnostic &) { return success(); });
  if (operation->getNumRegions() || operation->getNumResults() != 1)
    return rewriter.notifyMatchFailure(
        operation, "requires one region-free tensor result");
  if (failed(checkTensor(operation, operation->getResult(0).getType())))
    return failure();
  for (Type type : operation->getOperandTypes()) {
    if (isa<hip::ContextType>(type))
      continue;
    if (failed(checkTensor(operation, type)))
      return failure();
  }
  return convert(operation, rewriter);
}

LogicalResult checkTensor(Operation *owner, Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor || !tensor.hasStaticShape() || tensor.getEncoding())
    return owner->emitError("HipToXIR requires static, unencoded ranked "
                            "tensors before bufferization");
  if (llvm::any_of(tensor.getShape(),
                   [](int64_t extent) { return extent <= 0; }))
    return owner->emitError(
        "HipToXIR does not support empty tensor dimensions");
  Type element = tensor.getElementType();
  if (element.isF32() || element.isF16() || element.isBF16())
    return success();
  auto integer = dyn_cast<IntegerType>(element);
  if (integer && !integer.isSigned() &&
      (integer.getWidth() == 8 || integer.getWidth() == 16 ||
       integer.getWidth() == 32 || integer.getWidth() == 64))
    return success();
  return owner->emitError(
             "HipToXIR does not support this tensor element type: ")
         << element;
}

LogicalResult checkAttributes(Operation *operation,
                              ArrayRef<StringRef> supported) {
  for (NamedAttribute attribute : operation->getAttrs()) {
    StringRef name = attribute.getName().getValue();
    if (llvm::is_contained(supported, name) || name == "ResultNames" ||
        name == "op_name")
      continue;
    return operation->emitError("HipToXIR refuses unsupported attribute '")
           << name << "'";
  }
  return success();
}

FailureOr<SmallVector<int64_t>> getArray(Operation *operation, StringRef name,
                                         size_t size) {
  auto attribute = operation->getAttrOfType<ArrayAttr>(name);
  if (!attribute || attribute.size() != size) {
    operation->emitError("HipToXIR requires ")
        << size << " entries in '" << name << "'";
    return failure();
  }
  SmallVector<int64_t> values;
  for (Attribute value : attribute) {
    auto integer = dyn_cast<IntegerAttr>(value);
    if (!integer) {
      operation->emitError("HipToXIR requires integer array '") << name << "'";
      return failure();
    }
    values.push_back(integer.getInt());
  }
  return values;
}

Operation *XIRBuilder::create(StringRef name, Type type, ValueRange operands,
                              ArrayRef<NamedAttribute> attributes,
                              Location location) {
  OperationState operation(location, name);
  operation.addTypes(type);
  operation.addOperands(operands);
  operation.addAttributes(attributes);
  std::string resultName;
  do {
    resultName = source.getSymName().str() + ".hip_to_xir." +
                 std::to_string(state.nextName++);
  } while (!state.names.insert(resultName).second);
  operation.addAttribute(
      "ResultNames", builder.getArrayAttr({builder.getStrArrayAttr({resultName})}));
  return builder.create(operation);
}

void propagateTransposeResultNames(Value input, Operation *output,
                                   ArrayRef<int32_t> permutations) {
  Attribute name;
  if (auto result = dyn_cast<OpResult>(input)) {
    auto names = result.getOwner()->getAttrOfType<ArrayAttr>("ResultNames");
    if (names && result.getResultNumber() < names.size())
      name = names[result.getResultNumber()];
  } else if (auto argument = dyn_cast<BlockArgument>(input)) {
    if (auto function = dyn_cast<func::FuncOp>(argument.getOwner()->getParentOp()))
      name = function.getArgAttr(argument.getArgNumber(), "onnx.name");
  }
  SmallVector<Attribute> lineage;
  if (auto text = dyn_cast_or_null<StringAttr>(name)) {
    if (text.getValue().empty())
      return;
    lineage.push_back(text);
  } else if (auto chain = dyn_cast_or_null<ArrayAttr>(name)) {
    if (chain.empty() || !isa<StringAttr>(chain[0]) ||
        cast<StringAttr>(chain[0]).getValue().empty())
      return;
    lineage.append(chain.begin(), chain.end());
  } else {
    return;
  }
  Builder builder(output->getContext());
  auto inputType = cast<RankedTensorType>(input.getType());
  auto outputType = cast<RankedTensorType>(output->getResult(0).getType());
  SmallVector<int64_t> axes(permutations.begin(), permutations.end());
  lineage.push_back(builder.getArrayAttr(
      {builder.getStringAttr("Transpose"),
       builder.getI64ArrayAttr(inputType.getShape()), builder.getI64ArrayAttr(axes),
       builder.getI64ArrayAttr(outputType.getShape())}));
  output->setAttr("ResultNames",
                  builder.getArrayAttr({builder.getArrayAttr(lineage)}));
}

Value XIRBuilder::transpose(Value input, ArrayRef<int32_t> permutations,
                            Location location) {
  auto inputType = cast<RankedTensorType>(input.getType());
  SmallVector<int64_t> shape;
  for (int32_t axis : permutations)
    shape.push_back(inputType.getDimSize(axis));
  auto resultType = RankedTensorType::get(shape, inputType.getElementType());
  auto *operation = create("xir.transpose", resultType, input,
                {builder.getNamedAttr("perms",
                                      builder.getI32ArrayAttr(permutations))},
                location);
  propagateTransposeResultNames(input, operation, permutations);
  return operation->getResult(0);
}

LogicalResult validateHipOperation(Operation *operation) {
  auto function = operation->getParentOfType<func::FuncOp>();
  auto destinationOp = dyn_cast<DestinationStyleOpInterface>(operation);
  if (!destinationOp || destinationOp.getNumDpsInits() != 1 ||
      operation->getNumOperands() < 3 ||
      operation->getOperand(0) != function.getArgument(0))
    return operation->emitError("HipToXIR requires one tensor destination and "
                                "the function's HIP context");
  Value destination = destinationOp.getDpsInits()[0];
  if (destination.getType() != operation->getResult(0).getType() ||
      !destination.getDefiningOp<tensor::EmptyOp>())
    return operation->emitError(
        "HipToXIR requires a matching tensor.empty destination");
  return success();
}

LogicalResult rewriteHipOperation(Operation *operation,
                                  PatternRewriter &rewriter,
                                  ConversionState &state,
                                  ConversionMethod convert) {
  if (failed(validateHipOperation(operation)))
    return failure();
  auto inputs = operation->getOperands().drop_front().drop_back();
  XIRBuilder builder(operation, rewriter, state);
  auto converted = (builder.*convert)(
      operation, inputs,
      cast<RankedTensorType>(operation->getResult(0).getType()));
  if (failed(converted))
    return failure();
  if (auto names = operation->getAttrOfType<ArrayAttr>("ResultNames"))
    converted->getDefiningOp()->setAttr("ResultNames", names);
  rewriter.replaceOp(operation, *converted);
  return success();
}

}

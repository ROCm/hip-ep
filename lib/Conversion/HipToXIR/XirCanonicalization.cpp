#include "HipToXIRUtils.h"
#include "llvm/ADT/APSInt.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "mlir/IR/Diagnostics.h"

#include <limits>
#include <cmath>
#include <tuple>

namespace mlir::hip {
namespace {

bool hasOnlyCanonicalAttributes(Operation *operation,
                                ArrayRef<StringRef> supported) {
  return llvm::all_of(operation->getAttrs(), [&](NamedAttribute attribute) {
    StringRef name = attribute.getName().getValue();
    return name == "ResultNames" || name == "op_name" ||
           llvm::is_contained(supported, name);
  });
}

DictionaryAttr exportSource(Operation *operation) {
  DictionaryAttr source;
  bool ambiguous = false;
  operation->getLoc()->walk([&](Location location) {
    auto fused = dyn_cast<FusedLoc>(location);
    auto metadata = fused ? dyn_cast_or_null<DictionaryAttr>(fused.getMetadata())
                          : DictionaryAttr();
    if (!metadata || !metadata.get("hip.xir_export.origin"))
      return WalkResult::advance();
    if (source && source != metadata) {
      ambiguous = true;
      return WalkResult::interrupt();
    }
    source = metadata;
    return WalkResult::advance();
  });
  return ambiguous ? DictionaryAttr() : source;
}

struct RestoreSourceDivision : OpRewritePattern<xmc::MulOp> {
  explicit RestoreSourceDivision(MLIRContext *context)
      : OpRewritePattern(context, 0) {}

  LogicalResult matchAndRewrite(xmc::MulOp operation,
                                PatternRewriter &rewriter) const override {
    auto source = exportSource(operation);
    if (!source)
      return failure();
    auto kind = source.getAs<StringAttr>("hip.xir_export.source_operation");
    auto originalType = source.getAs<TypeAttr>("hip.xir_export.source_type");
    auto origin = source.getAs<IntegerAttr>("hip.xir_export.origin");
    auto type = dyn_cast<RankedTensorType>(operation.getType());
    auto reciprocal = operation->getOperand(1).getDefiningOp<xmc::ReciprocalOp>();
    if (!kind || kind.getValue() != "onnx.Div" || !origin || origin.getInt() < 0 ||
        !originalType || originalType.getValue() != type || !type ||
        !type.getElementType().isF32() || !reciprocal ||
        !reciprocal->hasOneUse() || reciprocal->getBlock() != operation->getBlock() ||
        exportSource(reciprocal) != source ||
        !hasOnlyCanonicalAttributes(operation, {}) ||
        !hasOnlyCanonicalAttributes(reciprocal, {}))
      return failure();
    OperationState replacement(operation.getLoc(), "xir.div");
    replacement.addOperands({operation->getOperand(0), reciprocal->getOperand(0)});
    replacement.addTypes(operation->getResultTypes());
    replacement.addAttributes(operation->getAttrs());
    auto *division = rewriter.create(replacement);
    rewriter.replaceOp(operation, division->getResults());
    rewriter.eraseOp(reciprocal);
    return success();
  }
};

FailureOr<SmallVector<int32_t>> permutationOf(xmc::TransposeOp transpose) {
  auto inputType = dyn_cast<RankedTensorType>(transpose.getInput().getType());
  auto outputType = dyn_cast<RankedTensorType>(transpose.getType());
  if (!inputType || !outputType || !inputType.hasStaticShape() ||
      !outputType.hasStaticShape() || inputType.getRank() != outputType.getRank() ||
      inputType.getEncoding() || outputType.getEncoding() ||
      inputType.getElementType() != outputType.getElementType() ||
      transpose.getPerms().size() != inputType.getRank())
    return failure();
  SmallVector<int32_t> permutation;
  llvm::SmallDenseSet<int64_t> seen;
  for (Attribute attribute : transpose.getPerms()) {
    auto integer = dyn_cast<IntegerAttr>(attribute);
    if (!integer)
      return failure();
    int64_t axis = integer.getInt();
    if (axis < 0 || axis >= inputType.getRank() || !seen.insert(axis).second ||
        inputType.getDimSize(axis) <= 0 ||
        outputType.getDimSize(permutation.size()) != inputType.getDimSize(axis))
      return failure();
    permutation.push_back(axis);
  }
  return permutation;
}

bool isScalarQdq(Operation *operation) {
  if (!isa<xmc::QuantizeLinearOp, xmc::DequantizeLinearOp>(operation) ||
      operation->getNumOperands() != 3 ||
      operation->hasAttr("x_scale_attr") ||
      operation->hasAttr("x_zero_point_attr") ||
      operation->hasAttr("y_scale_attr") ||
      operation->hasAttr("y_zero_point_attr"))
    return false;
  for (Value value : operation->getOperands().drop_front()) {
    auto type = dyn_cast<RankedTensorType>(value.getType());
    if (!type || !type.hasStaticShape() || type.getRank() != 0 ||
        type.getNumElements() != 1 || !value.getDefiningOp<xmc::ConstOp>())
      return false;
  }
  auto input = dyn_cast<RankedTensorType>(operation->getOperand(0).getType());
  auto output = dyn_cast<RankedTensorType>(operation->getResult(0).getType());
  return input && output && input.hasStaticShape() && output.hasStaticShape() &&
         !input.getEncoding() && !output.getEncoding() &&
         input.getShape() == output.getShape();
}

bool dependsOnBlockArgument(Value value) {
  SmallVector<Value> pending{value};
  llvm::SmallPtrSet<Operation *, 32> visited;
  while (!pending.empty()) {
    Value current = pending.pop_back_val();
    if (isa<BlockArgument>(current))
      return true;
    auto *producer = current.getDefiningOp();
    if (!producer || producer->getNumRegions() != 0)
      return true;
    if (visited.insert(producer).second)
      llvm::append_range(pending, producer->getOperands());
  }
  return false;
}

bool feedsCrdDepthToSpace(Value value) {
  SmallVector<Value> pending{value};
  llvm::SmallPtrSet<Operation *, 16> visited;
  while (!pending.empty()) {
    for (Operation *user : pending.pop_back_val().getUsers()) {
      if (!visited.insert(user).second)
        continue;
      if (auto spatial = dyn_cast<xmc::DepthToSpaceOp>(user)) {
        auto mode = spatial.getModeAttr();
        if (mode && mode.getValue() == "CRD")
          return true;
      }
      if (isa<xmc::DequantizeLinearOp, xmc::TransposeOp>(user))
        pending.push_back(user->getResult(0));
    }
  }
  return false;
}

void propagateReshapeNames(Value input, Operation *output) {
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
  if (auto text = dyn_cast_or_null<StringAttr>(name))
    lineage.push_back(text);
  else if (auto chain = dyn_cast_or_null<ArrayAttr>(name))
    llvm::append_range(lineage, chain);
  if (lineage.empty() || !isa<StringAttr>(lineage.front()))
    return;
  Builder builder(output->getContext());
  lineage.push_back(builder.getArrayAttr({builder.getStringAttr("Reshape"),
      builder.getI64ArrayAttr(cast<RankedTensorType>(input.getType()).getShape()),
      builder.getI64ArrayAttr(cast<RankedTensorType>(output->getResult(0).getType()).getShape())}));
  output->setAttr("ResultNames", builder.getArrayAttr({builder.getArrayAttr(lineage)}));
}

template <typename ConvOp>
struct QuantizedConv : OpRewritePattern<ConvOp> {
  QuantizedConv(MLIRContext *context, ConversionState &state)
      : OpRewritePattern<ConvOp>(context), state(state) {}

  LogicalResult matchAndRewrite(ConvOp convolution,
                               PatternRewriter &rewriter) const override {
    if (!convolution->hasOneUse())
      return failure();
    xmc::TransposeOp inputTranspose =
        convolution->getOperand(0).template getDefiningOp<xmc::TransposeOp>();
    xmc::TransposeOp weightTranspose =
        convolution.getWeights().template getDefiningOp<xmc::TransposeOp>();
    auto outputTranspose =
        dyn_cast<xmc::TransposeOp>(*convolution->user_begin());
    if (!inputTranspose || !weightTranspose || !outputTranspose ||
        !outputTranspose->hasOneUse())
      return failure();
    auto inputPermutation = permutationOf(inputTranspose);
    auto weightPermutation = permutationOf(weightTranspose);
    auto outputPermutation = permutationOf(outputTranspose);
    bool transposed = isa<xmc::Conv2dTransposeOp>(convolution.getOperation());
    bool depthwise = isa<xmc::DptConv2dOp>(convolution.getOperation());
    SmallVector<int32_t> expectedWeightPermutation =
        transposed || depthwise ? SmallVector<int32_t>{1, 2, 3, 0}
                   : SmallVector<int32_t>{0, 2, 3, 1};
    if (failed(inputPermutation) || failed(weightPermutation) ||
        failed(outputPermutation) ||
        ArrayRef<int32_t>(*inputPermutation) != ArrayRef<int32_t>{0, 2, 3, 1} ||
        *weightPermutation != expectedWeightPermutation ||
        ArrayRef<int32_t>(*outputPermutation) != ArrayRef<int32_t>{0, 3, 1, 2})
      return failure();
    auto inputReshape = inputTranspose.getInput().getDefiningOp<xmc::ReshapeOp>();
    auto weightReshape = weightTranspose.getInput().getDefiningOp<xmc::ReshapeOp>();
    auto outputReshape = dyn_cast<xmc::ReshapeOp>(*outputTranspose->user_begin());
    bool promoted = inputReshape || weightReshape || outputReshape;
    if (promoted) {
      if (transposed || depthwise || !inputReshape || !weightReshape || !outputReshape ||
          !outputReshape->hasOneUse())
        return failure();
      auto validReshape = [](xmc::ReshapeOp reshape, bool expand) {
        if (reshape->getNumOperands() != 1 ||
            !hasOnlyCanonicalAttributes(reshape, {"shape"}))
          return false;
        auto source = dyn_cast<RankedTensorType>(reshape.getInput().getType());
        auto target = dyn_cast<RankedTensorType>(reshape.getType());
        if (!source || !target || !source.hasStaticShape() || !target.hasStaticShape() ||
            source.getEncoding() || target.getEncoding() ||
            !source.getElementType().isF32() || !target.getElementType().isF32())
          return false;
        auto narrow = expand ? source : target;
        auto wide = expand ? target : source;
        if (narrow.getRank() != 3 || wide.getRank() != 4 || wide.getDimSize(2) != 1 ||
            narrow.getDimSize(0) != wide.getDimSize(0) ||
            narrow.getDimSize(1) != wide.getDimSize(1) ||
            narrow.getDimSize(2) != wide.getDimSize(3))
          return false;
        auto shape = reshape.getShapeAttr();
        if (!shape || shape.size() != target.getRank())
          return false;
        for (auto [attribute, extent] : llvm::zip(shape, target.getShape())) {
          auto integer = dyn_cast<IntegerAttr>(attribute);
          if (!integer || integer.getInt() != extent)
            return false;
        }
        return true;
      };
      if (!validReshape(inputReshape, true) || !validReshape(weightReshape, true) ||
          !validReshape(outputReshape, false))
        return failure();
      for (Operation *operation : {inputTranspose.getOperation(), weightTranspose.getOperation(),
                                   outputTranspose.getOperation()})
        if (!hasOnlyCanonicalAttributes(operation, {"perms"}))
          return failure();
    }
    auto input = (promoted ? inputReshape.getInput() : inputTranspose.getInput())
                     .getDefiningOp<xmc::DequantizeLinearOp>();
    auto weight = (promoted ? weightReshape.getInput() : weightTranspose.getInput())
                      .getDefiningOp<xmc::DequantizeLinearOp>();
    auto output = dyn_cast<xmc::QuantizeLinearOp>(
        promoted ? *outputReshape->user_begin() : *outputTranspose->user_begin());
    if (!input || !weight || !output || !isScalarQdq(input) ||
        !isScalarQdq(output) || weight->getNumOperands() != 3 ||
        weight.getXScaleAttrAttr() || weight.getXZeroPointAttrAttr() ||
        output.getSaturate() != 1)
      return failure();
    if (promoted && (!isScalarQdq(weight) ||
        !hasOnlyCanonicalAttributes(input, {"axis"}) ||
        !hasOnlyCanonicalAttributes(weight, {"axis"}) ||
        !hasOnlyCanonicalAttributes(output, {"axis", "saturate"})))
      return failure();
    if (transposed && !dependsOnBlockArgument(input.getX()))
      return failure();
    auto isIntegerStorage = [](Type type, bool allow16) {
      auto integer =
          dyn_cast<IntegerType>(cast<RankedTensorType>(type).getElementType());
      return integer && (integer.getWidth() == 8 ||
                         (allow16 && integer.getWidth() == 16));
    };
    if (!isIntegerStorage(input.getX().getType(), true) ||
        !isIntegerStorage(weight.getX().getType(), false) ||
        !isIntegerStorage(output.getType(), true) ||
        !cast<RankedTensorType>(convolution.getType()).getElementType().isF32())
      return failure();
    auto constant = weight.getX().getDefiningOp<xmc::ConstOp>();
    auto data = constant
                    ? dyn_cast<DenseIntElementsAttr>(constant.getValueAttr())
                    : DenseIntElementsAttr();
    auto scale = weight.getXScale().getDefiningOp<xmc::ConstOp>();
    auto zero = weight.getXZeroPoint().getDefiningOp<xmc::ConstOp>();
    if (!data || !scale || !zero)
      return failure();
    auto storageType = cast<RankedTensorType>(weight.getX().getType());
    auto floatType = cast<RankedTensorType>(weight.getType());
    if (depthwise) {
      auto inputType = cast<RankedTensorType>(input.getX().getType());
      auto resultType = cast<RankedTensorType>(output.getType());
      if (!hasOnlyCanonicalAttributes(convolution, {"kernel", "stride", "dilation", "pad", "pad_mode"}) ||
          !hasOnlyCanonicalAttributes(inputTranspose, {"perms"}) ||
          !hasOnlyCanonicalAttributes(weightTranspose, {"perms"}) ||
          !hasOnlyCanonicalAttributes(outputTranspose, {"perms"}) ||
          !hasOnlyCanonicalAttributes(input, {"axis"}) ||
          !hasOnlyCanonicalAttributes(weight, {"axis"}) ||
          !hasOnlyCanonicalAttributes(output, {"axis", "saturate"}) ||
          storageType.getRank() != 4 || inputType.getRank() != 4 || resultType.getRank() != 4 ||
          storageType.getDimSize(1) != 1 || storageType.getDimSize(0) != inputType.getDimSize(1) ||
          resultType.getDimSize(1) != inputType.getDimSize(1))
        return failure();
    }
    auto scaleType = dyn_cast<RankedTensorType>(scale.getType());
    auto zeroType = dyn_cast<RankedTensorType>(zero.getType());
    if (!scaleType || !zeroType || scaleType.getRank() > 1 ||
        !scaleType.hasStaticShape() || !zeroType.hasStaticShape() ||
        scaleType.getShape() != zeroType.getShape() ||
        storageType.getShape() != floatType.getShape() ||
        storageType.getEncoding() || data.getType() != storageType)
      return failure();
    int64_t axis = weight.getAxis();
    if (scaleType.getRank() == 1) {
      if (axis < 0)
        axis += storageType.getRank();
      if (axis != (transposed ? 1 : 0) ||
          scaleType.getNumElements() != storageType.getDimSize(axis))
        return failure();
    }
    if (promoted) {
      storageType = cast<RankedTensorType>(weightReshape.getType()).clone(storageType.getElementType());
      data = cast<DenseIntElementsAttr>(data.reshape(storageType));
    }
    xmc::DequantizeLinearOp bias;
    if (convolution.getBias()) {
      if (feedsCrdDepthToSpace(output.getResult()))
        return failure();
      bias = convolution.getBias()
                 .template getDefiningOp<xmc::DequantizeLinearOp>();
      if (!bias || bias->getNumOperands() != 3 ||
          bias.getXScaleAttrAttr() || bias.getXZeroPointAttrAttr())
        return failure();
      auto biasType = dyn_cast<RankedTensorType>(bias.getX().getType());
      auto biasFloatType = dyn_cast<RankedTensorType>(bias.getType());
      auto biasScaleType = dyn_cast<RankedTensorType>(bias.getXScale().getType());
      auto biasZeroType = dyn_cast<RankedTensorType>(bias.getXZeroPoint().getType());
      if (!biasType || !biasFloatType || !biasScaleType || !biasZeroType ||
          !biasType.hasStaticShape() || biasType.getRank() != 1 ||
          !biasType.getElementType().isSignlessInteger(32) ||
          biasType.getEncoding() || biasFloatType.getEncoding() ||
          !biasFloatType.getElementType().isF32() ||
          biasFloatType.getShape() != biasType.getShape() ||
          biasType.getDimSize(0) != storageType.getDimSize(transposed ? 1 : 0) ||
          !biasScaleType.hasStaticShape() || biasScaleType.getRank() > 1 ||
          biasScaleType.getShape() != biasZeroType.getShape() ||
          (biasScaleType.getRank() == 1 &&
           (biasScaleType.getShape() != biasType.getShape() ||
            (bias.getAxis() != 0 && bias.getAxis() != -1))))
        return failure();
      auto biasConstant = bias.getX().getDefiningOp<xmc::ConstOp>();
      auto biasData = biasConstant
                          ? dyn_cast<DenseIntElementsAttr>(biasConstant.getValueAttr())
                          : DenseIntElementsAttr();
      if (!biasData || biasData.getType() != biasType)
        return failure();
    }
    SmallVector<NamedAttribute> attributes;
    for (NamedAttribute attribute : convolution->getAttrs())
      if (attribute.getName() != "ResultNames")
        attributes.push_back(attribute);
    auto addQuantization = [&](StringRef prefix, Value scaleValue,
                               Value zeroValue, Type storageElementType) {
      auto scaleConstant = scaleValue.getDefiningOp<xmc::ConstOp>();
      auto zeroConstant = zeroValue.getDefiningOp<xmc::ConstOp>();
      auto scales = scaleConstant
                        ? dyn_cast<DenseFPElementsAttr>(scaleConstant.getValueAttr())
                        : DenseFPElementsAttr();
      auto zeros = zeroConstant
                       ? dyn_cast<DenseIntElementsAttr>(zeroConstant.getValueAttr())
                       : DenseIntElementsAttr();
      if (!scales || !zeros || !scales.getElementType().isF32() ||
          zeros.getElementType() != storageElementType ||
          scales.getNumElements() != zeros.getNumElements())
        return failure();
      SmallVector<Attribute> scaleAttributes, zeroAttributes;
      for (APFloat value : scales.getValues<APFloat>()) {
        if (!value.isFinite() || value.isZero() || value.isNegative())
          return failure();
        scaleAttributes.push_back(
            rewriter.getF32FloatAttr(value.convertToFloat()));
      }
      bool isUnsigned = cast<IntegerType>(zeros.getElementType()).isUnsigned();
      for (APInt value : zeros.getValues<APInt>())
        zeroAttributes.push_back(rewriter.getI32IntegerAttr(
            isUnsigned ? value.getZExtValue() : value.getSExtValue()));
      attributes.push_back(rewriter.getNamedAttr(
          (prefix + "_scale").str(), rewriter.getArrayAttr(scaleAttributes)));
      attributes.push_back(rewriter.getNamedAttr(
          (prefix + "_zero_point").str(), rewriter.getArrayAttr(zeroAttributes)));
      return success();
    };
    if (failed(addQuantization("x", input.getXScale(), input.getXZeroPoint(),
                              cast<RankedTensorType>(input.getX().getType())
                                  .getElementType())) ||
        failed(addQuantization("w", weight.getXScale(), weight.getXZeroPoint(),
                              storageType.getElementType())) ||
        failed(addQuantization("y", output.getYScale(), output.getYZeroPoint(),
                              cast<RankedTensorType>(output.getType())
                                  .getElementType())))
      return failure();
    if (bias && failed(addQuantization("b", bias.getXScale(), bias.getXZeroPoint(),
                                      cast<RankedTensorType>(bias.getX().getType())
                                          .getElementType())))
      return failure();
    auto transposedFloatType = cast<RankedTensorType>(weightTranspose.getType());
    auto transposedType = RankedTensorType::get(
        transposedFloatType.getShape(), storageType.getElementType());
    DenseElementsAttr reordered;
    if (data.isSplat()) {
      reordered = data.reshape(transposedType);
    } else {
      auto raw = data.getRawData();
      SmallVector<char> bytes(raw.size());
      SmallVector<int64_t> strides(storageType.getRank(), 1);
      for (int64_t dimension = storageType.getRank() - 2; dimension >= 0;
           --dimension)
        strides[dimension] =
            strides[dimension + 1] * storageType.getDimSize(dimension + 1);
      for (int64_t index = 0; index < data.getNumElements(); ++index) {
        int64_t remaining = index;
        int64_t sourceIndex = 0;
        for (int64_t dimension = transposedType.getRank() - 1; dimension >= 0;
             --dimension) {
          sourceIndex += (remaining % transposedType.getDimSize(dimension)) *
                         strides[(*weightPermutation)[dimension]];
          remaining /= transposedType.getDimSize(dimension);
        }
        bytes[index] = raw[sourceIndex];
      }
      reordered = DenseElementsAttr::getFromRawBuffer(transposedType, bytes);
    }
    XIRBuilder builder(convolution, rewriter, state);
    Value inputCodes = input.getX();
    Value weightOrigin = constant.getResult();
    if (promoted) {
      auto inputType = cast<RankedTensorType>(inputReshape.getType()).clone(
          cast<RankedTensorType>(inputCodes.getType()).getElementType());
      auto *reshaped = builder.create("xir.reshape", inputType, inputCodes,
          {rewriter.getNamedAttr("shape", inputReshape.getShapeAttr())}, inputReshape.getLoc());
      propagateReshapeNames(inputCodes, reshaped);
      inputCodes = reshaped->getResult(0);
      auto *reshapedWeight = builder.create("xir.const", storageType, {},
          {rewriter.getNamedAttr("value", data)}, weightReshape.getLoc());
      propagateReshapeNames(weightOrigin, reshapedWeight);
      weightOrigin = reshapedWeight->getResult(0);
    }
    Value quantizedInput = builder.transpose(
        inputCodes, *inputPermutation, inputTranspose.getLoc());
    auto *newWeight = builder.create(
        "xir.const", transposedType, {},
        {rewriter.getNamedAttr("value", reordered)}, constant.getLoc());
    propagateTransposeResultNames(weightOrigin, newWeight,
                                  *weightPermutation);
    rewriter.setInsertionPoint(output);
    auto outputType = RankedTensorType::get(
        cast<RankedTensorType>(convolution.getType()).getShape(),
        cast<RankedTensorType>(output.getType()).getElementType());
    SmallVector<Value> operands{quantizedInput, newWeight->getResult(0)};
    if (bias)
      operands.push_back(bias.getX());
    auto *quantizedConv = builder.create(
        transposed ? "xir.qlinear_transposed_conv2d" :
            depthwise ? "xir.qlinear_depthwise_conv2d" : "xir.qlinear_conv2d",
        outputType,
        operands, attributes,
        convolution.getLoc());
    if (!promoted)
      propagateTransposeResultNames(output.getResult(), quantizedConv,
                                    *inputPermutation);
    Value newOutput = quantizedConv->getResult(0);
    Value restored =
        builder.transpose(newOutput, *outputPermutation, output.getLoc());
    if (promoted) {
      propagateReshapeNames(output.getResult(), restored.getDefiningOp());
      propagateTransposeResultNames(restored, quantizedConv, *inputPermutation);
      restored = builder.create("xir.reshape", output.getType(), restored,
          {rewriter.getNamedAttr("shape", outputReshape.getShapeAttr())}, outputReshape.getLoc())->getResult(0);
    }
    if (auto names = output->getAttr("ResultNames"))
      restored.getDefiningOp()->setAttr("ResultNames", names);
    rewriter.replaceOp(output, restored);
    return success();
  }

  ConversionState &state;
};

struct QuantizedSpaceToDepth : OpRewritePattern<xmc::SpaceToDepthOp> {
  QuantizedSpaceToDepth(MLIRContext *context, ConversionState &state)
      : OpRewritePattern<xmc::SpaceToDepthOp>(context), state(state) {}

  LogicalResult matchAndRewrite(xmc::SpaceToDepthOp spatial,
                               PatternRewriter &rewriter) const override {
    if (!spatial->hasOneUse())
      return failure();
    auto inputTranspose = spatial.getInput().getDefiningOp<xmc::TransposeOp>();
    auto outputTranspose = dyn_cast<xmc::TransposeOp>(*spatial->user_begin());
    if (!inputTranspose || !outputTranspose || !outputTranspose->hasOneUse())
      return failure();
    auto inputPermutation = permutationOf(inputTranspose);
    auto outputPermutation = permutationOf(outputTranspose);
    if (failed(inputPermutation) || failed(outputPermutation) ||
        ArrayRef<int32_t>(*inputPermutation) != ArrayRef<int32_t>{0, 2, 3, 1} ||
        ArrayRef<int32_t>(*outputPermutation) != ArrayRef<int32_t>{0, 3, 1, 2})
      return failure();
    auto input = inputTranspose.getInput().getDefiningOp<xmc::DequantizeLinearOp>();
    auto output = dyn_cast<xmc::QuantizeLinearOp>(*outputTranspose->user_begin());
    if (!input || !output || !isScalarQdq(input) || !isScalarQdq(output) ||
        output.getSaturate() != 1)
      return failure();
    auto inputType = cast<RankedTensorType>(spatial.getInput().getType());
    auto outputType = cast<RankedTensorType>(spatial.getType());
    auto storage = cast<RankedTensorType>(input.getX().getType()).getElementType();
    auto resultStorage = cast<RankedTensorType>(output.getType()).getElementType();
    int64_t block = spatial.getBlockSize();
    if (inputType.getRank() != 4 || outputType.getRank() != 4 ||
        !inputType.getElementType().isF32() ||
        !outputType.getElementType().isF32() || block < 2 || block > 4 ||
        !(storage.isInteger(8) || storage.isInteger(16)) ||
        resultStorage != storage)
      return failure();
    int64_t channels = inputType.getDimSize(3);
    if (channels <= 0 || channels > 64)
      return failure();
    int64_t outputChannels = channels * block * block;
    if (inputType.getDimSize(1) % block || inputType.getDimSize(2) % block ||
        outputType.getDimSize(0) != inputType.getDimSize(0) ||
        outputType.getDimSize(1) != inputType.getDimSize(1) / block ||
        outputType.getDimSize(2) != inputType.getDimSize(2) / block ||
        outputType.getDimSize(3) != outputChannels)
      return failure();
    SmallVector<NamedAttribute> attributes;
    for (auto [prefix, scaleValue, zeroValue] :
         {std::make_tuple(StringRef("x"), input.getXScale(), input.getXZeroPoint()),
          std::make_tuple(StringRef("y"), output.getYScale(), output.getYZeroPoint())}) {
      auto scale = dyn_cast<DenseFPElementsAttr>(
          scaleValue.getDefiningOp<xmc::ConstOp>().getValueAttr());
      auto zero = dyn_cast<DenseIntElementsAttr>(
          zeroValue.getDefiningOp<xmc::ConstOp>().getValueAttr());
      if (!scale || !zero || !scale.getElementType().isF32() ||
          zero.getElementType() != storage)
        return failure();
      APFloat scaleValueFloat = *scale.getValues<APFloat>().begin();
      if (!scaleValueFloat.isNormal() || scaleValueFloat.isNegative() ||
          scaleValueFloat.convertToFloat() >
              std::numeric_limits<float>::max() / 65536.0f)
        return failure();
      APInt zeroValueInteger = *zero.getValues<APInt>().begin();
      int64_t zeroPoint = cast<IntegerType>(storage).isUnsigned()
                              ? zeroValueInteger.getZExtValue()
                              : zeroValueInteger.getSExtValue();
      attributes.push_back(rewriter.getNamedAttr(
          (prefix + "_scale").str(),
          rewriter.getF32ArrayAttr({scaleValueFloat.convertToFloat()})));
      attributes.push_back(rewriter.getNamedAttr(
          (prefix + "_zero_point").str(),
          rewriter.getI32ArrayAttr({static_cast<int32_t>(zeroPoint)})));
    }
    for (auto [name, value] :
         {std::make_pair(StringRef("kernel"), rewriter.getI64ArrayAttr({block, block})),
          std::make_pair(StringRef("strides"), rewriter.getI64ArrayAttr({block, block})),
          std::make_pair(StringRef("dilations"), rewriter.getI64ArrayAttr({1, 1})),
          std::make_pair(StringRef("pads"), rewriter.getI64ArrayAttr({0, 0, 0, 0}))})
      attributes.push_back(rewriter.getNamedAttr(name, value));
    attributes.push_back(rewriter.getNamedAttr("group", rewriter.getI64IntegerAttr(1)));
    attributes.push_back(rewriter.getNamedAttr("pad_mode", rewriter.getStringAttr("FLOOR")));
    attributes.push_back(rewriter.getNamedAttr("w_scale", rewriter.getF32ArrayAttr({1.0f})));
    attributes.push_back(rewriter.getNamedAttr("w_zero_point", rewriter.getI32ArrayAttr({0})));
    auto weightType = RankedTensorType::get(
        {outputChannels, block, block, channels}, rewriter.getI8Type());
    SmallVector<int8_t> weights(weightType.getNumElements(), 0);
    for (int64_t channel = 0; channel < outputChannels; ++channel)
      weights[channel * outputChannels + channel] = 1;
    XIRBuilder builder(spatial, rewriter, state);
    auto *weight = builder.create(
        "xir.const", weightType, {},
        {rewriter.getNamedAttr("value", DenseIntElementsAttr::get(
                                            weightType, ArrayRef<int8_t>(weights)))},
        spatial.getLoc());
    Value quantizedInput = builder.transpose(input.getX(), *inputPermutation,
                                             inputTranspose.getLoc());
    rewriter.setInsertionPoint(output);
    auto *convolution = builder.create(
        "xir.qlinear_conv2d", outputType.clone(storage),
        {quantizedInput, weight->getResult(0)}, attributes, spatial.getLoc());
    propagateTransposeResultNames(output.getResult(), convolution, *inputPermutation);
    Value restored = builder.transpose(convolution->getResult(0),
                                       *outputPermutation, output.getLoc());
    if (auto names = output->getAttr("ResultNames"))
      restored.getDefiningOp()->setAttr("ResultNames", names);
    rewriter.replaceOp(output, restored);
    return success();
  }

  ConversionState &state;
};

Value toSpatialLayout(Value input, XIRBuilder &builder,
                      PatternRewriter &rewriter, Location location) {
  auto type = cast<RankedTensorType>(input.getType());
  if (type.getRank() < 4) {
    SmallVector<int64_t> shape(4 - type.getRank(), 1);
    llvm::append_range(shape, type.getShape());
    SmallVector<int32_t> dimensions(shape.begin(), shape.end());
    auto *reshape = builder.create("xir.reshape", type.clone(shape), input,
        {rewriter.getNamedAttr("shape", rewriter.getI32ArrayAttr(dimensions))}, location);
    if (auto names = input.getDefiningOp()->getAttrOfType<ArrayAttr>("ResultNames")) {
      if (names.size() == 1) {
        SmallVector<Attribute> lineage;
        if (auto chain = dyn_cast<ArrayAttr>(names[0]))
          llvm::append_range(lineage, chain);
        else if (isa<StringAttr>(names[0]))
          lineage.push_back(names[0]);
        if (!lineage.empty() && isa<StringAttr>(lineage.front())) {
          lineage.push_back(rewriter.getArrayAttr({rewriter.getStringAttr("Reshape"),
              rewriter.getI64ArrayAttr(type.getShape()), rewriter.getI64ArrayAttr(shape)}));
          reshape->setAttr("ResultNames", rewriter.getArrayAttr({rewriter.getArrayAttr(lineage)}));
        }
      }
    }
    input = reshape->getResult(0);
  }
  return builder.transpose(input, {0, 2, 3, 1}, location);
}

template <typename BinaryOp>
struct QuantizedSpatialBinary : OpRewritePattern<BinaryOp> {
  QuantizedSpatialBinary(MLIRContext *context, ConversionState &state)
      : OpRewritePattern<BinaryOp>(context), state(state) {}

  LogicalResult matchAndRewrite(BinaryOp binary,
                               PatternRewriter &rewriter) const override {
    Operation *operation = binary.getOperation();
    if (!operation->hasOneUse() ||
        !hasOnlyCanonicalAttributes(operation, {}) ||
        !dependsOnBlockArgument(operation->getResult(0)))
      return failure();
    auto left = operation->getOperand(0).getDefiningOp<xmc::DequantizeLinearOp>();
    auto right = operation->getOperand(1).getDefiningOp<xmc::DequantizeLinearOp>();
    auto output = dyn_cast<xmc::QuantizeLinearOp>(*operation->user_begin());
    if (!left || !right || !output || !isScalarQdq(left) ||
        !isScalarQdq(right) || !isScalarQdq(output) || output.getSaturate() != 1)
      return failure();
    for (Operation *candidate : {operation, left.getOperation(),
                                 right.getOperation(), output.getOperation()})
      if (candidate->hasAttr("xmc.no_fold") ||
          candidate->hasAttr("tiling_ifm_shape") ||
          candidate->hasAttr("tiling_ofm_shape"))
        return failure();
    auto leftType = cast<RankedTensorType>(left.getX().getType());
    auto rightType = cast<RankedTensorType>(right.getX().getType());
    auto resultType = cast<RankedTensorType>(output.getType());
    auto storageType = dyn_cast<IntegerType>(resultType.getElementType());
    SmallVector<int64_t> broadcastShape;
    if (!storageType ||
        (storageType.getWidth() != 8 && storageType.getWidth() != 16) ||
        leftType.getElementType() != storageType ||
        rightType.getElementType() != storageType ||
        !cast<RankedTensorType>(left.getType()).getElementType().isF32() ||
        !cast<RankedTensorType>(right.getType()).getElementType().isF32() ||
        !OpTrait::util::getBroadcastedShape(
            leftType.getShape(), rightType.getShape(), broadcastShape) ||
        ArrayRef<int64_t>(broadcastShape) != resultType.getShape())
      return failure();
    auto isSequenceConstant = [&](Value value, RankedTensorType type) {
      return value.getDefiningOp<xmc::ConstOp>() && type.getRank() == 2 &&
             type.getShape() == resultType.getShape().drop_front();
    };
    bool sequenceAdd = isa<xmc::AddOp>(operation) && resultType.getRank() == 3 &&
        ((leftType == resultType && isSequenceConstant(right.getX(), rightType)) ||
         (rightType == resultType && isSequenceConstant(left.getX(), leftType)));
    if ((!sequenceAdd && resultType.getRank() != 4) ||
        leftType.getRank() > 4 || rightType.getRank() > 4)
      return failure();
    if (sequenceAdd &&
        (!hasOnlyCanonicalAttributes(left, {"axis"}) ||
         !hasOnlyCanonicalAttributes(right, {"axis"}) ||
         !hasOnlyCanonicalAttributes(output, {"axis", "saturate"})))
      return failure();
    for (Value value : {left.getX(), right.getX()}) {
      auto type = cast<RankedTensorType>(value.getType());
      if (!sequenceAdd && type.getRank() < 4 &&
          (!value.getDefiningOp<xmc::ConstOp>() ||
           llvm::any_of(type.getShape(), [](int64_t dimension) {
             return dimension <= 0 || dimension > std::numeric_limits<int32_t>::max();
           })))
        return failure();
    }
    bool bothDynamic = dependsOnBlockArgument(left.getX()) &&
                       dependsOnBlockArgument(right.getX());
    auto isChannelConstant = [&](Value value, RankedTensorType type) {
      SmallVector<int64_t> shape(4 - type.getRank(), 1);
      llvm::append_range(shape, type.getShape());
      return value.getDefiningOp<xmc::ConstOp>() && shape[0] == 1 &&
             shape[1] == resultType.getDimSize(1) && shape[2] == 1 && shape[3] == 1;
    };
    bool channelConstant = isChannelConstant(left.getX(), leftType) ||
                           isChannelConstant(right.getX(), rightType);
    bool fullConstantAdd = isa<xmc::AddOp>(operation) && resultType.getRank() == 4 &&
        ((left.getX().getDefiningOp<xmc::ConstOp>() && leftType == resultType) ||
         (right.getX().getDefiningOp<xmc::ConstOp>() && rightType == resultType));
    if (!sequenceAdd && !bothDynamic && !channelConstant && !fullConstantAdd)
      return failure();
    if (isa<xmc::SubOp>(operation) && bothDynamic &&
        (!hasOnlyCanonicalAttributes(left, {"axis"}) ||
         !hasOnlyCanonicalAttributes(right, {"axis"}) ||
         !hasOnlyCanonicalAttributes(output, {"axis", "saturate"})))
      return failure();
    bool hasChannelLastSource = false;
    bool nativeGridMultiply = false;
    for (Value value : {left.getX(), right.getX()}) {
      while (auto quantize = value.getDefiningOp<xmc::QuantizeLinearOp>()) {
        auto source = quantize.getX().getDefiningOp<xmc::DequantizeLinearOp>();
        if (!source || !isScalarQdq(quantize) || !isScalarQdq(source))
          break;
        value = source.getX();
      }
      if (auto quantize = value.getDefiningOp<xmc::QuantizeLinearOp>()) {
        if (isScalarQdq(quantize)) {
          if (auto division = quantize.getX().getDefiningOp<xmc::DivOp>()) {
            auto source = division.getLhs().getDefiningOp<xmc::DequantizeLinearOp>();
            if (source && isScalarQdq(source) && source.getType() == division.getType())
              value = source.getX();
          }
        }
      }
      if (auto transpose = value.getDefiningOp<xmc::TransposeOp>()) {
        auto permutation = permutationOf(transpose);
        if (succeeded(permutation) && *permutation == ArrayRef<int32_t>({0, 3, 1, 2})) {
          if (isa<xmc::MulOp>(operation) &&
              transpose.getInput().getDefiningOp<xmc::QLinearGridSampleOp>())
            nativeGridMultiply = true;
          hasChannelLastSource = true;
        }
      }
    }
    if (!sequenceAdd && !hasChannelLastSource)
      return failure();
    SmallVector<NamedAttribute> attributes;
    for (auto parameters : {
             std::make_tuple(StringRef("a"), left.getXScale(), left.getXZeroPoint()),
             std::make_tuple(StringRef("b"), right.getXScale(), right.getXZeroPoint()),
             std::make_tuple(StringRef("y"), output.getYScale(), output.getYZeroPoint())}) {
      auto prefix = std::get<0>(parameters);
      Value scaleOperand = std::get<1>(parameters);
      Value zeroOperand = std::get<2>(parameters);
      auto scale = dyn_cast<DenseFPElementsAttr>(scaleOperand
          .getDefiningOp<xmc::ConstOp>().getValueAttr());
      auto zero = dyn_cast<DenseIntElementsAttr>(zeroOperand
          .getDefiningOp<xmc::ConstOp>().getValueAttr());
      if (!scale || !zero || !scale.getElementType().isF32() ||
          zero.getElementType() != storageType)
        return failure();
      APFloat scaleValue = *scale.getValues<APFloat>().begin();
      if (!scaleValue.isNormal() || scaleValue.isNegative())
        return failure();
      APInt zeroValue = *zero.getValues<APInt>().begin();
      int64_t zeroPoint = storageType.isUnsigned() ? zeroValue.getZExtValue()
                                                  : zeroValue.getSExtValue();
      attributes.push_back(rewriter.getNamedAttr(
          (prefix + "_scale").str(),
          rewriter.getArrayAttr({rewriter.getF32FloatAttr(scaleValue.convertToFloat())})));
      attributes.push_back(rewriter.getNamedAttr(
          (prefix + "_zero_point").str(),
          rewriter.getArrayAttr({rewriter.getI32IntegerAttr(zeroPoint)})));
    }
    attributes.push_back(rewriter.getNamedAttr("op_type",
        rewriter.getStringAttr(isa<xmc::AddOp>(operation) ? "ADD" :
                              isa<xmc::SubOp>(operation) ? "SUB" : "MUL")));
    attributes.push_back(rewriter.getNamedAttr("alpha", rewriter.getF32FloatAttr(0.01)));
    attributes.push_back(rewriter.getNamedAttr("nonlinear", rewriter.getStringAttr("NONE")));
    XIRBuilder builder(operation, rewriter, state);
    if (sequenceAdd || nativeGridMultiply ||
        (isa<xmc::SubOp>(operation) && bothDynamic)) {
      auto *replacement = builder.create("xir.qlinear_eltwise", resultType,
          {left.getX(), right.getX()}, attributes, operation->getLoc());
      if (auto names = output->getAttr("ResultNames"))
        replacement->setAttr("ResultNames", names);
      rewriter.replaceOp(output, replacement->getResults());
      return success();
    }
    Value leftValue = toSpatialLayout(left.getX(), builder, rewriter, operation->getLoc());
    Value rightValue = toSpatialLayout(right.getX(), builder, rewriter, operation->getLoc());
    auto nativeType = resultType.clone({resultType.getDimSize(0), resultType.getDimSize(2),
                                        resultType.getDimSize(3), resultType.getDimSize(1)});
    auto *replacement = builder.create("xir.qlinear_eltwise", nativeType,
        {leftValue, rightValue}, attributes, operation->getLoc());
    propagateTransposeResultNames(output.getResult(), replacement, {0, 2, 3, 1});
    Value restored = builder.transpose(replacement->getResult(0), {0, 3, 1, 2}, operation->getLoc());
    if (auto names = output->getAttr("ResultNames"))
      restored.getDefiningOp()->setAttr("ResultNames", names);
    rewriter.replaceOp(output, restored);
    return success();
  }

  ConversionState &state;
};

struct QuantizedBatchedMatmul : OpRewritePattern<xmc::MatMulOp> {
  QuantizedBatchedMatmul(MLIRContext *context, ConversionState &state)
      : OpRewritePattern(context), state(state) {}

  LogicalResult matchAndRewrite(xmc::MatMulOp matrix,
                               PatternRewriter &rewriter) const override {
    if (!matrix->hasOneUse() || matrix->getNumOperands() != 2 ||
        matrix.getTransposeA() || matrix.getTransposeB() ||
        !hasOnlyCanonicalAttributes(matrix, {"transpose_a", "transpose_b"}))
      return failure();
    auto input = matrix->getOperand(0).getDefiningOp<xmc::DequantizeLinearOp>();
    auto weight = matrix->getOperand(1).getDefiningOp<xmc::DequantizeLinearOp>();
    auto output = dyn_cast<xmc::QuantizeLinearOp>(*matrix->user_begin());
    if (!input || !weight || !output || !isScalarQdq(input) ||
        !isScalarQdq(weight) || !isScalarQdq(output) || output.getSaturate() != 1 ||
        !dependsOnBlockArgument(input.getX()))
      return failure();
    for (Operation *operation : {input.getOperation(), weight.getOperation(), output.getOperation()})
      if (operation->hasAttr("xmc.no_fold") || operation->hasAttr("tiling_ifm_shape") ||
          operation->hasAttr("tiling_ofm_shape"))
        return failure();
    auto inputType = cast<RankedTensorType>(input.getX().getType());
    auto weightType = cast<RankedTensorType>(weight.getX().getType());
    auto resultType = cast<RankedTensorType>(output.getType());
    bool constantWeight = weightType.getRank() == 2 &&
                          weight.getX().getDefiningOp<xmc::ConstOp>();
    bool batchedWeight = weightType.getRank() == inputType.getRank() &&
                         dependsOnBlockArgument(weight.getX());
    int64_t rank = inputType.getRank();
    if ((rank != 3 && rank != 4) || resultType.getRank() != rank ||
        (rank == 4 && constantWeight) ||
        (!constantWeight && !batchedWeight) ||
        (batchedWeight && inputType.getShape().drop_back(2) != weightType.getShape().drop_back(2)) ||
        inputType.getShape().drop_back(1) != resultType.getShape().drop_back(1) ||
        inputType.getDimSize(rank - 1) != weightType.getDimSize(weightType.getRank() - 2) ||
        resultType.getDimSize(rank - 1) != weightType.getDimSize(weightType.getRank() - 1) ||
        input.getType() != inputType.clone(rewriter.getF32Type()) ||
        weight.getType() != weightType.clone(rewriter.getF32Type()) ||
        matrix.getType() != resultType.clone(rewriter.getF32Type()))
      return failure();
    if (rank == 4) {
      SmallVector<Value> pending{input.getX(), weight.getX()};
      llvm::SmallPtrSet<Operation *, 32> visited;
      while (!pending.empty()) {
        Operation *producer = pending.pop_back_val().getDefiningOp();
        if (!producer || !visited.insert(producer).second)
          continue;
        if (isa<xmc::MulOp>(producer)) {
          for (Value operand : producer->getOperands()) {
            auto decoded = operand.getDefiningOp<xmc::DequantizeLinearOp>();
            auto type = dyn_cast<RankedTensorType>(operand.getType());
            if (!decoded || !type || !type.hasStaticShape() ||
                type.getNumElements() != 1 ||
                !decoded.getX().getDefiningOp<xmc::ConstOp>())
              continue;
            if (!isScalarQdq(decoded))
              return failure();
            auto codes = dyn_cast<DenseIntElementsAttr>(decoded.getX()
                .getDefiningOp<xmc::ConstOp>().getValueAttr());
            auto scales = dyn_cast<DenseFPElementsAttr>(decoded.getXScale()
                .getDefiningOp<xmc::ConstOp>().getValueAttr());
            auto zeros = dyn_cast<DenseIntElementsAttr>(decoded.getXZeroPoint()
                .getDefiningOp<xmc::ConstOp>().getValueAttr());
            if (!codes || !scales || !zeros || !scales.getElementType().isF32() ||
                codes.getElementType() != zeros.getElementType())
              return failure();
            auto storage = dyn_cast<IntegerType>(codes.getElementType());
            if (!storage || (storage.getWidth() != 8 && storage.getWidth() != 16))
              return failure();
            APInt code = *codes.getValues<APInt>().begin();
            APInt zero = *zeros.getValues<APInt>().begin();
            int64_t centered = storage.isUnsigned()
                ? static_cast<int64_t>(code.getZExtValue()) - zero.getZExtValue()
                : code.getSExtValue() - zero.getSExtValue();
            APFloat factor(static_cast<float>(centered));
            factor.multiply(*scales.getValues<APFloat>().begin(), APFloat::rmNearestTiesToEven);
            if (factor.compare(APFloat(1.0f)) != APFloat::cmpEqual)
              return failure();
          }
        }
        if (!isa<xmc::QuantizeLinearOp, xmc::DequantizeLinearOp,
                 xmc::ReshapeOp, xmc::TransposeOp, xmc::MatMulOp,
                 xmc::QLinearMatMulOp, xmc::SoftmaxOp, xmc::AddOp, xmc::MulOp,
                 xmc::QLinearEltwiseOp>(producer))
          continue;
        for (Value operand : producer->getOperands()) {
          auto type = dyn_cast<RankedTensorType>(operand.getType());
          if (type && type.getRank() == 4)
            pending.push_back(operand);
        }
      }
    }
    SmallVector<NamedAttribute> attributes{
        rewriter.getNamedAttr("transpose_a", rewriter.getBoolAttr(false)),
        rewriter.getNamedAttr("transpose_b", rewriter.getBoolAttr(false)),
        rewriter.getNamedAttr("alpha", rewriter.getF32FloatAttr(0.01)),
        rewriter.getNamedAttr("nonlinear", rewriter.getStringAttr("NONE"))};
    for (auto [prefix, operation] : SmallVector<std::pair<StringRef, Operation *>>{
             {"x", input}, {"w", weight}, {"y", output}}) {
      auto type = prefix == "y" ? resultType : cast<RankedTensorType>(operation->getOperand(0).getType());
      auto storage = dyn_cast<IntegerType>(type.getElementType());
      if (!storage || storage.isSigned() ||
          (storage.getWidth() != 8 && storage.getWidth() != 16))
        return failure();
      auto scale = dyn_cast<DenseFPElementsAttr>(operation->getOperand(1)
          .getDefiningOp<xmc::ConstOp>().getValueAttr());
      auto zero = dyn_cast<DenseIntElementsAttr>(operation->getOperand(2)
          .getDefiningOp<xmc::ConstOp>().getValueAttr());
      if (!scale || !zero || !scale.getElementType().isF32() || zero.getElementType() != storage)
        return failure();
      APFloat scaleValue = *scale.getValues<APFloat>().begin();
      if (!scaleValue.isNormal() || scaleValue.isNegative())
        return failure();
      APInt zeroValue = *zero.getValues<APInt>().begin();
      int64_t zeroPoint = storage.isUnsigned() ? zeroValue.getZExtValue() : zeroValue.getSExtValue();
      attributes.push_back(rewriter.getNamedAttr((prefix + "_scale").str(),
          rewriter.getF32ArrayAttr({scaleValue.convertToFloat()})));
      attributes.push_back(rewriter.getNamedAttr((prefix + "_zero_point").str(),
          rewriter.getI32ArrayAttr({static_cast<int32_t>(zeroPoint)})));
    }
    XIRBuilder builder(matrix, rewriter, state);
    auto *replacement = builder.create("xir.qlinear_matmul", resultType,
        {input.getX(), weight.getX()}, attributes, matrix.getLoc());
    if (auto names = output->getAttr("ResultNames"))
      replacement->setAttr("ResultNames", names);
    rewriter.replaceOp(output, replacement->getResults());
    return success();
  }

  ConversionState &state;
};

struct PowerOfTwoReciprocalMultiply : OpRewritePattern<xmc::MulOp> {
  PowerOfTwoReciprocalMultiply(MLIRContext *context, ConversionState &state)
      : OpRewritePattern(context), state(state) {}

  LogicalResult matchAndRewrite(xmc::MulOp multiply,
                               PatternRewriter &rewriter) const override {
    if (!multiply->hasOneUse() || !hasOnlyCanonicalAttributes(multiply, {}))
      return failure();
    auto output = dyn_cast<xmc::QuantizeLinearOp>(*multiply->user_begin());
    auto input = multiply.getLhs().getDefiningOp<xmc::DequantizeLinearOp>();
    auto reciprocal = multiply.getRhs().getDefiningOp<xmc::ReciprocalOp>();
    if (!input || !reciprocal) {
      input = multiply.getRhs().getDefiningOp<xmc::DequantizeLinearOp>();
      reciprocal = multiply.getLhs().getDefiningOp<xmc::ReciprocalOp>();
    }
    if (!input || !reciprocal || !output || !isScalarQdq(input) ||
        !isScalarQdq(output) || output.getSaturate() != 1 ||
        !hasOnlyCanonicalAttributes(reciprocal, {}))
      return failure();
    auto denominator = reciprocal.getInput().getDefiningOp<xmc::DequantizeLinearOp>();
    if (!denominator || !isScalarQdq(denominator))
      return failure();
    for (Operation *operation : {input.getOperation(), denominator.getOperation(), output.getOperation()})
      if (operation->hasAttr("xmc.no_fold") || operation->hasAttr("tiling_ifm_shape") ||
          operation->hasAttr("tiling_ofm_shape"))
        return failure();
    auto constant = denominator.getX().getDefiningOp<xmc::ConstOp>();
    auto values = constant ? dyn_cast<DenseIntElementsAttr>(constant.getValueAttr())
                           : DenseIntElementsAttr();
    auto resultType = dyn_cast<RankedTensorType>(multiply.getType());
    if (!values || values.getNumElements() < 1 || values.getNumElements() > 16 ||
        !resultType || !resultType.getElementType().isF32() ||
        resultType != input.getType() ||
        denominator.getType() != values.getType().clone(rewriter.getF32Type()) ||
        reciprocal.getType() != denominator.getType())
      return failure();
    auto storage = cast<IntegerType>(values.getElementType());
    if (storage.getWidth() != 8 && storage.getWidth() != 16)
      return failure();
    auto scale = dyn_cast<DenseFPElementsAttr>(denominator.getXScale()
        .getDefiningOp<xmc::ConstOp>().getValueAttr());
    auto zero = dyn_cast<DenseIntElementsAttr>(denominator.getXZeroPoint()
        .getDefiningOp<xmc::ConstOp>().getValueAttr());
    if (!scale || !zero || !scale.getElementType().isF32() ||
        zero.getElementType() != storage)
      return failure();
    APFloat scaleValue = *scale.getValues<APFloat>().begin();
    if (!scaleValue.isNormal() || scaleValue.isNegative())
      return failure();
    APInt zeroValue = *zero.getValues<APInt>().begin();
    int64_t zeroPoint = storage.isUnsigned() ? zeroValue.getZExtValue() : zeroValue.getSExtValue();
    for (APInt value : values.getValues<APInt>()) {
      int64_t integer = storage.isUnsigned() ? value.getZExtValue() : value.getSExtValue();
      APFloat denominatorValue(static_cast<float>(integer - zeroPoint));
      denominatorValue.multiply(scaleValue, APFloat::rmNearestTiesToEven);
      if (!denominatorValue.isNormal() ||
          (denominatorValue.bitcastToAPInt().getZExtValue() & 0x7fffff) != 0)
        return failure();
      APFloat inverse(1.0f);
      inverse.divide(denominatorValue, APFloat::rmNearestTiesToEven);
      if (!inverse.isNormal())
        return failure();
    }
    XIRBuilder builder(multiply, rewriter, state);
    auto *replacement = builder.create("xir.div", resultType,
        {input.getY(), denominator.getY()}, {}, multiply.getLoc());
    if (auto names = multiply->getAttr("ResultNames"))
      replacement->setAttr("ResultNames", names);
    rewriter.replaceOp(multiply, replacement->getResults());
    return success();
  }

  ConversionState &state;
};

struct ExactQuantizedReciprocalMultiply : OpRewritePattern<xmc::MulOp> {
  ExactQuantizedReciprocalMultiply(MLIRContext *context, ConversionState &state)
      : OpRewritePattern(context), state(state) {}

  LogicalResult matchAndRewrite(xmc::MulOp multiply,
                               PatternRewriter &rewriter) const override {
    if (!multiply->hasOneUse() || !hasOnlyCanonicalAttributes(multiply, {}))
      return failure();
    auto input = multiply.getLhs().getDefiningOp<xmc::DequantizeLinearOp>();
    auto reciprocal = multiply.getRhs().getDefiningOp<xmc::ReciprocalOp>();
    if (!input || !reciprocal) {
      input = multiply.getRhs().getDefiningOp<xmc::DequantizeLinearOp>();
      reciprocal = multiply.getLhs().getDefiningOp<xmc::ReciprocalOp>();
    }
    auto output = dyn_cast<xmc::QuantizeLinearOp>(*multiply->user_begin());
    if (!input || !reciprocal || !output || !isScalarQdq(input) ||
        !isScalarQdq(output) || output.getSaturate() != 1 ||
        !hasOnlyCanonicalAttributes(reciprocal, {}))
      return failure();
    auto denominator = reciprocal.getInput().getDefiningOp<xmc::DequantizeLinearOp>();
    if (!denominator || !isScalarQdq(denominator) ||
        !hasOnlyCanonicalAttributes(input, {"axis"}) ||
        !hasOnlyCanonicalAttributes(denominator, {"axis"}) ||
        !hasOnlyCanonicalAttributes(output, {"axis", "saturate"}))
      return failure();
    auto constant = denominator.getX().getDefiningOp<xmc::ConstOp>();
    auto values = constant ? dyn_cast<DenseIntElementsAttr>(constant.getValueAttr())
                           : DenseIntElementsAttr();
    auto inputType = cast<RankedTensorType>(input.getX().getType());
    auto resultType = cast<RankedTensorType>(output.getType());
    auto storage = dyn_cast<IntegerType>(inputType.getElementType());
    SmallVector<int64_t> broadcastShape;
    if (!values || values.getNumElements() < 1 || values.getNumElements() > 16 ||
        !storage || storage.isSigned() ||
        (storage.getWidth() != 8 && storage.getWidth() != 16) ||
        inputType != resultType ||
        (inputType.getRank() != 4 &&
         (inputType.getRank() != 3 || values.getNumElements() != 1 ||
          values.getType().getRank() != 0)) ||
        values.getElementType() != storage || values.getType().getRank() > 4 ||
        input.getType() != multiply.getType() ||
        !cast<RankedTensorType>(input.getType()).getElementType().isF32() ||
        denominator.getType() != values.getType().clone(rewriter.getF32Type()) ||
        reciprocal.getType() != denominator.getType() ||
        !OpTrait::util::getBroadcastedShape(inputType.getShape(),
            values.getType().getShape(), broadcastShape) ||
        ArrayRef<int64_t>(broadcastShape) != inputType.getShape())
      return failure();
    SmallVector<APFloat> scales;
    SmallVector<int64_t> zeros;
    SmallVector<NamedAttribute> attributes;
    for (auto parameters : {
             std::make_tuple(StringRef("a"), input.getXScale(), input.getXZeroPoint()),
             std::make_tuple(StringRef("b"), denominator.getXScale(), denominator.getXZeroPoint()),
             std::make_tuple(StringRef("y"), output.getYScale(), output.getYZeroPoint())}) {
      auto scale = dyn_cast<DenseFPElementsAttr>(std::get<1>(parameters)
          .getDefiningOp<xmc::ConstOp>().getValueAttr());
      auto zero = dyn_cast<DenseIntElementsAttr>(std::get<2>(parameters)
          .getDefiningOp<xmc::ConstOp>().getValueAttr());
      if (!scale || !zero || !scale.getElementType().isF32() ||
          zero.getElementType() != storage)
        return failure();
      APFloat scaleValue = *scale.getValues<APFloat>().begin();
      if (!scaleValue.isNormal() || scaleValue.isNegative())
        return failure();
      APInt zeroValue = *zero.getValues<APInt>().begin();
      int64_t zeroPoint = storage.isUnsigned() ? zeroValue.getZExtValue()
                                              : zeroValue.getSExtValue();
      scales.push_back(scaleValue);
      zeros.push_back(zeroPoint);
      attributes.push_back(rewriter.getNamedAttr((std::get<0>(parameters) + "_scale").str(),
          rewriter.getArrayAttr({rewriter.getF32FloatAttr(scaleValue.convertToFloat())})));
      attributes.push_back(rewriter.getNamedAttr((std::get<0>(parameters) + "_zero_point").str(),
          rewriter.getArrayAttr({rewriter.getI32IntegerAttr(zeroPoint)})));
    }
    int64_t levels = int64_t{1} << storage.getWidth();
    int64_t minimum = storage.isUnsigned() ? 0 : -levels / 2;
    int64_t maximum = minimum + levels - 1;
    auto quantize = [&](APFloat value) -> FailureOr<int64_t> {
      value.divide(scales[2], APFloat::rmNearestTiesToEven);
      if (!value.isFinite())
        return failure();
      if (value.compare(APFloat(static_cast<float>(minimum - zeros[2]))) != APFloat::cmpGreaterThan)
        return minimum;
      if (value.compare(APFloat(static_cast<float>(maximum - zeros[2]))) != APFloat::cmpLessThan)
        return maximum;
      llvm::APSInt rounded(32, false);
      bool exact;
      auto status = value.convertToInteger(rounded, APFloat::rmNearestTiesToEven, &exact);
      if (status & APFloat::opInvalidOp)
        return failure();
      return rounded.getSExtValue() + zeros[2];
    };
    bool nonPowerOfTwo = false;
    llvm::SmallDenseSet<uint64_t> checked;
    for (APInt value : values.getValues<APInt>()) {
      if (!checked.insert(value.getZExtValue()).second)
        continue;
      int64_t integer = storage.isUnsigned() ? value.getZExtValue() : value.getSExtValue();
      APFloat divisor(static_cast<float>(integer - zeros[1]));
      divisor.multiply(scales[1], APFloat::rmNearestTiesToEven);
      APFloat inverse(1.0f);
      inverse.divide(divisor, APFloat::rmNearestTiesToEven);
      if (!divisor.isNormal() || !inverse.isNormal())
        return failure();
      nonPowerOfTwo |= (divisor.bitcastToAPInt().getZExtValue() & 0x7fffff) != 0;
      for (int64_t level = minimum; level <= maximum; ++level) {
        APFloat decoded(static_cast<float>(level - zeros[0]));
        decoded.multiply(scales[0], APFloat::rmNearestTiesToEven);
        APFloat product = decoded;
        product.multiply(inverse, APFloat::rmNearestTiesToEven);
        decoded.divide(divisor, APFloat::rmNearestTiesToEven);
        auto before = quantize(product);
        auto after = quantize(decoded);
        if (failed(before) || failed(after) || *before != *after)
          return failure();
      }
    }
    if (!nonPowerOfTwo)
      return failure();
    attributes.push_back(rewriter.getNamedAttr("op_type", rewriter.getStringAttr("DIV")));
    attributes.push_back(rewriter.getNamedAttr("alpha", rewriter.getF32FloatAttr(0.01)));
    attributes.push_back(rewriter.getNamedAttr("nonlinear", rewriter.getStringAttr("NONE")));
    XIRBuilder builder(multiply, rewriter, state);
    if (inputType.getRank() == 3) {
      auto *replacement = builder.create("xir.qlinear_eltwise", resultType,
          {input.getX(), denominator.getX()}, attributes, multiply.getLoc());
      if (auto names = output->getAttr("ResultNames"))
        replacement->setAttr("ResultNames", names);
      rewriter.replaceOp(output, replacement->getResults());
      return success();
    }
    Value left = toSpatialLayout(input.getX(), builder, rewriter, multiply.getLoc());
    Value right = toSpatialLayout(denominator.getX(), builder, rewriter, multiply.getLoc());
    auto nativeType = resultType.clone({resultType.getDimSize(0), resultType.getDimSize(2),
                                       resultType.getDimSize(3), resultType.getDimSize(1)});
    auto *replacement = builder.create("xir.qlinear_eltwise", nativeType,
        {left, right}, attributes, multiply.getLoc());
    propagateTransposeResultNames(output.getResult(), replacement, {0, 2, 3, 1});
    Value restored = builder.transpose(replacement->getResult(0), {0, 3, 1, 2}, multiply.getLoc());
    if (auto names = output->getAttr("ResultNames"))
      restored.getDefiningOp()->setAttr("ResultNames", names);
    rewriter.replaceOp(output, restored);
    return success();
  }

  ConversionState &state;
};

struct Int32BiasedQuantizedLayerNorm : OpRewritePattern<xmc::LayernormOp> {
  Int32BiasedQuantizedLayerNorm(MLIRContext *context, ConversionState &state)
      : OpRewritePattern(context), state(state) {}

  LogicalResult matchAndRewrite(xmc::LayernormOp normalize,
                               PatternRewriter &rewriter) const override {
    if (!normalize->hasOneUse() || !normalize.getBias())
      return failure();
    auto input = normalize.getInput().getDefiningOp<xmc::DequantizeLinearOp>();
    auto weight = normalize.getWeights().getDefiningOp<xmc::DequantizeLinearOp>();
    auto bias = normalize.getBias().getDefiningOp<xmc::DequantizeLinearOp>();
    auto output = dyn_cast<xmc::QuantizeLinearOp>(*normalize->user_begin());
    if (!input || !weight || !bias || !output || !isScalarQdq(input) ||
        !isScalarQdq(weight) || !isScalarQdq(bias) || !isScalarQdq(output) ||
        output.getSaturate() != 1 || !weight.getX().getDefiningOp<xmc::ConstOp>() ||
        !bias.getX().getDefiningOp<xmc::ConstOp>())
      return failure();
    for (Operation *operation : {normalize.getOperation(), input.getOperation(),
                                 weight.getOperation(), bias.getOperation(), output.getOperation()})
      if (operation->hasAttr("xmc.no_fold") || operation->hasAttr("tiling_ifm_shape") ||
          operation->hasAttr("tiling_ofm_shape"))
        return failure();
    auto resultType = cast<RankedTensorType>(output.getType());
    auto floatType = cast<RankedTensorType>(normalize.getType());
    auto weightType = cast<RankedTensorType>(weight.getX().getType());
    auto biasType = cast<RankedTensorType>(bias.getX().getType());
    auto storage = dyn_cast<IntegerType>(resultType.getElementType());
    auto weightStorage = dyn_cast<IntegerType>(weightType.getElementType());
    if (!storage || (storage.getWidth() != 8 && storage.getWidth() != 16) ||
        !weightStorage || (weightStorage.getWidth() != 8 && weightStorage.getWidth() != 16) ||
        input.getX().getType() != resultType || !biasType.getElementType().isSignlessInteger(32) ||
        !floatType.getElementType().isF32() || floatType.getRank() < 1 ||
        input.getType() != floatType ||
        weight.getType() != weightType.clone(rewriter.getF32Type()) ||
        bias.getType() != biasType.clone(rewriter.getF32Type()) ||
        !floatType.hasStaticShape() || floatType.getEncoding() ||
        resultType.getShape() != floatType.getShape() ||
        resultType.getEncoding() || weightType.getEncoding() || biasType.getEncoding() ||
        normalize.getAxis() != floatType.getRank() - 1 ||
        weightType.getRank() != 1 || biasType.getShape() != weightType.getShape() ||
        weightType.getDimSize(0) != floatType.getShape().back() ||
        !normalize.getEpsilon().isFinite() || normalize.getEpsilon().isNegative())
      return failure();
    SmallVector<NamedAttribute> attributes{
        rewriter.getNamedAttr("axis", normalize.getAxisAttr()),
        rewriter.getNamedAttr("epsilon", normalize.getEpsilonAttr()),
        rewriter.getNamedAttr("stash_type", rewriter.getI32IntegerAttr(1)),
        rewriter.getNamedAttr("operandSegmentSizes", rewriter.getDenseI32ArrayAttr({1, 1, 0, 1}))};
    SmallVector<std::pair<StringRef, Operation *>> quantization{
        {"x", input}, {"w", weight}, {"b", bias}, {"y", output}};
    for (auto [prefix, operation] : quantization) {
      auto scale = dyn_cast<DenseFPElementsAttr>(operation->getOperand(1)
          .getDefiningOp<xmc::ConstOp>().getValueAttr());
      auto zero = dyn_cast<DenseIntElementsAttr>(operation->getOperand(2)
          .getDefiningOp<xmc::ConstOp>().getValueAttr());
      auto type = prefix == "y" ? storage : cast<IntegerType>(
          cast<RankedTensorType>(operation->getOperand(0).getType()).getElementType());
      if (!scale || !zero || !scale.getElementType().isF32() || zero.getElementType() != type)
        return failure();
      APFloat scaleValue = *scale.getValues<APFloat>().begin();
      if (!scaleValue.isNormal() || scaleValue.isNegative())
        return failure();
      APInt zeroValue = *zero.getValues<APInt>().begin();
      int64_t zeroPoint = type.isUnsigned() ? zeroValue.getZExtValue() : zeroValue.getSExtValue();
      attributes.push_back(rewriter.getNamedAttr((prefix + "_scale").str(),
          rewriter.getF32ArrayAttr({scaleValue.convertToFloat()})));
      attributes.push_back(rewriter.getNamedAttr((prefix + "_zero_point").str(),
          rewriter.getI32ArrayAttr({static_cast<int32_t>(zeroPoint)})));
    }
    XIRBuilder builder(normalize, rewriter, state);
    auto *replacement = builder.create("xir.qlinear_layernorm", resultType,
        {input.getX(), weight.getX(), bias.getX()}, attributes, normalize.getLoc());
    if (auto names = output->getAttr("ResultNames"))
      replacement->setAttr("ResultNames", names);
    rewriter.replaceOp(output, replacement->getResults());
    return success();
  }

  ConversionState &state;
};

struct ExactQuantizedZeroPad : OpRewritePattern<xmc::PadOp> {
  ExactQuantizedZeroPad(MLIRContext *context, ConversionState &state)
      : OpRewritePattern(context), state(state) {}

  LogicalResult matchAndRewrite(xmc::PadOp pad,
                               PatternRewriter &rewriter) const override {
    if (!pad->hasOneUse())
      return failure();
    auto input = pad.getInput().getDefiningOp<xmc::DequantizeLinearOp>();
    auto output = dyn_cast<xmc::QuantizeLinearOp>(*pad->user_begin());
    if (!input || !output || !isScalarQdq(input) || !isScalarQdq(output) ||
        output.getSaturate() != 1 || pad.getMode() != "constant")
      return failure();
    for (Operation *operation : {pad.getOperation(), input.getOperation(),
                                 output.getOperation()})
      if (operation->hasAttr("xmc.no_fold") ||
          operation->hasAttr("tiling_ifm_shape") ||
          operation->hasAttr("tiling_ofm_shape"))
        return failure();
    auto fill = pad->getAttrOfType<ArrayAttr>("constant_values");
    if (!fill || fill.size() != 1 || !isa<FloatAttr>(fill[0]) ||
        !cast<FloatAttr>(fill[0]).getValue().isZero())
      return failure();
    auto inputType = cast<RankedTensorType>(input.getX().getType());
    auto resultType = cast<RankedTensorType>(output.getType());
    auto storage = dyn_cast<IntegerType>(resultType.getElementType());
    if (!storage || storage.getWidth() != 8 ||
        inputType.getElementType() != storage ||
        inputType.getRank() != resultType.getRank() ||
        !cast<RankedTensorType>(input.getType()).getElementType().isF32() ||
        !cast<RankedTensorType>(pad.getType()).getElementType().isF32())
      return failure();
    auto paddings = getArray(pad, "paddings", inputType.getRank() * 2);
    if (failed(paddings))
      return failure();
    for (int64_t axis = 0; axis < inputType.getRank(); ++axis)
      if ((*paddings)[2 * axis] < 0 || (*paddings)[2 * axis + 1] < 0 ||
          static_cast<__int128>(inputType.getDimSize(axis)) +
                  (*paddings)[2 * axis] + (*paddings)[2 * axis + 1] !=
              resultType.getDimSize(axis))
        return failure();
    auto data = [](Value value) {
      return value.getDefiningOp<xmc::ConstOp>().getValueAttr();
    };
    auto scale = dyn_cast<DenseFPElementsAttr>(data(input.getXScale()));
    auto zero = dyn_cast<DenseIntElementsAttr>(data(input.getXZeroPoint()));
    if (!scale || !zero || !scale.getElementType().isF32() ||
        zero.getElementType() != storage || scale != data(output.getYScale()) ||
        zero != data(output.getYZeroPoint()))
      return failure();
    APFloat scaleValue = *scale.getValues<APFloat>().begin();
    if (!scaleValue.isNormal() || scaleValue.isNegative())
      return failure();
    APInt zeroValue = *zero.getValues<APInt>().begin();
    int64_t zeroPoint = storage.isUnsigned() ? zeroValue.getZExtValue()
                                            : zeroValue.getSExtValue();
    int64_t minimum = storage.isUnsigned() ? 0 : -128;
    for (int64_t level = minimum; level < minimum + 256; ++level) {
      APFloat roundtrip(static_cast<float>(level - zeroPoint));
      roundtrip.multiply(scaleValue, APFloat::rmNearestTiesToEven);
      if (!roundtrip.isFinite())
        return failure();
      roundtrip.divide(scaleValue, APFloat::rmNearestTiesToEven);
      llvm::APSInt rounded(32, false);
      bool exact;
      auto status = roundtrip.convertToInteger(
          rounded, APFloat::rmNearestTiesToEven, &exact);
      if ((status & APFloat::opInvalidOp) ||
          rounded.getSExtValue() != level - zeroPoint)
        return failure();
    }
    SmallVector<NamedAttribute> attributes;
    for (NamedAttribute attribute : pad->getAttrs())
      if (attribute.getName() != "ResultNames")
        attributes.push_back(attribute);
    attributes.push_back(rewriter.getNamedAttr("constant_values_quantized",
        rewriter.getI32ArrayAttr({static_cast<int32_t>(zeroPoint)})));
    for (StringRef prefix : {StringRef("x"), StringRef("y")}) {
      attributes.push_back(rewriter.getNamedAttr((prefix + "_scale").str(),
          rewriter.getF32ArrayAttr({scaleValue.convertToFloat()})));
      attributes.push_back(rewriter.getNamedAttr((prefix + "_zero_point").str(),
          rewriter.getI32ArrayAttr({static_cast<int32_t>(zeroPoint)})));
    }
    XIRBuilder builder(pad, rewriter, state);
    if (inputType.getRank() == 4 && (*paddings)[0] == 0 &&
        (*paddings)[1] == 0 && (*paddings)[2] == 0 && (*paddings)[3] == 0 &&
        ((*paddings)[6] != 0 || (*paddings)[7] != 0)) {
      SmallVector<int32_t> permutation{0, 2, 3, 1};
      SmallVector<int32_t> movedPaddings;
      SmallVector<int64_t> movedShape;
      for (int32_t axis : permutation) {
        movedPaddings.push_back((*paddings)[2 * axis]);
        movedPaddings.push_back((*paddings)[2 * axis + 1]);
        movedShape.push_back(resultType.getDimSize(axis));
      }
      for (NamedAttribute &attribute : attributes)
        if (attribute.getName() == "paddings")
          attribute.setValue(rewriter.getI32ArrayAttr(movedPaddings));
      Value movedInput = builder.transpose(input.getX(), permutation, input.getLoc());
      auto *replacement = builder.create("xir.qlinear_pad",
          RankedTensorType::get(movedShape, storage), movedInput, attributes, pad.getLoc());
      propagateTransposeResultNames(output.getResult(), replacement, permutation);
      Value restored = builder.transpose(replacement->getResult(0), {0, 3, 1, 2},
                                          output.getLoc());
      if (auto names = output->getAttr("ResultNames"))
        restored.getDefiningOp()->setAttr("ResultNames", names);
      rewriter.replaceOp(output, restored);
      return success();
    }
    auto *replacement = builder.create("xir.qlinear_pad", resultType,
        input.getX(), attributes, pad.getLoc());
    if (auto names = output->getAttr("ResultNames"))
      replacement->setAttr("ResultNames", names);
    rewriter.replaceOp(output, replacement->getResults());
    return success();
  }

  ConversionState &state;
};

struct QuantizeMixedConcat : OpRewritePattern<xmc::ConcatOp> {
  QuantizeMixedConcat(MLIRContext *context, ConversionState &state)
      : OpRewritePattern(context), state(state) {}

  LogicalResult matchAndRewrite(xmc::ConcatOp concat,
                               PatternRewriter &rewriter) const override {
    if (!concat->hasOneUse())
      return failure();
    auto quantize = dyn_cast<xmc::QuantizeLinearOp>(*concat->user_begin());
    if (!quantize || !isScalarQdq(quantize) || quantize.getSaturate() != 1)
      return failure();
    for (Operation *operation : {concat.getOperation(), quantize.getOperation()})
      if (operation->hasAttr("xmc.no_fold") ||
          operation->hasAttr("tiling_ifm_shape") ||
          operation->hasAttr("tiling_ofm_shape"))
        return failure();
    auto resultType = cast<RankedTensorType>(quantize.getType());
    auto storageType = dyn_cast<IntegerType>(resultType.getElementType());
    auto scale = dyn_cast<DenseFPElementsAttr>(
        quantize.getYScale().getDefiningOp<xmc::ConstOp>().getValueAttr());
    auto zero = dyn_cast<DenseIntElementsAttr>(
        quantize.getYZeroPoint().getDefiningOp<xmc::ConstOp>().getValueAttr());
    if (!storageType ||
        (storageType.getWidth() != 8 && storageType.getWidth() != 16) || !scale || !zero ||
        zero.getElementType() != storageType || !scale.getElementType().isF32())
      return failure();
    APFloat scaleValue = *scale.getValues<APFloat>().begin();
    if (!scaleValue.isNormal() || scaleValue.isNegative())
      return failure();
    bool hasConstantBranch = false;
    bool hasDynamicBranch = false;
    bool spatial = resultType.getRank() == 4 && concat.getAxis() == 1 &&
        hasOnlyCanonicalAttributes(concat, {"axis"}) &&
        hasOnlyCanonicalAttributes(quantize, {"axis", "saturate"});
    bool hasChannelLastSource = false;
    for (Value input : concat.getInputs()) {
      auto dequantize = input.getDefiningOp<xmc::DequantizeLinearOp>();
      if (!dequantize || !isScalarQdq(dequantize) ||
          !cast<RankedTensorType>(input.getType()).getElementType().isF32() ||
          dequantize->hasAttr("xmc.no_fold") ||
          dequantize->hasAttr("tiling_ifm_shape") ||
          dequantize->hasAttr("tiling_ofm_shape"))
        return failure();
      spatial &= cast<RankedTensorType>(input.getType()).getRank() == 4 &&
                 hasOnlyCanonicalAttributes(dequantize, {"axis"});
      auto inputStorage = cast<RankedTensorType>(dequantize.getX().getType());
      auto inputScale = dyn_cast<DenseFPElementsAttr>(
          dequantize.getXScale().getDefiningOp<xmc::ConstOp>().getValueAttr());
      auto inputZero = dyn_cast<DenseIntElementsAttr>(
          dequantize.getXZeroPoint().getDefiningOp<xmc::ConstOp>().getValueAttr());
      spatial &= inputStorage.getElementType() == storageType &&
                 input.getType() == inputStorage.clone(rewriter.getF32Type()) &&
                 inputScale && inputScale.getElementType().isF32() &&
                 inputZero && inputZero.getElementType() == storageType;
      if (spatial) {
        auto inputScaleValue = *inputScale.getValues<APFloat>().begin();
        spatial &= inputScaleValue.isNormal() && !inputScaleValue.isNegative();
      }
      if (auto transpose = dequantize.getX().getDefiningOp<xmc::TransposeOp>()) {
        auto permutation = permutationOf(transpose);
        hasChannelLastSource |= succeeded(permutation) &&
            *permutation == ArrayRef<int32_t>({0, 3, 1, 2});
      }
      if (dependsOnBlockArgument(input))
        hasDynamicBranch = true;
      else
        hasConstantBranch = true;
    }
    bool spatialDynamic = spatial && hasDynamicBranch && !hasConstantBranch;
    if ((!hasConstantBranch || !hasDynamicBranch) && !spatialDynamic)
      return failure();
    if (storageType.getWidth() == 16 && !spatialDynamic)
      return failure();
    SmallVector<NamedAttribute> quantizeAttributes;
    for (NamedAttribute attribute : quantize->getAttrs())
      if (attribute.getName() != "ResultNames")
        quantizeAttributes.push_back(attribute);
    SmallVector<NamedAttribute> concatAttributes;
    for (NamedAttribute attribute : concat->getAttrs())
      if (attribute.getName() != "ResultNames")
        concatAttributes.push_back(attribute);
    rewriter.setInsertionPoint(quantize);
    XIRBuilder builder(concat, rewriter, state);
    SmallVector<Value> inputs;
    for (Value input : concat.getInputs()) {
      auto inputType = cast<RankedTensorType>(input.getType());
      if (spatialDynamic) {
        auto dequantize = input.getDefiningOp<xmc::DequantizeLinearOp>();
        Value transposed = hasChannelLastSource
            ? builder.transpose(dequantize.getX(), {0, 2, 3, 1}, concat.getLoc())
            : dequantize.getX();
        auto inputScale = cast<DenseFPElementsAttr>(
            dequantize.getXScale().getDefiningOp<xmc::ConstOp>().getValueAttr());
        auto inputZero = cast<DenseIntElementsAttr>(
            dequantize.getXZeroPoint().getDefiningOp<xmc::ConstOp>().getValueAttr());
        auto integerZero = [&](DenseIntElementsAttr attribute) {
          APInt value = *attribute.getValues<APInt>().begin();
          return static_cast<int32_t>(storageType.isUnsigned() ? value.getZExtValue() : value.getSExtValue());
        };
        auto *branch = builder.create("xir.qlinear_eltwise", transposed.getType(), transposed,
            {rewriter.getNamedAttr("op_type", rewriter.getStringAttr("REQUANTIZE")),
             rewriter.getNamedAttr("a_scale", rewriter.getF32ArrayAttr({(*inputScale.getValues<APFloat>().begin()).convertToFloat()})),
             rewriter.getNamedAttr("a_zero_point", rewriter.getI32ArrayAttr({integerZero(inputZero)})),
             rewriter.getNamedAttr("y_scale", rewriter.getF32ArrayAttr({scaleValue.convertToFloat()})),
             rewriter.getNamedAttr("y_zero_point", rewriter.getI32ArrayAttr({integerZero(zero)})),
             rewriter.getNamedAttr("alpha", rewriter.getF32FloatAttr(0.01f)),
             rewriter.getNamedAttr("nonlinear", rewriter.getStringAttr("NONE"))}, quantize.getLoc());
        inputs.push_back(branch->getResult(0));
        continue;
      }
      auto type = RankedTensorType::get(inputType.getShape(), storageType);
      auto *branch = builder.create("xir.quantize_linear", type,
          {input, quantize.getYScale(), quantize.getYZeroPoint()},
          quantizeAttributes, quantize.getLoc());
      inputs.push_back(branch->getResult(0));
    }
    if (spatialDynamic) {
      auto nativeType = hasChannelLastSource
          ? resultType.clone({resultType.getDimSize(0), resultType.getDimSize(2),
                              resultType.getDimSize(3), resultType.getDimSize(1)})
          : resultType;
      auto *replacement = builder.create("xir.concat", nativeType, inputs,
          {rewriter.getNamedAttr("axis", rewriter.getIntegerAttr(
              IntegerType::get(getContext(), 64, IntegerType::Signed), hasChannelLastSource ? 3 : 1))}, concat.getLoc());
      if (!hasChannelLastSource) {
        if (auto names = quantize->getAttr("ResultNames"))
          replacement->setAttr("ResultNames", names);
        rewriter.replaceOp(quantize, replacement->getResults());
        return success();
      }
      propagateTransposeResultNames(quantize.getResult(), replacement, {0, 2, 3, 1});
      Value restored = builder.transpose(replacement->getResult(0), {0, 3, 1, 2}, concat.getLoc());
      if (auto names = quantize->getAttr("ResultNames"))
        restored.getDefiningOp()->setAttr("ResultNames", names);
      rewriter.replaceOp(quantize, restored);
      return success();
    }
    auto *replacement = builder.create("xir.concat", resultType, inputs,
                                      concatAttributes, concat.getLoc());
    if (auto names = quantize->getAttr("ResultNames"))
      replacement->setAttr("ResultNames", names);
    rewriter.replaceOp(quantize, replacement->getResults());
    return success();
  }

  ConversionState &state;
};

struct NonnegativeDequantizeRelu : OpRewritePattern<xmc::ReluOp> {
  NonnegativeDequantizeRelu(MLIRContext *context, ConversionState &state)
      : OpRewritePattern(context), state(state) {}

  LogicalResult matchAndRewrite(xmc::ReluOp relu,
                               PatternRewriter &rewriter) const override {
    auto dequantize = relu.getInput().getDefiningOp<xmc::DequantizeLinearOp>();
    if (!dequantize || !isScalarQdq(dequantize) ||
        relu.getType() != dequantize.getType())
      return failure();
    for (Operation *operation : {relu.getOperation(), dequantize.getOperation()})
      if (operation->hasAttr("xmc.no_fold") ||
          operation->hasAttr("tiling_ifm_shape") ||
          operation->hasAttr("tiling_ofm_shape"))
        return failure();
    auto inputType = cast<RankedTensorType>(dequantize.getX().getType());
    auto outputType = cast<RankedTensorType>(dequantize.getType());
    auto storageType = dyn_cast<IntegerType>(inputType.getElementType());
    if (!storageType || !storageType.isUnsigned() ||
        storageType.getWidth() != 8 || !outputType.getElementType().isF32())
      return failure();
    auto scale = dyn_cast<DenseFPElementsAttr>(
        dequantize.getXScale().getDefiningOp<xmc::ConstOp>().getValueAttr());
    auto zero = dyn_cast<DenseIntElementsAttr>(
        dequantize.getXZeroPoint().getDefiningOp<xmc::ConstOp>().getValueAttr());
    if (!scale || !zero || !scale.getElementType().isF32() ||
        zero.getElementType() != storageType ||
        !(*zero.getValues<APInt>().begin()).isZero())
      return failure();
    APFloat scaleValue = *scale.getValues<APFloat>().begin();
    if (!scaleValue.isNormal() || scaleValue.isNegative())
      return failure();
    APFloat maximum(255.0f);
    maximum.multiply(scaleValue, APFloat::rmNearestTiesToEven);
    if (!maximum.isFinite())
      return failure();
    SmallVector<NamedAttribute> attributes;
    for (NamedAttribute attribute : dequantize->getAttrs())
      if (attribute.getName() != "ResultNames")
        attributes.push_back(attribute);
    XIRBuilder builder(relu, rewriter, state);
    auto *replacement = builder.create("xir.dequantize_linear", relu.getType(),
        dequantize->getOperands(), attributes, relu.getLoc());
    if (auto names = relu->getAttr("ResultNames"))
      replacement->setAttr("ResultNames", names);
    rewriter.replaceOp(relu, replacement->getResults());
    return success();
  }

  ConversionState &state;
};

struct SharedScalarDequantizeTranspose : OpRewritePattern<xmc::TransposeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(xmc::TransposeOp transpose,
                               PatternRewriter &rewriter) const override {
    auto dequantize = transpose.getInput().getDefiningOp<xmc::DequantizeLinearOp>();
    auto permutation = permutationOf(transpose);
    if (!dequantize || failed(permutation) || !isScalarQdq(dequantize) ||
        dequantize->getBlock() != transpose->getBlock() ||
        !hasOnlyCanonicalAttributes(transpose, {"perms"}) ||
        !hasOnlyCanonicalAttributes(dequantize, {"axis"}))
      return failure();
    auto storageType = cast<RankedTensorType>(dequantize.getX().getType());
    auto resultType = cast<RankedTensorType>(transpose.getType());
    auto storage = dyn_cast<IntegerType>(storageType.getElementType());
    if (!storage || (storage.getWidth() != 8 && storage.getWidth() != 16) ||
        !resultType.getElementType().isF32())
      return failure();
    auto scale = dyn_cast<DenseFPElementsAttr>(
        dequantize.getXScale().getDefiningOp<xmc::ConstOp>().getValueAttr());
    auto zero = dyn_cast<DenseIntElementsAttr>(
        dequantize.getXZeroPoint().getDefiningOp<xmc::ConstOp>().getValueAttr());
    if (!scale || !zero || !scale.getElementType().isF32() ||
        zero.getElementType() != storage)
      return failure();
    APFloat scaleValue = *scale.getValues<APFloat>().begin();
    if (!scaleValue.isNormal() || scaleValue.isNegative())
      return failure();
    xmc::TransposeOp shared;
    for (Operation *user : dequantize.getX().getUsers()) {
      auto candidate = dyn_cast<xmc::TransposeOp>(user);
      if (!candidate || candidate->getBlock() != transpose->getBlock() ||
          !hasOnlyCanonicalAttributes(candidate, {"perms"}))
        continue;
      auto candidatePermutation = permutationOf(candidate);
      if (failed(candidatePermutation) || *candidatePermutation != *permutation)
        continue;
      if (!shared || candidate->isBeforeInBlock(shared))
        shared = candidate;
    }
    if (!shared)
      return failure();
    if (transpose->isBeforeInBlock(shared))
      rewriter.moveOpBefore(shared, transpose);
    OperationState replacement(transpose.getLoc(), "xir.dequantize_linear");
    replacement.addOperands({shared.getResult(), dequantize.getXScale(),
                             dequantize.getXZeroPoint()});
    replacement.addTypes(resultType);
    replacement.addAttributes(dequantize->getAttrs());
    auto *moved = rewriter.create(replacement);
    for (StringRef name : {"ResultNames", "op_name"}) {
      if (auto attribute = transpose->getAttr(name))
        moved->setAttr(name, attribute);
      else
        moved->removeAttr(name);
    }
    rewriter.replaceOp(transpose, moved->getResults());
    if (dequantize.getResult().use_empty())
      rewriter.eraseOp(dequantize);
    return success();
  }
};

struct ExactQuantizedTranspose : OpRewritePattern<xmc::TransposeOp> {
  ExactQuantizedTranspose(MLIRContext *context, ConversionState &state)
      : OpRewritePattern(context), state(state) {}

  LogicalResult matchAndRewrite(xmc::TransposeOp transpose,
                               PatternRewriter &rewriter) const override {
    if (!transpose->hasOneUse() ||
        !hasOnlyCanonicalAttributes(transpose, {"perms"}))
      return failure();
    auto permutation = permutationOf(transpose);
    auto input = transpose.getInput().getDefiningOp<xmc::DequantizeLinearOp>();
    auto output = dyn_cast<xmc::QuantizeLinearOp>(*transpose->user_begin());
    if (failed(permutation) || !input || !output || !isScalarQdq(input) ||
        !isScalarQdq(output) || output.getSaturate() != 1 ||
        !hasOnlyCanonicalAttributes(input, {"axis"}) ||
        !hasOnlyCanonicalAttributes(output, {"axis", "saturate"}))
      return failure();
    auto inputType = cast<RankedTensorType>(input.getX().getType());
    auto outputType = cast<RankedTensorType>(output.getType());
    auto storage = dyn_cast<IntegerType>(inputType.getElementType());
    if (!storage || storage.isSigned() ||
        (storage.getWidth() != 8 && storage.getWidth() != 16) ||
        outputType.getElementType() != storage ||
        !cast<RankedTensorType>(transpose.getType()).getElementType().isF32())
      return failure();
    auto constantData = [](Value value) {
      return value.getDefiningOp<xmc::ConstOp>().getValueAttr();
    };
    auto scale = dyn_cast<DenseFPElementsAttr>(constantData(input.getXScale()));
    auto outputScale = dyn_cast<DenseFPElementsAttr>(constantData(output.getYScale()));
    auto zero = dyn_cast<DenseIntElementsAttr>(constantData(input.getXZeroPoint()));
    if (!scale || !outputScale || !zero || !scale.getElementType().isF32() ||
        !outputScale.getElementType().isF32() || zero.getElementType() != storage ||
        zero != constantData(output.getYZeroPoint()))
      return failure();
    APFloat scaleValue = *scale.getValues<APFloat>().begin();
    APFloat outputScaleValue = *outputScale.getValues<APFloat>().begin();
    if (!scaleValue.isNormal() || scaleValue.isNegative() ||
        !outputScaleValue.isNormal() || outputScaleValue.isNegative())
      return failure();
    APInt zeroValue = *zero.getValues<APInt>().begin();
    int64_t zeroPoint = storage.isUnsigned() ? zeroValue.getZExtValue()
                                            : zeroValue.getSExtValue();
    int64_t levels = int64_t{1} << storage.getWidth();
    int64_t minimum = storage.isUnsigned() ? 0 : -levels / 2;
    for (int64_t level = minimum; level < minimum + levels; ++level) {
      APFloat roundtrip(static_cast<float>(level - zeroPoint));
      roundtrip.multiply(scaleValue, APFloat::rmNearestTiesToEven);
      if (!roundtrip.isFinite())
        return failure();
      roundtrip.divide(outputScaleValue, APFloat::rmNearestTiesToEven);
      llvm::APSInt rounded(32, false);
      bool exact;
      auto status = roundtrip.convertToInteger(
          rounded, APFloat::rmNearestTiesToEven, &exact);
      if ((status & APFloat::opInvalidOp) ||
          rounded.getSExtValue() != level - zeroPoint)
        return failure();
    }
    XIRBuilder builder(transpose, rewriter, state);
    Value replacement = builder.transpose(input.getX(), *permutation,
                                          transpose.getLoc());
    if (auto names = output->getAttr("ResultNames"))
      replacement.getDefiningOp()->setAttr("ResultNames", names);
    rewriter.replaceOp(output, replacement);
    return success();
  }

  ConversionState &state;
};

struct ExactQuantizedReshape : OpRewritePattern<xmc::ReshapeOp> {
  ExactQuantizedReshape(MLIRContext *context, ConversionState &state)
      : OpRewritePattern(context), state(state) {}

  LogicalResult matchAndRewrite(xmc::ReshapeOp reshape,
                               PatternRewriter &rewriter) const override {
    if (!reshape->hasOneUse() || reshape->hasAttr("xmc.no_fold") ||
        reshape->hasAttr("tiling_ifm_shape") ||
        reshape->hasAttr("tiling_ofm_shape"))
      return failure();
    Value input = reshape.getInput();
    while (auto previous = input.getDefiningOp<xmc::ReshapeOp>()) {
      auto sourceType = dyn_cast<RankedTensorType>(previous.getInput().getType());
      auto targetType = dyn_cast<RankedTensorType>(previous.getType());
      if (previous->hasAttr("xmc.no_fold") ||
          previous->hasAttr("tiling_ifm_shape") ||
          previous->hasAttr("tiling_ofm_shape") || !sourceType || !targetType ||
          !sourceType.hasStaticShape() || !targetType.hasStaticShape() ||
          sourceType.getEncoding() || targetType.getEncoding() ||
          sourceType.getElementType() != targetType.getElementType() ||
          sourceType.getNumElements() != targetType.getNumElements())
        return failure();
      input = previous.getInput();
    }
    auto slice = input.getDefiningOp<xmc::StridedSliceOp>();
    if (slice) {
      if (!hasOnlyCanonicalAttributes(slice, {"begin", "end", "strides"}))
        return failure();
      auto sourceType = dyn_cast<RankedTensorType>(slice.getInput().getType());
      auto targetType = dyn_cast<RankedTensorType>(slice.getType());
      if (!sourceType || !targetType || !sourceType.hasStaticShape() ||
          !targetType.hasStaticShape() || sourceType.getEncoding() || targetType.getEncoding() ||
          sourceType.getRank() != targetType.getRank() ||
          sourceType.getElementType() != targetType.getElementType())
        return failure();
      auto begin = getArray(slice, "begin", sourceType.getRank());
      auto end = getArray(slice, "end", sourceType.getRank());
      auto strides = getArray(slice, "strides", sourceType.getRank());
      if (failed(begin) || failed(end) || failed(strides))
        return failure();
      for (int64_t axis = 0; axis < sourceType.getRank(); ++axis)
        if ((*begin)[axis] < 0 || (*end)[axis] > sourceType.getDimSize(axis) ||
            (*end)[axis] <= (*begin)[axis] || (*strides)[axis] <= 0 ||
            ((*end)[axis] - (*begin)[axis] - 1) / (*strides)[axis] + 1 != targetType.getDimSize(axis))
          return failure();
      input = slice.getInput();
    }
    auto dequantize = input.getDefiningOp<xmc::DequantizeLinearOp>();
    auto quantize = dyn_cast<xmc::QuantizeLinearOp>(*reshape->user_begin());
    if (!dequantize || !quantize || !isScalarQdq(dequantize) ||
        !isScalarQdq(quantize) || quantize.getSaturate() != 1)
      return failure();
    if (slice)
      for (Operation *operation : {dequantize.getOperation(), quantize.getOperation()})
        if (operation->hasAttr("xmc.no_fold") || operation->hasAttr("tiling_ifm_shape") ||
            operation->hasAttr("tiling_ofm_shape"))
          return failure();
    auto inputType = cast<RankedTensorType>(dequantize.getX().getType());
    auto resultType = cast<RankedTensorType>(quantize.getType());
    auto storageType = dyn_cast<IntegerType>(inputType.getElementType());
    if (!storageType ||
        (storageType.getWidth() != 8 && storageType.getWidth() != 16) ||
        storageType != resultType.getElementType() ||
        (slice ? cast<RankedTensorType>(slice.getType()) : inputType).getNumElements() !=
            resultType.getNumElements() ||
        !cast<RankedTensorType>(reshape.getType()).getElementType().isF32())
      return failure();
    auto constantData = [](Value value) {
      return value.getDefiningOp<xmc::ConstOp>().getValueAttr();
    };
    auto scale = dyn_cast<DenseFPElementsAttr>(constantData(dequantize.getXScale()));
    auto outputScale = dyn_cast<DenseFPElementsAttr>(constantData(quantize.getYScale()));
    auto zero = dyn_cast<DenseIntElementsAttr>(constantData(dequantize.getXZeroPoint()));
    if (!scale || !outputScale || !zero || !scale.getElementType().isF32() ||
        !outputScale.getElementType().isF32() ||
        zero.getElementType() != storageType ||
        zero != constantData(quantize.getYZeroPoint()))
      return failure();
    APFloat scaleValue = *scale.getValues<APFloat>().begin();
    APFloat outputScaleValue = *outputScale.getValues<APFloat>().begin();
    if (!scaleValue.isNormal() || scaleValue.isNegative() ||
        !outputScaleValue.isNormal() || outputScaleValue.isNegative())
      return failure();
    APInt zeroValue = *zero.getValues<APInt>().begin();
    int64_t zeroPoint = storageType.isUnsigned() ? zeroValue.getZExtValue()
                                                : zeroValue.getSExtValue();
    int64_t levels = int64_t{1} << storageType.getWidth();
    int64_t minimum = storageType.isUnsigned() ? 0 : -levels / 2;
    for (int64_t level = minimum; level < minimum + levels; ++level) {
      APFloat roundtrip(static_cast<float>(level - zeroPoint));
      roundtrip.multiply(scaleValue, APFloat::rmNearestTiesToEven);
      if (!roundtrip.isFinite())
        return failure();
      roundtrip.divide(outputScaleValue, APFloat::rmNearestTiesToEven);
      llvm::APSInt rounded(32, false);
      bool exact;
      auto status = roundtrip.convertToInteger(
          rounded, APFloat::rmNearestTiesToEven, &exact);
      if ((status & APFloat::opInvalidOp) ||
          rounded.getSExtValue() != level - zeroPoint)
        return failure();
    }
    SmallVector<NamedAttribute> attributes;
    for (NamedAttribute attribute : reshape->getAttrs())
      if (attribute.getName() != "ResultNames")
        attributes.push_back(attribute);
    XIRBuilder builder(reshape, rewriter, state);
    Value quantizedInput = dequantize.getX();
    if (slice) {
      auto type = cast<RankedTensorType>(slice.getType()).clone(storageType);
      auto *sliced = builder.create("xir.strided_slice", type, quantizedInput,
          {rewriter.getNamedAttr("begin", slice.getBeginAttr()),
           rewriter.getNamedAttr("end", slice.getEndAttr()),
           rewriter.getNamedAttr("strides", slice.getStridesAttr())}, slice.getLoc());
      if (auto names = quantize->getAttrOfType<ArrayAttr>("ResultNames")) {
        if (names.size() == 1) {
          SmallVector<Attribute> lineage;
          if (auto chain = dyn_cast<ArrayAttr>(names[0]))
            llvm::append_range(lineage, chain);
          else if (isa<StringAttr>(names[0]))
            lineage.push_back(names[0]);
          if (!lineage.empty() && isa<StringAttr>(lineage.front())) {
            lineage.push_back(rewriter.getArrayAttr({rewriter.getStringAttr("Reshape"),
                rewriter.getI64ArrayAttr(resultType.getShape()), rewriter.getI64ArrayAttr(type.getShape())}));
            sliced->setAttr("ResultNames", rewriter.getArrayAttr({rewriter.getArrayAttr(lineage)}));
          }
        }
      }
      quantizedInput = sliced->getResult(0);
    }
    auto *replacement = builder.create("xir.reshape", resultType,
        {quantizedInput}, attributes, reshape.getLoc());
    if (auto names = quantize->getAttr("ResultNames"))
      replacement->setAttr("ResultNames", names);
    rewriter.replaceOp(quantize, replacement->getResults());
    return success();
  }

  ConversionState &state;
};

struct ExactQuantizedCopy : OpRewritePattern<xmc::QuantizeLinearOp> {
  ExactQuantizedCopy(MLIRContext *context, ConversionState &state)
      : OpRewritePattern(context), state(state) {}

  LogicalResult matchAndRewrite(xmc::QuantizeLinearOp output,
                               PatternRewriter &rewriter) const override {
    if (!isScalarQdq(output) || output.getSaturate() != 1 ||
        !hasOnlyCanonicalAttributes(output, {"axis", "saturate"}))
      return failure();
    Value value = output->getOperand(0);
    auto expand = value.getDefiningOp<xmc::ExpandOp>();
    auto slice = value.getDefiningOp<xmc::StridedSliceOp>();
    if (expand) {
      if (!hasOnlyCanonicalAttributes(expand, {}))
        return failure();
      value = expand->getOperand(0);
    }
    if (slice) {
      if (!hasOnlyCanonicalAttributes(slice, {"begin", "end", "strides"}))
        return failure();
      value = slice->getOperand(0);
    }
    auto input = value.getDefiningOp<xmc::DequantizeLinearOp>();
    if (!input || !isScalarQdq(input) ||
        !hasOnlyCanonicalAttributes(input, {"axis"}))
      return failure();
    if (!expand && !slice) {
      Value origin = input.getX();
      while (Operation *producer = origin.getDefiningOp()) {
        if (!isa<xmc::ReshapeOp, xmc::TransposeOp, xmc::StridedSliceOp>(producer))
          break;
        origin = producer->getOperand(0);
      }
      if (!origin.getDefiningOp<xmc::QLinearTopkOp>())
        return failure();
    }
    auto inputType = cast<RankedTensorType>(input.getX().getType());
    auto resultType = cast<RankedTensorType>(output.getType());
    auto storage = dyn_cast<IntegerType>(inputType.getElementType());
    if (!storage || storage.isSigned() ||
        (storage.getWidth() != 8 && storage.getWidth() != 16) ||
        storage != resultType.getElementType() ||
        input.getType() != inputType.clone(rewriter.getF32Type()) ||
        output->getOperand(0).getType() != resultType.clone(rewriter.getF32Type()) ||
        llvm::any_of(inputType.getShape(), [](int64_t extent) { return extent <= 0; }) ||
        llvm::any_of(resultType.getShape(), [](int64_t extent) { return extent <= 0; }))
      return failure();
    if (slice) {
      if (inputType.getRank() != resultType.getRank() ||
          slice.getBegin().size() != static_cast<size_t>(inputType.getRank()) ||
          slice.getEnd().size() != slice.getBegin().size() ||
          slice.getStrides().size() != slice.getBegin().size())
        return failure();
      for (int64_t axis = 0; axis < inputType.getRank(); ++axis) {
        int64_t begin = cast<IntegerAttr>(slice.getBegin()[axis]).getInt();
        int64_t end = cast<IntegerAttr>(slice.getEnd()[axis]).getInt();
        int64_t stride = cast<IntegerAttr>(slice.getStrides()[axis]).getInt();
        if (begin < 0 || end <= begin || end > inputType.getDimSize(axis) ||
            stride <= 0 ||
            (end - begin - 1) / stride + 1 != resultType.getDimSize(axis))
          return failure();
      }
    } else if (expand) {
      auto shape = expand->getOperand(1).getDefiningOp<xmc::ConstOp>();
      auto extents = shape ? dyn_cast<DenseIntElementsAttr>(shape.getValueAttr())
                           : DenseIntElementsAttr{};
      if (!extents || extents.getType().getRank() != 1 ||
          !extents.getElementType().isSignlessInteger(64))
        return failure();
      SmallVector<int64_t> requested;
      for (const APInt &extent : extents.getValues<APInt>()) {
        if (extent.getSExtValue() <= 0)
          return failure();
        requested.push_back(extent.getSExtValue());
      }
      int64_t rank = std::max<int64_t>(inputType.getRank(), requested.size());
      if (resultType.getRank() != rank)
        return failure();
      for (int64_t offset = 0; offset < rank; ++offset) {
        int64_t sourceExtent = offset < inputType.getRank()
            ? inputType.getDimSize(inputType.getRank() - 1 - offset) : 1;
        int64_t targetExtent = offset < static_cast<int64_t>(requested.size())
            ? requested[requested.size() - 1 - offset] : 1;
        if ((sourceExtent != targetExtent && sourceExtent != 1 && targetExtent != 1) ||
            resultType.getDimSize(rank - 1 - offset) != std::max(sourceExtent, targetExtent))
          return failure();
      }
    } else if (inputType.getShape() != resultType.getShape()) {
      return failure();
    }
    auto data = [](Value operand) {
      return operand.getDefiningOp<xmc::ConstOp>().getValueAttr();
    };
    auto scale = dyn_cast<DenseFPElementsAttr>(data(input.getXScale()));
    auto outputScale = dyn_cast<DenseFPElementsAttr>(data(output.getYScale()));
    auto zero = dyn_cast<DenseIntElementsAttr>(data(input.getXZeroPoint()));
    if (!scale || !outputScale || !zero ||
        !scale.getElementType().isF32() || !outputScale.getElementType().isF32() ||
        zero.getElementType() != storage || zero != data(output.getYZeroPoint()))
      return failure();
    APFloat scaleValue = *scale.getValues<APFloat>().begin();
    APFloat outputScaleValue = *outputScale.getValues<APFloat>().begin();
    if (!scaleValue.isNormal() || scaleValue.isNegative() ||
        !outputScaleValue.isNormal() || outputScaleValue.isNegative())
      return failure();
    APInt zeroValue = *zero.getValues<APInt>().begin();
    int64_t zeroPoint = storage.isUnsigned() ? zeroValue.getZExtValue() : zeroValue.getSExtValue();
    int64_t levels = int64_t{1} << storage.getWidth();
    int64_t minimum = storage.isUnsigned() ? 0 : -levels / 2;
    for (int64_t level = minimum; level < minimum + levels; ++level) {
      APFloat roundtrip(static_cast<float>(level - zeroPoint));
      roundtrip.multiply(scaleValue, APFloat::rmNearestTiesToEven);
      if (!roundtrip.isFinite())
        return failure();
      roundtrip.divide(outputScaleValue, APFloat::rmNearestTiesToEven);
      llvm::APSInt rounded(32, false);
      bool exact;
      auto status = roundtrip.convertToInteger(rounded, APFloat::rmNearestTiesToEven, &exact);
      if ((status & APFloat::opInvalidOp) || rounded.getSExtValue() != level - zeroPoint)
        return failure();
    }
    XIRBuilder builder(output, rewriter, state);
    Operation *replacement;
    if (slice) {
      replacement = builder.create("xir.strided_slice", resultType, input.getX(),
          {rewriter.getNamedAttr("begin", slice.getBegin()),
           rewriter.getNamedAttr("end", slice.getEnd()),
           rewriter.getNamedAttr("strides", slice.getStrides())}, output.getLoc());
    } else if (expand) {
      SmallVector<int64_t> zeroShape;
      int64_t offset = resultType.getRank() - inputType.getRank();
      for (int64_t axis = 0; axis < resultType.getRank(); ++axis) {
        int64_t extent = axis < offset ? 1 : inputType.getDimSize(axis - offset);
        zeroShape.push_back(extent == resultType.getDimSize(axis)
                                ? 1 : resultType.getDimSize(axis));
      }
      auto zeroType = resultType.clone(zeroShape);
      auto *zeros = builder.create("xir.const", zeroType, {},
          {rewriter.getNamedAttr("value", DenseElementsAttr::get(zeroType,
              rewriter.getIntegerAttr(storage, 0)))}, output.getLoc());
      auto scales = rewriter.getF32ArrayAttr({scaleValue.convertToFloat()});
      auto zeroPoints = rewriter.getI32ArrayAttr({static_cast<int32_t>(zeroPoint)});
      replacement = builder.create("xir.qlinear_eltwise", resultType,
          ValueRange{input.getX(), zeros->getResult(0)},
          {rewriter.getNamedAttr("op_type", rewriter.getStringAttr("ADD")),
           rewriter.getNamedAttr("a_scale", scales), rewriter.getNamedAttr("a_zero_point", zeroPoints),
           rewriter.getNamedAttr("b_scale", scales), rewriter.getNamedAttr("b_zero_point", rewriter.getI32ArrayAttr({0})),
           rewriter.getNamedAttr("y_scale", rewriter.getF32ArrayAttr({outputScaleValue.convertToFloat()})),
           rewriter.getNamedAttr("y_zero_point", zeroPoints),
           rewriter.getNamedAttr("alpha", rewriter.getF32FloatAttr(0.01f)),
           rewriter.getNamedAttr("nonlinear", rewriter.getStringAttr("NONE"))}, output.getLoc());
    } else {
      SmallVector<int32_t> shape;
      for (int64_t extent : resultType.getShape()) {
        if (extent > std::numeric_limits<int32_t>::max())
          return failure();
        shape.push_back(extent);
      }
      replacement = builder.create("xir.reshape", resultType, input.getX(),
          {rewriter.getNamedAttr("shape", rewriter.getI32ArrayAttr(shape))}, output.getLoc());
    }
    if (auto names = output->getAttr("ResultNames"))
      replacement->setAttr("ResultNames", names);
    rewriter.replaceOp(output, replacement->getResults());
    return success();
  }

  ConversionState &state;
};

struct QuantizedIntegerCast : OpRewritePattern<xmc::QuantizeLinearOp> {
  QuantizedIntegerCast(MLIRContext *context, ConversionState &state)
      : OpRewritePattern(context), state(state) {}

  LogicalResult matchAndRewrite(xmc::QuantizeLinearOp output,
                               PatternRewriter &rewriter) const override {
    auto conversion = output.getX().getDefiningOp<xmc::CastOp>();
    if (!conversion || !hasOnlyCanonicalAttributes(conversion, {"data_type"}) ||
        conversion->getAttrOfType<StringAttr>("data_type") != rewriter.getStringAttr("f32") ||
        !isScalarQdq(output) || output.getSaturate() != 1 ||
        !hasOnlyCanonicalAttributes(output, {"axis", "saturate"}))
      return failure();
    auto inputType = dyn_cast<RankedTensorType>(conversion.getInput().getType());
    auto resultType = dyn_cast<RankedTensorType>(output.getType());
    if (!inputType || !resultType || !inputType.hasStaticShape() ||
        !resultType.hasStaticShape() || inputType.getEncoding() || resultType.getEncoding() ||
        inputType.getShape() != resultType.getShape() ||
        conversion.getType() != inputType.clone(rewriter.getF32Type()))
      return failure();
    auto inputStorage = dyn_cast<IntegerType>(inputType.getElementType());
    auto outputStorage = dyn_cast<IntegerType>(resultType.getElementType());
    if (!inputStorage || !outputStorage ||
        (inputStorage.getWidth() != 8 && inputStorage.getWidth() != 16 &&
         !(inputStorage.getWidth() == 32 && !inputStorage.isUnsigned())) ||
        (outputStorage.getWidth() != 8 && outputStorage.getWidth() != 16))
      return failure();
    auto scales = dyn_cast<DenseFPElementsAttr>(output.getYScale().getDefiningOp<xmc::ConstOp>().getValueAttr());
    auto zeros = dyn_cast<DenseIntElementsAttr>(output.getYZeroPoint().getDefiningOp<xmc::ConstOp>().getValueAttr());
    if (!scales || !zeros || !scales.getElementType().isF32() ||
        zeros.getElementType() != outputStorage)
      return failure();
    APFloat scale = *scales.getValues<APFloat>().begin();
    if (!scale.isNormal() || scale.isNegative())
      return failure();
    APInt zero = *zeros.getValues<APInt>().begin();
    int32_t zeroPoint = outputStorage.isUnsigned() ? zero.getZExtValue() : zero.getSExtValue();
    XIRBuilder builder(output, rewriter, state);
    auto *replacement = builder.create("xir.qlinear_eltwise", resultType, conversion.getInput(),
        {rewriter.getNamedAttr("op_type", rewriter.getStringAttr("REQUANTIZE")),
         rewriter.getNamedAttr("a_scale", rewriter.getF32ArrayAttr({1.0f})),
         rewriter.getNamedAttr("a_zero_point", rewriter.getI32ArrayAttr({0})),
         rewriter.getNamedAttr("y_scale", rewriter.getF32ArrayAttr({scale.convertToFloat()})),
         rewriter.getNamedAttr("y_zero_point", rewriter.getI32ArrayAttr({zeroPoint})),
         rewriter.getNamedAttr("alpha", rewriter.getF32FloatAttr(0.01f)),
         rewriter.getNamedAttr("nonlinear", rewriter.getStringAttr("NONE"))}, output.getLoc());
    if (auto names = output->getAttr("ResultNames"))
      replacement->setAttr("ResultNames", names);
    rewriter.replaceOp(output, replacement->getResults());
    return success();
  }

  ConversionState &state;
};

bool hasExactPositiveIntegerQuantization(APFloat scale, unsigned width) {
  if (!scale.isNormal() || scale.isNegative() || scale.convertToFloat() >= 2.0f ||
      (width != 8 && width != 16))
    return false;
  APFloat multiplier(1.0f);
  multiplier.divide(scale, APFloat::rmNearestTiesToEven);
  APFloat bound(0x1p64f);
  bound.multiply(multiplier, APFloat::rmNearestTiesToEven);
  if (!multiplier.isNormal() || !bound.isFinite())
    return false;
  unsigned maximum = (1u << width) - 1;
  unsigned limit = static_cast<unsigned>(
      std::ceil(static_cast<double>(scale.convertToFloat()) * (maximum + 1))) + 1;
  APFloat maximumValue(static_cast<float>(maximum));
  for (unsigned integer = 0; integer <= limit; ++integer) {
    APFloat divided(static_cast<float>(integer));
    APFloat multiplied = divided;
    divided.divide(scale, APFloat::rmNearestTiesToEven);
    multiplied.multiply(multiplier, APFloat::rmNearestTiesToEven);
    divided.roundToIntegral(APFloat::rmNearestTiesToEven);
    multiplied.roundToIntegral(APFloat::rmNearestTiesToEven);
    if (divided.compare(maximumValue) == APFloat::cmpGreaterThan)
      divided = maximumValue;
    if (multiplied.compare(maximumValue) == APFloat::cmpGreaterThan)
      multiplied = maximumValue;
    if (divided.compare(multiplied) != APFloat::cmpEqual)
      return false;
  }
  return true;
}

Operation *createRangeCorrectedIntegerReduction(
    Value input, RankedTensorType resultType, ArrayAttr axes, BoolAttr keep,
    float scale, PatternRewriter &rewriter, XIRBuilder &builder, Location loc) {
  auto quantizedAttributes = [&](ArrayRef<StringRef> prefixes) {
    SmallVector<NamedAttribute> attributes;
    for (StringRef prefix : prefixes) {
      attributes.push_back(rewriter.getNamedAttr((prefix + "_scale").str(), rewriter.getF32ArrayAttr({1.0f})));
      attributes.push_back(rewriter.getNamedAttr((prefix + "_zero_point").str(), rewriter.getI32ArrayAttr({0})));
    }
    return attributes;
  };
  auto constant = [&](RankedTensorType type, int64_t value) {
    auto data = DenseElementsAttr::get(type, rewriter.getIntegerAttr(type.getElementType(), value));
    return builder.create("xir.const", type, {},
        {rewriter.getNamedAttr("value", data)}, loc)->getResult(0);
  };
  auto makeReduction = [&](Value source, RankedTensorType type, float outputScale) {
    return builder.create("xir.qlinear_reduction_sum", type, source,
        {rewriter.getNamedAttr("axis", axes), rewriter.getNamedAttr("keep_dims", keep),
         rewriter.getNamedAttr("x_scale", rewriter.getF32ArrayAttr({1.0f})),
         rewriter.getNamedAttr("x_zero_point", rewriter.getI32ArrayAttr({0})),
         rewriter.getNamedAttr("y_scale", rewriter.getF32ArrayAttr({outputScale})),
         rewriter.getNamedAttr("y_zero_point", rewriter.getI32ArrayAttr({0}))}, loc)->getResult(0);
  };
  Value residue = makeReduction(input, resultType, scale);
  auto coarseInputType = cast<RankedTensorType>(input.getType()).clone(rewriter.getI16Type());
  auto coarseResultType = resultType.clone(rewriter.getI16Type());
  auto predicateType = resultType.clone(rewriter.getIntegerType(8, false));
  Value coarseInput = builder.create("xir.qlinear_eltwise", coarseInputType, input,
      {rewriter.getNamedAttr("op_type", rewriter.getStringAttr("REQUANTIZE")),
       rewriter.getNamedAttr("a_scale", rewriter.getF32ArrayAttr({1.0f})),
       rewriter.getNamedAttr("a_zero_point", rewriter.getI32ArrayAttr({0})),
       rewriter.getNamedAttr("y_scale", rewriter.getF32ArrayAttr({131072.0f})),
       rewriter.getNamedAttr("y_zero_point", rewriter.getI32ArrayAttr({0})),
       rewriter.getNamedAttr("alpha", rewriter.getF32FloatAttr(0.01f)),
       rewriter.getNamedAttr("nonlinear", rewriter.getStringAttr("NONE"))}, loc)->getResult(0);
  Value coarse = makeReduction(coarseInput, coarseResultType, 256.0f);
  auto greater = [&](Value left, Value right) {
    auto attributes = quantizedAttributes({"a", "b", "y"});
    attributes.push_back(rewriter.getNamedAttr("op_type", rewriter.getStringAttr("GREATER")));
    attributes.push_back(rewriter.getNamedAttr("alpha", rewriter.getF32FloatAttr(0.01f)));
    attributes.push_back(rewriter.getNamedAttr("nonlinear", rewriter.getStringAttr("NONE")));
    return builder.create("xir.qlinear_eltwise", predicateType, {left, right}, attributes, loc)->getResult(0);
  };
  Value positive = greater(coarse, constant(coarseResultType, 2));
  Value negative = greater(constant(coarseResultType, -2), coarse);
  auto select = [&](Value condition, Value left, Value right) {
    auto attributes = quantizedAttributes({"a", "b", "y"});
    return builder.create("xir.qlinear_where", resultType, {condition, left, right}, attributes, loc);
  };
  Value nonpositive = select(negative, constant(resultType, 0), residue)->getResult(0);
  unsigned maximum = (1u << cast<IntegerType>(resultType.getElementType()).getWidth()) - 1;
  return select(positive, constant(resultType, maximum), nonpositive);
}

struct QuantizedWideIntegerReductionUsers : OpRewritePattern<xmc::QuantizeLinearOp> {
  QuantizedWideIntegerReductionUsers(MLIRContext *context, ConversionState &state)
      : OpRewritePattern(context), state(state) {}

  LogicalResult matchAndRewrite(xmc::QuantizeLinearOp output,
                               PatternRewriter &rewriter) const override {
    auto conversion = output.getX().getDefiningOp<xmc::CastOp>();
    if (!conversion || conversion.getDataType() != "f32" ||
        !hasOnlyCanonicalAttributes(conversion, {"data_type"}) ||
        !isScalarQdq(output) || output.getSaturate() != 1 ||
        !hasOnlyCanonicalAttributes(output, {"axis", "saturate"}) ||
        !conversion->hasOneUse())
      return failure();
    auto reduction = conversion.getInput().getDefiningOp<xmc::ReduceSumOp>();
    if (!reduction || !hasOnlyCanonicalAttributes(reduction, {"axis", "keep_dims"}))
      return failure();
    auto widening = reduction->getOperand(0).getDefiningOp<xmc::CastOp>();
    if (!widening || widening.getDataType() != "i64" ||
        !hasOnlyCanonicalAttributes(widening, {"data_type"}))
      return failure();
    auto inputType = dyn_cast<RankedTensorType>(widening.getInput().getType());
    auto resultType = dyn_cast<RankedTensorType>(output.getType());
    if (!inputType || !inputType.hasStaticShape() || inputType.getEncoding() ||
        !inputType.getElementType().isSignlessInteger(32) ||
        widening.getType() != inputType.clone(rewriter.getI64Type()) ||
        !resultType || !resultType.hasStaticShape() || resultType.getEncoding() ||
        (!resultType.getElementType().isUnsignedInteger(8) &&
         !resultType.getElementType().isUnsignedInteger(16)) ||
        conversion.getType() != resultType.clone(rewriter.getF32Type()) ||
        reduction.getType() != resultType.clone(rewriter.getI64Type()))
      return failure();
    auto axes = reduction->getAttrOfType<ArrayAttr>("axis");
    auto keep = reduction->getAttrOfType<BoolAttr>("keep_dims");
    if (!axes || axes.size() != 1 || !keep)
      return failure();
    auto axis = dyn_cast<IntegerAttr>(axes[0]);
    if (!axis || axis.getInt() < 0 || axis.getInt() >= inputType.getRank())
      return failure();
    auto scales = dyn_cast<DenseFPElementsAttr>(
        output.getYScale().getDefiningOp<xmc::ConstOp>().getValueAttr());
    auto zeros = dyn_cast<DenseIntElementsAttr>(
        output.getYZeroPoint().getDefiningOp<xmc::ConstOp>().getValueAttr());
    if (!scales || !zeros || !scales.getElementType().isF32() ||
        zeros.getElementType() != resultType.getElementType() ||
        !(*zeros.getValues<APInt>().begin()).isZero())
      return failure();
    APFloat scale = *scales.getValues<APFloat>().begin();
    if (!scale.isNormal() || scale.isNegative() || scale.convertToFloat() >= 2.0f)
      return failure();
    if (!hasExactPositiveIntegerQuantization(
            scale, cast<IntegerType>(resultType.getElementType()).getWidth()))
      return failure();
    SmallVector<Operation *> comparisons;
    for (Operation *user : reduction.getResult().getUsers()) {
      if (user == conversion.getOperation())
        continue;
      if (user->getName().getStringRef() != "hip.less" ||
          user->getNumOperands() != 4 || user->getNumResults() != 1 ||
          user->getOperand(2) != reduction.getResult() ||
          !hasOnlyCanonicalAttributes(user, {}) ||
          user->getResult(0).getType() != resultType.clone(rewriter.getIntegerType(8, false)))
        return failure();
      auto threshold = user->getOperand(1).getDefiningOp<xmc::ConstOp>();
      auto values = threshold ? dyn_cast_or_null<DenseIntElementsAttr>(threshold.getValueAttr())
                              : DenseIntElementsAttr();
      if (!values || values.getNumElements() != 1 ||
          !values.getElementType().isSignlessInteger(64) ||
          !(*values.getValues<APInt>().begin()).isZero() ||
          user->getBlock() != output->getBlock() || !output->isBeforeInBlock(user))
        return failure();
      ScopedDiagnosticHandler diagnostics(getContext(), [](Diagnostic &) { return success(); });
      if (failed(validateHipOperation(user)))
        return failure();
      comparisons.push_back(user);
    }
    if (comparisons.empty())
      return failure();
    XIRBuilder builder(output, rewriter, state);
    int64_t reductionSize = inputType.getDimSize(axis.getInt());
    Operation *replacement;
    if (reductionSize >= 1 && reductionSize <= 256) {
      replacement = createRangeCorrectedIntegerReduction(widening.getInput(),
          resultType, axes, keep, scale.convertToFloat(), rewriter, builder, output.getLoc());
    } else {
      replacement = builder.create("xir.qlinear_eltwise", resultType,
        conversion.getInput(),
        {rewriter.getNamedAttr("op_type", rewriter.getStringAttr("REQUANTIZE")),
         rewriter.getNamedAttr("a_scale", rewriter.getF32ArrayAttr({1.0f})),
         rewriter.getNamedAttr("a_zero_point", rewriter.getI32ArrayAttr({0})),
         rewriter.getNamedAttr("y_scale", rewriter.getF32ArrayAttr({scale.convertToFloat()})),
         rewriter.getNamedAttr("y_zero_point", rewriter.getI32ArrayAttr({0})),
         rewriter.getNamedAttr("alpha", rewriter.getF32FloatAttr(0.01f)),
         rewriter.getNamedAttr("nonlinear", rewriter.getStringAttr("NONE"))}, output.getLoc());
    }
    if (auto names = output->getAttr("ResultNames"))
      replacement->setAttr("ResultNames", names);
    for (Operation *comparison : comparisons) {
      rewriter.setInsertionPoint(comparison);
      SmallVector<NamedAttribute> attributes{
          rewriter.getNamedAttr("op_type", rewriter.getStringAttr("GREATER")),
          rewriter.getNamedAttr("alpha", rewriter.getF32FloatAttr(0.01f)),
          rewriter.getNamedAttr("nonlinear", rewriter.getStringAttr("NONE"))};
      for (StringRef prefix : {StringRef("a"), StringRef("b"), StringRef("y")}) {
        attributes.push_back(rewriter.getNamedAttr((prefix + "_scale").str(), rewriter.getF32ArrayAttr({1.0f})));
        attributes.push_back(rewriter.getNamedAttr((prefix + "_zero_point").str(), rewriter.getI32ArrayAttr({0})));
      }
      auto zeroData = DenseElementsAttr::get(resultType,
          rewriter.getIntegerAttr(resultType.getElementType(), 0));
      auto *zero = builder.create("xir.const", resultType, {},
          {rewriter.getNamedAttr("value", zeroData)}, comparison->getLoc());
      auto *predicate = builder.create("xir.qlinear_eltwise", comparison->getResult(0).getType(),
          {replacement->getResult(0), zero->getResult(0)}, attributes, comparison->getLoc());
      if (auto names = comparison->getAttr("ResultNames"))
        predicate->setAttr("ResultNames", names);
      rewriter.replaceOp(comparison, predicate->getResults());
    }
    rewriter.replaceOp(output, replacement->getResults());
    return success();
  }

  ConversionState &state;
};

struct QuantizedHipLess : RewritePattern {
  QuantizedHipLess(MLIRContext *context, ConversionState &state)
      : RewritePattern("hip.less", 1, context), state(state) {}

  LogicalResult matchAndRewrite(Operation *operation,
                               PatternRewriter &rewriter) const override {
    ScopedDiagnosticHandler diagnostics(getContext(), [](Diagnostic &) { return success(); });
    if (operation->getNumOperands() != 4 || failed(validateHipOperation(operation)) ||
        !hasOnlyCanonicalAttributes(operation, {}))
      return failure();
    auto left = operation->getOperand(1).getDefiningOp<xmc::DequantizeLinearOp>();
    auto right = operation->getOperand(2).getDefiningOp<xmc::DequantizeLinearOp>();
    auto resultType = cast<RankedTensorType>(operation->getResult(0).getType());
    if (!left || !right || !isScalarQdq(left) || !isScalarQdq(right) ||
        !hasOnlyCanonicalAttributes(left, {"axis"}) || !hasOnlyCanonicalAttributes(right, {"axis"}) ||
        !resultType.getElementType().isUnsignedInteger(8))
      return failure();
    auto leftType = cast<RankedTensorType>(left.getX().getType());
    auto rightType = cast<RankedTensorType>(right.getX().getType());
    auto storage = dyn_cast<IntegerType>(leftType.getElementType());
    SmallVector<int64_t> broadcast;
    if (!storage || (storage.getWidth() != 8 && storage.getWidth() != 16) ||
        rightType.getElementType() != storage ||
        left.getType() != leftType.clone(rewriter.getF32Type()) ||
        right.getType() != rightType.clone(rewriter.getF32Type()) ||
        !OpTrait::util::getBroadcastedShape(leftType.getShape(), rightType.getShape(), broadcast) ||
        ArrayRef<int64_t>(broadcast) != resultType.getShape())
      return failure();
    SmallVector<NamedAttribute> attributes{
        rewriter.getNamedAttr("op_type", rewriter.getStringAttr("GREATER")),
        rewriter.getNamedAttr("y_scale", rewriter.getF32ArrayAttr({1.0f})),
        rewriter.getNamedAttr("y_zero_point", rewriter.getI32ArrayAttr({0})),
        rewriter.getNamedAttr("alpha", rewriter.getF32FloatAttr(0.01f)),
        rewriter.getNamedAttr("nonlinear", rewriter.getStringAttr("NONE"))};
    for (auto [prefix, input] : SmallVector<std::pair<StringRef, xmc::DequantizeLinearOp>>{
             {"a", right}, {"b", left}}) {
      auto scale = dyn_cast<DenseFPElementsAttr>(input.getXScale().getDefiningOp<xmc::ConstOp>().getValueAttr());
      auto zero = dyn_cast<DenseIntElementsAttr>(input.getXZeroPoint().getDefiningOp<xmc::ConstOp>().getValueAttr());
      if (!scale || !zero || !scale.getElementType().isF32() || zero.getElementType() != storage)
        return failure();
      APFloat scaleValue = *scale.getValues<APFloat>().begin();
      if (!scaleValue.isNormal() || scaleValue.isNegative() ||
          !std::isfinite(scaleValue.convertToFloat() * ((1 << storage.getWidth()) - 1)))
        return failure();
      APInt zeroValue = *zero.getValues<APInt>().begin();
      int32_t zeroPoint = storage.isUnsigned() ? zeroValue.getZExtValue() : zeroValue.getSExtValue();
      attributes.push_back(rewriter.getNamedAttr((prefix + "_scale").str(), rewriter.getF32ArrayAttr({scaleValue.convertToFloat()})));
      attributes.push_back(rewriter.getNamedAttr((prefix + "_zero_point").str(), rewriter.getI32ArrayAttr({zeroPoint})));
    }
    XIRBuilder builder(operation, rewriter, state);
    auto *replacement = builder.create("xir.qlinear_eltwise", resultType,
        {right.getX(), left.getX()}, attributes, operation->getLoc());
    if (auto names = operation->getAttr("ResultNames"))
      replacement->setAttr("ResultNames", names);
    rewriter.replaceOp(operation, replacement->getResults());
    return success();
  }

  ConversionState &state;
};

struct ProvenBooleanAnd : RewritePattern {
  ProvenBooleanAnd(MLIRContext *context, ConversionState &state)
      : RewritePattern("hip.and", 1, context), state(state) {}

  LogicalResult matchAndRewrite(Operation *operation,
                               PatternRewriter &rewriter) const override {
    ScopedDiagnosticHandler diagnostics(getContext(), [](Diagnostic &) { return success(); });
    if (operation->getNumOperands() != 4 || failed(validateHipOperation(operation)) ||
        !hasOnlyCanonicalAttributes(operation, {}))
      return failure();
    auto isBoolean = [&](Value value) {
      while (Operation *producer = value.getDefiningOp()) {
        if (!isa<xmc::ReshapeOp, xmc::TransposeOp>(producer))
          break;
        if (producer->getNumOperands() != 1 ||
            (isa<xmc::ReshapeOp>(producer) && !hasOnlyCanonicalAttributes(producer, {"shape"})) ||
            (isa<xmc::TransposeOp>(producer) && !hasOnlyCanonicalAttributes(producer, {"perms"})))
          return false;
        auto sourceType = dyn_cast<RankedTensorType>(producer->getOperand(0).getType());
        auto outputType = dyn_cast<RankedTensorType>(value.getType());
        if (!sourceType || !outputType || !sourceType.hasStaticShape() || !outputType.hasStaticShape() ||
            sourceType.getEncoding() || outputType.getEncoding() ||
            !sourceType.getElementType().isUnsignedInteger(8) ||
            sourceType.getElementType() != outputType.getElementType() ||
            sourceType.getNumElements() != outputType.getNumElements())
          return false;
        value = producer->getOperand(0);
      }
      auto compare = value.getDefiningOp<xmc::QLinearEltwiseOp>();
      return compare && hasOnlyCanonicalAttributes(compare,
          {"op_type", "alpha", "nonlinear", "a_scale", "a_zero_point", "b_scale", "b_zero_point", "y_scale", "y_zero_point"}) &&
             compare.getOpType() == "GREATER" && compare.getNonlinear() == "NONE" &&
             compare.getYScaleAttr() == rewriter.getF32ArrayAttr({1.0f}) &&
             compare.getYZeroPointAttr() == rewriter.getI32ArrayAttr({0});
    };
    Value left = operation->getOperand(1);
    Value right = operation->getOperand(2);
    auto resultType = cast<RankedTensorType>(operation->getResult(0).getType());
    auto leftType = cast<RankedTensorType>(left.getType());
    auto rightType = cast<RankedTensorType>(right.getType());
    SmallVector<int64_t> broadcast;
    if (!leftType.getElementType().isUnsignedInteger(8) ||
        !rightType.getElementType().isUnsignedInteger(8) ||
        !resultType.getElementType().isUnsignedInteger(8) ||
        !isBoolean(left) || !isBoolean(right) ||
        !OpTrait::util::getBroadcastedShape(leftType.getShape(), rightType.getShape(), broadcast) ||
        ArrayRef<int64_t>(broadcast) != resultType.getShape())
      return failure();
    SmallVector<NamedAttribute> attributes{
        rewriter.getNamedAttr("op_type", rewriter.getStringAttr("MUL")),
        rewriter.getNamedAttr("alpha", rewriter.getF32FloatAttr(0.01f)),
        rewriter.getNamedAttr("nonlinear", rewriter.getStringAttr("NONE"))};
    for (StringRef prefix : {StringRef("a"), StringRef("b"), StringRef("y")}) {
      attributes.push_back(rewriter.getNamedAttr((prefix + "_scale").str(), rewriter.getF32ArrayAttr({1.0f})));
      attributes.push_back(rewriter.getNamedAttr((prefix + "_zero_point").str(), rewriter.getI32ArrayAttr({0})));
    }
    XIRBuilder builder(operation, rewriter, state);
    auto *replacement = builder.create("xir.qlinear_eltwise", resultType,
        {left, right}, attributes, operation->getLoc());
    if (auto names = operation->getAttr("ResultNames"))
      replacement->setAttr("ResultNames", names);
    rewriter.replaceOp(operation, replacement->getResults());
    return success();
  }

  ConversionState &state;
};

struct QuantizedNativeChannelMean : OpRewritePattern<xmc::QuantizeLinearOp> {
  QuantizedNativeChannelMean(MLIRContext *context, ConversionState &state)
      : OpRewritePattern(context), state(state) {}

  LogicalResult matchAndRewrite(xmc::QuantizeLinearOp output,
                               PatternRewriter &rewriter) const override {
    auto mean = output.getX().getDefiningOp<xmc::ReduceMeanOp>();
    if (!mean || !mean->hasOneUse() ||
        !hasOnlyCanonicalAttributes(mean, {"axis", "keep_dims"}) ||
        !isScalarQdq(output) || output.getSaturate() != 1 ||
        !hasOnlyCanonicalAttributes(output, {"axis", "saturate"}) ||
        mean->getAttrOfType<ArrayAttr>("axis") != rewriter.getI32ArrayAttr({1}) ||
        mean->getAttrOfType<BoolAttr>("keep_dims") != rewriter.getBoolAttr(true))
      return failure();
    auto input = mean->getOperand(0).getDefiningOp<xmc::DequantizeLinearOp>();
    if (!input || !isScalarQdq(input) || !hasOnlyCanonicalAttributes(input, {"axis"}))
      return failure();
    auto transpose = input.getX().getDefiningOp<xmc::TransposeOp>();
    if (!transpose)
      return failure();
    auto permutation = permutationOf(transpose);
    if (failed(permutation) || *permutation != ArrayRef<int32_t>({0, 3, 1, 2}))
      return failure();
    auto inputType = cast<RankedTensorType>(input.getX().getType());
    auto resultType = cast<RankedTensorType>(output.getType());
    auto storage = dyn_cast<IntegerType>(resultType.getElementType());
    if (!storage || storage != inputType.getElementType() ||
        (storage.getWidth() != 8 && storage.getWidth() != 16) ||
        input.getType() != inputType.clone(rewriter.getF32Type()) ||
        resultType.getRank() != 4 || resultType.getDimSize(1) != 1 ||
        mean.getType() != resultType.clone(rewriter.getF32Type()) ||
        resultType.getDimSize(0) != inputType.getDimSize(0) ||
        resultType.getDimSize(2) != inputType.getDimSize(2) ||
        resultType.getDimSize(3) != inputType.getDimSize(3))
      return failure();
    SmallVector<NamedAttribute> attributes{
        rewriter.getNamedAttr("axis", mean->getAttr("axis")),
        rewriter.getNamedAttr("keep_dims", mean->getAttr("keep_dims"))};
    for (auto [prefix, operation] : SmallVector<std::pair<StringRef, Operation *>>{
             {"x", input}, {"y", output}}) {
      auto scale = dyn_cast<DenseFPElementsAttr>(operation->getOperand(1).getDefiningOp<xmc::ConstOp>().getValueAttr());
      auto zero = dyn_cast<DenseIntElementsAttr>(operation->getOperand(2).getDefiningOp<xmc::ConstOp>().getValueAttr());
      if (!scale || !zero || !scale.getElementType().isF32() || zero.getElementType() != storage)
        return failure();
      APFloat scaleValue = *scale.getValues<APFloat>().begin();
      if (!scaleValue.isNormal() || scaleValue.isNegative() ||
          !std::isfinite(scaleValue.convertToFloat() * ((1 << storage.getWidth()) - 1)))
        return failure();
      APInt zeroValue = *zero.getValues<APInt>().begin();
      int32_t zeroPoint = storage.isUnsigned() ? zeroValue.getZExtValue() : zeroValue.getSExtValue();
      attributes.push_back(rewriter.getNamedAttr((prefix + "_scale").str(), rewriter.getF32ArrayAttr({scaleValue.convertToFloat()})));
      attributes.push_back(rewriter.getNamedAttr((prefix + "_zero_point").str(), rewriter.getI32ArrayAttr({zeroPoint})));
    }
    XIRBuilder builder(output, rewriter, state);
    auto *replacement = builder.create("xir.qlinear_reduction_mean", resultType,
        input.getX(), attributes, mean.getLoc());
    if (auto names = output->getAttr("ResultNames"))
      replacement->setAttr("ResultNames", names);
    rewriter.replaceOp(output, replacement->getResults());
    return success();
  }

  ConversionState &state;
};

struct IntegerExpandConcat : OpRewritePattern<xmc::ExpandOp> {
  IntegerExpandConcat(MLIRContext *context, ConversionState &state)
      : OpRewritePattern(context), state(state) {}

  LogicalResult matchAndRewrite(xmc::ExpandOp expand,
                               PatternRewriter &rewriter) const override {
    if (!hasOnlyCanonicalAttributes(expand, {}) || expand->getNumOperands() != 2)
      return failure();
    auto inputType = dyn_cast<RankedTensorType>(expand->getOperand(0).getType());
    auto resultType = dyn_cast<RankedTensorType>(expand.getType());
    if (!inputType || !resultType || !inputType.hasStaticShape() ||
        !resultType.hasStaticShape() || inputType.getEncoding() || resultType.getEncoding() ||
        inputType.getRank() < 1 || inputType.getRank() > 4 ||
        inputType.getRank() != resultType.getRank() ||
        inputType.getElementType() != resultType.getElementType())
      return failure();
    auto storage = dyn_cast<IntegerType>(inputType.getElementType());
    auto shape = expand->getOperand(1).getDefiningOp<xmc::ConstOp>();
    auto requested = shape ? dyn_cast<DenseIntElementsAttr>(shape.getValueAttr()) : DenseIntElementsAttr{};
    if (!storage || (storage.getWidth() != 8 && storage.getWidth() != 16 && storage.getWidth() != 32) ||
        !requested || requested.getType().getRank() != 1 ||
        !requested.getElementType().isSignlessInteger(64) ||
        requested.getNumElements() != inputType.getRank())
      return failure();
    int64_t copies = 1;
    for (auto [axis, extent] : llvm::enumerate(requested.getValues<APInt>())) {
      int64_t inputExtent = inputType.getDimSize(axis);
      int64_t outputExtent = resultType.getDimSize(axis);
      int64_t target = extent.getSExtValue();
      if (inputExtent <= 0 || target <= 0 || outputExtent <= 0 ||
          outputExtent > std::numeric_limits<int32_t>::max() ||
          (inputExtent != target && inputExtent != 1 && target != 1) ||
          outputExtent != std::max(inputExtent, target))
        return failure();
      if (outputExtent != inputExtent) {
        if (outputExtent > 6 || copies > 64 / outputExtent)
          return failure();
        copies *= outputExtent;
      }
    }
    if (copies == 1)
      return failure();
    XIRBuilder builder(expand, rewriter, state);
    Value value = expand->getOperand(0);
    SmallVector<int64_t> currentShape(inputType.getShape());
    for (int64_t axis = 0; axis < inputType.getRank(); ++axis) {
      int64_t extent = resultType.getDimSize(axis);
      if (currentShape[axis] == extent)
        continue;
      currentShape[axis] = extent;
      SmallVector<Value> inputs(extent, value);
      value = builder.create("xir.concat", inputType.clone(currentShape), inputs,
          {rewriter.getNamedAttr("axis", rewriter.getIntegerAttr(
              IntegerType::get(getContext(), 64, IntegerType::Signed), axis))}, expand.getLoc())->getResult(0);
    }
    if (auto names = expand->getAttr("ResultNames"))
      value.getDefiningOp()->setAttr("ResultNames", names);
    rewriter.replaceOp(expand, value);
    return success();
  }

  ConversionState &state;
};

struct LosslessIndexCast : OpRewritePattern<xmc::CastOp> {
  LosslessIndexCast(MLIRContext *context, ConversionState &state)
      : OpRewritePattern(context), state(state) {}

  LogicalResult matchAndRewrite(xmc::CastOp output,
                               PatternRewriter &rewriter) const override {
    auto input = output->getOperand(0).getDefiningOp<xmc::CastOp>();
    if (!input || !hasOnlyCanonicalAttributes(input, {"data_type"}) ||
        !hasOnlyCanonicalAttributes(output, {"data_type"}))
      return failure();
    auto sourceType = dyn_cast<RankedTensorType>(input->getOperand(0).getType());
    auto intermediateType = dyn_cast<RankedTensorType>(input.getType());
    auto resultType = dyn_cast<RankedTensorType>(output.getType());
    if (!sourceType || !intermediateType || !resultType ||
        !sourceType.hasStaticShape() || sourceType.getEncoding() ||
        intermediateType.getEncoding() || resultType.getEncoding() ||
        sourceType.getShape() != intermediateType.getShape() ||
        sourceType.getShape() != resultType.getShape() ||
        !sourceType.getElementType().isUnsignedInteger(16) ||
        !intermediateType.getElementType().isSignlessInteger(64) ||
        (!resultType.getElementType().isSignlessInteger(32) &&
         !resultType.getElementType().isF32()) ||
        input.getDataType() != "i64" ||
        output.getDataType() != (resultType.getElementType().isF32() ? "f32" : "i32"))
      return failure();
    XIRBuilder builder(output, rewriter, state);
    Operation *replacement;
    if (resultType.getElementType().isF32()) {
      auto scaleType = RankedTensorType::get({}, rewriter.getF32Type());
      auto zeroType = RankedTensorType::get({}, sourceType.getElementType());
      auto *scale = builder.create("xir.const", scaleType, {},
          {rewriter.getNamedAttr("value", DenseElementsAttr::get(scaleType, 1.0f))}, output.getLoc());
      auto *zero = builder.create("xir.const", zeroType, {},
          {rewriter.getNamedAttr("value", DenseElementsAttr::get(zeroType, rewriter.getIntegerAttr(sourceType.getElementType(), 0)))}, output.getLoc());
      replacement = builder.create("xir.dequantize_linear", resultType,
          ValueRange{input->getOperand(0), scale->getResult(0), zero->getResult(0)},
          {rewriter.getNamedAttr("axis", rewriter.getIntegerAttr(IntegerType::get(getContext(), 64, IntegerType::Signed), 1))}, output.getLoc());
    } else {
      auto scale = rewriter.getF32ArrayAttr({1.0f});
      auto zero = rewriter.getI32ArrayAttr({0});
      replacement = builder.create("xir.qlinear_eltwise", resultType, input->getOperand(0),
          {rewriter.getNamedAttr("op_type", rewriter.getStringAttr("REQUANTIZE")),
           rewriter.getNamedAttr("a_scale", scale), rewriter.getNamedAttr("a_zero_point", zero),
           rewriter.getNamedAttr("b_scale", scale), rewriter.getNamedAttr("b_zero_point", zero),
           rewriter.getNamedAttr("y_scale", scale), rewriter.getNamedAttr("y_zero_point", zero),
           rewriter.getNamedAttr("alpha", rewriter.getF32FloatAttr(0.01f)),
           rewriter.getNamedAttr("nonlinear", rewriter.getStringAttr("NONE"))}, output.getLoc());
    }
    if (auto names = output->getAttr("ResultNames"))
      replacement->setAttr("ResultNames", names);
    rewriter.replaceOp(output, replacement->getResults());
    return success();
  }

  ConversionState &state;
};

struct GatherExtendedIndices : OpRewritePattern<hip::GatherElementsOp> {
  GatherExtendedIndices(MLIRContext *context, ConversionState &state)
      : OpRewritePattern(context), state(state) {}

  LogicalResult matchAndRewrite(hip::GatherElementsOp operation,
                               PatternRewriter &rewriter) const override {
    ScopedDiagnosticHandler diagnostics(operation.getContext(),
                                        [](Diagnostic &) { return success(); });
    if (failed(validateHipOperation(operation)) ||
        !hasOnlyCanonicalAttributes(operation, {"axis"}) ||
        operation->getNumOperands() != 4)
      return failure();
    Value indices = operation->getOperand(2);
    auto extendedType = dyn_cast<RankedTensorType>(indices.getType());
    Value compactIndices;
    bool boundedArgmax = false;
    if (auto cast = indices.getDefiningOp<xmc::CastOp>()) {
      if (!hasOnlyCanonicalAttributes(cast, {"data_type"}) || cast.getDataType() != "i64")
        return failure();
      compactIndices = cast->getOperand(0);
    } else if (auto argmax = indices.getDefiningOp<xmc::QLinearArgMaxOp>()) {
      if (!hasOnlyCanonicalAttributes(argmax,
              {"axis", "x_scale", "x_zero_point", "y_scale", "y_zero_point"}) ||
          argmax->getNumOperands() != 1)
        return failure();
      auto inputType = dyn_cast<RankedTensorType>(argmax->getOperand(0).getType());
      auto axis = argmax->getAttrOfType<IntegerAttr>("axis");
      auto scales = argmax->getAttrOfType<ArrayAttr>("y_scale");
      auto zeros = argmax->getAttrOfType<ArrayAttr>("y_zero_point");
      auto scale = scales && scales.size() == 1 ? dyn_cast<FloatAttr>(scales[0]) : FloatAttr();
      auto zero = zeros && zeros.size() == 1 ? dyn_cast<IntegerAttr>(zeros[0]) : IntegerAttr();
      if (!inputType || !inputType.hasStaticShape() || inputType.getEncoding() ||
          !extendedType || !axis || axis.getInt() < 0 || axis.getInt() >= inputType.getRank() ||
          !scale || scale.getValueAsDouble() != 1.0 || !zero || zero.getInt() != 0 ||
          inputType.getDimSize(axis.getInt()) <= 0 ||
          inputType.getDimSize(axis.getInt()) > (int64_t{1} << 24))
        return failure();
      SmallVector<int64_t> shape(inputType.getShape());
      shape[axis.getInt()] = 1;
      if (ArrayRef<int64_t>(shape) != extendedType.getShape())
        return failure();
      boundedArgmax = true;
    } else {
      return failure();
    }
    auto indexType = boundedArgmax ? extendedType.clone(rewriter.getI32Type()) :
        dyn_cast<RankedTensorType>(compactIndices.getType());
    auto dataType = cast<RankedTensorType>(operation->getOperand(1).getType());
    auto resultType = cast<RankedTensorType>(operation->getResult(0).getType());
    auto axisAttr = operation->getAttrOfType<IntegerAttr>("axis");
    if (!indexType || !extendedType || !indexType.hasStaticShape() ||
        indexType.getEncoding() || extendedType.getEncoding() ||
        (!boundedArgmax && !indexType.getElementType().isUnsignedInteger(16)) ||
        !extendedType.getElementType().isSignlessInteger(64) ||
        indexType.getShape() != extendedType.getShape() ||
        indexType.getRank() != dataType.getRank() ||
        indexType.getShape() != resultType.getShape() ||
        dataType.getElementType() != resultType.getElementType() || !axisAttr)
      return failure();
    int64_t axis = axisAttr.getInt();
    if (axis < 0)
      axis += dataType.getRank();
    if (axis < 0 || axis >= dataType.getRank())
      return failure();
    for (int64_t dimension = 0; dimension < dataType.getRank(); ++dimension)
      if (dimension != axis && indexType.getDimSize(dimension) > dataType.getDimSize(dimension))
        return failure();
    XIRBuilder builder(operation, rewriter, state);
    if (boundedArgmax) {
      auto *narrowed = builder.create("xir.qlinear_eltwise", indexType, indices,
          {rewriter.getNamedAttr("op_type", rewriter.getStringAttr("REQUANTIZE")),
           rewriter.getNamedAttr("a_scale", rewriter.getF32ArrayAttr({1.0f})),
           rewriter.getNamedAttr("a_zero_point", rewriter.getI32ArrayAttr({0})),
           rewriter.getNamedAttr("y_scale", rewriter.getF32ArrayAttr({1.0f})),
           rewriter.getNamedAttr("y_zero_point", rewriter.getI32ArrayAttr({0})),
           rewriter.getNamedAttr("alpha", rewriter.getF32FloatAttr(0.01)),
           rewriter.getNamedAttr("nonlinear", rewriter.getStringAttr("NONE"))}, operation.getLoc());
      compactIndices = narrowed->getResult(0);
    }
    auto *replacement = builder.create("xir.gather_elements", resultType,
        ValueRange{operation->getOperand(1), compactIndices},
        {rewriter.getNamedAttr("axis", rewriter.getIntegerAttr(
            IntegerType::get(getContext(), 64, IntegerType::Signed), axis))}, operation.getLoc());
    if (auto names = operation->getAttr("ResultNames"))
      replacement->setAttr("ResultNames", names);
    rewriter.replaceOp(operation, replacement->getResults());
    return success();
  }

  ConversionState &state;
};

struct QuantizedTopK : OpRewritePattern<hip::TopKOp> {
  QuantizedTopK(MLIRContext *context, ConversionState &state)
      : OpRewritePattern<hip::TopKOp>(context), state(state) {}

  LogicalResult matchAndRewrite(hip::TopKOp operation,
                               PatternRewriter &rewriter) const override {
    ScopedDiagnosticHandler diagnostics(operation.getContext(),
                                        [](Diagnostic &) { return success(); });
    auto function = operation->getParentOfType<func::FuncOp>();
    auto destination = dyn_cast<DestinationStyleOpInterface>(operation.getOperation());
    if (!function || function.getNumArguments() == 0 || !destination ||
        operation->getNumOperands() != 5 || operation->getNumResults() != 2 ||
        destination.getNumDpsInits() != 2 ||
        operation->getOperand(0) != function.getArgument(0) ||
        !hasOnlyCanonicalAttributes(operation, {"axis", "largest", "sorted"}))
      return failure();
    for (Value operand : operation->getOperands().drop_front())
      if (failed(checkTensor(operation, operand.getType())))
        return failure();
    for (unsigned index = 0; index < 2; ++index) {
      Value initial = destination.getDpsInits()[index];
      if (!initial.getDefiningOp<tensor::EmptyOp>() ||
          initial.getType() != operation->getResult(index).getType())
        return failure();
    }
    auto input = operation->getOperand(1).getDefiningOp<xmc::DequantizeLinearOp>();
    auto count = operation->getOperand(2).getDefiningOp<xmc::ConstOp>();
    auto countValue = count ? dyn_cast<DenseIntElementsAttr>(count.getValueAttr())
                            : DenseIntElementsAttr{};
    auto axisAttr = operation->getAttrOfType<IntegerAttr>("axis");
    auto largest = operation->getAttrOfType<BoolAttr>("largest");
    auto sorted = operation->getAttrOfType<BoolAttr>("sorted");
    if (!input || !isScalarQdq(input) ||
        !hasOnlyCanonicalAttributes(input, {"axis"}) || !countValue ||
        countValue.getNumElements() != 1 || !countValue.getElementType().isSignlessInteger(64) ||
        !axisAttr || !largest || !sorted || !largest.getValue() || !sorted.getValue())
      return failure();
    auto inputType = cast<RankedTensorType>(input.getX().getType());
    auto valuesType = dyn_cast<RankedTensorType>(operation->getResult(0).getType());
    auto indicesType = dyn_cast<RankedTensorType>(operation->getResult(1).getType());
    if (!valuesType || !indicesType || !inputType.getElementType().isUnsignedInteger(16) ||
        inputType.getRank() < 1 || inputType.getRank() > 4 ||
        input.getType() != inputType.clone(rewriter.getF32Type()) ||
        !valuesType.getElementType().isF32() ||
        !indicesType.getElementType().isSignlessInteger(64) ||
        valuesType.getShape() != indicesType.getShape())
      return failure();
    int64_t axis = axisAttr.getInt();
    if (axis < 0)
      axis += inputType.getRank();
    int64_t selectedCount = (*countValue.getValues<APInt>().begin()).getSExtValue();
    if (axis < 0 || axis >= inputType.getRank() || selectedCount < 1 ||
        selectedCount > inputType.getDimSize(axis) || inputType.getDimSize(axis) > 65536 ||
        llvm::any_of(inputType.getShape(), [](int64_t extent) {
          return extent > std::numeric_limits<int32_t>::max() / 2;
        }))
      return failure();
    SmallVector<int64_t> expected(inputType.getShape());
    expected[axis] = selectedCount;
    if (valuesType.getShape() != ArrayRef<int64_t>(expected))
      return failure();
    auto scale = dyn_cast<DenseFPElementsAttr>(input->getOperand(1)
        .getDefiningOp<xmc::ConstOp>().getValueAttr());
    auto zero = dyn_cast<DenseIntElementsAttr>(input->getOperand(2)
        .getDefiningOp<xmc::ConstOp>().getValueAttr());
    if (!scale || !zero || !scale.getElementType().isF32() ||
        zero.getElementType() != inputType.getElementType())
      return failure();
    APFloat scaleValue = *scale.getValues<APFloat>().begin();
    if (!scaleValue.isNormal() || scaleValue.isNegative() ||
        !std::isfinite(scaleValue.convertToFloat() * 65535.0f))
      return failure();
    int32_t zeroPoint = (*zero.getValues<APInt>().begin()).getZExtValue();
    XIRBuilder builder(operation, rewriter, state);
    auto reshape = [&](Value value, ArrayRef<int64_t> shape) {
      SmallVector<int32_t> extents(shape.begin(), shape.end());
      auto type = cast<RankedTensorType>(value.getType()).clone(shape);
      return builder.create("xir.reshape", type, value,
          {rewriter.getNamedAttr("shape", rewriter.getI32ArrayAttr(extents))}, operation.getLoc())->getResult(0);
    };
    int64_t padding = std::max<int64_t>(0, 3 - inputType.getRank());
    SmallVector<int64_t> shape(padding, 1);
    llvm::append_range(shape, inputType.getShape());
    Value prepared = padding ? reshape(input.getX(), shape) : input.getX();
    axis += padding;
    int64_t rank = shape.size();
    SmallVector<int32_t> permutation;
    for (int64_t dimension = 0; dimension < rank; ++dimension)
      permutation.push_back(dimension);
    std::swap(permutation[axis], permutation.back());
    if (axis != rank - 1) {
      prepared = builder.transpose(prepared, permutation, operation.getLoc());
      std::swap(shape[axis], shape.back());
    }
    shape[0] *= 2;
    shape.back() = selectedCount;
    auto packedType = RankedTensorType::get(shape, inputType.getElementType());
    auto scaleAttr = rewriter.getF32ArrayAttr({scaleValue.convertToFloat()});
    auto zeroAttr = rewriter.getI32ArrayAttr({zeroPoint});
    auto *packed = builder.create("xir.qlinear_topk", packedType, prepared,
        {rewriter.getNamedAttr("k", rewriter.getI32IntegerAttr(selectedCount)),
         rewriter.getNamedAttr("axis", rewriter.getI32IntegerAttr(rank - 1)),
         rewriter.getNamedAttr("largest", rewriter.getBoolAttr(true)),
         rewriter.getNamedAttr("sorted", rewriter.getBoolAttr(true)),
         rewriter.getNamedAttr("x_scale", scaleAttr), rewriter.getNamedAttr("x_zero_point", zeroAttr),
         rewriter.getNamedAttr("y_scale", scaleAttr), rewriter.getNamedAttr("y_zero_point", zeroAttr)}, operation.getLoc());
    packed->removeAttr("ResultNames");
    SmallVector<Value> slices;
    for (int64_t part = 0; part < 2; ++part) {
      SmallVector<int32_t> begin(rank, 0), end(shape.begin(), shape.end()), strides(rank, 1);
      begin[0] = part * shape[0] / 2;
      end[0] = (part + 1) * shape[0] / 2;
      auto sliceShape = shape;
      sliceShape[0] /= 2;
      Value sliced = builder.create("xir.strided_slice", packedType.clone(sliceShape), packed->getResult(0),
          {rewriter.getNamedAttr("begin", rewriter.getI32ArrayAttr(begin)),
           rewriter.getNamedAttr("end", rewriter.getI32ArrayAttr(end)),
           rewriter.getNamedAttr("strides", rewriter.getI32ArrayAttr(strides))}, operation.getLoc())->getResult(0);
      sliced.getDefiningOp()->removeAttr("ResultNames");
      if (axis != rank - 1) {
        sliced = builder.transpose(sliced, permutation, operation.getLoc());
        sliced.getDefiningOp()->removeAttr("ResultNames");
      }
      if (padding) {
        sliced = reshape(sliced, expected);
        sliced.getDefiningOp()->removeAttr("ResultNames");
      }
      slices.push_back(sliced);
    }
    auto *values = builder.create("xir.dequantize_linear", valuesType,
        ValueRange{slices[0], input->getOperand(1), input->getOperand(2)},
        {rewriter.getNamedAttr("axis", input->getAttr("axis"))}, operation.getLoc());
    auto *indices = builder.create("xir.cast", indicesType, slices[1],
        {rewriter.getNamedAttr("data_type", rewriter.getStringAttr("i64"))}, operation.getLoc());
    values->removeAttr("ResultNames");
    indices->removeAttr("ResultNames");
    if (auto names = operation->getAttrOfType<ArrayAttr>("ResultNames"))
      if (names.size() == 2) {
        values->setAttr("ResultNames", rewriter.getArrayAttr({names[0]}));
        indices->setAttr("ResultNames", rewriter.getArrayAttr({names[1]}));
      }
    rewriter.replaceOp(operation, ValueRange{values->getResult(0), indices->getResult(0)});
    return success();
  }

  ConversionState &state;
};

struct QuantizedHipGridSample : OpRewritePattern<xmc::QuantizeLinearOp> {
  QuantizedHipGridSample(MLIRContext *context, ConversionState &state)
      : OpRewritePattern(context), state(state) {}

  LogicalResult matchAndRewrite(xmc::QuantizeLinearOp output,
                               PatternRewriter &rewriter) const override {
    Operation *sample = output.getX().getDefiningOp();
    if (!sample || sample->getName().getStringRef() != "hip.grid_sample" ||
        sample->getNumOperands() != 4 || !sample->hasOneUse() ||
        !hasOnlyCanonicalAttributes(sample, {"mode", "padding_mode", "align_corners"}) ||
        !isScalarQdq(output) || output.getSaturate() != 1 ||
        !hasOnlyCanonicalAttributes(output, {"axis", "saturate"}))
      return failure();
    ScopedDiagnosticHandler diagnostics(getContext(), [](Diagnostic &) { return success(); });
    if (failed(validateHipOperation(sample)))
      return failure();
    auto input = sample->getOperand(1).getDefiningOp<xmc::DequantizeLinearOp>();
    auto grid = sample->getOperand(2).getDefiningOp<xmc::DequantizeLinearOp>();
    if (!input || !grid || !isScalarQdq(input) || !isScalarQdq(grid) ||
        !hasOnlyCanonicalAttributes(input, {"axis"}) || !hasOnlyCanonicalAttributes(grid, {"axis"}))
      return failure();
    auto inputType = cast<RankedTensorType>(input.getX().getType());
    auto gridType = cast<RankedTensorType>(grid.getX().getType());
    auto resultType = cast<RankedTensorType>(output.getType());
    auto storage = dyn_cast<IntegerType>(resultType.getElementType());
    auto gridStorage = dyn_cast<IntegerType>(gridType.getElementType());
    if (!storage || !gridStorage || inputType.getElementType() != storage ||
        (storage.getWidth() != 8 && storage.getWidth() != 16) ||
        (gridStorage.getWidth() != 8 && gridStorage.getWidth() != 16) ||
        inputType.getRank() != 4 || gridType.getRank() != 4 || resultType.getRank() != 4 ||
        input.getType() != inputType.clone(rewriter.getF32Type()) ||
        grid.getType() != gridType.clone(rewriter.getF32Type()) ||
        sample->getResult(0).getType() != resultType.clone(rewriter.getF32Type()) ||
        gridType.getDimSize(0) != inputType.getDimSize(0) || gridType.getDimSize(3) != 2 ||
        resultType.getDimSize(0) != inputType.getDimSize(0) ||
        resultType.getDimSize(1) != inputType.getDimSize(1) ||
        resultType.getDimSize(2) != gridType.getDimSize(1) ||
        resultType.getDimSize(3) != gridType.getDimSize(2))
      return failure();
    auto mode = sample->getAttrOfType<IntegerAttr>("mode");
    auto padding = sample->getAttrOfType<IntegerAttr>("padding_mode");
    auto align = sample->getAttrOfType<IntegerAttr>("align_corners");
    if (!mode || !padding || !align || mode.getInt() < 0 || mode.getInt() > 1 ||
        padding.getInt() < 0 || padding.getInt() > 2 || align.getInt() < 0 || align.getInt() > 1)
      return failure();
    static constexpr StringRef paddingModes[] = {"zeros", "border", "reflection"};
    SmallVector<NamedAttribute> attributes{
        rewriter.getNamedAttr("mode", rewriter.getStringAttr(mode.getInt() == 0 ? "nearest" : "bilinear")),
        rewriter.getNamedAttr("padding_mode", rewriter.getStringAttr(paddingModes[padding.getInt()])),
        rewriter.getNamedAttr("align_corners", rewriter.getI32IntegerAttr(align.getInt()))};
    for (auto [prefix, operation] : SmallVector<std::pair<StringRef, Operation *>>{
             {"x", input}, {"w", grid}, {"y", output}}) {
      auto scale = dyn_cast<DenseFPElementsAttr>(operation->getOperand(1).getDefiningOp<xmc::ConstOp>().getValueAttr());
      auto zero = dyn_cast<DenseIntElementsAttr>(operation->getOperand(2).getDefiningOp<xmc::ConstOp>().getValueAttr());
      auto element = prefix == "w" ? gridStorage : storage;
      if (!scale || !zero || !scale.getElementType().isF32() || zero.getElementType() != element)
        return failure();
      APFloat scaleValue = *scale.getValues<APFloat>().begin();
      if (!scaleValue.isNormal() || scaleValue.isNegative() ||
          !std::isfinite(scaleValue.convertToFloat() * ((1 << element.getWidth()) - 1)))
        return failure();
      APInt zeroValue = *zero.getValues<APInt>().begin();
      int32_t zeroPoint = element.isUnsigned() ? zeroValue.getZExtValue() : zeroValue.getSExtValue();
      attributes.push_back(rewriter.getNamedAttr((prefix + "_scale").str(), rewriter.getF32ArrayAttr({scaleValue.convertToFloat()})));
      attributes.push_back(rewriter.getNamedAttr((prefix + "_zero_point").str(), rewriter.getI32ArrayAttr({zeroPoint})));
    }
    XIRBuilder builder(output, rewriter, state);
    Value transposed = builder.transpose(input.getX(), {0, 2, 3, 1}, sample->getLoc());
    auto nativeType = resultType.clone({resultType.getDimSize(0), resultType.getDimSize(2),
                                        resultType.getDimSize(3), resultType.getDimSize(1)});
    auto *sampled = builder.create("xir.qlinear_grid_sample", nativeType,
        {transposed, grid.getX()}, attributes, sample->getLoc());
    propagateTransposeResultNames(output.getResult(), sampled, {0, 2, 3, 1});
    Value restored = builder.transpose(sampled->getResult(0), {0, 3, 1, 2}, output.getLoc());
    if (auto names = output->getAttr("ResultNames"))
      restored.getDefiningOp()->setAttr("ResultNames", names);
    rewriter.replaceOp(output, restored);
    return success();
  }

  ConversionState &state;
};

struct ConstantReciprocalPointwise : OpRewritePattern<xmc::MulOp> {
  ConstantReciprocalPointwise(MLIRContext *context, ConversionState &state)
      : OpRewritePattern(context), state(state) {}

  LogicalResult matchAndRewrite(xmc::MulOp multiply,
                               PatternRewriter &rewriter) const override {
    if (!multiply->hasOneUse() || !hasOnlyCanonicalAttributes(multiply, {}))
      return failure();
    auto output = dyn_cast<xmc::QuantizeLinearOp>(*multiply->user_begin());
    xmc::DequantizeLinearOp input;
    xmc::ReciprocalOp reciprocal;
    for (unsigned index = 0; index < 2; ++index) {
      input = multiply->getOperand(index).getDefiningOp<xmc::DequantizeLinearOp>();
      reciprocal = multiply->getOperand(1 - index).getDefiningOp<xmc::ReciprocalOp>();
      if (input && reciprocal)
        break;
    }
    auto denominator = reciprocal ? reciprocal->getOperand(0).getDefiningOp<xmc::DequantizeLinearOp>()
                                  : xmc::DequantizeLinearOp();
    if (!input || !reciprocal || !denominator || !output ||
        !isScalarQdq(input) || !isScalarQdq(denominator) || !isScalarQdq(output) ||
        output.getSaturate() != 1 || !dependsOnBlockArgument(input.getX()) ||
        !hasOnlyCanonicalAttributes(input, {"axis"}) ||
        !hasOnlyCanonicalAttributes(denominator, {"axis"}) ||
        !hasOnlyCanonicalAttributes(reciprocal, {}) ||
        !hasOnlyCanonicalAttributes(output, {"axis", "saturate"}))
      return failure();
    auto inputType = cast<RankedTensorType>(input.getX().getType());
    auto resultType = cast<RankedTensorType>(output.getType());
    auto denominatorType = cast<RankedTensorType>(denominator.getX().getType());
    auto storage = dyn_cast<IntegerType>(inputType.getElementType());
    auto denominatorStorage = dyn_cast<IntegerType>(denominatorType.getElementType());
    if (!storage || !denominatorStorage ||
        (storage.getWidth() != 8 && storage.getWidth() != 16) ||
        (denominatorStorage.getWidth() != 8 && denominatorStorage.getWidth() != 16) ||
        resultType.getElementType() != storage ||
        (inputType.getRank() != 3 && inputType.getRank() != 4) ||
        inputType.getRank() != resultType.getRank() ||
        input.getType() != inputType.clone(rewriter.getF32Type()) ||
        denominator.getType() != denominatorType.clone(rewriter.getF32Type()) ||
        reciprocal.getType() != denominator.getType() ||
        multiply.getType() != resultType.clone(rewriter.getF32Type()))
      return failure();
    SmallVector<int64_t> broadcastShape;
    if (!OpTrait::util::getBroadcastedShape(inputType.getShape(), denominatorType.getShape(), broadcastShape) ||
        ArrayRef<int64_t>(broadcastShape) != resultType.getShape())
      return failure();
    for (auto type : {inputType, resultType, denominatorType})
      if (llvm::any_of(type.getShape(), [](int64_t extent) {
            return extent <= 0 || extent > std::numeric_limits<int32_t>::max();
          }))
        return failure();
    bool spatial = inputType.getRank() == 4;
    int64_t channelAxis = spatial ? 1 : 2;
    int64_t inputChannels = inputType.getDimSize(channelAxis);
    int64_t outputChannels = resultType.getDimSize(channelAxis);
    if (inputChannels > 256 || outputChannels > 256 ||
        (inputChannels != 1 && inputChannels != outputChannels))
      return failure();
    if (denominatorType.getNumElements() != 1) {
      if (spatial) {
        if (denominatorType.getShape() != ArrayRef<int64_t>({1, outputChannels, 1, 1}))
          return failure();
      } else if (denominatorType.getRank() != 1 || denominatorType.getDimSize(0) != outputChannels) {
        return failure();
      }
    }
    for (int64_t axis = 0; axis < inputType.getRank(); ++axis)
      if (axis != channelAxis && inputType.getDimSize(axis) != resultType.getDimSize(axis))
        return failure();
    auto constant = denominator.getX().getDefiningOp<xmc::ConstOp>();
    auto values = constant ? dyn_cast<DenseIntElementsAttr>(constant.getValueAttr()) : DenseIntElementsAttr();
    if (!values || values.getType() != denominatorType ||
        !hasOnlyCanonicalAttributes(constant, {"value"}))
      return failure();
    auto parameters = [](Operation *operation, IntegerType type, float &scale, int32_t &zero) {
      auto scales = dyn_cast<DenseFPElementsAttr>(operation->getOperand(1).getDefiningOp<xmc::ConstOp>().getValueAttr());
      auto zeros = dyn_cast<DenseIntElementsAttr>(operation->getOperand(2).getDefiningOp<xmc::ConstOp>().getValueAttr());
      if (!scales || !zeros || !scales.getElementType().isF32() || zeros.getElementType() != type)
        return false;
      APFloat floating = *scales.getValues<APFloat>().begin();
      if (!floating.isNormal() || floating.isNegative())
        return false;
      scale = floating.convertToFloat();
      APInt integer = *zeros.getValues<APInt>().begin();
      zero = type.isUnsigned() ? integer.getZExtValue() : integer.getSExtValue();
      return true;
    };
    float inputScale, denominatorScale, outputScale;
    int32_t inputZero, denominatorZero, outputZero;
    if (!parameters(input, storage, inputScale, inputZero) ||
        !parameters(denominator, denominatorStorage, denominatorScale, denominatorZero) ||
        !parameters(output, storage, outputScale, outputZero) ||
        !std::isfinite(inputScale * ((1 << storage.getWidth()) - 1)))
      return failure();
    SmallVector<float> reciprocals;
    for (APInt value : values.getValues<APInt>()) {
      int64_t code = denominatorStorage.isUnsigned() ? value.getZExtValue() : value.getSExtValue();
      APFloat decoded(static_cast<float>(code - denominatorZero));
      decoded.multiply(APFloat(denominatorScale), APFloat::rmNearestTiesToEven);
      if (!decoded.isNormal() || decoded.isNegative())
        return failure();
      APFloat factor(1.0f);
      factor.divide(decoded, APFloat::rmNearestTiesToEven);
      if (!factor.isNormal() || factor.isNegative())
        return failure();
      reciprocals.push_back(factor.convertToFloat());
    }
    if (reciprocals.size() == 1)
      reciprocals.resize(outputChannels, reciprocals.front());
    if (reciprocals.size() != outputChannels)
      return failure();
    SmallVector<int8_t> weights(outputChannels * inputChannels, 0);
    for (int64_t channel = 0; channel < outputChannels; ++channel)
      weights[channel * inputChannels + (inputChannels == 1 ? 0 : channel)] = 1;
    SmallVector<int32_t> weightZeros(outputChannels, 0);
    XIRBuilder builder(multiply, rewriter, state);
    Value inputValue;
    if (spatial) {
      inputValue = builder.transpose(input.getX(), {0, 2, 3, 1}, input.getLoc());
    } else {
      SmallVector<int64_t> shape{inputType.getDimSize(0), 1, inputType.getDimSize(1), inputChannels};
      SmallVector<int32_t> dimensions(shape.begin(), shape.end());
      auto *layout = builder.create("xir.reshape", inputType.clone(shape), input.getX(),
          {rewriter.getNamedAttr("shape", rewriter.getI32ArrayAttr(dimensions))}, input.getLoc());
      propagateReshapeNames(input.getX(), layout);
      inputValue = layout->getResult(0);
    }
    auto weightType = RankedTensorType::get({outputChannels, 1, 1, inputChannels}, rewriter.getI8Type());
    auto *weight = builder.create("xir.const", weightType, {},
        {rewriter.getNamedAttr("value", DenseIntElementsAttr::get(weightType, ArrayRef<int8_t>(weights)))}, denominator.getLoc());
    auto nativeType = spatial ? resultType.clone({resultType.getDimSize(0), resultType.getDimSize(2), resultType.getDimSize(3), outputChannels})
                             : resultType.clone({resultType.getDimSize(0), 1, resultType.getDimSize(1), outputChannels});
    auto *convolution = builder.create("xir.qlinear_conv2d", nativeType, {inputValue, weight->getResult(0)},
        {rewriter.getNamedAttr("kernel", rewriter.getI64ArrayAttr({1, 1})),
         rewriter.getNamedAttr("strides", rewriter.getI64ArrayAttr({1, 1})),
         rewriter.getNamedAttr("dilations", rewriter.getI64ArrayAttr({1, 1})),
         rewriter.getNamedAttr("pads", rewriter.getI64ArrayAttr({0, 0, 0, 0})),
         rewriter.getNamedAttr("group", rewriter.getI64IntegerAttr(1)),
         rewriter.getNamedAttr("pad_mode", rewriter.getStringAttr("FLOOR")),
         rewriter.getNamedAttr("x_scale", rewriter.getF32ArrayAttr({inputScale})),
         rewriter.getNamedAttr("x_zero_point", rewriter.getI32ArrayAttr({inputZero})),
         rewriter.getNamedAttr("w_scale", rewriter.getF32ArrayAttr(reciprocals)),
         rewriter.getNamedAttr("w_zero_point", rewriter.getI32ArrayAttr(weightZeros)),
         rewriter.getNamedAttr("y_scale", rewriter.getF32ArrayAttr({outputScale})),
         rewriter.getNamedAttr("y_zero_point", rewriter.getI32ArrayAttr({outputZero}))}, multiply.getLoc());
    Value restored;
    if (spatial) {
      propagateTransposeResultNames(output.getResult(), convolution, {0, 2, 3, 1});
      restored = builder.transpose(convolution->getResult(0), {0, 3, 1, 2}, output.getLoc());
    } else {
      propagateReshapeNames(output.getResult(), convolution);
      SmallVector<int32_t> dimensions(resultType.getShape().begin(), resultType.getShape().end());
      restored = builder.create("xir.reshape", resultType, convolution->getResult(0),
          {rewriter.getNamedAttr("shape", rewriter.getI32ArrayAttr(dimensions))}, output.getLoc())->getResult(0);
    }
    if (auto names = output->getAttr("ResultNames"))
      restored.getDefiningOp()->setAttr("ResultNames", names);
    rewriter.replaceOp(output, restored);
    return success();
  }

  ConversionState &state;
};

struct QuantizeWhereReshapes : OpRewritePattern<xmc::QuantizeLinearOp> {
  QuantizeWhereReshapes(MLIRContext *context, ConversionState &state)
      : OpRewritePattern(context), state(state) {}

  LogicalResult matchAndRewrite(xmc::QuantizeLinearOp output,
                               PatternRewriter &rewriter) const override {
    auto reshape = output.getX().getDefiningOp<xmc::ReshapeOp>();
    Operation *select = reshape ? reshape.getInput().getDefiningOp() : nullptr;
    if (!select || select->getName().getStringRef() != "hip.where" ||
        select->getNumResults() != 1 || !hasOnlyCanonicalAttributes(select, {}) ||
        !isScalarQdq(output) || output.getSaturate() != 1)
      return failure();
    ScopedDiagnosticHandler diagnostics(getContext(), [](Diagnostic &) { return success(); });
    if (failed(validateHipOperation(select)))
      return failure();
    auto selectedType = dyn_cast<RankedTensorType>(select->getResult(0).getType());
    auto outputType = cast<RankedTensorType>(output.getType());
    auto storage = dyn_cast<IntegerType>(outputType.getElementType());
    if (!selectedType || !selectedType.hasStaticShape() || selectedType.getEncoding() ||
        !selectedType.getElementType().isF32() || !storage || storage.isSigned() ||
        (storage.getWidth() != 8 && storage.getWidth() != 16) ||
        llvm::any_of(selectedType.getShape(), [](int64_t size) { return size <= 0; }))
      return failure();
    auto scale = output.getYScale().getDefiningOp<xmc::ConstOp>();
    auto zero = output.getYZeroPoint().getDefiningOp<xmc::ConstOp>();
    for (Operation *parameter : {scale.getOperation(), zero.getOperation()})
      if (parameter->getBlock() != select->getBlock() || !parameter->isBeforeInBlock(select))
        return failure();
    SmallVector<std::pair<xmc::ReshapeOp, xmc::QuantizeLinearOp>> branches;
    for (Operation *user : select->getUsers()) {
      auto layout = dyn_cast<xmc::ReshapeOp>(user);
      if (!layout || !layout->hasOneUse() || layout->getNumOperands() != 1 ||
          !hasOnlyCanonicalAttributes(layout, {"shape"}))
        return failure();
      auto quantize = dyn_cast<xmc::QuantizeLinearOp>(*layout->user_begin());
      auto layoutType = dyn_cast<RankedTensorType>(layout.getType());
      if (!quantize || !isScalarQdq(quantize) || quantize.getSaturate() != 1 ||
          !hasOnlyCanonicalAttributes(quantize, {"axis", "saturate"}) ||
          !layoutType || !layoutType.hasStaticShape() || layoutType.getEncoding() ||
          !layoutType.getElementType().isF32() ||
          layoutType.getNumElements() != selectedType.getNumElements() ||
          cast<RankedTensorType>(quantize.getType()).getElementType() != storage ||
          quantize.getYScale().getDefiningOp<xmc::ConstOp>().getValueAttr() != scale.getValueAttr() ||
          quantize.getYZeroPoint().getDefiningOp<xmc::ConstOp>().getValueAttr() != zero.getValueAttr())
        return failure();
      auto shape = layout.getShapeAttr();
      if (!shape || shape.size() != layoutType.getRank())
        return failure();
      for (auto [attribute, extent] : llvm::zip(shape, layoutType.getShape())) {
        auto integer = dyn_cast<IntegerAttr>(attribute);
        if (!integer || integer.getInt() != extent || extent <= 0)
          return failure();
      }
      branches.emplace_back(layout, quantize);
    }
    if (branches.empty())
      return failure();
    rewriter.setInsertionPointAfter(select);
    XIRBuilder builder(output, rewriter, state);
    auto *quantized = builder.create("xir.quantize_linear", selectedType.clone(storage),
        {select->getResult(0), output.getYScale(), output.getYZeroPoint()},
        {rewriter.getNamedAttr("axis", rewriter.getIntegerAttr(
            IntegerType::get(getContext(), 64, IntegerType::Signed), 0)),
         rewriter.getNamedAttr("saturate", output.getSaturateAttr())}, output.getLoc());
    propagateReshapeNames(output.getResult(), quantized);
    for (auto [layout, quantize] : branches) {
      rewriter.setInsertionPoint(quantize);
      auto *replacement = builder.create("xir.reshape", quantize.getType(), quantized->getResult(0),
          {rewriter.getNamedAttr("shape", layout.getShapeAttr())}, layout.getLoc());
      if (auto names = quantize->getAttr("ResultNames"))
        replacement->setAttr("ResultNames", names);
      rewriter.replaceOp(quantize, replacement->getResults());
      rewriter.eraseOp(layout);
    }
    return success();
  }

  ConversionState &state;
};

struct QuantizedWhere : OpRewritePattern<xmc::QuantizeLinearOp> {
  QuantizedWhere(MLIRContext *context, ConversionState &state)
      : OpRewritePattern<xmc::QuantizeLinearOp>(context), state(state) {}

  LogicalResult matchAndRewrite(xmc::QuantizeLinearOp output,
                               PatternRewriter &rewriter) const override {
    Operation *select = output->getOperand(0).getDefiningOp();
    if (!select || select->getName().getStringRef() != "hip.where" ||
        select->getNumOperands() != 5 || select->getNumResults() != 1 ||
        !select->hasOneUse() || !hasOnlyCanonicalAttributes(select, {}) ||
        failed(validateHipOperation(select)) || !isScalarQdq(output) ||
        output.getSaturate() != 1 ||
        !hasOnlyCanonicalAttributes(output, {"axis", "saturate"}))
      return failure();
    auto resultType = cast<RankedTensorType>(output.getType());
    auto storage = dyn_cast<IntegerType>(resultType.getElementType());
    auto conditionType = dyn_cast<RankedTensorType>(select->getOperand(1).getType());
    if (!storage || storage.isSigned() ||
        (storage.getWidth() != 8 && storage.getWidth() != 16) ||
        llvm::any_of(resultType.getShape(), [](int64_t extent) { return extent <= 0; }) ||
        !conditionType || !conditionType.hasStaticShape() || conditionType.getEncoding() ||
        (!conditionType.getElementType().isUnsignedInteger(8) &&
         !conditionType.getElementType().isSignlessInteger(8)) ||
        select->getResult(0).getType() != resultType.clone(rewriter.getF32Type()))
      return failure();
    auto scalarParameters = [](Operation *operation, IntegerType type,
                               float &scaleValue, int32_t &zeroValue) {
      auto scale = dyn_cast<DenseFPElementsAttr>(operation->getOperand(1)
          .getDefiningOp<xmc::ConstOp>().getValueAttr());
      auto zero = dyn_cast<DenseIntElementsAttr>(operation->getOperand(2)
          .getDefiningOp<xmc::ConstOp>().getValueAttr());
      if (!scale || !zero || !scale.getElementType().isF32() ||
          zero.getElementType() != type)
        return false;
      APFloat floating = *scale.getValues<APFloat>().begin();
      if (!floating.isNormal() || floating.isNegative())
        return false;
      scaleValue = floating.convertToFloat();
      APInt integer = *zero.getValues<APInt>().begin();
      zeroValue = type.isUnsigned() ? integer.getZExtValue() : integer.getSExtValue();
      return std::isfinite(scaleValue * ((1 << type.getWidth()) - 1));
    };
    float outputScale;
    int32_t outputZero;
    if (!scalarParameters(output, storage, outputScale, outputZero))
      return failure();
    SmallVector<float> scales;
    SmallVector<int32_t> zeros;
    SmallVector<Value> inputs;
    SmallVector<DenseElementsAttr> constants;
    for (Value operand : select->getOperands().slice(1, 3)) {
      auto type = dyn_cast<RankedTensorType>(operand.getType());
      if (!type || !type.hasStaticShape() || type.getEncoding() ||
          type.getRank() > resultType.getRank())
        return failure();
      int64_t offset = resultType.getRank() - type.getRank();
      for (int64_t axis = 0; axis < type.getRank(); ++axis)
        if (type.getDimSize(axis) != 1 &&
            type.getDimSize(axis) != resultType.getDimSize(axis + offset))
          return failure();
    }
    int64_t levels = int64_t{1} << storage.getWidth();
    int64_t minimum = storage.isUnsigned() ? 0 : -levels / 2;
    int64_t maximum = minimum + levels - 1;
    for (Value operand : select->getOperands().slice(2, 2)) {
      auto type = cast<RankedTensorType>(operand.getType());
      if (!type.getElementType().isF32())
        return failure();
      auto dequantize = operand.getDefiningOp<xmc::DequantizeLinearOp>();
      auto constant = operand.getDefiningOp<xmc::ConstOp>();
      float scale;
      int32_t zero;
      if (dequantize && isScalarQdq(dequantize) &&
          hasOnlyCanonicalAttributes(dequantize, {"axis"}) &&
          cast<RankedTensorType>(dequantize.getX().getType()).getElementType() == storage &&
          scalarParameters(dequantize, storage, scale, zero)) {
        inputs.push_back(dequantize.getX());
        constants.push_back({});
        scales.push_back(scale);
        zeros.push_back(zero);
      } else if (constant && hasOnlyCanonicalAttributes(constant, {"value"})) {
        auto values = dyn_cast<DenseFPElementsAttr>(constant.getValueAttr());
        if (!values)
          return failure();
        SmallVector<APInt> quantized;
        for (APFloat value : values.getValues<APFloat>()) {
          if (!value.isFinite())
            return failure();
          value.divide(APFloat(outputScale), APFloat::rmNearestTiesToEven);
          int64_t code;
          if (value.compare(APFloat(static_cast<float>(minimum - outputZero))) != APFloat::cmpGreaterThan)
            code = minimum;
          else if (value.compare(APFloat(static_cast<float>(maximum - outputZero))) != APFloat::cmpLessThan)
            code = maximum;
          else {
            llvm::APSInt rounded(32, false);
            bool exact;
            auto status = value.convertToInteger(rounded, APFloat::rmNearestTiesToEven, &exact);
            if (status & APFloat::opInvalidOp)
              return failure();
            code = rounded.getSExtValue() + outputZero;
          }
          quantized.push_back(APInt(storage.getWidth(), code, true));
        }
        inputs.push_back({});
        constants.push_back(DenseElementsAttr::get(type.clone(storage), quantized));
        scales.push_back(outputScale);
        zeros.push_back(outputZero);
      } else {
        return failure();
      }
    }
    for (int64_t code = minimum; code <= maximum; ++code) {
      APFloat roundtrip(static_cast<float>(code - outputZero));
      roundtrip.multiply(APFloat(outputScale), APFloat::rmNearestTiesToEven);
      roundtrip.divide(APFloat(outputScale), APFloat::rmNearestTiesToEven);
      llvm::APSInt rounded(32, false);
      bool exact;
      auto status = roundtrip.convertToInteger(rounded, APFloat::rmNearestTiesToEven, &exact);
      if ((status & APFloat::opInvalidOp) || rounded.getSExtValue() != code - outputZero)
        return failure();
    }
    XIRBuilder builder(output, rewriter, state);
    for (size_t index = 0; index < inputs.size(); ++index)
      if (constants[index])
        inputs[index] = builder.create("xir.const", constants[index].getType(), {},
            {rewriter.getNamedAttr("value", constants[index])}, select->getLoc())->getResult(0);
    auto *replacement = builder.create("xir.qlinear_where", resultType,
        ValueRange{select->getOperand(1), inputs[0], inputs[1]},
        {rewriter.getNamedAttr("a_scale", rewriter.getF32ArrayAttr({scales[0]})),
         rewriter.getNamedAttr("a_zero_point", rewriter.getI32ArrayAttr({zeros[0]})),
         rewriter.getNamedAttr("b_scale", rewriter.getF32ArrayAttr({scales[1]})),
         rewriter.getNamedAttr("b_zero_point", rewriter.getI32ArrayAttr({zeros[1]})),
         rewriter.getNamedAttr("y_scale", rewriter.getF32ArrayAttr({outputScale})),
         rewriter.getNamedAttr("y_zero_point", rewriter.getI32ArrayAttr({outputZero}))}, output.getLoc());
    if (auto names = output->getAttr("ResultNames"))
      replacement->setAttr("ResultNames", names);
    rewriter.replaceOp(output, replacement->getResults());
    return success();
  }

  ConversionState &state;
};

struct QuantizedArgMax : OpRewritePattern<xmc::ArgMaxOp> {
  QuantizedArgMax(MLIRContext *context, ConversionState &state)
      : OpRewritePattern<xmc::ArgMaxOp>(context), state(state) {}

  LogicalResult matchAndRewrite(xmc::ArgMaxOp output,
                               PatternRewriter &rewriter) const override {
    auto input = output->getOperand(0).getDefiningOp<xmc::DequantizeLinearOp>();
    if (!input || !isScalarQdq(input) ||
        !hasOnlyCanonicalAttributes(input, {"axis"}) ||
        !hasOnlyCanonicalAttributes(output, {"axis"}))
      return failure();
    auto inputType = cast<RankedTensorType>(input.getX().getType());
    auto resultType = dyn_cast<RankedTensorType>(output.getType());
    auto storage = dyn_cast<IntegerType>(inputType.getElementType());
    if (!resultType || !resultType.getElementType().isSignlessInteger(64) ||
        !storage || storage.isSigned() ||
        (storage.getWidth() != 8 && storage.getWidth() != 16) ||
        input.getType() != inputType.clone(rewriter.getF32Type()))
      return failure();
    auto scale = dyn_cast<DenseFPElementsAttr>(input->getOperand(1)
        .getDefiningOp<xmc::ConstOp>().getValueAttr());
    auto zero = dyn_cast<DenseIntElementsAttr>(input->getOperand(2)
        .getDefiningOp<xmc::ConstOp>().getValueAttr());
    if (!scale || !zero || !scale.getElementType().isF32() ||
        zero.getElementType() != storage)
      return failure();
    APFloat scaleValue = *scale.getValues<APFloat>().begin();
    if (!scaleValue.isNormal() || scaleValue.isNegative() ||
        !std::isfinite(scaleValue.convertToFloat() * ((1 << storage.getWidth()) - 1)))
      return failure();
    APInt zeroValue = *zero.getValues<APInt>().begin();
    int32_t zeroPoint = storage.isUnsigned() ? zeroValue.getZExtValue()
                                           : zeroValue.getSExtValue();
    XIRBuilder builder(output, rewriter, state);
    auto *replacement = builder.create("xir.qlinear_argmax", resultType,
        input.getX(),
        {rewriter.getNamedAttr("axis", output->getAttr("axis")),
         rewriter.getNamedAttr("x_scale", rewriter.getF32ArrayAttr({scaleValue.convertToFloat()})),
         rewriter.getNamedAttr("x_zero_point", rewriter.getI32ArrayAttr({zeroPoint})),
         rewriter.getNamedAttr("y_scale", rewriter.getF32ArrayAttr({1.0f})),
         rewriter.getNamedAttr("y_zero_point", rewriter.getI32ArrayAttr({0}))}, output.getLoc());
    if (auto names = output->getAttr("ResultNames"))
      replacement->setAttr("ResultNames", names);
    rewriter.replaceOp(output, replacement->getResults());
    return success();
  }

  ConversionState &state;
};

struct RestoreArgMaxShapeName : OpRewritePattern<xmc::ReshapeOp> {
  RestoreArgMaxShapeName(MLIRContext *context, ConversionState &)
      : OpRewritePattern<xmc::ReshapeOp>(context) {}

  LogicalResult matchAndRewrite(xmc::ReshapeOp output,
                               PatternRewriter &rewriter) const override {
    auto squeeze = output.getInput().getDefiningOp<xmc::ReshapeOp>();
    if (!squeeze || !hasOnlyCanonicalAttributes(output, {"shape"}) ||
        !hasOnlyCanonicalAttributes(squeeze, {"shape"}))
      return failure();
    Operation *argmax = squeeze.getInput().getDefiningOp();
    if (!argmax || !isa<xmc::ArgMaxOp, xmc::QLinearArgMaxOp>(argmax) ||
        !argmax->hasOneUse() || argmax->getResult(0).getType() != output.getType())
      return failure();
    auto names = output->getAttrOfType<ArrayAttr>("ResultNames");
    auto inputType = dyn_cast<RankedTensorType>(squeeze.getInput().getType());
    auto squeezedType = dyn_cast<RankedTensorType>(squeeze.getType());
    if (!names || !inputType || !squeezedType || !inputType.hasStaticShape() ||
        !squeezedType.hasStaticShape() || inputType.getEncoding() || squeezedType.getEncoding() ||
        inputType.getElementType() != squeezedType.getElementType() ||
        inputType.getNumElements() != squeezedType.getNumElements())
      return failure();
    rewriter.modifyOpInPlace(argmax, [&] { argmax->setAttr("ResultNames", names); });
    rewriter.replaceOp(output, argmax->getResults());
    return success();
  }
};

struct StableLogSoftmax : OpRewritePattern<xmc::SubOp> {
  StableLogSoftmax(MLIRContext *context, ConversionState &state)
      : OpRewritePattern<xmc::SubOp>(context), state(state) {}

  LogicalResult matchAndRewrite(xmc::SubOp output,
                               PatternRewriter &rewriter) const override {
    auto shifted = output->getOperand(0).getDefiningOp<xmc::SubOp>();
    Operation *logarithm = output->getOperand(1).getDefiningOp();
    auto unaryInput = [](Operation *operation, StringRef name) -> Value {
      if (!operation || operation->getName().getStringRef() != name ||
          operation->getNumOperands() != 3 || operation->getNumResults() != 1 ||
          !operation->hasOneUse() ||
          !hasOnlyCanonicalAttributes(operation, {}) ||
          failed(validateHipOperation(operation)) ||
          operation->getOperand(1).getType() != operation->getResult(0).getType())
        return {};
      return operation->getOperand(1);
    };
    Value sumValue = unaryInput(logarithm, "hip.log");
    if (!shifted || !sumValue)
      return failure();
    auto sum = sumValue.getDefiningOp<xmc::ReduceSumOp>();
    auto maximum = shifted->getOperand(1).getDefiningOp<xmc::ReduceMaxOp>();
    if (!sum || !maximum || !sum->hasOneUse() || !maximum->hasOneUse())
      return failure();
    Operation *exponential = sum->getOperand(0).getDefiningOp();
    Value shiftedValue = unaryInput(exponential, "hip.exp");
    if (!shiftedValue || shiftedValue != shifted.getResult() ||
        maximum->getOperand(0) != shifted->getOperand(0) ||
        !llvm::hasNItems(shifted->getUsers(), 2) ||
        llvm::any_of(shifted->getUsers(), [&](Operation *user) {
          return user != output.getOperation() && user != exponential;
        }))
      return failure();
    if (!hasOnlyCanonicalAttributes(output, {}) ||
        !hasOnlyCanonicalAttributes(shifted, {}) ||
        !hasOnlyCanonicalAttributes(sum, {"axis", "keep_dims"}) ||
        !hasOnlyCanonicalAttributes(maximum, {"axis", "keep_dims"}))
      return failure();
    auto type = dyn_cast<RankedTensorType>(output.getType());
    if (!type || !type.hasStaticShape() || type.getEncoding() ||
        !type.getElementType().isF32() || type.getRank() == 0 ||
        llvm::any_of(type.getShape(), [](int64_t extent) { return extent <= 0; }) ||
        shifted.getType() != type || shifted->getOperand(0).getType() != type)
      return failure();
    auto axes = maximum->getAttrOfType<ArrayAttr>("axis");
    auto maxKeep = maximum->getAttrOfType<BoolAttr>("keep_dims");
    auto sumKeep = sum->getAttrOfType<BoolAttr>("keep_dims");
    if (!axes || axes.size() != 1 || sum->getAttr("axis") != axes ||
        !maxKeep || !sumKeep || !maxKeep.getValue() || !sumKeep.getValue())
      return failure();
    auto axisAttr = dyn_cast<IntegerAttr>(axes[0]);
    if (!axisAttr || axisAttr.getInt() < 0 || axisAttr.getInt() >= type.getRank())
      return failure();
    int64_t axis = axisAttr.getInt();
    SmallVector<int64_t> reducedShape(type.getShape());
    reducedShape[axis] = 1;
    auto reducedType = RankedTensorType::get(reducedShape, type.getElementType());
    if (maximum.getType() != reducedType || sum.getType() != reducedType)
      return failure();
    XIRBuilder builder(output, rewriter, state);
    auto *replacement = builder.create(
        "xir.log_softmax", type, shifted->getOperand(0),
        {rewriter.getNamedAttr("axis", IntegerAttr::get(
             rewriter.getIntegerType(64, true), axis))}, output.getLoc());
    if (auto names = output->getAttr("ResultNames"))
      replacement->setAttr("ResultNames", names);
    rewriter.replaceOp(output, replacement->getResults());
    return success();
  }

  ConversionState &state;
};

struct SharedTerminalDequantize : OpRewritePattern<xmc::DequantizeLinearOp> {
  using OpRewritePattern::OpRewritePattern;

  static FailureOr<SmallVector<Attribute>> outputNames(Operation *operation) {
    auto names = operation->getAttrOfType<ArrayAttr>("ResultNames");
    if (!names || names.size() != 1)
      return failure();
    SmallVector<Attribute> result;
    if (isa<StringAttr>(names[0]))
      result.push_back(names[0]);
    else if (auto aliases = dyn_cast<ArrayAttr>(names[0]))
      llvm::append_range(result, aliases);
    if (result.empty() || llvm::any_of(result, [](Attribute attribute) {
          auto name = dyn_cast<StringAttr>(attribute);
          return !name || name.getValue().empty();
        }))
      return failure();
    return result;
  }

  static bool terminal(xmc::DequantizeLinearOp operation) {
    return !operation->use_empty() && isScalarQdq(operation) &&
           hasOnlyCanonicalAttributes(operation, {"axis"}) &&
           llvm::all_of(operation->getUsers(), [&](Operation *user) {
             return isa<func::ReturnOp>(user) &&
                    user->getBlock() == operation->getBlock();
           });
  }

  LogicalResult matchAndRewrite(xmc::DequantizeLinearOp operation,
                               PatternRewriter &rewriter) const override {
    if (!terminal(operation))
      return failure();
    auto names = outputNames(operation);
    if (failed(names))
      return failure();
    NamedAttrList attributes(operation->getAttrs());
    attributes.erase("ResultNames");
    attributes.erase("op_name");
    for (Operation *user : operation.getX().getUsers()) {
      auto candidate = dyn_cast<xmc::DequantizeLinearOp>(user);
      if (!candidate || candidate == operation ||
          candidate->getBlock() != operation->getBlock() ||
          !candidate->isBeforeInBlock(operation) || !terminal(candidate) ||
          candidate.getType() != operation.getType() ||
          !llvm::equal(candidate->getOperands(), operation->getOperands()))
        continue;
      NamedAttrList candidateAttributes(candidate->getAttrs());
      candidateAttributes.erase("ResultNames");
      candidateAttributes.erase("op_name");
      auto aliases = outputNames(candidate);
      if (failed(aliases) || candidateAttributes != attributes)
        continue;
      for (Attribute name : *names)
        if (!llvm::is_contained(*aliases, name))
          aliases->push_back(name);
      rewriter.modifyOpInPlace(candidate, [&] {
        candidate->setAttr("ResultNames", rewriter.getArrayAttr(
            {rewriter.getArrayAttr(*aliases)}));
      });
      rewriter.replaceOp(operation, candidate->getResults());
      return success();
    }
    return failure();
  }
};

struct SharedInverseTransposeBoundary : OpRewritePattern<xmc::TransposeOp> {
  SharedInverseTransposeBoundary(MLIRContext *context, ConversionState &state)
      : OpRewritePattern(context), state(state) {}

  LogicalResult matchAndRewrite(xmc::TransposeOp transpose,
                               PatternRewriter &rewriter) const override {
    auto inner = transpose.getInput().getDefiningOp<xmc::TransposeOp>();
    auto outerPermutation = permutationOf(transpose);
    if (!inner || failed(outerPermutation) ||
        !hasOnlyCanonicalAttributes(transpose, {"perms"}) ||
        !hasOnlyCanonicalAttributes(inner, {"perms"}))
      return failure();
    auto innerPermutation = permutationOf(inner);
    auto names = transpose->getAttrOfType<ArrayAttr>("ResultNames");
    auto resultType = cast<RankedTensorType>(transpose.getType());
    auto storage = dyn_cast<IntegerType>(resultType.getElementType());
    if (failed(innerPermutation) || !names || names.empty() || !storage ||
        (storage.getWidth() != 8 && storage.getWidth() != 16) ||
        inner.getInput().getType() != resultType ||
        inner->getBlock() != transpose->getBlock() ||
        llvm::any_of(resultType.getShape(), [](int64_t extent) {
          return extent > std::numeric_limits<int32_t>::max();
        }))
      return failure();
    for (unsigned axis = 0; axis < outerPermutation->size(); ++axis)
      if ((*innerPermutation)[(*outerPermutation)[axis]] != axis)
        return failure();
    SmallVector<xmc::TransposeOp> duplicates;
    for (Operation *user : inner->getUsers()) {
      if (user == transpose.getOperation())
        continue;
      auto peer = dyn_cast<xmc::TransposeOp>(user);
      if (!peer || peer->getBlock() != transpose->getBlock() ||
          peer->isBeforeInBlock(transpose) || peer.getType() != resultType ||
          peer.getPerms() != transpose.getPerms() ||
          peer->getAttrDictionary() != transpose->getAttrDictionary())
        return failure();
      duplicates.push_back(peer);
    }
    if (duplicates.empty())
      return failure();
    SmallVector<int32_t> shape(resultType.getShape().begin(),
                               resultType.getShape().end());
    rewriter.setInsertionPointAfter(transpose);
    XIRBuilder builder(transpose, rewriter, state);
    auto *anchor = builder.create("xir.reshape", resultType,
        transpose.getResult(),
        {rewriter.getNamedAttr("shape", rewriter.getI32ArrayAttr(shape)),
         rewriter.getNamedAttr("xmc.no_fold", rewriter.getUnitAttr())},
        transpose.getLoc());
    anchor->setAttr("ResultNames", names);
    rewriter.replaceAllUsesExcept(transpose.getResult(), anchor->getResult(0),
                                 anchor);
    for (auto peer : duplicates)
      rewriter.replaceOp(peer, anchor->getResults());
    return success();
  }

  ConversionState &state;
};

struct IntegerSingletonTranspose : OpRewritePattern<xmc::TransposeOp> {
  IntegerSingletonTranspose(MLIRContext *context, ConversionState &state)
      : OpRewritePattern(context), state(state) {}

  LogicalResult matchAndRewrite(xmc::TransposeOp transpose,
                               PatternRewriter &rewriter) const override {
    auto permutation = permutationOf(transpose);
    if (failed(permutation) ||
        !hasOnlyCanonicalAttributes(transpose, {"perms"}))
      return failure();
    auto inputType = cast<RankedTensorType>(transpose.getInput().getType());
    auto resultType = cast<RankedTensorType>(transpose.getType());
    auto element = dyn_cast<IntegerType>(inputType.getElementType());
    if (!element || (element.getWidth() != 32 && element.getWidth() != 64) ||
        llvm::any_of(resultType.getShape(), [](int64_t extent) {
          return extent > std::numeric_limits<int32_t>::max();
        }))
      return failure();
    SmallVector<int32_t> originalAxes;
    SmallVector<int32_t> permutedAxes;
    for (int32_t axis = 0; axis < inputType.getRank(); ++axis)
      if (inputType.getDimSize(axis) != 1)
        originalAxes.push_back(axis);
    for (int32_t axis : *permutation)
      if (inputType.getDimSize(axis) != 1)
        permutedAxes.push_back(axis);
    if (originalAxes != permutedAxes)
      return failure();
    SmallVector<int32_t> shape(resultType.getShape().begin(),
                               resultType.getShape().end());
    XIRBuilder builder(transpose, rewriter, state);
    auto *replacement = builder.create("xir.reshape", resultType,
        transpose.getInput(),
        {rewriter.getNamedAttr("shape", rewriter.getI32ArrayAttr(shape))},
        transpose.getLoc());
    if (auto names = transpose->getAttr("ResultNames"))
      replacement->setAttr("ResultNames", names);
    rewriter.replaceOp(transpose, replacement->getResults());
    return success();
  }

  ConversionState &state;
};

struct UnitTransposeReshape : OpRewritePattern<xmc::ReshapeOp> {
  UnitTransposeReshape(MLIRContext *context, ConversionState &state)
      : OpRewritePattern(context), state(state) {}

  LogicalResult matchAndRewrite(xmc::ReshapeOp reshape,
                               PatternRewriter &rewriter) const override {
    if (reshape->hasAttr("xmc.no_fold") || reshape->hasAttr("tiling_ifm_shape") ||
        reshape->hasAttr("tiling_ofm_shape"))
      return failure();
    Value input = reshape.getInput();
    SmallVector<Operation *> quantization;
    while (auto *producer = input.getDefiningOp()) {
      if (!isScalarQdq(producer))
        break;
      quantization.push_back(producer);
      input = producer->getOperand(0);
    }
    auto transpose = input.getDefiningOp<xmc::TransposeOp>();
    if (!transpose)
      return failure();
    auto permutation = permutationOf(transpose);
    auto inputType = dyn_cast<RankedTensorType>(transpose.getInput().getType());
    auto resultType = dyn_cast<RankedTensorType>(reshape.getType());
    if (failed(permutation) || !resultType || !resultType.hasStaticShape() ||
        resultType.getEncoding() ||
        inputType.getNumElements() != resultType.getNumElements())
      return failure();
    unsigned nonUnitDimensions = llvm::count_if(
        inputType.getShape(), [](int64_t dimension) { return dimension != 1; });
    if (nonUnitDimensions > 1)
      return failure();
    SmallVector<int32_t> inverse(permutation->size());
    for (unsigned axis = 0; axis < permutation->size(); ++axis)
      inverse[(*permutation)[axis]] = axis;
    XIRBuilder builder(reshape, rewriter, state);
    Value replacement = transpose.getInput();
    for (Operation *operation : llvm::reverse(quantization)) {
      auto oldType = cast<RankedTensorType>(operation->getResult(0).getType());
      auto type = RankedTensorType::get(inputType.getShape(),
                                       oldType.getElementType());
      SmallVector<NamedAttribute> attributes;
      for (NamedAttribute attribute : operation->getAttrs())
        if (attribute.getName() != "ResultNames")
          attributes.push_back(attribute);
      SmallVector<Value> operands(operation->getOperands());
      operands[0] = replacement;
      auto *moved = builder.create(operation->getName().getStringRef(), type,
                                  operands, attributes, operation->getLoc());
      propagateTransposeResultNames(operation->getResult(0), moved, inverse);
      replacement = moved->getResult(0);
    }
    rewriter.modifyOpInPlace(reshape, [&] {
      reshape.getInputMutable().assign(replacement);
    });
    return success();
  }

  ConversionState &state;
};
}

void populateXirLayoutReusePatterns(RewritePatternSet &patterns) {
  patterns.add<SharedScalarDequantizeTranspose>(patterns.getContext());
}

void populateXirCanonicalizationPatterns(RewritePatternSet &patterns,
                                        ConversionState &state) {
  patterns.add<RestoreSourceDivision>(patterns.getContext());
  patterns.add<ExactQuantizedTranspose>(patterns.getContext(), state);
  patterns.add<SharedTerminalDequantize>(patterns.getContext());
  patterns.add<QuantizedConv<xmc::Conv2dOp>,
               QuantizedConv<xmc::Conv2dTransposeOp>, QuantizedConv<xmc::DptConv2dOp>, QuantizedSpaceToDepth,
               ExactQuantizedReshape, NonnegativeDequantizeRelu,
               QuantizeMixedConcat, ExactQuantizedZeroPad, Int32BiasedQuantizedLayerNorm,
               PowerOfTwoReciprocalMultiply, ExactQuantizedReciprocalMultiply, ConstantReciprocalPointwise, QuantizedHipGridSample, IntegerExpandConcat, QuantizedNativeChannelMean, QuantizedIntegerCast, QuantizedWideIntegerReductionUsers, QuantizedHipLess, ProvenBooleanAnd,
               QuantizedBatchedMatmul, ExactQuantizedCopy, LosslessIndexCast, GatherExtendedIndices, QuantizedTopK, QuantizeWhereReshapes, QuantizedWhere, QuantizedArgMax,
               RestoreArgMaxShapeName, StableLogSoftmax,
               QuantizedSpatialBinary<xmc::AddOp>, QuantizedSpatialBinary<xmc::MulOp>,
               QuantizedSpatialBinary<xmc::SubOp>,
               SharedInverseTransposeBoundary, IntegerSingletonTranspose,
               UnitTransposeReshape>(
      patterns.getContext(), state);
}
}

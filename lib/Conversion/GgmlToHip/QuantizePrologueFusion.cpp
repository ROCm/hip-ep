/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- QuantizePrologueFusion.cpp - Elementwise work into Q8_1 ------------===//
//
// The elementwise operations that make a packed projection's activation, done
// by the quantization that prepares it (hip.quantize_q8_1's input_scale,
// input_activation and gate): a SiLU of a scaled value (a hyper-connection's
// low-rank mix), a squared ReLU (a feed-forward's activation), or a value
// times the sigmoid of a gate (an attention's or a gated delta net's output
// gate). And the quantization of a hyper-connection's pre-mix or
// post-mix-norm value, done where it is written; and of an RMS norm's groups
// (a gated one's too), done by the norm.
//
//===----------------------------------------------------------------------===//

#include "GgmlToHipUtils.h"
#include "hip/ggml_q40_runtime_abi.h"

#include "mlir/Dialect/Utils/StaticValueUtils.h"

namespace mlir {
namespace hip {
namespace {

/// Whether `use` only reads `value`'s shape: a constant-index tensor.dim, or
/// a reshape whose own uses do (left by a rewrite, not yet folded away).
static bool isShapeOnlyUse(OpOperand &use) {
  Operation *owner = use.getOwner();
  if (auto dim = dyn_cast<tensor::DimOp>(owner))
    return dim.getSource() == use.get() && getConstantIntValue(dim.getIndex());
  if (!isa<tensor::ReshapeOp, tensor::ExpandShapeOp, tensor::CollapseShapeOp>(
          owner) ||
      use.getOperandNumber() != 0)
    return false;
  return llvm::all_of(owner->getResult(0).getUses(), isShapeOnlyUse);
}

static bool hasSingleNonShapeUse(Value value) {
  unsigned count = 0;
  for (OpOperand &use : value.getUses()) {
    auto dim = dyn_cast<tensor::DimOp>(use.getOwner());
    if (dim && dim.getSource() == value && getConstantIntValue(dim.getIndex()))
      continue;
    ++count;
  }
  return count == 1;
}

/// As hasSingleNonShapeUse, a reshape read only for its shape no reader:
/// for a value left in place for its dead readers to go.
static bool hasSingleReader(Value value) {
  return llvm::count_if(value.getUses(), [](OpOperand &use) {
           return !isShapeOnlyUse(use);
         }) == 1;
}

/// The single F32 value of a splat hip.constant.
static std::optional<float> splatValue(Value value) {
  auto constant = value.getDefiningOp<ConstantOp>();
  if (!constant || !constant.getValue())
    return std::nullopt;
  auto elements = dyn_cast<DenseFPElementsAttr>(*constant.getValue());
  if (!elements || !elements.isSplat() || !elements.getElementType().isF32())
    return std::nullopt;
  return elements.getSplatValue<APFloat>().convertToFloat();
}

/// What a quantization's prologue computes, and from what.
struct Prologue {
  Value activation;
  Value gate;
  float scale = 1.0f;
  StringRef inputActivation = "none";
  SmallVector<Operation *> erased; // users first
};

/// Whether every non-shape use of `value` is an operand of `user`.
static bool onlyReadBy(Value value, Operation *user) {
  return llvm::all_of(value.getUses(), [&](OpOperand &use) {
    auto dim = dyn_cast<tensor::DimOp>(use.getOwner());
    return use.getOwner() == user || (dim && dim.getSource() == value &&
                                      getConstantIntValue(dim.getIndex()));
  });
}

/// `value` as act(x * scale), max(x, 0)^2 or x * sigmoid(g), elementwise
/// over equal shapes, each step read only here.
static std::optional<Prologue> matchPrologue(Value value) {
  if (!hasSingleNonShapeUse(value))
    return std::nullopt;
  Prologue prologue;
  if (auto swish = value.getDefiningOp<SwishOp>()) {
    if (swish.getAlpha().convertToDouble() != 1.0 ||
        swish.getInputScale().convertToDouble() != 1.0 ||
        swish.getResultTensors().size() != 1)
      return std::nullopt;
    prologue.inputActivation = "silu";
    prologue.activation = swish.getInput();
    prologue.erased.push_back(swish);
    if (auto multiply = prologue.activation.getDefiningOp<MulOp>();
        multiply && hasSingleNonShapeUse(prologue.activation) &&
        multiply.getLhs().getType() == prologue.activation.getType()) {
      if (std::optional<float> factor = splatValue(multiply.getRhs())) {
        prologue.scale = *factor;
        prologue.activation = multiply.getLhs();
        prologue.erased.push_back(multiply);
      }
    }
    return prologue;
  }
  if (auto multiply = value.getDefiningOp<MulOp>()) {
    if (multiply.getResultTensors().size() != 1)
      return std::nullopt;
    Value lhs = multiply.getLhs();
    Value rhs = multiply.getRhs();
    // A ReLU's value times itself (GGML's relu then sqr): leaky_relu of
    // alpha 0 is max(x, 0) up to the sign of a zero, which the square drops.
    if (auto relu = lhs.getDefiningOp<LeakyReluOp>();
        relu && lhs == rhs && relu.getAlpha().convertToDouble() == 0.0 &&
        relu.getResultTensors().size() == 1 &&
        relu.getInput().getType() == value.getType() &&
        lhs.getType() == value.getType() && onlyReadBy(lhs, multiply)) {
      prologue.inputActivation = "relu_sqr";
      prologue.activation = relu.getInput();
      prologue.erased.append({multiply.getOperation(), relu.getOperation()});
      return prologue;
    }
    auto sigmoid = rhs.getDefiningOp<SigmoidOp>();
    if (!sigmoid) {
      std::swap(lhs, rhs);
      sigmoid = rhs.getDefiningOp<SigmoidOp>();
    }
    if (!sigmoid || !hasSingleNonShapeUse(rhs) ||
        lhs.getType() != value.getType() ||
        sigmoid.getX().getType() != value.getType())
      return std::nullopt;
    prologue.activation = lhs;
    prologue.gate = sigmoid.getX();
    prologue.erased.append({multiply.getOperation(), sigmoid.getOperation()});
    return prologue;
  }
  return std::nullopt;
}

/// The quantization of `activation`, or of a reshape of it (the rows kept),
/// with its prologue: the reshape applied to the prologue's inputs instead.
static std::optional<Prologue> matchActivation(Value activation, int64_t k,
                                               PatternRewriter &rewriter) {
  if (std::optional<Prologue> direct = matchPrologue(activation))
    return direct;
  auto reshape = activation.getDefiningOp<tensor::ReshapeOp>();
  if (!reshape || !hasSingleNonShapeUse(activation))
    return std::nullopt;
  auto sourceType = cast<RankedTensorType>(reshape.getSource().getType());
  auto resultType = cast<RankedTensorType>(activation.getType());
  if (sourceType.getRank() < 1 || resultType.getShape().back() != k)
    return std::nullopt;
  std::optional<Prologue> inner = matchPrologue(reshape.getSource());
  if (!inner)
    return std::nullopt;
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(reshape);
  const auto reshaped = [&](Value value) -> Value {
    return tensor::ReshapeOp::create(rewriter, reshape.getLoc(), resultType,
                                     value, reshape.getShape());
  };
  inner->activation = reshaped(inner->activation);
  if (inner->gate)
    inner->gate = reshaped(inner->gate);
  inner->erased.insert(inner->erased.begin(), reshape.getOperation());
  return inner;
}

/// Erases the prologue's operations, their shape-only readers reading the
/// extents from a value alike that stays (an operand of the same type, else
/// `reshaped`, the prologue's reshaped activation).
static void eraseProlog(PatternRewriter &rewriter, Prologue &prologue,
                        Value reshaped) {
  for (Operation *op : prologue.erased) {
    for (Value result : op->getResults()) {
      Value tokenSource = reshaped;
      for (Value operand : op->getOperands())
        if (operand.getType() == result.getType() &&
            !llvm::is_contained(op->getResults(), operand)) {
          tokenSource = operand;
          break;
        }
      SmallVector<tensor::DimOp> dims;
      for (Operation *user : result.getUsers())
        if (auto dim = dyn_cast<tensor::DimOp>(user))
          dims.push_back(dim);
      for (tensor::DimOp dim : dims) {
        auto type = cast<RankedTensorType>(result.getType());
        const int64_t index = *getConstantIntValue(dim.getIndex());
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPoint(dim);
        Value replacement =
            type.isDynamicDim(index)
                ? tensor::DimOp::create(rewriter, dim.getLoc(), tokenSource,
                                        index)
                      .getResult()
                : arith::ConstantIndexOp::create(rewriter, dim.getLoc(),
                                                 type.getDimSize(index))
                      .getResult();
        rewriter.replaceOp(dim, replacement);
      }
    }
    rewriter.eraseOp(op);
  }
}

static Value createQuantize(PatternRewriter &rewriter, Location loc,
                            Value context, const Prologue &prologue,
                            RankedTensorType q8Type, IntegerAttr k) {
  Value init =
      createGgmlEmptyTensor(rewriter, loc, q8Type, prologue.activation);
  if (!init)
    return {};
  return QuantizeQ8_1Op::create(
             rewriter, loc, TypeRange{q8Type}, context, prologue.activation,
             prologue.gate, init, k, rewriter.getF32FloatAttr(prologue.scale),
             rewriter.getStringAttr(prologue.inputActivation),
             rewriter.getStringAttr(prologue.gate ? "sigmoid" : "none"))
      .getResultTensors()
      .front();
}

/// A plain quantization of a value elementwise work made.
struct FuseQuantizePrologue final : OpRewritePattern<QuantizeQ8_1Op> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(QuantizeQ8_1Op quantize,
                                PatternRewriter &rewriter) const override {
    if (quantize.getResultTensors().size() != 1 || !isPlainQuantize(quantize))
      return failure();
    std::optional<Prologue> prologue =
        matchActivation(quantize.getActivation(), quantize.getK(), rewriter);
    if (!prologue)
      return failure();
    auto q8Type =
        cast<RankedTensorType>(quantize.getResultTensors().front().getType());
    Value quantized =
        createQuantize(rewriter, quantize.getLoc(), quantize.getCtx(),
                       *prologue, q8Type, quantize.getKAttr());
    if (!quantized)
      return failure();
    Value tokens = prologue->activation;
    rewriter.replaceOp(quantize, quantized);
    eraseProlog(rewriter, *prologue, tokens);
    return success();
  }
};

/// A quantization with a prologue of a value scaled by one constant (left
/// by a rewrite that split the scaled value's producer): the constant folded
/// into its input scale, act(x * s) reading x.
struct FoldQuantizeInputScale final : OpRewritePattern<QuantizeQ8_1Op> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(QuantizeQ8_1Op quantize,
                                PatternRewriter &rewriter) const override {
    if (quantize.getResultTensors().size() != 1 || quantize.getGate() ||
        isPlainQuantize(quantize))
      return failure();
    Value activation = quantize.getActivation();
    auto multiply = activation.getDefiningOp<MulOp>();
    if (!multiply || multiply.getResultTensors().size() != 1 ||
        multiply.getLhs().getType() != activation.getType() ||
        !hasSingleNonShapeUse(activation))
      return failure();
    std::optional<float> factor = splatValue(multiply.getRhs());
    if (!factor)
      return failure();
    Prologue prologue;
    prologue.activation = multiply.getLhs();
    prologue.scale = quantize.getInputScale().convertToFloat() * *factor;
    prologue.inputActivation = quantize.getInputActivation();
    prologue.erased.push_back(multiply);
    auto q8Type =
        cast<RankedTensorType>(quantize.getResultTensors().front().getType());
    Value quantized =
        createQuantize(rewriter, quantize.getLoc(), quantize.getCtx(), prologue,
                       q8Type, quantize.getKAttr());
    if (!quantized)
      return failure();
    rewriter.replaceOp(quantize, quantized);
    eraseProlog(rewriter, prologue, prologue.activation);
    return success();
  }
};

/// A packed projection of an F32 activation elementwise work made: the
/// quantization it does inside, made explicit with the work as its prologue.
struct FuseKQuantMatmulPrologue final : OpRewritePattern<KQuantMatmulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(KQuantMatmulOp matmul,
                                PatternRewriter &rewriter) const override {
    if (matmul->hasAttr(HIP_GGML_Q40_MATMUL_NBITS_ATTR))
      return failure();
    // hip_kquant_matmul's Q5_K product reads the activation's sums as a
    // prepared Q8_1 activation of one row does not hold them.
    if (matmul.getResultTensors().size() != 1 || matmul.getFormat() == "q5_k")
      return failure();
    auto activationType =
        dyn_cast<RankedTensorType>(matmul.getActivation().getType());
    const int64_t k = matmul.getK();
    if (!activationType || activationType.getShape().back() != k ||
        k % kquant::kQ8_1BlockElements != 0)
      return failure();
    std::optional<Prologue> prologue =
        matchActivation(matmul.getActivation(), k, rewriter);
    if (!prologue)
      return failure();
    SmallVector<int64_t> q8Shape(activationType.getShape());
    q8Shape.back() = k / kquant::kQ8_1BlockElements * kquant::kQ8_1BlockBytes;
    auto q8Type = RankedTensorType::get(
        q8Shape, rewriter.getIntegerType(8, /*isSigned=*/false));
    Value quantized = createQuantize(rewriter, matmul.getLoc(), matmul.getCtx(),
                                     *prologue, q8Type, matmul.getKAttr());
    if (!quantized)
      return failure();
    auto prepared = KQuantMatmulQ8_1Op::create(
        rewriter, matmul.getLoc(), matmul.getCtx(), quantized,
        matmul.getPackedWeights(), /*activation_values=*/Value(),
        matmul.getOutput(),
        /*quantized_output=*/Value(), matmul.getKAttr(), matmul.getNAttr(),
        matmul.getFormatAttr());
    for (NamedAttribute attribute : matmul->getAttrs())
      if (attribute.getName().getValue().starts_with("ggml."))
        prepared->setAttr(attribute.getName(), attribute.getValue());
    Value tokens = prologue->activation;
    rewriter.replaceOp(matmul, prepared.getResultTensors());
    eraseProlog(rewriter, *prologue, tokens);
    return success();
  }
};

/// An RMS norm of groups of a row of `k` values, as a quantization of the
/// rows reads it (through reshapes): its input - an input and a gate when a
/// SwiGLU made it - and its weight.
struct NormSource {
  Value input;
  Value gate;
  Value scale;
  FloatAttr epsilon;
  int64_t groupWidth = 0;
};

/// `value`'s source through reshapes read only here.
static Value throughSingleUseReshapes(Value value) {
  while (isa_and_nonnull<tensor::ReshapeOp, tensor::ExpandShapeOp,
                         tensor::CollapseShapeOp>(value.getDefiningOp()) &&
         hasSingleNonShapeUse(value))
    value = value.getDefiningOp()->getOperand(0);
  return value;
}

static std::optional<NormSource> matchNormSource(Value activation, int64_t k,
                                                 bool onlyReader = true) {
  Value value = throughSingleUseReshapes(activation);
  auto norm = value.getDefiningOp<RmsNormOp>();
  if (!norm || norm.getResultTensors().size() != 1 ||
      (onlyReader && !hasSingleReader(value)))
    return std::nullopt;
  auto inputType = dyn_cast<RankedTensorType>(norm.getInput().getType());
  auto scaleType = dyn_cast<RankedTensorType>(norm.getScale().getType());
  if (!inputType || !scaleType || !inputType.getElementType().isF32() ||
      !scaleType.getElementType().isF32() || !scaleType.hasStaticShape() ||
      scaleType.getRank() > inputType.getRank())
    return std::nullopt;
  // The norm's groups: the extents from its axis on.
  const int64_t rank = inputType.getRank();
  // The attribute is a signless 64-bit integer: -1 reads as 2^64 - 1.
  const int64_t signedAxis = static_cast<int64_t>(norm.getAxis());
  const int64_t axis = signedAxis < 0 ? signedAxis + rank : signedAxis;
  if (axis < 0 || axis >= rank)
    return std::nullopt;
  int64_t width = 1;
  for (int64_t extent : inputType.getShape().drop_front(axis)) {
    if (ShapedType::isDynamic(extent))
      return std::nullopt;
    width *= extent;
  }
  // A weight of the group's values, or of the row's (a weight a group): the
  // input's trailing extents.
  if (width % kquant::kQ8_1BlockElements != 0 || k % width != 0 ||
      (scaleType.getNumElements() != width &&
       scaleType.getNumElements() != k) ||
      scaleType.getShape() !=
          inputType.getShape().take_back(scaleType.getRank()))
    return std::nullopt;
  NormSource source{norm.getInput(), Value(), norm.getScale(),
                    norm.getEpsilonAttr(), width};
  // The values in order are all the norm needs: a SwiGLU's operands are its
  // input through reshapes.
  Value made = throughSingleUseReshapes(source.input);
  if (auto swiglu = made.getDefiningOp<SwigluOp>();
      swiglu && hasSingleNonShapeUse(made) && !swiglu.getPromoteActivation() &&
      swiglu.getActivationAlpha().convertToDouble() == 1.0 &&
      swiglu.getActivationBeta().convertToDouble() == 0.0 &&
      swiglu.getSwigluLimit().convertToDouble() == 0.0 &&
      swiglu.getGate().getType() == made.getType() &&
      swiglu.getUp().getType() == made.getType()) {
    source.input = swiglu.getUp();
    source.gate = swiglu.getGate();
  }
  return source;
}

static Value createNormQuantize(PatternRewriter &rewriter, Location loc,
                                Value context, const NormSource &source,
                                RankedTensorType q8Type, Value init,
                                int64_t k) {
  return RmsNormQ8_1Op::create(
             rewriter, loc, TypeRange{q8Type}, context, source.input,
             source.scale, source.gate, init, rewriter.getI64IntegerAttr(k),
             rewriter.getI64IntegerAttr(source.groupWidth), source.epsilon)
      .getResultTensors()
      .front();
}

/// A plain quantization of an RMS norm's groups: the norm quantizes them.
/// The norm and what made its input, read only here, are left dead.
struct FuseRmsNormQuantize final : OpRewritePattern<QuantizeQ8_1Op> {
  // After FuseAddRmsNormQ8, which also takes a residual's addition.
  FuseRmsNormQuantize(MLIRContext *context)
      : OpRewritePattern(context, /*benefit=*/0) {}

  LogicalResult matchAndRewrite(QuantizeQ8_1Op quantize,
                                PatternRewriter &rewriter) const override {
    if (quantize.getResultTensors().size() != 1 || !isPlainQuantize(quantize))
      return failure();
    std::optional<NormSource> source =
        matchNormSource(quantize.getActivation(), quantize.getK());
    if (!source)
      return failure();
    auto q8Type =
        cast<RankedTensorType>(quantize.getResultTensors().front().getType());
    Value quantized = createNormQuantize(rewriter, quantize.getLoc(),
                                         quantize.getCtx(), *source, q8Type,
                                         quantize.getOutput(), quantize.getK());
    rewriter.replaceOp(quantize, quantized);
    return success();
  }
};

/// Whether `value` is the output of a K-quant product that can quantize it as
/// it writes it (populateHipQuantizedOutputPatterns), rows of `k` values.
static bool madeByQuantizingProduct(Value value, int64_t k) {
  Operation *producer = value.getDefiningOp();
  return isa_and_nonnull<KQuantMatmulQ8_1Op, KQuantSwigluQ8_1Op,
                         KQuantMulMatIdQ8_1Op, KQuantMulMatIdSwigluQ8_1Op>(
             producer) &&
         producer->getNumResults() == 1 && k % kquant::kQ8_1BlockElements == 0;
}

/// A packed projection of an RMS norm's groups, or of a product that can
/// quantize its output: the quantization it does inside made explicit, for
/// the norm (or a residual's addition and the norm, which may write the
/// normalized value for its other readers too) or the product to take.
struct QuantizeRmsNormForKQuantMatmul final : OpRewritePattern<KQuantMatmulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(KQuantMatmulOp matmul,
                                PatternRewriter &rewriter) const override {
    if (matmul->hasAttr(HIP_GGML_Q40_MATMUL_NBITS_ATTR))
      return failure();
    // As FuseKQuantMatmulPrologue: Q5_K reads sums a prepared row lacks.
    if (matmul.getResultTensors().size() != 1 || matmul.getFormat() == "q5_k")
      return failure();
    Value activation = matmul.getActivation();
    auto activationType = dyn_cast<RankedTensorType>(activation.getType());
    const int64_t k = matmul.getK();
    if (!activationType || activationType.getShape().back() != k ||
        (!matchNormSource(activation, k, /*onlyReader=*/false) &&
         !madeByQuantizingProduct(activation, k)))
      return failure();
    SmallVector<int64_t> q8Shape(activationType.getShape());
    q8Shape.back() = k / kquant::kQ8_1BlockElements * kquant::kQ8_1BlockBytes;
    auto q8Type = RankedTensorType::get(
        q8Shape, rewriter.getIntegerType(8, /*isSigned=*/false));
    Value init =
        createGgmlEmptyTensor(rewriter, matmul.getLoc(), q8Type, activation);
    if (!init)
      return failure();
    Value quantized = QuantizeQ8_1Op::create(
                          rewriter, matmul.getLoc(), TypeRange{q8Type},
                          matmul.getCtx(), activation, init, matmul.getKAttr())
                          .getResultTensors()[0];
    // A product's F32 values stay: a prompt's MMQ quantizes them itself.
    const bool product = madeByQuantizingProduct(activation, k);
    auto prepared = KQuantMatmulQ8_1Op::create(
        rewriter, matmul.getLoc(), matmul.getCtx(), quantized,
        matmul.getPackedWeights(), product ? activation : Value(),
        matmul.getOutput(), /*quantized_output=*/Value(), matmul.getKAttr(),
        matmul.getNAttr(), matmul.getFormatAttr());
    for (NamedAttribute attribute : matmul->getAttrs())
      if (attribute.getName().getValue().starts_with("ggml."))
        prepared->setAttr(attribute.getName(), attribute.getValue());
    rewriter.replaceOp(matmul, prepared.getResultTensors());
    return success();
  }
};

/// A plain quantization (or a squared ReLU's, for a projection) of a K-quant
/// product's whole output, done by the product as it writes it: the product
/// again with the quantization's rows as its quantized output.
struct QuantizeProductOutput final : OpRewritePattern<QuantizeQ8_1Op> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(QuantizeQ8_1Op quantize,
                                PatternRewriter &rewriter) const override {
    StringRef activation = quantize.getInputActivation();
    if (quantize.getResultTensors().size() != 1 || quantize.getGate() ||
        quantize.getInputScale().convertToDouble() != 1.0 ||
        (activation != "none" && activation != "relu_sqr"))
      return failure();
    Value values = quantize.getActivation();
    Operation *producer = values.getDefiningOp();
    if (!producer || producer->getNumResults() != 1)
      return failure();
    const bool glu =
        isa<KQuantSwigluQ8_1Op, KQuantMulMatIdSwigluQ8_1Op>(producer);
    if (!glu && !isa<KQuantMatmulQ8_1Op, KQuantMulMatIdQ8_1Op>(producer))
      return failure();
    if (glu && activation != "none")
      return failure();
    auto valuesType = cast<RankedTensorType>(values.getType());
    const int64_t n = valuesType.getShape().back();
    auto q8Type =
        cast<RankedTensorType>(quantize.getResultTensors().front().getType());
    if (quantize.getK() != n || n % kquant::kQ8_1BlockElements != 0 ||
        q8Type.getRank() != valuesType.getRank())
      return failure();

    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(producer);
    Value f32Init =
        cast<DestinationStyleOpInterface>(producer).getDpsInitOperand(0)->get();
    Value q8Init =
        createGgmlEmptyTensor(rewriter, producer->getLoc(), q8Type, f32Init);
    if (!q8Init)
      return failure();
    StringAttr activationAttr = rewriter.getStringAttr(activation);
    // Read only by projections that take a prompt's F32 values: quantized
    // for a decode step's rows only.
    const bool decodeOnly = llvm::all_of(
        quantize.getResultTensors().front().getUsers(), [&](Operation *user) {
          auto reader = dyn_cast<KQuantMatmulQ8_1Op>(user);
          return reader && reader.getActivationValues() == values;
        });
    IntegerAttr rowsAttr = rewriter.getI64IntegerAttr(
        decodeOnly ? kquant::kQuantizedOutputRows : 0);
    Operation *rebuilt = nullptr;
    Location loc = producer->getLoc();
    if (auto op = dyn_cast<KQuantMatmulQ8_1Op>(producer))
      rebuilt = KQuantMatmulQ8_1Op::create(
          rewriter, loc, op.getCtx(), op.getQuantizedActivation(),
          op.getPackedWeights(), op.getActivationValues(), op.getOutput(),
          q8Init, op.getKAttr(), op.getNAttr(), op.getFormatAttr(),
          op.getRowOffsetAttr(), activationAttr, rowsAttr);
    else if (auto op = dyn_cast<KQuantMulMatIdQ8_1Op>(producer))
      rebuilt = KQuantMulMatIdQ8_1Op::create(
          rewriter, loc, op.getCtx(), op.getQuantizedActivation(),
          op.getPackedWeights(), op.getExpertIds(), op.getBias(),
          op.getOutput(), q8Init, op.getKAttr(), op.getNAttr(),
          op.getExpertCountAttr(), op.getFormatAttr(), activationAttr,
          rowsAttr);
    else if (auto op = dyn_cast<KQuantSwigluQ8_1Op>(producer))
      rebuilt = KQuantSwigluQ8_1Op::create(
          rewriter, loc, op.getCtx(), op.getQuantizedActivation(),
          op.getGateWeights(), op.getUpWeights(), op.getOutput(), q8Init,
          op.getKAttr(), op.getNAttr(), op.getGateFormatAttr(),
          op.getUpFormatAttr(), op.getActivationAttr(),
          op.getGateRowOffsetAttr(), op.getUpRowOffsetAttr(), rowsAttr);
    else {
      auto routed = cast<KQuantMulMatIdSwigluQ8_1Op>(producer);
      rebuilt = KQuantMulMatIdSwigluQ8_1Op::create(
          rewriter, loc, routed.getCtx(), routed.getQuantizedActivation(),
          routed.getGateWeights(), routed.getUpWeights(), routed.getExpertIds(),
          routed.getGateBias(), routed.getUpBias(), routed.getOutput(), q8Init,
          routed.getKAttr(), routed.getNAttr(), routed.getExpertCountAttr(),
          routed.getGateFormatAttr(), routed.getUpFormatAttr(),
          routed.getActivationAlphaAttr(), routed.getActivationBetaAttr(),
          routed.getSwigluLimitAttr(), rowsAttr, routed.getActivationAttr(),
          routed.getExpertRowsAttr(), routed.getGateRowOffsetAttr(),
          routed.getUpRowOffsetAttr());
    }
    for (NamedAttribute attribute : producer->getAttrs())
      if (attribute.getName().getValue().starts_with("ggml."))
        rebuilt->setAttr(attribute.getName(), attribute.getValue());
    rewriter.replaceOp(producer, rebuilt->getResult(0));
    rewriter.replaceOp(quantize, rebuilt->getResult(1));
    return success();
  }
};

/// A weighted sum whose addend is a shared expert's down projection of a
/// Q8_1 activation, read only there: the projection made by the weighted
/// sum.
struct FoldSharedExpertDown final
    : OpRewritePattern<KQuantMulMatIdWeightedSumQ8_1Op> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(KQuantMulMatIdWeightedSumQ8_1Op sum,
                                PatternRewriter &rewriter) const override {
    Value addend = sum.getAddend();
    auto down = addend ? addend.getDefiningOp<KQuantMatmulQ8_1Op>()
                       : KQuantMatmulQ8_1Op{};
    if (!down || down->getNumResults() != 1 || !hasSingleNonShapeUse(addend) ||
        down.getRowOffset() != 0 || down.getN() != sum.getN() ||
        down.getK() % kquant::kQ8_1BlockElements != 0 ||
        addend.getType() != sum.getOutput().getType())
      return failure();
    auto activationType =
        cast<RankedTensorType>(down.getQuantizedActivation().getType());
    if (activationType.getRank() != 4)
      return failure();
    auto folded = KQuantMulMatIdWeightedSumQ8_1Op::create(
        rewriter, sum.getLoc(), sum.getCtx(), sum.getQuantizedActivation(),
        sum.getPackedWeights(), sum.getExpertIds(), sum.getRouteWeights(),
        sum.getBias(), /*addend=*/Value(), sum.getAddendGate(),
        down.getQuantizedActivation(), down.getPackedWeights(),
        sum.getExpertScale(), sum.getOutput(), sum.getKAttr(), sum.getNAttr(),
        sum.getExpertCountAttr(), sum.getFormatAttr(), down.getKAttr(),
        down.getFormatAttr());
    for (NamedAttribute attribute : sum->getAttrs())
      if (attribute.getName().getValue().starts_with("ggml."))
        folded->setAttr(attribute.getName(), attribute.getValue());
    rewriter.replaceOp(sum, folded.getResultTensors());
    return success();
  }
};

/// A hyper-connection's pre-mix output or post-mix-norm `normed`, as a
/// quantization of `k`-value rows reads it (through reshapes): the
/// operation, its result and that result's init.
struct HyperConnectionValue {
  Operation *op = nullptr;
  Value value;
  Value init;
};

static std::optional<HyperConnectionValue>
matchHyperConnectionValue(Value activation, int64_t k) {
  HyperConnectionValue source;
  Value value = activation;
  // The value stays for its other readers (a reshape is pure): only the
  // quantization moves.
  while (auto reshape = value.getDefiningOp<tensor::ReshapeOp>())
    value = reshape.getSource();
  int64_t rowWidth = 0;
  if (auto pre = value.getDefiningOp<HyperConnectionPreMixOp>()) {
    if (!pre.getQuantOutputs().empty() || pre.getResultTensors().size() != 1)
      return std::nullopt;
    source.op = pre;
    source.init = pre.getOutput();
    rowWidth = pre.getHidden();
  } else if (auto post = value.getDefiningOp<HyperConnectionPostMixNormOp>()) {
    if (!post.getQuantOutputs().empty() ||
        post.getResultTensors().size() != 2 ||
        value != post.getResultTensors()[1])
      return std::nullopt;
    source.op = post;
    source.init = post.getOutputs()[1];
    rowWidth = post.getBranches() * post.getHidden();
  } else {
    return std::nullopt;
  }
  // Rows of `k` values, the operation's rows: one token's sums are integers
  // when there is one row (wrap_hyper_connection_*_q8_1).
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || !type.getElementType().isF32() || rowWidth != k ||
      k % kquant::kQ8_1BlockElements != 0 || source.init.getType() != type)
    return std::nullopt;
  source.value = value;
  return source;
}

/// The extents other than one dynamic extent, multiplied: the dynamic
/// extent's position, or -1 when all are static.
static std::optional<std::pair<int64_t, int64_t>>
staticProduct(RankedTensorType type) {
  int64_t product = 1;
  int64_t dynamicIndex = -1;
  for (auto [index, extent] : llvm::enumerate(type.getShape())) {
    if (ShapedType::isDynamic(extent)) {
      if (dynamicIndex >= 0)
        return std::nullopt;
      dynamicIndex = static_cast<int64_t>(index);
      continue;
    }
    product *= extent;
  }
  return std::make_pair(product, dynamicIndex);
}

/// The hyper-connection operation of `source` again, with a Q8_1 copy of
/// its value, of `q8Type` (the quantization's: `activationType`'s rows): the
/// copy, or null.
static Value attachQ8_1(PatternRewriter &rewriter,
                        const HyperConnectionValue &source,
                        RankedTensorType activationType,
                        RankedTensorType q8Type) {
  auto valueType = cast<RankedTensorType>(source.value.getType());
  std::optional<std::pair<int64_t, int64_t>> valueExtents =
      staticProduct(valueType);
  std::optional<std::pair<int64_t, int64_t>> activationExtents =
      staticProduct(activationType);
  std::optional<std::pair<int64_t, int64_t>> q8Extents = staticProduct(q8Type);
  // The same values in the same order: the static extents agree, so the
  // one dynamic extent of each (the tokens) does too.
  if (!valueExtents || !activationExtents || !q8Extents ||
      valueExtents->first != activationExtents->first ||
      (valueExtents->second < 0) != (q8Extents->second < 0) ||
      (activationExtents->second < 0) != (q8Extents->second < 0) ||
      q8Type.getRank() != activationType.getRank())
    return {};
  for (int64_t index : llvm::seq<int64_t>(q8Type.getRank() - 1))
    if (q8Type.getDimSize(index) != activationType.getDimSize(index))
      return {};
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(source.op);
  Location loc = source.op->getLoc();
  SmallVector<Value> dynamicSizes;
  if (q8Extents->second >= 0)
    dynamicSizes.push_back(tensor::DimOp::create(rewriter, loc, source.init,
                                                 valueExtents->second));
  Value q8Init = tensor::EmptyOp::create(rewriter, loc, q8Type.getShape(),
                                         q8Type.getElementType(), dynamicSizes);
  SmallVector<Type> resultTypes(source.op->getResultTypes());
  resultTypes.push_back(q8Type);
  SmallVector<Value> quant{q8Init};
  IntegerAttr block = rewriter.getI64IntegerAttr(kquant::kQ8_1BlockElements);
  Operation *rebuilt = nullptr;
  if (auto pre = dyn_cast<HyperConnectionPreMixOp>(source.op))
    rebuilt = HyperConnectionPreMixOp::create(
        rewriter, loc, resultTypes, pre.getCtx(), pre.getStreams(),
        pre.getPreMix(), pre.getOutput(), quant, pre.getBranchesAttr(),
        pre.getHiddenAttr(), pre.getFlattenedAttr(), pre.getGateLayoutAttr(),
        pre.getReductionScaleAttr(), pre.getGateSigmoidAttr(), block);
  else {
    auto post = cast<HyperConnectionPostMixNormOp>(source.op);
    rebuilt = HyperConnectionPostMixNormOp::create(
        rewriter, loc, resultTypes, post.getCtx(), post.getStreams(),
        post.getBlockOutput(), post.getGate(), post.getNormScale(),
        post.getStreamMix(), post.getOutputs(), quant, post.getBranchesAttr(),
        post.getHiddenAttr(), post.getFlattenedAttr(), post.getGateLayoutAttr(),
        post.getGateActivationAttr(), post.getEpsilonAttr(), block);
  }
  for (NamedAttribute attribute : source.op->getAttrs())
    if (attribute.getName().getValue().starts_with("ggml."))
      rebuilt->setAttr(attribute.getName(), attribute.getValue());
  rewriter.replaceOp(source.op, rebuilt->getResults().drop_back(1));
  return rebuilt->getResults().back();
}

/// A plain quantization of a hyper-connection's pre-mix output or
/// post-mix-norm `normed`, done by the hyper-connection as it writes them.
struct FuseHyperConnectionQuantize final : OpRewritePattern<QuantizeQ8_1Op> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(QuantizeQ8_1Op quantize,
                                PatternRewriter &rewriter) const override {
    if (quantize.getResultTensors().size() != 1 || !isPlainQuantize(quantize))
      return failure();
    Value activation = quantize.getActivation();
    std::optional<HyperConnectionValue> source =
        matchHyperConnectionValue(activation, quantize.getK());
    if (!source)
      return failure();
    auto q8Type =
        cast<RankedTensorType>(quantize.getResultTensors().front().getType());
    Value quantized =
        attachQ8_1(rewriter, *source,
                   cast<RankedTensorType>(activation.getType()), q8Type);
    if (!quantized)
      return failure();
    // The reshapes, read only by shape queries now, are pure and left to
    // fold away.
    rewriter.replaceOp(quantize, quantized);
    return success();
  }
};

/// A packed projection of a hyper-connection's pre-mix output or
/// post-mix-norm `normed`: the quantization it does inside, done by the
/// hyper-connection.
struct FuseHyperConnectionKQuantMatmul final
    : OpRewritePattern<KQuantMatmulOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(KQuantMatmulOp matmul,
                                PatternRewriter &rewriter) const override {
    if (matmul->hasAttr(HIP_GGML_Q40_MATMUL_NBITS_ATTR))
      return failure();
    // As FuseKQuantMatmulPrologue: Q5_K reads sums a prepared row lacks.
    if (matmul.getResultTensors().size() != 1 || matmul.getFormat() == "q5_k")
      return failure();
    Value activation = matmul.getActivation();
    auto activationType = dyn_cast<RankedTensorType>(activation.getType());
    const int64_t k = matmul.getK();
    if (!activationType || activationType.getShape().back() != k)
      return failure();
    std::optional<HyperConnectionValue> source =
        matchHyperConnectionValue(activation, k);
    if (!source)
      return failure();
    SmallVector<int64_t> q8Shape(activationType.getShape());
    q8Shape.back() = k / kquant::kQ8_1BlockElements * kquant::kQ8_1BlockBytes;
    auto q8Type = RankedTensorType::get(
        q8Shape, rewriter.getIntegerType(8, /*isSigned=*/false));
    Value quantized = attachQ8_1(rewriter, *source, activationType, q8Type);
    if (!quantized)
      return failure();
    rewriter.setInsertionPoint(matmul);
    auto prepared = KQuantMatmulQ8_1Op::create(
        rewriter, matmul.getLoc(), matmul.getCtx(), quantized,
        matmul.getPackedWeights(), /*activation_values=*/Value(),
        matmul.getOutput(), /*quantized_output=*/Value(), matmul.getKAttr(),
        matmul.getNAttr(), matmul.getFormatAttr());
    for (NamedAttribute attribute : matmul->getAttrs())
      if (attribute.getName().getValue().starts_with("ggml."))
        prepared->setAttr(attribute.getName(), attribute.getValue());
    rewriter.replaceOp(matmul, prepared.getResultTensors());
    return success();
  }
};

} // namespace

void populateHipQuantizedOutputPatterns(RewritePatternSet &patterns) {
  patterns.add<QuantizeProductOutput>(patterns.getContext());
}

void populateHipSharedExpertFoldPatterns(RewritePatternSet &patterns) {
  patterns.add<FoldSharedExpertDown>(patterns.getContext());
}

void populateHipQuantizePrologueFusionPatterns(RewritePatternSet &patterns) {
  patterns.add<FuseQuantizePrologue, FoldQuantizeInputScale,
               FuseKQuantMatmulPrologue, FuseHyperConnectionQuantize,
               FuseHyperConnectionKQuantMatmul, FuseRmsNormQuantize,
               QuantizeRmsNormForKQuantMatmul>(patterns.getContext());
}

} // namespace hip
} // namespace mlir

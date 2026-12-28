/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- MatmulConversion.cpp - Lower GGML matrix multiplication ------------===//

#include "GgmlToHipUtils.h"
#include "PackedMatmulConversion.h"
#include "hip/Dialect/Ggml/IR/GgmlShapeExpr.h"
#include "hip/Dialect/Ggml/IR/GgmlSymbols.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Dominance.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/MathExtras.h"

#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace mlir {
namespace hip {
namespace {

/// Return one explicit Q8_1 preparation for an activation SSA value and K.
///
/// The operation is placed immediately after the activation producer (or at
/// the start of the block for a block argument), so it dominates every use of
/// that SSA value. Looking through the activation's users makes the result
/// independent of the order in which dialect-conversion visits its MUL_MAT
/// consumers. Tensor SSA identity is the cache key deliberately: bufferized
/// pointers are reused for different logical values and are not safe keys.
static Value findQ8Activation(Value activation, int64_t k, Value context,
                              Operation *consumer) {
  auto activationType = dyn_cast<RankedTensorType>(activation.getType());
  if (!activationType)
    return {};
  int64_t q8RowBytes = 0;
  if (llvm::MulOverflow(k / kquant::kQ8_1BlockElements, kquant::kQ8_1BlockBytes,
                        q8RowBytes))
    return {};
  SmallVector<int64_t> q8Shape(activationType.getShape());
  q8Shape.back() = q8RowBytes;

  DominanceInfo dominance(consumer->getParentOfType<func::FuncOp>());
  for (Operation *user : activation.getUsers()) {
    auto quantize = dyn_cast<QuantizeQ8_1Op>(user);
    if (!quantize || !isPlainQuantize(quantize) ||
        quantize.getCtx() != context || quantize.getKAttr().getInt() != k ||
        quantize.getResultTensors().size() != 1)
      continue;
    auto resultType = dyn_cast<RankedTensorType>(
        quantize.getResultTensors().front().getType());
    if (resultType && resultType.getShape() == ArrayRef<int64_t>(q8Shape) &&
        resultType.getElementType().isUnsignedInteger(8) &&
        dominance.dominates(quantize.getOperation(), consumer))
      return quantize.getResultTensors().front();
  }
  return {};
}

static bool isEligibleNativeKQuantWeight(Value weight, int64_t k) {
  // A packed runtime weight behind its cast (lowerPackedRuntimeWeights).
  Operation *source = nullptr;
  StringAttr encoding;
  if (auto cast = weight.getDefiningOp<UnrealizedConversionCastOp>()) {
    source = cast;
    encoding = cast->getAttrOfType<StringAttr>("ggml.source_encoding");
  }
  auto weightType = dyn_cast<RankedTensorType>(weight.getType());
  const std::optional<GgmlKQuantFormatInfo> packedFormat =
      encoding ? getGgmlKQuantFormatInfo(encoding.getValue()) : std::nullopt;
  if (!source || !source->hasOneUse() || !weightType ||
      weightType.getRank() != 4 || weightType.getDimSize(0) != 1 ||
      weightType.getDimSize(3) != k ||
      (!weightType.getElementType().isF16() &&
       !weightType.getElementType().isF32()) ||
      !packedFormat) {
    return false;
  }

  const int64_t n = weightType.getDimSize(2);
  if (ShapedType::isDynamic(n) || n <= 0)
    return false;
  return weightType.getDimSize(1) == 1;
}

/// Return true for a packed projection that consumes `activation` and can
/// share an explicit Q8_1 preparation with another packed projection.
static bool isEligibleNativeKQuantConsumer(Operation *user, Value activation,
                                           int64_t k) {
  auto candidate = dyn_cast<ggml::MulMatOp>(user);
  return candidate && candidate.getInput() == activation &&
         !mulMatRefusal(candidate, MulMatWeight::Quantized) &&
         isEligibleNativeKQuantWeight(candidate.getWeight(), k);
}

static bool hasMultipleNativeKQuantConsumers(Value activation, int64_t k) {
  unsigned count = 0;
  for (Operation *user : activation.getUsers()) {
    if (isEligibleNativeKQuantConsumer(user, activation, k) && ++count > 1)
      return true;
  }
  return false;
}

static FailureOr<Value> createQ8Activation(PatternRewriter &rewriter,
                                           Location loc, Value context,
                                           Value activation, int64_t k) {

  auto activationType = cast<RankedTensorType>(activation.getType());
  int64_t q8RowBytes = 0;
  if (llvm::MulOverflow(k / kquant::kQ8_1BlockElements, kquant::kQ8_1BlockBytes,
                        q8RowBytes)) {
    emitError(loc) << "Q8_1 row byte cardinality overflows int64";
    return failure();
  }
  SmallVector<int64_t> q8Shape(activationType.getShape());
  q8Shape.back() = q8RowBytes;
  auto q8Type = RankedTensorType::get(
      q8Shape, rewriter.getIntegerType(8, /*isSigned=*/false));

  OpBuilder::InsertionGuard guard(rewriter);
  if (Operation *producer = activation.getDefiningOp())
    rewriter.setInsertionPointAfter(producer);
  else
    rewriter.setInsertionPointToStart(
        cast<BlockArgument>(activation).getOwner());

  Value init = createGgmlEmptyTensor(rewriter, loc, q8Type, activation);
  if (!init)
    return failure();
  auto quantize = QuantizeQ8_1Op::create(rewriter, loc, context, activation,
                                         init, rewriter.getI64IntegerAttr(k));
  return quantize.getResultTensors().front();
}

/// `op` as the native kernels multiply by a packed weight: its bytes
/// `packed` of `format`, K by N.
static LogicalResult packedMatmul(ggml::MulMatOp op, PatternRewriter &rewriter,
                                  Value context, Value input, Value packed,
                                  const GgmlKQuantFormatInfo &format, int64_t k,
                                  int64_t n) {
  auto resultType = cast<RankedTensorType>(op.getResult().getType());
  Value quantizedActivation = findQ8Activation(input, k, context, op);
  if (quantizedActivation || hasMultipleNativeKQuantConsumers(input, k)) {
    if (!quantizedActivation) {
      FailureOr<Value> created =
          createQ8Activation(rewriter, op.getLoc(), context, input, k);
      if (failed(created))
        return failure();
      quantizedActivation = *created;
    }
    Value init = createGgmlEmptyTensor(rewriter, op.getLoc(), resultType,
                                       quantizedActivation);
    if (!init)
      return failure();
    auto matmul = KQuantMatmulQ8_1Op::create(
        rewriter, op.getLoc(), context, quantizedActivation, packed,
        /*activation_values=*/Value(), init,
        /*quantized_output=*/Value(), rewriter.getI64IntegerAttr(k),
        rewriter.getI64IntegerAttr(n),
        rewriter.getStringAttr(kquant::getFormatName(format.format)));
    rewriter.replaceOp(op, matmul.getResultTensors());
    return success();
  }
  Value init = createGgmlEmptyTensor(rewriter, op.getLoc(), resultType, input);
  if (!init)
    return failure();
  auto matmul = KQuantMatmulOp::create(
      rewriter, op.getLoc(), context, input, packed, init,
      rewriter.getI64IntegerAttr(k), rewriter.getI64IntegerAttr(n),
      rewriter.getStringAttr(kquant::getFormatName(format.format)));
  rewriter.replaceOp(op, matmul.getResultTensors());
  return success();
}

/// Whether `value` is, through casts of its type, an argument of its function
/// that the split marks a weight of the model (ggml.model_weight): the same
/// values on every run.
static bool isModelConstant(Value value) {
  while (auto cast = value.getDefiningOp<UnrealizedConversionCastOp>()) {
    if (cast->getNumOperands() != 1)
      return false;
    value = cast->getOperand(0);
  }
  auto argument = dyn_cast<BlockArgument>(value);
  if (!argument)
    return false;
  auto function = dyn_cast<func::FuncOp>(argument.getOwner()->getParentOp());
  if (!function || argument.getOwner() != &function.getBody().front())
    return false;
  return function.getArgAttr(argument.getArgNumber(), "ggml.model_weight") !=
         nullptr;
}

/// The rows of `input` (its extents but the last, multiplied); nothing when
/// they are known only at run time.
static std::optional<int64_t> staticRows(Value input) {
  int64_t rows = 1;
  for (int64_t extent :
       cast<RankedTensorType>(input.getType()).getShape().drop_back()) {
    if (ShapedType::isDynamic(extent))
      return std::nullopt;
    rows *= extent;
  }
  return rows;
}

/// Whether `op` is an encoder's product: its function carries no state from
/// run to run (an image's or an audio clip's encoder, not a decoder with a
/// cache), so its rows are a whole input's, never a decode step's few, and
/// its rows are not known at compile time to be fewer than a prompt's
/// (dynamic, or many).
static bool isEncoderProduct(ggml::MulMatOp op, Value input) {
  auto function = op->getParentOfType<func::FuncOp>();
  if (!function)
    return false;
  for (unsigned index : llvm::seq<unsigned>(function.getNumArguments())) {
    auto kind =
        function.getArgAttrOfType<StringAttr>(index, "ggml.source_kind");
    if (kind && kind.getValue() == "state")
      return false;
  }
  // A product of few rows (a pooled token, a class row) reads its weight
  // once in f32 (the GEMV); hipBLASLt's f16 product pays from many rows.
  const std::optional<int64_t> rows = staticRows(input);
  return !rows || *rows >= kHalfProductRows;
}

/// `op` by a dense f32, f16 or bf16 weight (a router's gate, a model kept in
/// f16, a multi-token prediction layer's gates kept in bf16) as hip.matmul
/// against the weight's rows, the weight as it is stored: a half-precision
/// one is widened to the activation's f32 by the product, as GGML's f32
/// product computes it. A weight of the model (ggml.model_weight) is marked
/// `constant_b`, so the runtime may keep what it derives from it. hip.matmul
/// pairs the weight's matrices with the input's batches one to one, or
/// repeats a single matrix across all of them; GGML's repeat along one batch
/// dimension but not the other is neither.
static LogicalResult denseMatmul(ggml::MulMatOp op, PatternRewriter &rewriter,
                                 Value context, Value input,
                                 Value weightOperand) {
  auto weightType = cast<RankedTensorType>(weightOperand.getType());
  auto resultType = cast<RankedTensorType>(op.getResult().getType());
  if (!weightType.getElementType().isF16() &&
      !weightType.getElementType().isBF16() &&
      !weightType.getElementType().isF32())
    return op.emitOpError("HIP lowering requires a dense f16/bf16/f32 weight");
  const bool oneMatrix =
      weightType.getDimSize(0) == 1 && weightType.getDimSize(1) == 1;
  for (int64_t dimension = 0; dimension < 2 && !oneMatrix; ++dimension) {
    if (!haveEquivalentGgmlDimensionExtent(weightOperand, dimension, input,
                                           dimension)) {
      return op.emitOpError()
             << "cannot lower GGML repeated matrix batch dimension "
             << dimension << " to HIP broadcasting";
    }
  }
  // The fastest product that keeps what the precisions ask for
  // (MulMatProducts.h). An encoder's product by a half-precision weight may
  // be in f16 or bf16: its rows rounded to that type and its output of it,
  // explicit so that the ops around it read and write such rows themselves
  // (convert-ggml-to-hip's row programs take the casts) - hipBLASLt's f16 or
  // bf16 product, as ggml-hip computes it, rather than an f32 one by the
  // weight widened; a bf16 product by an f16 weight narrows the weight too.
  // Otherwise the runtime's product by an f16 weight scales many rows into
  // f16 (wrap_dense_weight_matmul, ScaledF16); one that must stay f32 widens
  // the weight here, so that the runtime's product is an f32 one.
  const Type weightElement = weightType.getElementType();
  const MulMatWeight weight = weightElement.isF16()    ? MulMatWeight::F16
                              : weightElement.isBF16() ? MulMatWeight::BF16
                                                       : MulMatWeight::F32;
  if (std::optional<StringRef> reason = mulMatRefusal(op, weight))
    return op.emitOpError("HIP lowering does not take the product's "
                          "parameters: ")
           << *reason;
  // mulMatRefusal found a product without halfRows, a tail of the products
  // with it.
  const bool constantWeight = isModelConstant(weightOperand);
  const MulMatProduct product = *selectMulMatProduct(
      op, weight,
      /*halfRows=*/constantWeight && isEncoderProduct(op, input));
  const bool halfProduct =
      product == MulMatProduct::F16 || product == MulMatProduct::BF16;
  Value lhs = input;
  Value rhs = weightOperand;
  RankedTensorType productType = resultType;
  if (halfProduct) {
    const Type element = product == MulMatProduct::F16
                             ? Type(rewriter.getF16Type())
                             : Type(rewriter.getBF16Type());
    lhs = castTensor(rewriter, op.getLoc(), context, input, element);
    if (!lhs)
      return failure();
    if (element != weightElement) {
      rhs = castTensor(rewriter, op.getLoc(), context, weightOperand, element);
      if (!rhs)
        return failure();
    }
    productType = RankedTensorType::get(resultType.getShape(), element);
  } else if (product == MulMatProduct::F32 && weightElement.isF16() &&
             runtimeMayScaleRows(staticRows(input), oneMatrix)) {
    // Where the runtime would scale the rows into f16: a decode step's few
    // rows read the f16 weight as stored, in f32, unconverted.
    rhs = castTensor(rewriter, op.getLoc(), context, weightOperand,
                     rewriter.getF32Type());
    if (!rhs)
      return failure();
  }
  Value init =
      createGgmlMatmulEmptyTensor(rewriter, op.getLoc(), productType, lhs, rhs);
  if (!init)
    return failure();
  auto matmul = hip::MatmulOp::create(rewriter, op.getLoc(), context, lhs, rhs,
                                      init, /*transA=*/0, /*transB=*/1);
  // A weight converted here is no longer the model's buffer.
  if (constantWeight && rhs == weightOperand)
    matmul.setConstantB(true);
  Value result = matmul.getResultTensors().front();
  if (halfProduct) {
    result = castTensor(rewriter, op.getLoc(), context, result,
                        rewriter.getF32Type());
    if (!result)
      return failure();
  }
  rewriter.replaceOp(op, result);
  return success();
}

/// A hip.constant of `value` at the start of `op`'s function - the one there
/// already when another product made it - so that the products of a graph
/// that need the same constant, and what they compute from it alone, are one.
/// (hip.constant: the code's constants are on the device.)
static Value getOrCreateEntryConstant(PatternRewriter &rewriter, Operation *op,
                                      DenseElementsAttr value) {
  Block &entry = op->getParentOfType<func::FuncOp>().getBody().front();
  for (auto constant : entry.getOps<hip::ConstantOp>())
    if (constant.getValueAttr() == value)
      return constant.getResult();
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(&entry);
  return hip::ConstantOp::create(rewriter, op->getLoc(),
                                 cast<RankedTensorType>(value.getType()), value)
      .getResult();
}

/// `value`'s batch and row dimensions transposed ([S, A, B, C] to
/// [S, B, A, C]).
static Value transposeBatches(PatternRewriter &rewriter, Location loc,
                              Value context, Value value) {
  constexpr std::array<int64_t, 4> kPermutation = {0, 2, 1, 3};
  auto type = cast<RankedTensorType>(value.getType());
  SmallVector<int64_t> shape;
  SmallVector<Value> dynamicSizes;
  for (int64_t dimension : kPermutation) {
    shape.push_back(type.getDimSize(dimension));
    if (type.isDynamicDim(dimension))
      dynamicSizes.push_back(
          tensor::DimOp::create(rewriter, loc, value, dimension));
  }
  Value init = tensor::EmptyOp::create(rewriter, loc, shape,
                                       type.getElementType(), dynamicSizes);
  auto transpose =
      hip::TransposeOp::create(rewriter, loc, context, value, init,
                               rewriter.getI64ArrayAttr(kPermutation));
  transpose->setAttr("ggml.contiguous", rewriter.getBoolAttr(true));
  return transpose->getResult(0);
}

/// `value` [A, B, C, D] regrouped as `sizes` ([1, A * B, C, D] or back): the
/// same elements in order.
static Value regroupLeading(PatternRewriter &rewriter, Location loc,
                            Value value, ArrayRef<OpFoldResult> sizes) {
  auto type = cast<RankedTensorType>(value.getType());
  const SmallVector<ReassociationIndices> leading = {{0, 1}, {2}, {3}};
  int64_t rows = ShapedType::kDynamic;
  if (!type.isDynamicDim(0) && !type.isDynamicDim(1))
    rows = type.getDimSize(0) * type.getDimSize(1);
  Value collapsed = tensor::CollapseShapeOp::create(
      rewriter, loc,
      RankedTensorType::get({rows, type.getDimSize(2), type.getDimSize(3)},
                            type.getElementType()),
      value, leading);
  SmallVector<int64_t> shape;
  for (OpFoldResult size : sizes)
    shape.push_back(getConstantIntValue(size).value_or(ShapedType::kDynamic));
  return tensor::ExpandShapeOp::create(
      rewriter, loc, RankedTensorType::get(shape, type.getElementType()),
      collapsed, leading, sizes);
}

/// A packed weight of several matrices, one per batch of the input (a
/// latent attention's per-head projections: [1, H, N, K] by [S, H, T, K]),
/// as GGML's expert-indexed product whose experts are the matrices: each of
/// the S * T tokens routed to every matrix in turn, its routes the input's
/// batches (hip.kquant_mul_mat_id_q8_1 over [1, S * T, H, K], the expert ids
/// a constant row expanded to every token, the batches transposed in and
/// out; the permutes around such a product undo the transposes). An input
/// of R times as many batches as matrices reads each matrix for R batches in
/// a row, as GGML broadcasts it. The native kernels read the matrices as
/// they are stored, as they read a mixture's experts.
static LogicalResult routedPackedMatmul(ggml::MulMatOp op,
                                        PatternRewriter &rewriter,
                                        Value context, Value input,
                                        UnrealizedConversionCastOp packed,
                                        const GgmlKQuantFormatInfo &format) {
  auto inputType = cast<RankedTensorType>(input.getType());
  auto weightType = cast<RankedTensorType>(op.getWeight().getType());
  const int64_t matrices = weightType.getDimSize(1);
  const int64_t routes = inputType.getDimSize(1);
  if (ShapedType::isDynamic(routes) || routes % matrices != 0 ||
      routes > std::numeric_limits<int32_t>::max())
    return op.emitOpError("HIP lowering reads a packed weight's matrices for "
                          "a static multiple of as many input batches");
  Value bytes = packed.getInputs().front();
  auto bytesType = cast<RankedTensorType>(bytes.getType());
  const Location loc = op.getLoc();
  const int64_t n = weightType.getDimSize(2);
  const int64_t k = weightType.getDimSize(3);

  // [S, H, T, K] -> [S, T, H, K] -> [1, S * T, H, K].
  Value tokenMajor = transposeBatches(rewriter, loc, context, input);
  const OpFoldResult sequences =
      tensor::getMixedSize(rewriter, loc, tokenMajor, 0);
  const OpFoldResult sequenceTokens =
      tensor::getMixedSize(rewriter, loc, tokenMajor, 1);
  const bool oneSequence = getConstantIntValue(sequences) == 1;
  OpFoldResult tokens = sequenceTokens;
  if (oneSequence && !getConstantIntValue(tokens)) {
    // The tokens as the request's symbols give them: one value for every
    // such product of the graph, so their expert ids are one expansion.
    std::optional<mlir::ggml::ShapeExprView> extent =
        mlir::ggml::getShapeExprView(
            getGgmlDimensionExpression(op.getInput(), 2, 4));
    SymbolValues symbols(op, rewriter);
    if (Value size = extent ? symbols.materialize(*extent) : Value())
      tokens = size;
  }
  if (!oneSequence) {
    std::optional<int64_t> staticSequences = getConstantIntValue(sequences);
    std::optional<int64_t> staticSequenceTokens =
        getConstantIntValue(sequenceTokens);
    tokens =
        staticSequences && staticSequenceTokens
            ? OpFoldResult(rewriter.getIndexAttr(*staticSequences *
                                                 *staticSequenceTokens))
            : OpFoldResult(
                  arith::MulIOp::create(
                      rewriter, loc,
                      getValueOrCreateConstantIndexOp(rewriter, loc, sequences),
                      getValueOrCreateConstantIndexOp(rewriter, loc,
                                                      sequenceTokens))
                      .getResult());
    tokenMajor = regroupLeading(rewriter, loc, tokenMajor,
                                {rewriter.getIndexAttr(1), tokens,
                                 rewriter.getIndexAttr(routes),
                                 rewriter.getIndexAttr(k)});
  }
  FailureOr<Value> quantized =
      createQ8Activation(rewriter, loc, context, tokenMajor, k);
  if (failed(quantized))
    return failure();
  Value table = tensor::CollapseShapeOp::create(
      rewriter, loc,
      RankedTensorType::get({bytesType.getNumElements()},
                            bytesType.getElementType()),
      bytes, SmallVector<ReassociationIndices>{{0, 1, 2, 3}});

  // Route r of every token reads matrix r / (routes / matrices).
  auto rowType =
      RankedTensorType::get({1, 1, 1, routes}, rewriter.getI32Type());
  SmallVector<int32_t> row(static_cast<size_t>(routes));
  for (auto [route, expert] : llvm::enumerate(row))
    expert = static_cast<int32_t>(route / (routes / matrices));
  Value idsRow = getOrCreateEntryConstant(
      rewriter, op, DenseElementsAttr::get(rowType, ArrayRef<int32_t>(row)));
  const int64_t staticTokens =
      getConstantIntValue(tokens).value_or(ShapedType::kDynamic);
  SmallVector<Value> tokenSizes;
  if (ShapedType::isDynamic(staticTokens))
    tokenSizes.push_back(
        getValueOrCreateConstantIndexOp(rewriter, loc, tokens));
  Value idsInit =
      tensor::EmptyOp::create(rewriter, loc, {1, 1, staticTokens, routes},
                              rewriter.getI32Type(), tokenSizes);
  Value expertIds =
      hip::ExpandOp::create(
          rewriter, loc, context, idsRow,
          shapeTensor(rewriter, loc,
                      {rewriter.getIndexAttr(1), rewriter.getIndexAttr(1),
                       tokens, rewriter.getIndexAttr(routes)}),
          idsInit)
          ->getResult(0);

  Value init =
      tensor::EmptyOp::create(rewriter, loc, {1, staticTokens, routes, n},
                              rewriter.getF32Type(), tokenSizes);
  Value routed =
      KQuantMulMatIdQ8_1Op::create(
          rewriter, loc, context, *quantized, table, expertIds,
          /*bias=*/Value(), init, /*quantized_output=*/Value(),
          rewriter.getI64IntegerAttr(k), rewriter.getI64IntegerAttr(n),
          rewriter.getI64IntegerAttr(matrices),
          rewriter.getStringAttr(kquant::getFormatName(format.format)))
          .getResultTensors()
          .front();
  // [1, S * T, H, N] -> [S, T, H, N] -> [S, H, T, N].
  if (!oneSequence)
    routed = regroupLeading(rewriter, loc, routed,
                            {sequences, sequenceTokens,
                             rewriter.getIndexAttr(routes),
                             rewriter.getIndexAttr(n)});
  rewriter.replaceOp(op, transposeBatches(rewriter, loc, context, routed));
  if (packed->use_empty())
    rewriter.eraseOp(packed);
  return success();
}

struct MulMatToHip final : OpRewritePattern<ggml::MulMatOp> {
  MulMatToHip(MLIRContext *context, const llvm::StringSet<> &packedEncodings)
      : OpRewritePattern(context), packedEncodings(packedEncodings) {}

  // Encodings to lower to hip.matmul_packed (owned by the pass).
  const llvm::StringSet<> &packedEncodings;

  LogicalResult matchAndRewrite(ggml::MulMatOp op,
                                PatternRewriter &rewriter) const override {
    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context)) {
      return failure();
    }

    Value input = op.getInput();
    Value weightOperand = op.getWeight();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto weightType = dyn_cast<RankedTensorType>(weightOperand.getType());
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!inputType || !weightType || !resultType || inputType.getRank() != 4 ||
        weightType.getRank() != 4 || resultType.getRank() != 4) {
      return op.emitOpError("HIP lowering requires rank-4 tensor operands");
    }
    const Type activationType = inputType.getElementType();
    if (!(activationType.isF32() || activationType.isF16() ||
          activationType.isBF16()) ||
        !resultType.getElementType().isF32()) {
      return op.emitOpError("HIP lowering requires f32, f16 or bf16 "
                            "activations and an f32 result");
    }
    if (!haveEquivalentGgmlDimensionExtent(weightOperand, 3, input, 3) ||
        !haveEquivalentGgmlDimensionExtent(input, 0, op.getResult(), 0) ||
        !haveEquivalentGgmlDimensionExtent(input, 1, op.getResult(), 1) ||
        !haveEquivalentGgmlDimensionExtent(input, 2, op.getResult(), 2) ||
        !haveEquivalentGgmlDimensionExtent(weightOperand, 2, op.getResult(),
                                           3)) {
      return op.emitOpError(
          "HIP lowering cannot prove GGML matrix/result dimension identities");
    }
    // Half-precision activations (an im2col's, a convolution's patches) are
    // widened to f32 first: the product is GGML's f32 one either way.
    if (!activationType.isF32()) {
      input = castTensor(rewriter, op.getLoc(), *context, input,
                         rewriter.getF32Type());
      if (!input)
        return op.emitOpError("cannot widen the activations to f32");
    }

    // A packed weight the caller hands over (a ggml backend's split reads
    // the model's tensors where llama.cpp loaded them): its bytes, [1, 1, N,
    // row bytes], behind a cast to its type (lowerPackedRuntimeWeights).
    auto cast = weightOperand.getDefiningOp<UnrealizedConversionCastOp>();
    if (!cast || cast.getInputs().size() != 1)
      return denseMatmul(op, rewriter, *context, input, weightOperand);
    // A packed weight's products read their activations in Q8_1.
    if (std::optional<StringRef> reason =
            mulMatRefusal(op, MulMatWeight::Quantized))
      return op.emitOpError("HIP lowering does not take the product's "
                            "parameters: ")
             << *reason;
    Value bytes = cast.getInputs().front();
    auto bytesType = dyn_cast<RankedTensorType>(bytes.getType());
    auto encoding = cast->getAttrOfType<StringAttr>("ggml.source_encoding");
    std::optional<GgmlKQuantFormatInfo> packedFormat =
        encoding ? getGgmlKQuantFormatInfo(encoding.getValue()) : std::nullopt;
    const int64_t n = weightType.getDimSize(2);
    const int64_t k = weightType.getDimSize(3);
    const bool staticMatrix =
        bytesType && bytesType.hasStaticShape() &&
        weightType.getDimSize(0) == 1 && weightType.getDimSize(1) == 1 &&
        !ShapedType::isDynamic(n) && !ShapedType::isDynamic(k);
    if (staticMatrix && succeeded(tryLowerPackedMatmul(
                            op, rewriter, *context, cast, packedEncodings))) {
      if (cast->use_empty())
        rewriter.eraseOp(cast);
      return success();
    }
    if (bytesType && bytesType.hasStaticShape() && packedFormat &&
        weightType.hasStaticShape() && weightType.getDimSize(0) == 1 &&
        weightType.getDimSize(1) > 1 && k % packedFormat->blockElements == 0)
      return routedPackedMatmul(op, rewriter, *context, input, cast,
                                *packedFormat);
    if (!staticMatrix || !packedFormat || k % packedFormat->blockElements != 0)
      return op.emitOpError("a packed runtime weight must be one static "
                            "matrix of whole blocks the native kernels read");
    Value flat = tensor::CollapseShapeOp::create(
        rewriter, op.getLoc(),
        RankedTensorType::get({bytesType.getNumElements()},
                              bytesType.getElementType()),
        bytes, SmallVector<ReassociationIndices>{{0, 1, 2, 3}});
    if (failed(packedMatmul(op, rewriter, *context, input, flat, *packedFormat,
                            k, n)))
      return failure();
    if (cast->use_empty())
      rewriter.eraseOp(cast);
    return success();
  }
};

/// GGML's expert-indexed product by packed K-quant experts the caller hands
/// over: the activations [1, tokens, routes, K] quantized to Q8_1 once,
/// then hip.kquant_mul_mat_id_q8_1 reads each route's expert matrix where
/// llama.cpp loaded the experts ([1, E, N, row bytes] behind its cast).
///
///   weights     [1, experts, rows, reduction]
///   activations [1, tokens, activation_routes, reduction]
///   expert_ids  [1, 1, tokens, selected_experts]
///   result      [1, tokens, selected_experts, rows]
struct MulMatIdToHip final : OpRewritePattern<ggml::MulMatIdOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ggml::MulMatIdOp op,
                                PatternRewriter &rewriter) const override {
    const Location loc = op.getLoc();
    auto weightsType = cast<RankedTensorType>(op.getWeights().getType());
    auto activationsType =
        cast<RankedTensorType>(op.getActivations().getType());
    auto idsType = cast<RankedTensorType>(op.getExpertIds().getType());
    auto resultType = cast<RankedTensorType>(op.getResult().getType());
    if (!activationsType.getElementType().isF32() ||
        !resultType.getElementType().isF32())
      return op.emitOpError("HIP lowering requires f32 activations and result");
    // The experts' products read their activations in Q8_1.
    if (std::optional<StringRef> reason =
            mulMatRefusal(op, MulMatWeight::Quantized))
      return op.emitOpError("HIP lowering does not take the product's "
                            "parameters: ")
             << *reason;

    const int64_t expertCount = weightsType.getDimSize(1);
    const int64_t n = weightsType.getDimSize(2);
    const int64_t k = weightsType.getDimSize(3);
    const int64_t activationRoutes = activationsType.getDimSize(2);
    const int64_t selectedExperts = idsType.getDimSize(3);
    for (int64_t extent :
         {expertCount, n, k, activationRoutes, selectedExperts}) {
      if (ShapedType::isDynamic(extent) || extent <= 0)
        return op.emitOpError("HIP lowering requires static positive expert, "
                              "row, reduction and route extents");
    }
    if (!haveEquivalentGgmlDimensionExtent(op.getWeights(), 3,
                                           op.getActivations(), 3) ||
        !haveEquivalentGgmlDimensionExtent(op.getActivations(), 1,
                                           op.getExpertIds(), 2) ||
        !haveEquivalentGgmlDimensionExtent(op.getExpertIds(), 2, op.getResult(),
                                           1) ||
        !haveEquivalentGgmlDimensionExtent(op.getExpertIds(), 3, op.getResult(),
                                           2) ||
        !haveEquivalentGgmlDimensionExtent(op.getWeights(), 2, op.getResult(),
                                           3))
      return op.emitOpError(
          "HIP lowering cannot prove GGML expert/result dimension identities");

    auto cast = op.getWeights().getDefiningOp<UnrealizedConversionCastOp>();
    auto encoding =
        cast ? cast->getAttrOfType<StringAttr>("ggml.source_encoding")
             : StringAttr();
    std::optional<GgmlKQuantFormatInfo> packedFormat =
        encoding ? getGgmlKQuantFormatInfo(encoding.getValue()) : std::nullopt;
    Value bytes = cast && cast.getInputs().size() == 1
                      ? cast.getInputs().front()
                      : Value();
    auto bytesType =
        bytes ? dyn_cast<RankedTensorType>(bytes.getType()) : nullptr;
    int64_t expectedBytes = 0;
    if (!packedFormat || !bytesType || !bytesType.hasStaticShape() ||
        k % packedFormat->blockElements != 0 ||
        llvm::MulOverflow(expertCount, n, expectedBytes) ||
        llvm::MulOverflow(expectedBytes, k / packedFormat->blockElements,
                          expectedBytes) ||
        llvm::MulOverflow(expectedBytes,
                          kquant::getBlockBytes(packedFormat->format),
                          expectedBytes) ||
        bytesType.getNumElements() != expectedBytes)
      return op.emitOpError("HIP lowering takes packed K-quant experts of "
                            "whole blocks the native kernels read");

    FailureOr<Value> context = getHipContext(op, rewriter);
    if (failed(context))
      return failure();
    Value packed = tensor::CollapseShapeOp::create(
        rewriter, loc,
        RankedTensorType::get({expectedBytes}, bytesType.getElementType()),
        bytes, SmallVector<ReassociationIndices>{{0, 1, 2, 3}});
    Value quantized = findQ8Activation(op.getActivations(), k, *context, op);
    if (!quantized) {
      FailureOr<Value> created =
          createQ8Activation(rewriter, loc, *context, op.getActivations(), k);
      if (failed(created))
        return failure();
      quantized = *created;
    }
    Value init = createGgmlEmptyTensor(rewriter, loc, resultType, quantized);
    if (!init)
      return failure();
    auto projected = KQuantMulMatIdQ8_1Op::create(
        rewriter, loc, *context, quantized, packed, op.getExpertIds(),
        /*bias=*/Value(), init, /*quantized_output=*/Value(),
        rewriter.getI64IntegerAttr(k), rewriter.getI64IntegerAttr(n),
        rewriter.getI64IntegerAttr(expertCount),
        rewriter.getStringAttr(kquant::getFormatName(packedFormat->format)));
    rewriter.replaceOp(op, projected.getResultTensors());
    if (cast->use_empty())
      rewriter.eraseOp(cast);
    return success();
  }
};

} // namespace

void populateGgmlMatmulConversionPatterns(
    RewritePatternSet &patterns, const llvm::StringSet<> &packedEncodings) {
  patterns.add<MulMatToHip>(patterns.getContext(), packedEncodings);
  patterns.add<MulMatIdToHip>(patterns.getContext());
}

} // namespace hip
} // namespace mlir

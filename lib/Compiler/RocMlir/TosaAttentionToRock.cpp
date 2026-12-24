/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Compiler/RocMlir/TosaAttentionToRock.h"

#include "hip/Conversion/HipToTosa/TosaAttention.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Rock/IR/Rock.h"
#include "mlir/Dialect/Rock/utility/loweringUtils.h"
#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <utility>

namespace mlir {
namespace hip {

namespace {

using ScoreShape = TosaAttentionAttrs::ScoreShape;

bool isAttentionOp(tosa::CustomOp op) {
  return op.getOperatorName() == kTosaAttentionOperator &&
         op.getDomainName() == kTosaAttentionDomain;
}

/// One attention op, read and checked against the contract of
/// TosaAttention.h.
struct Attention {
  TosaAttentionAttrs attrs;
  Value queries;
  Value keys;
  Value values;
  /// The factor, when the attributes name one, then the terms.
  SmallVector<Value, 4> scoreInputs;
  SmallVector<ScoreShape, 4> scoreShapes;
  Value lastValidKey;
  /// [G, S, T] f32: the scores the softmax reads.
  RankedTensorType scoreType;
  RankedTensorType resultType;
};

/// Whether `type` is a float type the op takes: one that the f32 scores hold
/// exactly (f16, bf16, f32). The body widens an input to f32 and never
/// narrows one.
bool isScoreFloat(Type type) {
  auto floatType = dyn_cast<FloatType>(type);
  return floatType && floatType.getWidth() <= 32;
}

/// A static [.., .., ..] tensor type of such a float type, or null.
RankedTensorType groupedFloatType(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor || !tensor.hasStaticShape() || tensor.getRank() != 3 ||
      !isScoreFloat(tensor.getElementType()))
    return nullptr;
  return tensor;
}

/// Reads `op`. On failure `error` names the part of the contract that the op
/// breaks.
std::optional<Attention> readAttention(tosa::CustomOp op, std::string &error) {
  Attention attention;
  std::optional<TosaAttentionAttrs> attrs =
      TosaAttentionAttrs::decode(op.getImplementationAttrs(), &error);
  if (!attrs) {
    error = "implementation_attrs: " + error;
    return std::nullopt;
  }
  attention.attrs = *attrs;

  OperandRange inputs = op.getInputList();
  if (inputs.size() != attrs->numInputs() || op.getOutputList().size() != 1) {
    error = "the attributes describe " + std::to_string(attrs->numInputs()) +
            " inputs and one result";
    return std::nullopt;
  }

  attention.queries = inputs[0];
  attention.keys = inputs[1];
  attention.values = inputs[2];
  RankedTensorType queries = groupedFloatType(inputs[0].getType());
  RankedTensorType keys = groupedFloatType(inputs[1].getType());
  RankedTensorType values = groupedFloatType(inputs[2].getType());
  if (!queries || !keys || !values ||
      queries.getElementType() != keys.getElementType() ||
      queries.getElementType() != values.getElementType()) {
    error = "the queries, keys and values are static rank-3 tensors of one "
            "float type of at most 32 bits";
    return std::nullopt;
  }
  const int64_t groups = queries.getDimSize(0);
  const int64_t seqQ = queries.getDimSize(1);
  const int64_t seqKV = values.getDimSize(1);
  SmallVector<int64_t, 3> keyShape = {groups, seqKV, queries.getDimSize(2)};
  if (attrs->keyColumns)
    std::swap(keyShape[1], keyShape[2]);
  if (keys.getShape() != ArrayRef<int64_t>(keyShape) ||
      values.getDimSize(0) != groups) {
    error = "the keys and values do not fit the queries: expected keys [G, " +
            std::string(attrs->keyColumns ? "H, T" : "T, H") +
            "] and values [G, T, Hv]";
    return std::nullopt;
  }
  attention.resultType = RankedTensorType::get(
      {groups, seqQ, values.getDimSize(2)}, queries.getElementType());
  if (op.getOutputList()[0].getType() != attention.resultType) {
    error = "the result is not [G, S, Hv] of the type of the queries";
    return std::nullopt;
  }
  attention.scoreType = RankedTensorType::get(
      {groups, seqQ, seqKV}, Float32Type::get(op.getContext()));

  // A factor or a term fits its shape when it has the rank of the shape,
  // broadcasts to it, and the shape holds the scores. The flags of a term
  // with a fill value are bytes; every other input is a float.
  auto addScoreInput = [&](Value input, const ScoreShape &shape, bool flags) {
    auto type = dyn_cast<RankedTensorType>(input.getType());
    if (!type || !type.hasStaticShape() ||
        (flags ? !type.getElementType().isSignlessInteger(8)
               : !isScoreFloat(type.getElementType())) ||
        type.getRank() != static_cast<int64_t>(shape.size()) ||
        ShapedType::getNumElements(shape) !=
            attention.scoreType.getNumElements())
      return false;
    for (auto [extent, full] : llvm::zip_equal(type.getShape(), shape))
      if (extent != full && extent != 1)
        return false;
    attention.scoreInputs.push_back(input);
    attention.scoreShapes.push_back(shape);
    return true;
  };
  unsigned next = 3;
  if (attrs->factor &&
      !addScoreInput(inputs[next++], *attrs->factor, /*flags=*/false)) {
    error = "the factor is not a float tensor of at most 32 bits that "
            "broadcasts to its shape, a view of the scores";
    return std::nullopt;
  }
  for (const TosaAttentionAttrs::Term &term : attrs->terms)
    if (!addScoreInput(inputs[next++], term.shape, term.fill.has_value())) {
      error = "input " + std::to_string(next - 1) +
              (term.fill ? ", the flags of a term with a fill value, is not "
                           "an i8 tensor"
                         : ", a term, is not a float tensor of at most 32 "
                           "bits") +
              " that broadcasts to its shape, a view of the scores";
      return std::nullopt;
    }
  if (attrs->lastValidKey) {
    attention.lastValidKey = inputs[next];
    auto type = dyn_cast<RankedTensorType>(inputs[next].getType());
    if (!type || type.getRank() != 1 || type.getDimSize(0) != groups ||
        !type.getElementType().isSignlessInteger(32)) {
      error = "the last valid key is not an i32 for each group";
      return std::nullopt;
    }
  }
  return attention;
}

/// `input` as a [G, S, T] input of the pre-softmax body: broadcast to the
/// view of the scores it applies to, and viewed back. The body reads an
/// input through views only, so the broadcast is a rock.transform.
Value scoreView(ImplicitLocOpBuilder &b, Value input, const ScoreShape &shape,
                RankedTensorType scoreType) {
  Value full = rock::insertBroadcast(b, b.getLoc(), input, shape);
  auto type = cast<RankedTensorType>(full.getType());
  if (type.getShape() == scoreType.getShape())
    return full;
  ArrayRef<int64_t> scores = scoreType.getShape();
  return tosa::ReshapeOp::create(
      b, type.clone(scores), full,
      tosa::ConstShapeOp::create(
          b, tosa::shapeType::get(b.getContext(), scores.size()),
          b.getIndexTensorAttr(scores)));
}

/// The pre-softmax body: scale * factor * qk, then the terms in order, in
/// f32. A term is added, or its flags select between the scores and its fill
/// value: a selection, not an addition of the fill value, so that a score
/// that is not finite is replaced too. Every block argument has one use,
/// which keeps one view chain per argument.
///
/// `scale`, `factorScale` and `fills` are the constants in front of the op
/// that the body reads: the scale, the scalar behind the factor (null
/// without one), and for each term with a fill value the zero its flags
/// are compared with and the fill value.
void emitScoreBody(ImplicitLocOpBuilder &b, rock::AttentionOp op,
                   const Attention &attention, Value scale, Value factorScale,
                   ArrayRef<Value> scoreInputs,
                   ArrayRef<std::pair<Value, Value>> fills) {
  RankedTensorType scoreType = attention.scoreType;
  Block *body = &op.getPreSoftmaxBody().emplaceBlock();
  ImplicitLocOpBuilder inBody(b.getLoc(), OpBuilder::atBlockEnd(body));
  auto addArgument = [&](Type elementType) -> Value {
    Value argument =
        body->addArgument(scoreType.clone(elementType), b.getLoc());
    // The scores never exist in half precision: the products widen before
    // the scale, and the softmax reads f32.
    if (elementType == scoreType.getElementType())
      return argument;
    return arith::ExtFOp::create(inBody, scoreType, argument);
  };
  auto elementTypeOf = [](Value value) {
    return cast<RankedTensorType>(value.getType()).getElementType();
  };

  Value scores = addArgument(attention.resultType.getElementType());
  if (scale)
    scores = arith::MulFOp::create(inBody, scores, scale);
  if (attention.attrs.factor) {
    scores = arith::MulFOp::create(
        inBody, scores, addArgument(elementTypeOf(scoreInputs.front())));
    scoreInputs = scoreInputs.drop_front();
    // A scalar behind the factor stays behind it, as in the graph.
    if (factorScale)
      scores = arith::MulFOp::create(inBody, scores, factorScale);
  }
  for (auto [input, term] :
       llvm::zip_equal(scoreInputs, attention.attrs.terms)) {
    if (!term.fill) {
      scores = arith::AddFOp::create(inBody, scores,
                                     addArgument(elementTypeOf(input)));
      continue;
    }
    // A flag is set when its byte is not 0, as a hip.where reads it.
    auto [zero, fill] = fills.front();
    fills = fills.drop_front();
    Value flags =
        body->addArgument(scoreType.clone(elementTypeOf(input)), b.getLoc());
    Value set =
        arith::CmpIOp::create(inBody, arith::CmpIPredicate::ne, flags, zero);
    scores = term.fillWhereSet
                 ? arith::SelectOp::create(inBody, set, fill, scores)
                 : arith::SelectOp::create(inBody, set, scores, fill);
  }
  rock::YieldOp::create(inBody, ValueRange{scores});
}

/// Replaces `op` with the rock.attention that `attention` describes.
void emitRockAttention(tosa::CustomOp op, const Attention &attention) {
  ImplicitLocOpBuilder b(op.getLoc(), op);
  const TosaAttentionAttrs &attrs = attention.attrs;
  RankedTensorType scoreType = attention.scoreType;

  SmallVector<Value, 4> scoreInputs;
  for (auto [input, shape] :
       llvm::zip_equal(attention.scoreInputs, attention.scoreShapes))
    scoreInputs.push_back(scoreView(b, input, shape, scoreType));

  // The scale is a constant in front of the op, which the body reads.
  Value scale;
  if (attrs.scale != 1.0f)
    scale = tosa::ConstOp::create(
        b, scoreType, DenseElementsAttr::get(scoreType, attrs.scale));

  Value factorScale;
  if (attrs.factorScale != 1.0f)
    factorScale = tosa::ConstOp::create(
        b, scoreType, DenseElementsAttr::get(scoreType, attrs.factorScale));

  SmallVector<std::pair<Value, Value>, 1> fills;
  for (auto [input, term] : llvm::zip_equal(
           ArrayRef(attention.scoreInputs).take_back(attrs.terms.size()),
           attrs.terms)) {
    if (!term.fill)
      continue;
    RankedTensorType flagsType = scoreType.clone(
        cast<RankedTensorType>(input.getType()).getElementType());
    Value zero = tosa::ConstOp::create(
        b, flagsType,
        DenseElementsAttr::get(
            flagsType, b.getIntegerAttr(flagsType.getElementType(), 0)));
    Value fill = tosa::ConstOp::create(
        b, scoreType, DenseElementsAttr::get(scoreType, *term.fill));
    fills.emplace_back(zero, fill);
  }

  IntegerAttr one = b.getI32IntegerAttr(1);
  auto rockAttention = rock::AttentionOp::create(
      b, attention.resultType, /*lse=*/Type(), attention.queries,
      attention.keys, attention.values, scoreInputs, attention.lastValidKey,
      /*prefixOffset=*/Value(), /*numHeadsQ=*/one, /*numHeadsKV=*/one,
      /*qTransposed=*/UnitAttr(),
      // Keys given as [G, T, H], the layout of the values, are the
      // transposed form of the kernel's [G, H, T].
      attrs.keyColumns ? UnitAttr() : b.getUnitAttr(),
      /*vTransposed=*/UnitAttr(), /*oTransposed=*/UnitAttr(),
      attrs.causal ? b.getUnitAttr() : UnitAttr(), /*splitKV=*/one,
      /*slidingWindowLookBack=*/IntegerAttr(), /*causalLookBack=*/IntegerAttr(),
      TypeAttr::get(scoreType.getElementType()), /*params0=*/nullptr,
      /*params1=*/nullptr);
  emitScoreBody(b, rockAttention, attention, scale, factorScale, scoreInputs,
                fills);

  op.getOutputList()[0].replaceAllUsesWith(rockAttention.getResult());
  op->erase();
}

class TosaAttentionToRockPass
    : public PassWrapper<TosaAttentionToRockPass, OperationPass<func::FuncOp>> {
public:
  StringRef getArgument() const final { return "tosa-attention-to-rock"; }
  StringRef getDescription() const final {
    return "Convert the attention tosa.custom op to rock.attention";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<rock::RockDialect, arith::ArithDialect>();
  }

  void runOnOperation() override {
    // First check every attention op; a malformed op leaves the function as
    // it is. Only the ops are kept: lowering one op erases it, so an operand
    // Value read now can be stale when a later op reads its result.
    SmallVector<tosa::CustomOp, 1> attentionOps;
    bool failed = false;
    getOperation().walk([&](tosa::CustomOp op) {
      if (!isAttentionOp(op))
        return;
      std::string error;
      if (!readAttention(op, error)) {
        op.emitError() << "malformed attention op: " << error;
        failed = true;
        return;
      }
      attentionOps.push_back(op);
    });
    if (failed)
      return signalPassFailure();
    // Read each op again right before it is lowered, so its operands include
    // the results of the attention ops lowered before it.
    for (tosa::CustomOp op : attentionOps) {
      std::string error;
      std::optional<Attention> attention = readAttention(op, error);
      assert(attention && "attention op was checked in the first walk");
      emitRockAttention(op, *attention);
    }
  }
};

} // namespace

std::unique_ptr<Pass> createTosaAttentionToRockPass() {
  return std::make_unique<TosaAttentionToRockPass>();
}

void registerTosaAttentionToRockPass() {
  PassRegistration<TosaAttentionToRockPass>();
}

} // namespace hip
} // namespace mlir

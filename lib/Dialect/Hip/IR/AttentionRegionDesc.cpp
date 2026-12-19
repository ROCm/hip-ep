/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// describeAttention for hip.rocmlir_attention: reads the separate ops of an
// attention into an AttentionDesc. The body is read in three walks from the
// softmax: down to the second product, up to the first product, and then
// forward over the ops on the scores, which is the order they evaluate in.
// Every op and every input of the region must have a part in the
// description; anything left over refuses the region.

#include "hip/Dialect/Hip/IR/AttentionDesc.h"
#include "hip/Dialect/Hip/IR/HipConstantData.h"

#include "mlir/Dialect/Tensor/IR/Tensor.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Twine.h"

#include <cmath>
#include <optional>

using namespace mlir;
using namespace mlir::hip;

namespace {

using Layout = AttentionDesc::Layout;

RankedTensorType tensorTypeOf(Value value) {
  return dyn_cast<RankedTensorType>(value.getType());
}

ArrayRef<int64_t> shapeOf(Value value) {
  return cast<ShapedType>(value.getType()).getShape();
}

Type elementTypeOf(Value value) {
  return cast<ShapedType>(value.getType()).getElementType();
}

bool isHalf(Type type) { return type.isF16() || type.isBF16(); }

/// A tensor.expand_shape or tensor.collapse_shape between static types.
bool isStaticReshape(Operation *op) {
  if (!isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(op))
    return false;
  RankedTensorType source = tensorTypeOf(op->getOperand(0));
  RankedTensorType result = tensorTypeOf(op->getResult(0));
  return source && result && source.hasStaticShape() && result.hasStaticShape();
}

/// The elements of an inline constant; null for any other value.
DenseElementsAttr inlineValuesOf(Value value) {
  auto constant = value.getDefiningOp<ConstantOp>();
  if (!constant || !constant.getValueAttr())
    return {};
  return dyn_cast<DenseElementsAttr>(constant.getValueAttr());
}

/// The value of a scalar constant: a one-element inline float constant, or
/// the hip.reciprocal of one, which is how a division by a constant arrives.
/// The reciprocal is taken in the type of the constant, as the graph does
/// (getScalarFactorValue).
std::optional<APFloat> scalarFloatOf(Value value) {
  return getScalarFactorValue(value);
}

double toDouble(APFloat value) {
  bool losesInfo = false;
  value.convert(APFloat::IEEEdouble(), APFloat::rmNearestTiesToEven,
                &losesInfo);
  return value.convertToDouble();
}

/// Whether `shape` broadcasts, aligned at the last dimension, to `full`.
bool broadcastsTo(ArrayRef<int64_t> shape, ArrayRef<int64_t> full) {
  if (shape.size() > full.size())
    return false;
  ArrayRef<int64_t> aligned = full.take_back(shape.size());
  return llvm::all_of(llvm::zip(shape, aligned), [](auto dims) {
    return std::get<0>(dims) == 1 || std::get<0>(dims) == std::get<1>(dims);
  });
}

class RegionDescriber {
public:
  explicit RegionDescriber(RocMlirAttentionOp op)
      : op(op), body(op.getBody().front()) {}

  bool run() {
    return readProbabilities() && readScoreChain() && readFirstProduct() &&
           readScoreOps() && readSecondProduct() && checkComplete();
  }

  AttentionDesc desc;
  std::string reason;

private:
  /// One op on the scores and the operand that carries the scores.
  struct ScoreOp {
    Operation *op;
    Value scores;
  };

  bool refuse(const Twine &why) {
    reason = why.str();
    return false;
  }

  bool isInput(Value value) const {
    auto argument = dyn_cast<BlockArgument>(value);
    return argument && argument.getOwner() == &body &&
           argument.getArgNumber() != 0;
  }

  /// The operand of the region behind a block argument of its body.
  Value input(Value argument) {
    unsigned index = cast<BlockArgument>(argument).getArgNumber();
    usedArguments.insert(index);
    return op.getInputs()[index - 1];
  }

  /// A value that does not carry the scores: an input of the region or a
  /// constant of its body.
  bool isSide(Value value) const {
    return isInput(value) || value.getDefiningOp<ConstantOp>() ||
           scalarFloatOf(value);
  }

  /// Marks `operation`, its inits and the constants it reads as described.
  void use(Operation *operation) {
    used.insert(operation);
    for (Value operand : operation->getOperands()) {
      Operation *def = operand.getDefiningOp();
      if (!def)
        continue;
      if (isa<tensor::EmptyOp, ConstantOp>(def))
        used.insert(def);
      else if (isa<ReciprocalOp>(def) && scalarFloatOf(operand))
        use(def);
    }
  }

  bool readProbabilities();
  bool readScoreChain();
  bool readFirstProduct();
  bool readScoreOps();
  bool readScale(ScoreOp step, Value factor, bool divides);
  bool readTerm(ScoreOp step, Value term);
  bool readFill(ScoreOp step);
  bool readSecondProduct();
  bool checkComplete();
  std::optional<Value> readScaledOperand(Value operand, StringRef name);
  bool isScoreLayout(ArrayRef<int64_t> shape) const {
    return shape == ArrayRef<int64_t>(scoreShape);
  }

  RocMlirAttentionOp op;
  Block &body;
  MiopenSoftmaxOp softmax;
  MatmulOp scoreProduct;
  MatmulOp valueProduct;
  /// The ops between the first product and the softmax, in evaluation order.
  SmallVector<ScoreOp> scoreOps;
  /// The cast of the probabilities back to the type of Q, when there is one.
  CastOp narrowing;
  /// The scores as the first product gives them: [B,N,S,T] or [G,S,T].
  SmallVector<int64_t, 4> scoreShape;
  double scale = 1.0;
  /// The scalar factors of `scale` in the order the graph applies them: on
  /// Q, on K, then on the scores.
  SmallVector<double, 4> scaleFactors;
  /// The scalar scales behind the tensor scale, and their factors in order.
  double scaleAfter = 1.0;
  SmallVector<double, 2> scaleAfterFactors;
  DenseSet<Operation *> used;
  DenseSet<unsigned> usedArguments;
};

/// From the softmax down: reshapes and at most one cast, each the only reader
/// of the value before it, end in the second product, whose result is the
/// result of the region.
bool RegionDescriber::readProbabilities() {
  for (Operation &operation : body) {
    if (auto found = dyn_cast<MiopenSoftmaxOp>(&operation)) {
      if (softmax)
        return refuse("the region holds more than one softmax");
      softmax = found;
    }
  }
  if (!softmax)
    return refuse("the region holds no softmax");
  use(softmax);

  Value probabilities = softmax->getResult(0);
  while (true) {
    if (!probabilities.hasOneUse())
      return refuse("the probabilities have more than one reader");
    OpOperand &read = *probabilities.use_begin();
    Operation *reader = read.getOwner();
    if (auto product = dyn_cast<MatmulOp>(reader)) {
      if (read.get() != product.getA() || product.getA() == product.getB())
        return refuse("the second product does not read the probabilities "
                      "as its left operand");
      valueProduct = product;
      break;
    }
    if (auto cast = dyn_cast<CastOp>(reader)) {
      if (narrowing)
        return refuse("the probabilities are cast more than once");
      narrowing = cast;
    } else if (!isStaticReshape(reader)) {
      return refuse("an op on the probabilities is not a reshape, a cast or "
                    "the second product");
    }
    use(reader);
    probabilities = reader->getResult(0);
  }
  use(valueProduct);
  auto yield = cast<YieldOp>(body.getTerminator());
  if (yield.getValues().size() != 1 ||
      yield.getValues()[0] != valueProduct->getResult(0) ||
      !valueProduct->getResult(0).hasOneUse())
    return refuse("the region does not yield the second product alone");
  return true;
}

/// From the softmax up to the first product. At each op exactly one operand
/// carries the scores; the others are inputs and constants.
bool RegionDescriber::readScoreChain() {
  Value scores = softmax.getInput();
  while (true) {
    Operation *def = scores.getDefiningOp();
    if (!def)
      return refuse("the scores are not the result of a product");
    if (!scores.hasOneUse())
      return refuse("the scores have more than one reader");
    use(def);
    if (auto product = dyn_cast<MatmulOp>(def)) {
      scoreProduct = product;
      break;
    }
    Value next;
    if (isStaticReshape(def)) {
      next = def->getOperand(0);
    } else if (auto cast = dyn_cast<CastOp>(def)) {
      next = cast.getInput();
    } else {
      SmallVector<Value, 2> candidates;
      if (auto add = dyn_cast<AddOp>(def))
        candidates = {add.getLhs(), add.getRhs()};
      else if (auto mul = dyn_cast<MulOp>(def))
        candidates = {mul.getLhs(), mul.getRhs()};
      else if (auto div = dyn_cast<DivOp>(def))
        candidates = {div.getLhs()};
      else if (auto where = dyn_cast<WhereOp>(def))
        candidates = {where.getX(), where.getY()};
      else
        return refuse("the op '" + def->getName().getStringRef() +
                      "' on the scores is not an addition, a scale, a mask, "
                      "a reshape or a cast");
      llvm::erase_if(candidates, [&](Value value) { return isSide(value); });
      if (candidates.size() != 1)
        return refuse("the op '" + def->getName().getStringRef() +
                      "' does not read the scores through one operand");
      next = candidates.front();
    }
    scoreOps.push_back({def, next});
    scores = next;
  }
  std::reverse(scoreOps.begin(), scoreOps.end());
  return true;
}

/// An operand of the first product: an input, or an input times or divided
/// by a scalar constant, which joins the scale.
std::optional<Value> RegionDescriber::readScaledOperand(Value operand,
                                                        StringRef name) {
  if (isInput(operand))
    return input(operand);
  Operation *def = operand.getDefiningOp();
  Value source;
  std::optional<APFloat> factor;
  bool divides = false;
  Value scalar;
  if (auto mul = dyn_cast_if_present<MulOp>(def)) {
    bool constantFirst = !isInput(mul.getLhs());
    source = constantFirst ? mul.getRhs() : mul.getLhs();
    scalar = constantFirst ? mul.getLhs() : mul.getRhs();
  } else if (auto div = dyn_cast_if_present<DivOp>(def)) {
    source = div.getLhs();
    scalar = div.getRhs();
    divides = true;
  }
  if (scalar)
    factor = scalarFloatOf(scalar);
  if (!source || !isInput(source) || !factor || !operand.hasOneUse() ||
      shapeOf(source) != shapeOf(operand)) {
    refuse(name + " is not an input of the region or one scaled by a scalar "
                  "constant");
    return std::nullopt;
  }
  // The kernel applies the scale behind the product. A scale that enlarges
  // Q or K must stay in front of it: the unscaled product can underflow to
  // zero where the product of the graph is a finite score.
  if (!scalarScaleShrinks(scalar, divides)) {
    refuse(name + " is enlarged by a scalar constant, which stays in front "
                  "of the product");
    return std::nullopt;
  }
  use(def);
  scale = divides ? scale / toDouble(*factor) : scale * toDouble(*factor);
  scaleFactors.push_back(divides ? 1.0 / toDouble(*factor) : toDouble(*factor));
  return input(source);
}

bool RegionDescriber::readFirstProduct() {
  if (scoreProduct.getTransA() != 0)
    return refuse("the first product transposes Q");
  std::optional<Value> query = readScaledOperand(scoreProduct.getA(), "Q");
  if (!query)
    return false;
  std::optional<Value> key = readScaledOperand(scoreProduct.getB(), "K");
  if (!key)
    return false;
  desc.source = op.getOperation();
  desc.query = *query;
  desc.key = *key;
  desc.packing = AttentionDesc::Packing::Separate;
  desc.queryLayout = Layout::BNSH;
  desc.kvLayout = Layout::BNSH;
  desc.keyColumns = scoreProduct.getTransB() == 0;
  desc.seqPast = 0;

  RankedTensorType queryType = tensorTypeOf(desc.query);
  RankedTensorType keyType = tensorTypeOf(desc.key);
  RankedTensorType scoreType = tensorTypeOf(scoreProduct->getResult(0));
  if (!queryType || !keyType || !scoreType || !queryType.hasStaticShape() ||
      !keyType.hasStaticShape() || !scoreType.hasStaticShape())
    return refuse("Q, K or the scores have a dynamic shape");
  desc.elementType = queryType.getElementType();
  if (!desc.elementType.isF32() && !isHalf(desc.elementType))
    return refuse("Q element type must be f16, bf16 or f32");
  if (keyType.getElementType() != desc.elementType)
    return refuse("K element type must be the element type of Q");

  ArrayRef<int64_t> q = queryType.getShape();
  ArrayRef<int64_t> k = keyType.getShape();
  if (q.size() != 3 && q.size() != 4)
    return refuse("Q must have rank 3 or 4, got rank " + Twine(q.size()));
  if (k.size() != q.size() || q.drop_back(2) != k.drop_back(2))
    return refuse("Q and K must have the same batch dimensions: a K shared "
                  "by several batch entries is not one key set per group");
  desc.batch = q[0];
  desc.numHeads = q.size() == 4 ? q[1] : 1;
  desc.seqQ = q[q.size() - 2];
  desc.headDimQK = q.back();
  desc.seqNew = desc.keyColumns ? k.back() : k[k.size() - 2];
  if ((desc.keyColumns ? k[k.size() - 2] : k.back()) != desc.headDimQK)
    return refuse("K head size differs from the head size of Q");
  if (queryType.getNumElements() == 0 || keyType.getNumElements() == 0)
    return refuse("Q or K is empty");

  scoreShape.assign(q.begin(), q.end() - 2);
  scoreShape.push_back(desc.seqQ);
  scoreShape.push_back(desc.seqNew);
  if (!isScoreLayout(scoreType.getShape()))
    return refuse("the first product does not give one score for each query "
                  "and key of a group");
  return true;
}

/// A multiplication or division of the scores by `factor`.
bool RegionDescriber::readScale(ScoreOp step, Value factor, bool divides) {
  // Scaling after an addition would scale the added tensor too.
  if (!desc.scoreTerms.empty() || desc.causal)
    return refuse("the scores are scaled after a tensor or a mask was "
                  "applied to them");
  if (std::optional<APFloat> scalar = scalarFloatOf(factor)) {
    // A scalar behind the tensor scale stays behind it in the kernel, as
    // in the graph: (scores * tensor) * scalar and (scores * scalar) *
    // tensor differ where one of them overflows or underflows on the way.
    double value = divides ? 1.0 / toDouble(*scalar) : toDouble(*scalar);
    if (desc.scoreScale.value) {
      scaleAfter *= value;
      scaleAfterFactors.push_back(value);
    } else {
      scale *= value;
      scaleFactors.push_back(value);
    }
    return true;
  }
  if (divides || !isInput(factor))
    return refuse("the scores are divided by a tensor, or scaled by a "
                  "constant that is not a scalar");
  if (desc.scoreScale.value)
    return refuse("the scores are scaled by more than one tensor");
  ArrayRef<int64_t> shape = shapeOf(step.scores);
  if (tensorTypeOf(factor).getRank() == 0 ||
      !broadcastsTo(shapeOf(factor), shape))
    return refuse("a tensor scale does not broadcast to the scores");
  desc.scoreScale = {input(factor), SmallVector<int64_t, 5>(shape)};
  return true;
}

/// An addition of `term` to the scores.
bool RegionDescriber::readTerm(ScoreOp step, Value term) {
  ArrayRef<int64_t> shape = shapeOf(step.scores);
  if (DenseElementsAttr values = inlineValuesOf(term)) {
    // The one constant the region holds as a term: a causal mask. Any other
    // constant stays outside the region and is an input.
    bool flagsDrop = false;
    if (!isa<FloatType>(values.getElementType()) ||
        !isCausalMaskConstant(values, &flagsDrop))
      return refuse("a constant added to the scores is not a causal mask");
    if (!isScoreLayout(shape) || desc.seqQ != desc.seqNew ||
        values.getType().getShape().back() != desc.seqNew)
      return refuse("a causal mask needs as many queries as keys and scores "
                    "in the layout of the first product");
    desc.causal = true;
    return true;
  }
  if (!isInput(term))
    return refuse("a tensor added to the scores is not an input of the "
                  "region");
  if (tensorTypeOf(term).getRank() == 0 || !broadcastsTo(shapeOf(term), shape))
    return refuse("a tensor added to the scores does not broadcast to them");
  desc.scoreTerms.push_back({input(term), SmallVector<int64_t, 5>(shape)});
  return true;
}

/// A hip.where that replaces scores by a fill value: a selection by run-time
/// flags, or a causal mask when its condition is a constant.
bool RegionDescriber::readFill(ScoreOp step) {
  auto where = cast<WhereOp>(step.op);
  // The scores are kept where the condition holds when they are the first
  // choice.
  bool keepsSet = step.scores == where.getX();
  std::optional<APFloat> fill =
      scalarFloatOf(keepsSet ? where.getY() : where.getX());
  if (!fill)
    return refuse("a hip.where on the scores does not fill with a scalar "
                  "constant");
  ArrayRef<int64_t> shape = shapeOf(step.scores);
  Value condition = where.getCondition();
  if (DenseElementsAttr values = inlineValuesOf(condition)) {
    // The kernel drops the keys of a causal mask, which is the mask only
    // for a fill value that masks.
    if (!isMaskingFill(*fill))
      return refuse("a hip.where on the scores with a constant condition "
                    "does not fill with a value that masks a key (-inf, the "
                    "lowest value, or at most -10000)");
    if (!isScoreLayout(shape))
      return refuse("a hip.where reads the scores in another layout than the "
                    "first product gives them");
    bool flagsDrop = false;
    if (isa<FloatType>(values.getElementType()) ||
        !isCausalMaskConstant(values, &flagsDrop) || flagsDrop == keepsSet)
      return refuse("a constant condition on the scores is not a causal "
                    "mask");
    if (desc.seqQ != desc.seqNew ||
        values.getType().getShape().back() != desc.seqNew)
      return refuse("a causal mask needs as many queries as keys");
    desc.causal = true;
    return true;
  }
  if (!isInput(condition))
    return refuse("the condition of a hip.where on the scores is not an "
                  "input of the region");
  // Run-time flags stay a selection in the kernel, at this place among the
  // terms: a replaced score is the fill value whatever the product gave, an
  // infinity or a NaN included, as the hip.where gives it. An addition of
  // the fill value would not be: inf + -inf is NaN, and a finite fill would
  // add to the score. Any fill value that the softmax can read is taken.
  double fillValue = toDouble(*fill);
  if (std::isnan(fillValue) || fillValue == HUGE_VAL)
    return refuse("a hip.where on the scores fills with NaN or +inf");
  // The kernel applies its causal mask after the body, so a selection behind
  // a causal mask in the graph runs in front of it in the kernel. The two
  // orders give the same attention while the fill value masks: a key behind
  // the query stays masked either way. Any other fill value gives such a key
  // a score again, which the causal mask of the kernel would drop.
  if (desc.causal && !isMaskingFill(*fill))
    return refuse("a hip.where behind a causal mask fills with a value that "
                  "does not mask, which gives a key behind the query a score "
                  "again");
  RankedTensorType flagsType = tensorTypeOf(condition);
  if (!flagsType.getElementType().isInteger(8))
    return refuse("the condition of a hip.where on the scores is not a byte "
                  "mask");
  if (flagsType.getRank() == 0 || !broadcastsTo(flagsType.getShape(), shape))
    return refuse("the condition of a hip.where on the scores does not "
                  "broadcast to them");
  AttentionDesc::ScoreInput flags{input(condition),
                                  SmallVector<int64_t, 5>(shape)};
  flags.fill = static_cast<float>(fillValue);
  flags.fillWhereSet = !keepsSet;
  desc.scoreTerms.push_back(std::move(flags));
  return true;
}

bool RegionDescriber::readScoreOps() {
  // Half-precision scores may be cast to f32 once on the way to the softmax.
  bool widened = false;
  for (ScoreOp step : scoreOps) {
    Operation *operation = step.op;
    RankedTensorType in = tensorTypeOf(step.scores);
    RankedTensorType out = tensorTypeOf(operation->getResult(0));
    if (!in || !out || !out.hasStaticShape())
      return refuse("the scores have a dynamic shape");
    if (isStaticReshape(operation))
      continue;
    // An addition that broadcasts the scores would repeat them.
    if (in.getShape() != out.getShape())
      return refuse("an op on the scores changes their shape");
    if (auto cast = dyn_cast<CastOp>(operation)) {
      if (widened || !isHalf(desc.elementType) ||
          in.getElementType() != desc.elementType ||
          !out.getElementType().isF32())
        return refuse("a cast on the scores is not the one cast of "
                      "half-precision scores to f32");
      widened = true;
      continue;
    }
    if (in.getElementType() != out.getElementType())
      return refuse("an op on the scores changes their element type");
    bool ok = true;
    if (auto add = dyn_cast<AddOp>(operation)) {
      ok = readTerm(step,
                    add.getLhs() == step.scores ? add.getRhs() : add.getLhs());
    } else if (auto mul = dyn_cast<MulOp>(operation)) {
      ok = readScale(step,
                     mul.getLhs() == step.scores ? mul.getRhs() : mul.getLhs(),
                     /*divides=*/false);
    } else if (auto div = dyn_cast<DivOp>(operation)) {
      ok = readScale(step, div.getRhs(), /*divides=*/true);
    } else {
      ok = readFill(step);
    }
    if (!ok)
      return false;
  }

  RankedTensorType softmaxType = tensorTypeOf(softmax.getInput());
  // Scores of one element can be collapsed to a rank-0 tensor.
  if (!softmaxType || softmaxType.getRank() == 0 ||
      softmaxType.getShape().back() != desc.seqNew)
    return refuse("the softmax does not run over the keys");
  if (softmax.getAxis() != -1 &&
      softmax.getAxis() != softmaxType.getRank() - 1)
    return refuse("the softmax does not run over the last axis");
  if (softmax->getResult(0).getType() != softmaxType)
    return refuse("the softmax changes the type of the scores");
  if (static_cast<bool>(narrowing) != widened)
    return refuse("a cast of the scores to f32 and a cast of the "
                  "probabilities back come as a pair");
  if (narrowing && elementTypeOf(narrowing->getResult(0)) != desc.elementType)
    return refuse("the probabilities are not cast back to the element type "
                  "of Q");
  if (!std::isfinite(scale) || scale == 0.0 ||
      !std::isfinite(static_cast<float>(scale)) ||
      static_cast<float>(scale) == 0.0f)
    return refuse("the scale of the scores is 0 or not finite");
  // The kernel applies the scalar scales as one factor; the graph rounds
  // after each. The two agree while no step leaves the range between the
  // unscaled and the scaled value: scores of 1 times 2^-100, 2^-100, 2^100
  // and 2^100 are 0 in an f32 graph and 1 with the one factor.
  if (!std::isfinite(static_cast<float>(scaleAfter)) ||
      static_cast<float>(scaleAfter) == 0.0f)
    return refuse("the scale of the scores is 0 or not finite");
  // Each run of scalar scales, in front of the tensor scale and behind it,
  // is one factor of its own.
  if (!scaleChainStaysInRange(scaleFactors) ||
      !scaleChainStaysInRange(scaleAfterFactors))
    return refuse("the scalar scales of the scores go up and down: a step "
                  "between them can overflow or underflow where their "
                  "product does not");
  desc.scale = static_cast<float>(scale);
  desc.scoreScaleAfter = static_cast<float>(scaleAfter);
  return true;
}

/// probabilities [.., S, T] x V [.., T, Hv], with the groups of the first
/// product: a reshape that regroups the rows would give the two products
/// different rows.
bool RegionDescriber::readSecondProduct() {
  if (valueProduct.getTransA() != 0 || valueProduct.getTransB() != 0)
    return refuse("the second product transposes the probabilities or V");
  if (!isInput(valueProduct.getB()))
    return refuse("V is not an input of the region");
  desc.value = input(valueProduct.getB());
  RankedTensorType probabilities = tensorTypeOf(valueProduct.getA());
  RankedTensorType valueType = tensorTypeOf(desc.value);
  RankedTensorType resultType = tensorTypeOf(valueProduct->getResult(0));
  if (!probabilities || !valueType || !resultType ||
      !valueType.hasStaticShape() || !resultType.hasStaticShape())
    return refuse("V or the result has a dynamic shape");
  if (valueType.getElementType() != desc.elementType ||
      probabilities.getElementType() != desc.elementType)
    return refuse("V and the probabilities must have the element type of Q");
  ArrayRef<int64_t> p = probabilities.getShape();
  ArrayRef<int64_t> v = valueType.getShape();
  if ((p.size() != 3 && p.size() != 4) || v.size() != p.size() ||
      p.drop_back(2) != v.drop_back(2))
    return refuse("the probabilities and V must have the same batch "
                  "dimensions, of rank 3 or 4");
  if (p[p.size() - 2] != desc.seqQ || p.back() != desc.seqNew ||
      v[v.size() - 2] != desc.seqNew)
    return refuse("the second product does not read one row for each query "
                  "and one column for each key");
  if (valueType.getNumElements() == 0)
    return refuse("V is empty");
  desc.headDimV = v.back();
  return true;
}

bool RegionDescriber::checkComplete() {
  for (Operation &operation : body.without_terminator())
    if (!used.contains(&operation))
      return refuse("the op '" + operation.getName().getStringRef() +
                    "' of the region is not part of the attention");
  for (unsigned index = 1; index < body.getNumArguments(); ++index)
    if (!usedArguments.contains(index))
      return refuse("an input of the region is not Q, K, V, a score tensor "
                    "or a mask");
  return true;
}

} // namespace

FailureOr<AttentionDesc> mlir::hip::describeAttention(RocMlirAttentionOp op,
                                                      std::string *reason) {
  RegionDescriber describer(op);
  if (describer.run())
    return std::move(describer.desc);
  if (reason)
    *reason = std::move(describer.reason);
  return failure();
}

bool mlir::hip::isCausalMaskConstant(ElementsAttr attr, bool *flagsDrop) {
  auto values = dyn_cast<DenseElementsAttr>(attr);
  if (!values)
    return false;
  ArrayRef<int64_t> shape = values.getType().getShape();
  if (shape.size() < 2 || shape.back() < 2 ||
      shape.back() != shape[shape.size() - 2] ||
      llvm::any_of(shape.drop_back(2), [](int64_t dim) { return dim != 1; }))
    return false;
  int64_t size = shape.back();
  // Whether key `column` is later than query `row`.
  auto later = [&](int64_t index) { return index % size > index / size; };

  Type elementType = values.getElementType();
  if (isa<FloatType>(elementType)) {
    if (values.isSplat())
      return false;
    for (auto [index, value] : llvm::enumerate(values.getValues<APFloat>()))
      if (later(index) ? !isMaskingFill(value) : !value.isZero())
        return false;
    return true;
  }
  if (!isa<IntegerType>(elementType) || values.isSplat())
    return false;
  // Flags: set for exactly the visible keys, or for exactly the later ones.
  bool drop = !values.getValues<APInt>()[0].isZero() ? false : true;
  for (auto [index, value] : llvm::enumerate(values.getValues<APInt>()))
    if (value.isZero() != (later(index) != drop))
      return false;
  if (flagsDrop)
    *flagsDrop = drop;
  return true;
}

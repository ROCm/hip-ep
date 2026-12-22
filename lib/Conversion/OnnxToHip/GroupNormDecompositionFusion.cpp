/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- GroupNormDecompositionFusion.cpp - Reshape+InstanceNorm -> GroupNorm
//===//
//
// Exporters without a GroupNormalization op (ONNX opset < 18, and later
// opsets on some paths) spell group normalization of an NCHW tensor as
//
//   Before (rooted on onnx.InstanceNormalization):
//     %g   = onnx.Constant dense<[0, G, -1]>        : tensor<3xi64>
//     %r   = onnx.Reshape(%x, %g)                   : tensor<NxGxLxT>
//     %n   = onnx.InstanceNormalization(%r, %scale, %bias)   // length G
//     %s   = onnx.Shape(%x)                         : tensor<Rxi64>
//     %b   = onnx.Reshape(%n, %s)                   : tensor<NxCx...xT>
//     %m   = onnx.Mul(%b, %gamma)                   // gamma [C,1,..] (opt.)
//     %a   = onnx.Add(%m, %beta)                    // beta  [C,1,..] (opt.)
//     %sg  = onnx.Sigmoid(%a)                       // SiLU tail (opt.)
//     %y   = onnx.Mul(%a, %sg)
//
//   After:
//     %gc  = onnx.Constant / onnx.Reshape(%gamma) : tensor<CxT>
//     %bc  = onnx.Constant / onnx.Reshape(%beta)  : tensor<CxT>
//     %y   = onnx.Custom(%x, %gc, %bc) <{function_name = "GroupNorm"}>
//              {domain_name = "com.microsoft", groups = G, activation = 1,
//               channels_last = 0, epsilon = <InstanceNormalization's>}
//
// The InstanceNormalization then normalizes each (n, group) slice over all
// of its channels and pixels, which is GroupNorm. The match proves that from
// the reshape operands, not from the types, so dynamic batch and spatial
// extents are fine:
//
//   * the first shape is the constant [0, G, -1] (allowzero 0): axis 0 keeps
//     N and the last axis takes the rest; a static N or the static product
//     may stand in for 0 or -1;
//   * the second shape is Shape(%x), its ReshapeShapeFold form
//     from_elements(index_cast(tensor.dim %x, i) or the static extent), or a
//     constant equal to %x's static shape (0 allowed for axis 0 only);
//   * the InstanceNormalization scale and bias are constants. Splats of 1
//     and 0 leave gamma and beta as they are. Any other per-group values are
//     folded into them at compile time, each group's value repeated for its
//     C/G channels:
//       gamma'[c] = gamma[c] * scale[g],  beta'[c] = gamma[c] * bias[g] +
//       beta[c]
//     so a Mul or Add whose operand is not a constant is then left behind the
//     fused op instead of joining it;
//   * gamma and beta must broadcast per channel: shape [C,1,...] of rank R-1
//     or [1,C,1,...] of rank R, with %x's element type.
//
// Every intermediate must have one use. The channel extent must be static
// and divisible by G. Anything else is left for the per-op conversions.
//
// onnx.GroupNormalization followed by the same Mul / Add / SiLU tail fuses
// the same way (NativeGroupNormTailFusion below).
//
// A com.microsoft GroupNorm with activation 0 takes the SiLU after it as
// activation 1 (GroupNormSiluFusion below). Models that carry GroupNorm
// already can still spell that SiLU as Sigmoid and Mul:
//
//   Before (rooted on onnx.Custom GroupNorm):
//     %n   = onnx.Custom(%x, %gamma, %beta) <{function_name = "GroupNorm"}>
//              {domain_name = "com.microsoft", activation = 0, ...}
//     %sg  = onnx.Sigmoid(%n)
//     %y   = onnx.Mul(%n, %sg)                      // either operand order
//
//   After:
//     %y   = onnx.Custom(%x, %gamma, %beta) <{function_name = "GroupNorm"}>
//              {domain_name = "com.microsoft", activation = 1, ...}
//
// %n must have exactly these two uses and %sg only the Mul, so nothing else
// reads the value before the SiLU.
//
//===----------------------------------------------------------------------===//

#include "OnnxToHipUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Matchers.h"

#include "llvm/ADT/Statistic.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "group-norm-decomposition-fusion"

STATISTIC(NumGroupNormFused,
          "Number of Reshape + InstanceNormalization chains and "
          "GroupNormalization tails fused to com.microsoft GroupNorm");
STATISTIC(NumGroupNormSiluFused,
          "Number of Sigmoid + Mul tails folded into a com.microsoft GroupNorm "
          "as activation 1");

namespace mlir {
namespace hip {

namespace {

bool isOnnxOp(mlir::Operation *op, llvm::StringRef name) {
  return op && op->getName().getStringRef() == name;
}

mlir::DenseElementsAttr inlineConstant(mlir::Value v) {
  mlir::Operation *def = v.getDefiningOp();
  if (!isOnnxOp(def, "onnx.Constant"))
    return {};
  return def->getAttrOfType<mlir::DenseElementsAttr>("value");
}

std::optional<llvm::SmallVector<int64_t>> intConstant(mlir::Value v) {
  mlir::DenseElementsAttr dense = inlineConstant(v);
  if (!dense || !mlir::isa<mlir::IntegerType>(dense.getElementType()))
    return std::nullopt;
  llvm::SmallVector<int64_t> values;
  for (const llvm::APInt &value : dense.getValues<llvm::APInt>())
    values.push_back(value.getSExtValue());
  return values;
}

// The `count` values of a float constant, or nullopt when `v` is not an
// inline float constant with that many elements.
std::optional<llvm::SmallVector<double>> floatConstant(mlir::Value v,
                                                       int64_t count) {
  mlir::DenseElementsAttr dense = inlineConstant(v);
  if (!dense || !mlir::isa<mlir::FloatType>(dense.getElementType()) ||
      dense.getNumElements() != count)
    return std::nullopt;
  llvm::SmallVector<double> values;
  for (const llvm::APFloat &value : dense.getValues<llvm::APFloat>())
    values.push_back(value.convertToDouble());
  return values;
}

bool isFloatSplat(mlir::Value v, double expected) {
  mlir::DenseElementsAttr dense = inlineConstant(v);
  if (!dense || !dense.isSplat() ||
      !mlir::isa<mlir::FloatType>(dense.getElementType()))
    return false;
  return dense.getSplatValue<llvm::APFloat>().convertToDouble() == expected;
}

bool allowsZeroCopy(mlir::Operation *reshape) {
  auto allowZero = reshape->getAttrOfType<mlir::IntegerAttr>("allowzero");
  return !allowZero || allowZero.getInt() == 0;
}

bool hasSingleUser(mlir::Value v, mlir::Operation *user) {
  return v.hasOneUse() && *v.getUsers().begin() == user;
}

// The one user of `v`, when `v` has exactly one use.
mlir::Operation *soleUser(mlir::Value v) {
  return v.hasOneUse() ? *v.getUsers().begin() : nullptr;
}

// Element `i` of the second reshape's shape is %x's extent on axis i.
bool isExtentOf(mlir::Value element, mlir::Value x, int64_t axis,
                mlir::RankedTensorType xType) {
  if (auto cast = element.getDefiningOp<mlir::arith::IndexCastOp>()) {
    auto dim = cast.getIn().getDefiningOp<mlir::tensor::DimOp>();
    if (!dim || dim.getSource() != x)
      return false;
    std::optional<int64_t> index = dim.getConstantIndex();
    return index && *index == axis;
  }
  if (xType.isDynamicDim(axis))
    return false;
  llvm::APInt value;
  return mlir::matchPattern(element, mlir::m_ConstantInt(&value)) &&
         value.getSExtValue() == xType.getDimSize(axis);
}

// The second reshape restores exactly %x's shape.
bool restoresShapeOf(mlir::Operation *reshape, mlir::Value x,
                     mlir::RankedTensorType xType) {
  mlir::Value shape = reshape->getOperand(1);
  int64_t rank = xType.getRank();
  mlir::Operation *def = shape.getDefiningOp();
  if (isOnnxOp(def, "onnx.Shape")) {
    if (def->getOperand(0) != x)
      return false;
    auto start = def->getAttrOfType<mlir::IntegerAttr>("start");
    auto end = def->getAttrOfType<mlir::IntegerAttr>("end");
    return (!start || start.getInt() == 0) && (!end || end.getInt() >= rank);
  }
  if (auto fromElements =
          mlir::dyn_cast_or_null<mlir::tensor::FromElementsOp>(def)) {
    if (static_cast<int64_t>(fromElements.getElements().size()) != rank)
      return false;
    for (int64_t axis : llvm::seq<int64_t>(0, rank))
      if (!isExtentOf(fromElements.getElements()[axis], x, axis, xType))
        return false;
    return true;
  }
  std::optional<llvm::SmallVector<int64_t>> values = intConstant(shape);
  if (!values || static_cast<int64_t>(values->size()) != rank)
    return false;
  for (int64_t axis : llvm::seq<int64_t>(0, rank)) {
    int64_t value = (*values)[axis];
    // 0 copies the InstanceNormalization input's extent, which is N only on
    // axis 0.
    if (axis == 0 && value == 0 && allowsZeroCopy(reshape))
      continue;
    if (xType.isDynamicDim(axis) || value != xType.getDimSize(axis))
      return false;
  }
  return true;
}

// G when the first reshape is [0, G, -1] (or the static equivalents) on %x.
std::optional<int64_t> groupsOf(mlir::Operation *reshape,
                                mlir::RankedTensorType xType) {
  std::optional<llvm::SmallVector<int64_t>> values =
      intConstant(reshape->getOperand(1));
  if (!values || values->size() != 3)
    return std::nullopt;
  int64_t batch = (*values)[0];
  int64_t groups = (*values)[1];
  int64_t rest = (*values)[2];
  int64_t channels = xType.getDimSize(1);
  if (groups <= 0 || channels % groups != 0)
    return std::nullopt;
  bool keepsBatch = (batch == 0 && allowsZeroCopy(reshape)) ||
                    (!xType.isDynamicDim(0) && batch == xType.getDimSize(0));
  if (!keepsBatch)
    return std::nullopt;
  if (rest == -1)
    return groups;
  int64_t perBatch = 1;
  for (int64_t axis : llvm::seq<int64_t>(1, xType.getRank())) {
    if (xType.isDynamicDim(axis))
      return std::nullopt;
    perBatch *= xType.getDimSize(axis);
  }
  if (rest * groups != perBatch)
    return std::nullopt;
  return groups;
}

// `v` is ranked like %x, with %x's element type and no extent that
// contradicts %x's.
bool isShapedLike(mlir::Value v, mlir::RankedTensorType xType) {
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  if (!type || type.getElementType() != xType.getElementType())
    return false;
  return mlir::succeeded(mlir::verifyCompatibleShape(type, xType));
}

// The constant operand of a commutative binary op whose other operand is
// `input`, or null.
mlir::Value otherOperand(mlir::Operation *op, mlir::Value input) {
  if (!op || op->getNumOperands() != 2)
    return {};
  if (op->getOperand(0) == input)
    return op->getOperand(1);
  if (op->getOperand(1) == input)
    return op->getOperand(0);
  return {};
}

// `v` broadcasts as one value per channel of %x: [C,1,...] of rank R-1 or
// [1,C,1,...] of rank R.
bool isPerChannel(mlir::Value v, mlir::RankedTensorType xType) {
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  if (!type || !type.hasStaticShape() ||
      type.getElementType() != xType.getElementType())
    return false;
  int64_t rank = xType.getRank();
  int64_t lead = rank - type.getRank();
  if (lead != 0 && lead != 1)
    return false;
  for (int64_t i : llvm::seq<int64_t>(0, type.getRank())) {
    int64_t axis = i + lead;
    int64_t want = axis == 1 ? xType.getDimSize(1) : 1;
    if (type.getDimSize(i) != want)
      return false;
  }
  return true;
}

/// The affine a group normalization applies before the Mul / Add / SiLU tail.
struct BaseAffine {
  /// One constant scale and bias per channel, to fold into gamma and beta.
  /// Unset when the norm applies (1, 0) or `scaleOperand` is set.
  std::optional<llvm::SmallVector<double>> scale, bias;
  /// A [C] scale and bias only known at run time, passed to the fused op as
  /// they are. A Mul or Add then stays behind the fused op.
  mlir::Value scaleOperand, biasOperand;
};

/// Fuses the group normalization of `x` that ends in `current`, made of the
/// ops in `chain`, and the per-channel Mul, Add and SiLU that follow it into
/// one com.microsoft GroupNorm. With `needsTail`, fails unless at least one
/// of those ops joins it. `root` is the op the pattern matched.
mlir::LogicalResult
fuseGroupNormTail(mlir::PatternRewriter &rewriter, mlir::Operation *root,
                  mlir::Value x, mlir::Value current,
                  llvm::SmallVector<mlir::Operation *> chain, int64_t groups,
                  float epsilon, const BaseAffine &base, bool needsTail) {
  auto xType = mlir::cast<mlir::RankedTensorType>(x.getType());
  int64_t channels = xType.getDimSize(1);
  size_t headSize = chain.size();

  // Optional per-channel Mul, then Add, then SiLU.
  mlir::Value gamma, beta;
  auto takeAffine = [&](llvm::StringRef name, mlir::Value &operand) {
    // The norm's own scale and bias are operands of the fused op already.
    if (base.scaleOperand)
      return;
    mlir::Operation *user = soleUser(current);
    if (!isOnnxOp(user, name) || !isShapedLike(user->getResult(0), xType))
      return;
    mlir::Value other = otherOperand(user, current);
    if (!other || other == current || !isPerChannel(other, xType))
      return;
    // Folding the norm's affine into this operand needs its values.
    if (base.scale && !inlineConstant(other))
      return;
    operand = other;
    chain.push_back(user);
    current = user->getResult(0);
  };
  takeAffine("onnx.Mul", gamma);
  takeAffine("onnx.Add", beta);

  int64_t activation = 0;
  if (!current.use_empty() && llvm::range_size(current.getUsers()) == 2) {
    mlir::Operation *sigmoid = nullptr, *product = nullptr;
    for (mlir::Operation *user : current.getUsers()) {
      if (isOnnxOp(user, "onnx.Sigmoid"))
        sigmoid = user;
      else if (isOnnxOp(user, "onnx.Mul"))
        product = user;
    }
    if (sigmoid && product && sigmoid != product &&
        hasSingleUser(sigmoid->getResult(0), product) &&
        otherOperand(product, current) == sigmoid->getResult(0) &&
        isShapedLike(product->getResult(0), xType)) {
      chain.push_back(sigmoid);
      chain.push_back(product);
      current = product->getResult(0);
      activation = 1;
    }
  }
  if (needsTail && chain.size() == headSize)
    return rewriter.notifyMatchFailure(root, "no Mul, Add or SiLU to fuse");
  mlir::Operation *last = current.getDefiningOp();

  // The folded constants, before any IR is created.
  llvm::SmallVector<llvm::APFloat> scales, shifts;
  if (base.scale) {
    // gamma * (scale * n + bias) + beta, as one scale and one shift per
    // channel.
    std::optional<llvm::SmallVector<double>> gammaValues, betaValues;
    if (gamma)
      gammaValues = floatConstant(gamma, channels);
    if (beta)
      betaValues = floatConstant(beta, channels);
    const llvm::fltSemantics &semantics =
        mlir::cast<mlir::FloatType>(xType.getElementType()).getFloatSemantics();
    auto toElement = [&](double value) {
      llvm::APFloat element(value);
      bool losesInfo = false;
      element.convert(semantics, llvm::APFloat::rmNearestTiesToEven,
                      &losesInfo);
      return element;
    };
    for (int64_t channel : llvm::seq<int64_t>(0, channels)) {
      double channelGamma = gammaValues ? (*gammaValues)[channel] : 1.0;
      double channelBeta = betaValues ? (*betaValues)[channel] : 0.0;
      double scale = channelGamma * (*base.scale)[channel];
      double shift = channelGamma * (*base.bias)[channel] + channelBeta;
      scales.push_back(toElement(scale));
      shifts.push_back(toElement(shift));
      // A coefficient that underflows to zero in the element type loses a
      // term the chain's two multiplies keep.
      if ((scale != 0.0 && scales.back().isZero()) ||
          (shift != 0.0 && shifts.back().isZero()))
        return rewriter.notifyMatchFailure(
            root, "a folded scale or shift underflows the element type");
    }
    // A product can overflow the element type where the chain's two
    // multiplies do not (an f16 scale and gamma of 256 give 65536, and the
    // normalized zero of a constant group then becomes inf * 0 = NaN).
    auto isFinite = [](const llvm::APFloat &value) { return value.isFinite(); };
    if (!llvm::all_of(scales, isFinite) || !llvm::all_of(shifts, isFinite))
      return rewriter.notifyMatchFailure(
          root, "a folded scale or shift overflows the element type");
  }

  mlir::Location loc = last->getLoc();
  rewriter.setInsertionPoint(last);
  auto vectorType =
      mlir::RankedTensorType::get({channels}, xType.getElementType());
  auto makeConstant = [&](mlir::DenseElementsAttr value) {
    mlir::OperationState state(loc, "onnx.Constant");
    state.addTypes(value.getType());
    state.addAttribute("value", value);
    return rewriter.create(state)->getResult(0);
  };
  // A per-channel tensor as the 1-D [C] operand GroupNorm takes, or a
  // splat of `fill` when the chain has no such Mul/Add.
  auto asVector = [&](mlir::Value perChannel, double fill) -> mlir::Value {
    if (!perChannel)
      return makeConstant(mlir::DenseElementsAttr::get(
          vectorType, rewriter.getFloatAttr(xType.getElementType(), fill)));
    if (mlir::DenseElementsAttr dense = inlineConstant(perChannel))
      return makeConstant(dense.reshape(vectorType));
    mlir::Value shape = makeConstant(mlir::DenseElementsAttr::get(
        mlir::RankedTensorType::get({1}, rewriter.getI64Type()),
        llvm::ArrayRef<int64_t>{channels}));
    mlir::OperationState state(loc, "onnx.Reshape");
    state.addOperands({perChannel, shape});
    state.addTypes(vectorType);
    return rewriter.create(state)->getResult(0);
  };
  mlir::Value gammaVector, betaVector;
  if (base.scaleOperand) {
    gammaVector = base.scaleOperand;
    betaVector = base.biasOperand;
  } else if (base.scale) {
    gammaVector = makeConstant(mlir::DenseElementsAttr::get(
        vectorType, llvm::ArrayRef<llvm::APFloat>(scales)));
    betaVector = makeConstant(mlir::DenseElementsAttr::get(
        vectorType, llvm::ArrayRef<llvm::APFloat>(shifts)));
  } else {
    gammaVector = asVector(gamma, 1.0);
    betaVector = asVector(beta, 0.0);
  }

  auto si64 = mlir::IntegerType::get(rewriter.getContext(), 64,
                                     mlir::IntegerType::Signed);
  mlir::OperationState state(loc, "onnx.Custom");
  state.addOperands({x, gammaVector, betaVector});
  state.addTypes(last->getResult(0).getType());
  state.addAttribute("function_name", rewriter.getStringAttr("GroupNorm"));
  state.addAttribute("domain_name", rewriter.getStringAttr("com.microsoft"));
  state.addAttribute("groups", rewriter.getIntegerAttr(si64, groups));
  state.addAttribute("activation", rewriter.getIntegerAttr(si64, activation));
  state.addAttribute("channels_last", rewriter.getIntegerAttr(si64, 0));
  state.addAttribute("epsilon", rewriter.getF32FloatAttr(epsilon));
  if (auto outputs = last->getAttrOfType<mlir::ArrayAttr>("node.outputs"))
    state.addAttribute("node.outputs", outputs);
  mlir::Operation *fused = rewriter.create(state);

  rewriter.replaceOp(last, fused->getResult(0));
  // Erase the rest of the chain from the end; each now has no users.
  // Shape and constant producers are left to the global onnx.* DCE.
  for (mlir::Operation *op : llvm::reverse(chain))
    if (op != last && op->use_empty())
      rewriter.eraseOp(op);

  LLVM_DEBUG(llvm::dbgs() << "[" DEBUG_TYPE "] fused G=" << groups
                          << " C=" << channels << " silu=" << activation
                          << " at " << loc << "\n");
  ++NumGroupNormFused;
  return mlir::success();
}

/// `values`, one per group, repeated for the C/G channels of each group.
llvm::SmallVector<double> perChannel(llvm::ArrayRef<double> values,
                                     int64_t channels) {
  int64_t channelsPerGroup = channels / static_cast<int64_t>(values.size());
  llvm::SmallVector<double> expanded;
  for (int64_t channel : llvm::seq<int64_t>(0, channels))
    expanded.push_back(values[channel / channelsPerGroup]);
  return expanded;
}

struct GroupNormDecompositionFusion : public mlir::RewritePattern {
  GroupNormDecompositionFusion(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.InstanceNormalization", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *norm,
                  mlir::PatternRewriter &rewriter) const override {
    if (norm->getNumOperands() != 3 || norm->getNumResults() != 1)
      return rewriter.notifyMatchFailure(norm, "operand count");
    mlir::Operation *grouped = norm->getOperand(0).getDefiningOp();
    if (!isOnnxOp(grouped, "onnx.Reshape") ||
        !hasSingleUser(grouped->getResult(0), norm))
      return rewriter.notifyMatchFailure(norm, "input is not a 1-use Reshape");
    mlir::Value x = grouped->getOperand(0);
    auto xType = mlir::dyn_cast<mlir::RankedTensorType>(x.getType());
    if (!xType || xType.getRank() < 3 || xType.isDynamicDim(1) ||
        !mlir::isa<mlir::FloatType>(xType.getElementType()))
      return rewriter.notifyMatchFailure(norm, "x needs rank >= 3, static C");
    int64_t channels = xType.getDimSize(1);

    std::optional<int64_t> groupsOrNone = groupsOf(grouped, xType);
    if (!groupsOrNone)
      return rewriter.notifyMatchFailure(norm, "not Reshape(x, [0, G, -1])");
    int64_t groups = *groupsOrNone;
    // A per-group affine other than (1, 0) is folded into gamma and beta,
    // which needs its values.
    BaseAffine base;
    if (!isFloatSplat(norm->getOperand(1), 1.0) ||
        !isFloatSplat(norm->getOperand(2), 0.0)) {
      std::optional<llvm::SmallVector<double>> groupScale =
          floatConstant(norm->getOperand(1), groups);
      std::optional<llvm::SmallVector<double>> groupBias =
          floatConstant(norm->getOperand(2), groups);
      if (!groupScale || !groupBias)
        return rewriter.notifyMatchFailure(
            norm, "scale/bias are not per-group constants");
      base.scale = perChannel(*groupScale, channels);
      base.bias = perChannel(*groupBias, channels);
    }

    mlir::Operation *restored = soleUser(norm->getResult(0));
    if (!isOnnxOp(restored, "onnx.Reshape") ||
        restored->getOperand(0) != norm->getResult(0) ||
        !isShapedLike(restored->getResult(0), xType) ||
        !restoresShapeOf(restored, x, xType))
      return rewriter.notifyMatchFailure(norm, "not Reshape(_, Shape(x))");

    // The ONNX default for InstanceNormalization's optional epsilon.
    float epsilon = 1e-5f;
    if (auto attr = norm->getAttrOfType<mlir::FloatAttr>("epsilon"))
      epsilon = static_cast<float>(attr.getValueAsDouble());

    return fuseGroupNormTail(rewriter, norm, x, restored->getResult(0),
                             {grouped, norm, restored}, groups, epsilon, base,
                             /*needsTail=*/false);
  }
};

/// onnx.GroupNormalization with the ops that follow it:
///
///   %n  = onnx.GroupNormalization(%x, %scale, %bias) {num_groups = G}
///   %m  = onnx.Mul(%n, %gamma)                 // gamma [C,1,..] (opt.)
///   %a  = onnx.Add(%m, %beta)                  // beta  [C,1,..] (opt.)
///   %sg = onnx.Sigmoid(%a)                     // SiLU tail (opt.)
///   %y  = onnx.Mul(%a, %sg)
///
/// becomes one com.microsoft GroupNorm, as the decomposed form above does.
/// The scale and bias are per channel (schema 21, length C) or per group
/// (schema 18, length G != C). The second is what exporters write with ones
/// and zeros in front of a per-channel Mul and Add, and has no conversion of
/// its own, so it is taken with or without a tail; it needs constant values.
/// The per-channel form is taken only when a Mul, Add or SiLU joins it:
///
///   * constants (1, 0): gamma and beta are used as they are;
///   * other constants: folded into gamma and beta, which must be constants;
///   * known only at run time: they stay the operands, and only a SiLU joins.
struct NativeGroupNormTailFusion : public mlir::RewritePattern {
  NativeGroupNormTailFusion(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.GroupNormalization", /*benefit=*/2, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *norm,
                  mlir::PatternRewriter &rewriter) const override {
    if (norm->getNumOperands() != 3 || norm->getNumResults() != 1)
      return rewriter.notifyMatchFailure(norm, "operand count");
    mlir::Value x = norm->getOperand(0);
    mlir::Value scale = norm->getOperand(1);
    mlir::Value bias = norm->getOperand(2);
    auto xType = mlir::dyn_cast<mlir::RankedTensorType>(x.getType());
    if (!xType || xType.getRank() < 3 || xType.isDynamicDim(1) ||
        !mlir::isa<mlir::FloatType>(xType.getElementType()))
      return rewriter.notifyMatchFailure(norm, "x needs rank >= 3, static C");
    int64_t channels = xType.getDimSize(1);
    auto groupsAttr = norm->getAttrOfType<mlir::IntegerAttr>("num_groups");
    if (!groupsAttr)
      return rewriter.notifyMatchFailure(norm, "no num_groups");
    int64_t groups = groupsAttr.getValue().getSExtValue();
    if (groups <= 0 || channels <= 0 || channels % groups != 0)
      return rewriter.notifyMatchFailure(norm, "C is not divisible by G");
    if (!isShapedLike(norm->getResult(0), xType))
      return rewriter.notifyMatchFailure(norm, "result is not shaped like x");

    auto scaleType = mlir::dyn_cast<mlir::RankedTensorType>(scale.getType());
    if (!scaleType || scaleType != bias.getType() || scaleType.getRank() != 1 ||
        scaleType.isDynamicDim(0) ||
        scaleType.getElementType() != xType.getElementType())
      return rewriter.notifyMatchFailure(
          norm, "scale and bias are not two static 1-D tensors of x's type");
    int64_t length = scaleType.getDimSize(0);
    bool perGroup = length == groups && groups != channels;
    if (!perGroup && length != channels)
      return rewriter.notifyMatchFailure(norm, "scale length is not G or C");

    BaseAffine base;
    if (!isFloatSplat(scale, 1.0) || !isFloatSplat(bias, 0.0)) {
      std::optional<llvm::SmallVector<double>> scaleValues =
          floatConstant(scale, length);
      std::optional<llvm::SmallVector<double>> biasValues =
          floatConstant(bias, length);
      if (scaleValues && biasValues) {
        base.scale = perChannel(*scaleValues, channels);
        base.bias = perChannel(*biasValues, channels);
      } else if (!perGroup) {
        base.scaleOperand = scale;
        base.biasOperand = bias;
      } else {
        return rewriter.notifyMatchFailure(
            norm, "per-group scale/bias are not constants");
      }
    }

    // The ONNX default for GroupNormalization's optional epsilon.
    float epsilon = 1e-5f;
    if (auto attr = norm->getAttrOfType<mlir::FloatAttr>("epsilon"))
      epsilon = static_cast<float>(attr.getValueAsDouble());

    return fuseGroupNormTail(rewriter, norm, x, norm->getResult(0), {norm},
                             groups, epsilon, base, /*needsTail=*/!perGroup);
  }
};

/// A com.microsoft GroupNorm with activation 0 whose only readers are a SiLU,
/// as Sigmoid and the Mul of the two, becomes the same GroupNorm with
/// activation 1.
struct GroupNormSiluFusion : public mlir::RewritePattern {
  GroupNormSiluFusion(mlir::MLIRContext *ctx)
      : RewritePattern("onnx.Custom", /*benefit=*/1, ctx) {}

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *norm,
                  mlir::PatternRewriter &rewriter) const override {
    auto function = norm->getAttrOfType<mlir::StringAttr>("function_name");
    auto domain = norm->getAttrOfType<mlir::StringAttr>("domain_name");
    if (!function || function.getValue() != "GroupNorm" || !domain ||
        domain.getValue() != "com.microsoft")
      return rewriter.notifyMatchFailure(norm, "not a com.microsoft GroupNorm");
    if (norm->getNumOperands() != 3 || norm->getNumResults() != 1)
      return rewriter.notifyMatchFailure(norm, "operand count");
    auto activation = norm->getAttrOfType<mlir::IntegerAttr>("activation");
    if (!activation || activation.getValue().getSExtValue() != 0)
      return rewriter.notifyMatchFailure(norm, "activation is not 0");

    mlir::Value y = norm->getResult(0);
    if (llvm::range_size(y.getUsers()) != 2)
      return rewriter.notifyMatchFailure(norm, "result needs exactly two uses");
    mlir::Operation *sigmoid = nullptr, *product = nullptr;
    for (mlir::Operation *user : y.getUsers()) {
      if (isOnnxOp(user, "onnx.Sigmoid"))
        sigmoid = user;
      else if (isOnnxOp(user, "onnx.Mul"))
        product = user;
    }
    if (!sigmoid || !product || sigmoid->getNumResults() != 1 ||
        !hasSingleUser(sigmoid->getResult(0), product) ||
        otherOperand(product, y) != sigmoid->getResult(0) ||
        product->getResult(0).getType() != y.getType())
      return rewriter.notifyMatchFailure(norm,
                                         "not followed by y * Sigmoid(y)");

    rewriter.modifyOpInPlace(norm, [&] {
      norm->setAttr("activation",
                    rewriter.getIntegerAttr(activation.getType(), 1));
      if (auto outputs =
              product->getAttrOfType<mlir::ArrayAttr>("node.outputs"))
        norm->setAttr("node.outputs", outputs);
    });
    rewriter.replaceOp(product, y);
    rewriter.eraseOp(sigmoid);

    LLVM_DEBUG(llvm::dbgs()
               << "[" DEBUG_TYPE "] folded SiLU at " << norm->getLoc() << "\n");
    ++NumGroupNormSiluFused;
    return mlir::success();
  }
};

} // namespace

void populateGroupNormDecompositionFusionPatterns(
    mlir::RewritePatternSet &patterns, mlir::MLIRContext *ctx) {
  patterns.add<GroupNormDecompositionFusion, NativeGroupNormTailFusion,
               GroupNormSiluFusion>(ctx);
}

} // namespace hip
} // namespace mlir

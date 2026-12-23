/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "sinkhorn_norm_fusion.hpp"

#include "fusion_utils.hpp"
#include "hip/Dialect/Hip/IR/HipDialect.h"

#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/Interfaces/DestinationStyleOpInterface.h>

#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>

namespace hip {
namespace fusion_transform {
namespace {

constexpr int64_t kSinkhornIterations = 39;
constexpr int64_t kMatrixSize = 4;

struct SinkhornStep {
  mlir::hip::DivOp div;
  mlir::hip::AddOp add;
  mlir::hip::ReduceSumOp reduce;
  int64_t axis;
};

std::optional<llvm::SmallVector<int64_t>>
getConstantI64Vector(mlir::Value value) {
  mlir::Attribute payload;
  if (auto constant =
          value.getDefiningOp<mlir::hip::ConstantOp>()) {
    payload = constant.getValueAttr();
  } else if (auto constant =
                 value.getDefiningOp<mlir::arith::ConstantOp>()) {
    payload = constant.getValue();
  } else {
    return std::nullopt;
  }

  auto dense = mlir::dyn_cast<mlir::DenseIntElementsAttr>(payload);
  if (!dense || !dense.getElementType().isInteger(64))
    return std::nullopt;

  llvm::SmallVector<int64_t> values;
  for (const llvm::APInt &value : dense.getValues<llvm::APInt>())
    values.push_back(value.getSExtValue());
  return values;
}

std::optional<llvm::APFloat> getF16Splat(mlir::Value value) {
  auto type = mlir::dyn_cast<mlir::ShapedType>(value.getType());
  if (!type || !type.hasRank() || !type.hasStaticShape() ||
      type.getNumElements() != 1 || !type.getElementType().isF16())
    return std::nullopt;
  return getScalarFloatConstantValue(value);
}

bool isMatrixType(mlir::Type type) {
  auto ranked = mlir::dyn_cast<mlir::RankedTensorType>(type);
  return ranked && ranked.getRank() == 4 && ranked.getDimSize(2) == kMatrixSize &&
         ranked.getDimSize(3) == kMatrixSize &&
         ranked.getElementType().isF16();
}

bool hasReducedMatrixType(mlir::Type type, mlir::RankedTensorType matrix,
                          int64_t axis) {
  auto ranked = mlir::dyn_cast<mlir::RankedTensorType>(type);
  if (!ranked || ranked.getRank() != 4 ||
      ranked.getElementType() != matrix.getElementType())
    return false;
  for (int64_t dim = 0; dim < 4; ++dim) {
    int64_t expected = dim == axis ? 1 : matrix.getDimSize(dim);
    if (ranked.getDimSize(dim) != expected)
      return false;
  }
  return true;
}

bool hasSingleValueUser(mlir::Value value, mlir::Operation *expected) {
  unsigned expectedUses = 0;
  for (mlir::OpOperand &use : value.getUses()) {
    if (auto dim = mlir::dyn_cast<mlir::tensor::DimOp>(use.getOwner())) {
      if (!dim.getConstantIndex())
        return false;
      continue;
    }
    if (use.getOwner() != expected)
      return false;
    ++expectedUses;
  }
  return expectedUses == 1;
}

bool hasTwoValueUsers(mlir::Value value, mlir::Operation *first,
                      mlir::Operation *second) {
  unsigned firstUses = 0;
  unsigned secondUses = 0;
  for (mlir::OpOperand &use : value.getUses()) {
    if (auto dim = mlir::dyn_cast<mlir::tensor::DimOp>(use.getOwner())) {
      if (!dim.getConstantIndex())
        return false;
      continue;
    }
    if (use.getOwner() == first)
      ++firstUses;
    else if (use.getOwner() == second)
      ++secondUses;
    else
      return false;
  }
  return firstUses == 1 && secondUses == 1;
}

bool canRetargetDimUsers(mlir::Value value) {
  for (mlir::Operation *user : value.getUsers())
    if (auto dim = mlir::dyn_cast<mlir::tensor::DimOp>(user)) {
      auto axis = dim.getConstantIndex();
      if (!axis || *axis < 0 || *axis >= 4)
        return false;
    }
  return true;
}

void retargetMatrixDimUsers(mlir::PatternRewriter &rewriter,
                            mlir::Value value, mlir::Value matrix) {
  llvm::SmallVector<mlir::tensor::DimOp> dimUsers;
  for (mlir::Operation *user : value.getUsers())
    if (auto dim = mlir::dyn_cast<mlir::tensor::DimOp>(user))
      dimUsers.push_back(dim);

  for (mlir::tensor::DimOp dim : dimUsers) {
    rewriter.setInsertionPoint(dim);
    auto replacement =
        mlir::tensor::DimOp::create(rewriter, dim.getLoc(), matrix,
                                    *dim.getConstantIndex());
    rewriter.replaceOp(dim, replacement.getResult());
  }
}

void retargetReducedDimUsers(mlir::PatternRewriter &rewriter,
                             mlir::Value value, mlir::Value matrix,
                             int64_t reducedAxis) {
  llvm::SmallVector<mlir::tensor::DimOp> dimUsers;
  for (mlir::Operation *user : value.getUsers())
    if (auto dim = mlir::dyn_cast<mlir::tensor::DimOp>(user))
      dimUsers.push_back(dim);

  for (mlir::tensor::DimOp dim : dimUsers) {
    int64_t axis = *dim.getConstantIndex();
    rewriter.setInsertionPoint(dim);
    mlir::Value replacement;
    if (axis < 2) {
      replacement =
          mlir::tensor::DimOp::create(rewriter, dim.getLoc(), matrix, axis);
    } else {
      int64_t extent = axis == reducedAxis ? 1 : kMatrixSize;
      replacement =
          mlir::arith::ConstantIndexOp::create(rewriter, dim.getLoc(), extent);
    }
    rewriter.replaceOp(dim, replacement);
  }
}

bool matchStep(mlir::hip::DivOp div, SinkhornStep &step,
               llvm::APFloat &epsilon) {
  auto add = div.getRhs().getDefiningOp<mlir::hip::AddOp>();
  if (!add || add.getCtx() != div.getCtx())
    return false;

  auto reduce = add.getLhs().getDefiningOp<mlir::hip::ReduceSumOp>();
  if (!reduce || reduce.getCtx() != div.getCtx() ||
      reduce.getData() != div.getLhs() ||
      reduce.getKeepdims() != 1 || reduce.getNoopWithEmptyAxes() != 0)
    return false;

  auto axes = reduce.getReducedAxesAttr();
  if (!axes || axes.asArrayRef().size() != 1)
    return false;
  int64_t axis = axes.asArrayRef().front();
  if (axis != 2 && axis != 3)
    return false;
  auto axesValue = getConstantI64Vector(reduce.getAxes());
  if (!axesValue || axesValue->size() != 1 || axesValue->front() != axis)
    return false;

  std::optional<llvm::APFloat> epsilonValue =
      getF16Splat(add.getRhs());
  if (!epsilonValue || !epsilonValue->isFinite() ||
      epsilonValue->isNegative() || epsilonValue->isZero())
    return false;

  auto matrixType =
      mlir::dyn_cast<mlir::RankedTensorType>(div.getLhs().getType());
  if (!isMatrixType(div.getLhs().getType()) ||
      div.getResult(0).getType() != matrixType ||
      div.getOutput().getType() != matrixType ||
      !isMatrixType(reduce.getData().getType()))
    return false;

  if (!hasReducedMatrixType(reduce.getResult(0).getType(), matrixType, axis) ||
      !hasReducedMatrixType(reduce.getOutput().getType(), matrixType, axis) ||
      !hasReducedMatrixType(add.getResult(0).getType(), matrixType, axis) ||
      !hasReducedMatrixType(add.getOutput().getType(), matrixType, axis))
    return false;

  step = {div, add, reduce, axis};
  epsilon = *epsilonValue;
  return true;
}

bool matchSinkhornChain(mlir::hip::DivOp root,
                        llvm::SmallVectorImpl<SinkhornStep> &steps,
                        mlir::Value &input, llvm::APFloat &epsilon) {
  mlir::hip::DivOp current = root;
  llvm::SmallVector<SinkhornStep, kSinkhornIterations> reverseSteps;
  std::optional<llvm::APFloat> sharedEpsilon;

  for (int64_t index = 0; index < kSinkhornIterations; ++index) {
    SinkhornStep step;
    llvm::APFloat stepEpsilon(llvm::APFloat::IEEEhalf());
    if (!matchStep(current, step, stepEpsilon))
      return false;

    if (sharedEpsilon &&
        !sharedEpsilon->bitwiseIsEqual(stepEpsilon))
      return false;
    if (!sharedEpsilon)
      sharedEpsilon = stepEpsilon;
    reverseSteps.push_back(step);

    mlir::Value previous = current.getLhs();
    auto previousDiv = previous.getDefiningOp<mlir::hip::DivOp>();
    if (index + 1 == kSinkhornIterations) {
      if (previousDiv)
        return false;
      input = previous;
    } else {
      if (!previousDiv || previousDiv.getCtx() != root.getCtx())
        return false;
      current = previousDiv;
    }
  }

  steps.assign(reverseSteps.rbegin(), reverseSteps.rend());
  for (auto [index, step] : llvm::enumerate(steps)) {
    int64_t expectedAxis = index % 2 == 0 ? 2 : 3;
    if (step.axis != expectedAxis)
      return false;

    if (!hasSingleValueUser(step.reduce.getResult(0),
                            step.add.getOperation()) ||
        !hasSingleValueUser(step.add.getResult(0),
                            step.div.getOperation()))
      return false;

    if (index + 1 < steps.size() &&
        !hasTwoValueUsers(step.div.getResult(0),
                          steps[index + 1].div.getOperation(),
                          steps[index + 1].reduce.getOperation()))
      return false;
  }

  if (!isMatrixType(input.getType()) ||
      steps.front().div.getLhs().getType() != input.getType())
    return false;

  for (const SinkhornStep &step : steps) {
    if (!canRetargetDimUsers(step.div.getResult(0)) ||
        !canRetargetDimUsers(step.reduce.getResult(0)) ||
        !canRetargetDimUsers(step.add.getResult(0)))
      return false;
  }

  epsilon = *sharedEpsilon;
  return true;
}

struct SinkhornNormFusion : public mlir::OpRewritePattern<mlir::hip::DivOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(mlir::hip::DivOp root,
                  mlir::PatternRewriter &rewriter) const override {
    llvm::SmallVector<SinkhornStep, kSinkhornIterations> steps;
    mlir::Value input;
    llvm::APFloat epsilon(llvm::APFloat::IEEEhalf());
    if (!matchSinkhornChain(root, steps, input, epsilon))
      return rewriter.notifyMatchFailure(
          root, "not a complete alternating 4x4 FP16 normalization chain");

    auto matrixType =
        mlir::cast<mlir::RankedTensorType>(root.getResult(0).getType());
    if (input.getType() != matrixType)
      return rewriter.notifyMatchFailure(root, "matrix shapes differ");

    llvm::SmallPtrSet<mlir::Operation *, 16> deadInits;
    for (const SinkhornStep &step : steps) {
      for (mlir::Operation *op :
           {step.div.getOperation(), step.add.getOperation(),
            step.reduce.getOperation()}) {
        auto dps = mlir::cast<mlir::DestinationStyleOpInterface>(op);
        for (mlir::Value init : dps.getDpsInits())
          if (mlir::Operation *empty =
                  init.getDefiningOp<mlir::tensor::EmptyOp>())
            deadInits.insert(empty);
      }
    }

    mlir::Location loc = root.getLoc();
    auto fused = mlir::hip::SinkhornNormOp::create(
        rewriter, loc, mlir::TypeRange{matrixType}, root.getCtx(), input,
        root.getOutput(),
        rewriter.getF32FloatAttr(static_cast<float>(epsilon.convertToDouble())),
        rewriter.getI64IntegerAttr(kSinkhornIterations),
        rewriter.getDenseI64ArrayAttr({2, 3}));

    for (const SinkhornStep &step : steps) {
      retargetMatrixDimUsers(rewriter, step.div.getResult(0), input);
      retargetReducedDimUsers(rewriter, step.reduce.getResult(0), input,
                              step.axis);
      retargetReducedDimUsers(rewriter, step.add.getResult(0), input,
                              step.axis);
    }

    mlir::Operation *rootOperation = root.getOperation();
    rewriter.replaceOp(root, fused->getResults());

    for (size_t index = steps.size(); index-- > 0;) {
      const SinkhornStep &step = steps[index];
      if (step.div.getOperation() != rootOperation)
        rewriter.eraseOp(step.div);
      rewriter.eraseOp(step.add);
      rewriter.eraseOp(step.reduce);
    }
    for (mlir::Operation *empty : deadInits)
      if (empty->use_empty())
        rewriter.eraseOp(empty);

    return mlir::success();
  }
};

} // namespace

void populateSinkhornNormFusionPattern(mlir::RewritePatternSet &patterns,
                                       mlir::PatternBenefit benefit) {
  patterns.add<SinkhornNormFusion>(patterns.getContext(), benefit);
}

} // namespace fusion_transform
} // namespace hip

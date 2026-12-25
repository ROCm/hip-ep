/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// An unregistered composite ATen op arrives from the importer as
// `torch.operator "torch.aten.<name>"`. Each such op listed in
// `loweredTorchOperators` is rewritten here into registered Torch ops, and the
// dialect conversion then legalizes those ops with their existing lowerings.
// Dtype, shape and runtime-support checks therefore stay in one place; if any
// created op is rejected, the rewrite is rolled back and the original
// `torch.operator` is reported as not legalized.
//
// Before / after, for diff with n = 1 on dim 1 of a 4x5 tensor:
//   %0 = torch.operator "torch.aten.diff"(%x, %n, %dim, %none, %none)
//   -->
//   %upper = torch.aten.slice.Tensor %x, %dim, %c1, %c5, %c1
//   %lower = torch.aten.slice.Tensor %x, %dim, %c0, %c4, %c1
//   %0 = torch.aten.sub.Tensor %upper, %lower, %c1

#include "Conversion/TorchToHip/Patterns.h"

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Traits.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/IR/TorchTypes.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"
#include "llvm/ADT/STLExtras.h"

#include <algorithm>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

// The `torch.operator` names this file lowers; the capability document
// publishes the same list. Sorted.
constexpr llvm::StringLiteral loweredTorchOperators[] = {
    "aten._weight_norm",
    "aten.argsort.stable",
    "aten.concat",
    "aten.diff",
    "aten.sort.stable",
    "aten.upsample_linear1d",
    "aten.upsample_linear1d.vec"};

Torch::ValueTensorType staticTorchTensor(Value value) {
  auto type = dyn_cast<Torch::ValueTensorType>(value.getType());
  if (!type || !type.hasSizes() || !type.hasDtype() ||
      llvm::is_contained(type.getSizes(), Torch::kUnknownSize))
    return {};
  return type;
}

Value torchInt(ConversionPatternRewriter &rewriter, Location loc,
               int64_t value) {
  return Torch::ConstantIntOp::create(rewriter, loc,
                                      rewriter.getI64IntegerAttr(value));
}

Value torchBool(ConversionPatternRewriter &rewriter, Location loc, bool value) {
  return Torch::ConstantBoolOp::create(rewriter, loc,
                                       rewriter.getBoolAttr(value));
}

Value torchNone(ConversionPatternRewriter &rewriter, Location loc) {
  return Torch::ConstantNoneOp::create(rewriter, loc);
}

Torch::ListType intListType(MLIRContext *context) {
  return Torch::ListType::get(Torch::IntType::get(context));
}

Torch::ListType tensorListType(MLIRContext *context) {
  return Torch::ListType::get(
      Torch::ValueTensorType::getWithLeastStaticInformation(context));
}

Torch::ValueTensorType withSizes(Torch::ValueTensorType type,
                                 ArrayRef<int64_t> sizes) {
  return Torch::ValueTensorType::get(type.getContext(), sizes, type.getDtype());
}

// Slices `length` elements of `tensor` along `dim`, starting at `start`.
Value narrow(ConversionPatternRewriter &rewriter, Location loc, Value tensor,
             int64_t dim, int64_t start, int64_t length) {
  auto type = cast<Torch::ValueTensorType>(tensor.getType());
  SmallVector<int64_t> sizes(type.getSizes());
  sizes[dim] = length;
  return Torch::AtenSliceTensorOp::create(
      rewriter, loc, withSizes(type, sizes), tensor,
      torchInt(rewriter, loc, dim), torchInt(rewriter, loc, start),
      torchInt(rewriter, loc, start + length), torchInt(rewriter, loc, 1));
}

class ConcatOperatorLowering : public OpConversionPattern<Torch::OperatorOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::OperatorOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!hip::pytorch::isAtenOperator(op, "aten.concat") ||
        op->getNumOperands() != 2 || op->getNumResults() != 1 ||
        op->getNumRegions() != 0 ||
        !isa<Torch::ListType>(op->getOperand(0).getType()))
      return failure();
    rewriter.replaceOpWithNewOp<Torch::AtenCatOp>(
        op, op->getResult(0).getType(), op->getOperand(0), op->getOperand(1));
    return success();
  }
};

// weight_norm(v, g, dim) = v * (g / norm_except_dim(v, 2, dim)); a dim of -1
// takes the norm of the whole tensor, as ATen does.
class WeightNormOperatorLowering
    : public OpConversionPattern<Torch::OperatorOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::OperatorOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!hip::pytorch::isAtenOperator(op, "aten._weight_norm") ||
        op->getNumOperands() != 3 || op->getNumResults() != 1 ||
        op->getNumRegions() != 0)
      return failure();
    Value v = op->getOperand(0);
    Value g = op->getOperand(1);
    auto vType = staticTorchTensor(v);
    auto gType = staticTorchTensor(g);
    auto resultType = staticTorchTensor(op->getResult(0));
    if (!vType || !gType || !resultType || vType.getDtype() != gType.getDtype())
      return rewriter.notifyMatchFailure(
          op, "requires static v, g and result of one dtype");
    int64_t dim;
    if (!matchPattern(op->getOperand(2), Torch::m_TorchConstantInt(&dim)))
      return rewriter.notifyMatchFailure(op, "requires a constant dim");

    int64_t rank = vType.getSizes().size();
    SmallVector<int64_t> axes;
    if (dim == -1) {
      for (int64_t axis = 0; axis < rank; ++axis)
        axes.push_back(axis);
    } else {
      int64_t kept = Torch::toPositiveDim(dim, rank);
      if (!Torch::isValidDim(kept, rank))
        return rewriter.notifyMatchFailure(op, "dim is out of range");
      for (int64_t axis = 0; axis < rank; ++axis)
        if (axis != kept)
          axes.push_back(axis);
    }

    SmallVector<int64_t> sumSizes(vType.getSizes());
    for (int64_t axis : axes)
      sumSizes[axis] = 1;
    SmallVector<int64_t> scaleSizes;
    if (!OpTrait::util::getBroadcastedShape(gType.getSizes(), sumSizes,
                                            scaleSizes))
      return rewriter.notifyMatchFailure(op,
                                         "g does not broadcast with the norm");

    Location loc = op.getLoc();
    // Squares of FP16 values overflow at 256, so normalize in FP32 and round
    // once at the end instead of only widening the reduction.
    bool widen = vType.getDtype().isF16();
    Type f32 = rewriter.getF32Type();
    auto asWork = [&](Torch::ValueTensorType type) {
      return widen ? Torch::ValueTensorType::get(type.getContext(),
                                                 type.getSizes(), f32)
                   : type;
    };
    // ScalarType codes: 5 is Half, 6 is Float.
    auto toDtype = [&](Value tensor, Torch::ValueTensorType type,
                       int64_t code) -> Value {
      return Torch::AtenToDtypeOp::create(
          rewriter, loc, type, tensor, torchInt(rewriter, loc, code),
          torchBool(rewriter, loc, false), torchBool(rewriter, loc, false),
          torchNone(rewriter, loc));
    };
    Torch::ValueTensorType workV = asWork(vType);
    Torch::ValueTensorType workG = asWork(gType);
    if (widen) {
      v = toDtype(v, workV, 6);
      g = toDtype(g, workG, 6);
    }
    Value squared = Torch::AtenMulTensorOp::create(rewriter, loc, workV, v, v);
    Value sum = squared;
    if (!axes.empty()) {
      SmallVector<Value> axisValues;
      for (int64_t axis : axes)
        axisValues.push_back(torchInt(rewriter, loc, axis));
      Value axisList = Torch::PrimListConstructOp::create(
          rewriter, loc, intListType(rewriter.getContext()), axisValues);
      sum = Torch::AtenSumDimIntListOp::create(
          rewriter, loc, withSizes(workV, sumSizes), squared, axisList,
          torchBool(rewriter, loc, true), torchNone(rewriter, loc));
    }
    Value norm = Torch::AtenSqrtOp::create(rewriter, loc, sum.getType(), sum);
    Value scale = Torch::AtenDivTensorOp::create(
        rewriter, loc, withSizes(workG, scaleSizes), g, norm);
    Value out = Torch::AtenMulTensorOp::create(rewriter, loc,
                                               asWork(resultType), v, scale);
    if (widen)
      out = toDtype(out, resultType, 5);
    rewriter.replaceOp(op, out);
    return success();
  }
};

// diff(self, n, dim, prepend, append): optionally concatenate prepend/append
// along dim, then n times subtract neighbouring slices (logical xor for bool).
class DiffOperatorLowering : public OpConversionPattern<Torch::OperatorOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::OperatorOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!hip::pytorch::isAtenOperator(op, "aten.diff") ||
        op->getNumOperands() != 5 || op->getNumResults() != 1 ||
        op->getNumRegions() != 0)
      return failure();
    Value self = op->getOperand(0);
    auto selfType = staticTorchTensor(self);
    if (!selfType || selfType.getSizes().empty())
      return rewriter.notifyMatchFailure(op,
                                         "requires a static self of rank 1+");
    int64_t order, dim;
    if (!matchPattern(op->getOperand(1), Torch::m_TorchConstantInt(&order)) ||
        !matchPattern(op->getOperand(2), Torch::m_TorchConstantInt(&dim)) ||
        order < 0)
      return rewriter.notifyMatchFailure(op, "requires constant n and dim");
    int64_t rank = selfType.getSizes().size();
    dim = Torch::toPositiveDim(dim, rank);
    if (!Torch::isValidDim(dim, rank))
      return rewriter.notifyMatchFailure(op, "dim is out of range");

    // ATen returns self unchanged for n == 0, ignoring prepend and append, so
    // the result is self's type even when padding operands are present.
    if (order == 0) {
      if (op->getResult(0).getType() != self.getType())
        return rewriter.notifyMatchFailure(
            op, "result type differs from the unchanged input");
      ValueRange converted = adaptor.getODSOperands(0).front();
      if (converted.size() != 1)
        return failure();
      rewriter.replaceOp(op, converted);
      return success();
    }

    // Operands 3 and 4 are prepend and append; each is none or a tensor that
    // matches self everywhere except along dim.
    SmallVector<Value> parts;
    bool padded = false;
    for (int64_t index : {3, 4}) {
      Value operand = op->getOperand(index);
      if (index == 4)
        parts.push_back(self);
      if (isa<Torch::NoneType>(operand.getType()))
        continue;
      auto type = staticTorchTensor(operand);
      if (!type || type.getDtype() != selfType.getDtype() ||
          type.getSizes().size() != selfType.getSizes().size())
        return rewriter.notifyMatchFailure(
            op, "requires prepend/append matching self");
      for (int64_t axis = 0; axis < rank; ++axis)
        if (axis != dim && type.getSizes()[axis] != selfType.getSizes()[axis])
          return rewriter.notifyMatchFailure(
              op, "prepend/append extents differ from self");
      parts.push_back(operand);
      padded = true;
    }
    int64_t extent = 0;
    for (Value part : parts)
      extent += cast<Torch::ValueTensorType>(part.getType()).getSizes()[dim];

    // Each step shortens dim by one; an empty dim stays empty.
    int64_t steps = std::min(order, extent);
    SmallVector<int64_t> resultSizes(selfType.getSizes());
    resultSizes[dim] = extent - steps;
    auto expected =
        dyn_cast<Torch::ValueTensorType>(op->getResult(0).getType());
    if (!expected || !expected.hasSizes() || !expected.hasDtype() ||
        expected.getSizes() != ArrayRef<int64_t>(resultSizes) ||
        expected.getDtype() != selfType.getDtype())
      return rewriter.notifyMatchFailure(
          op, "result type differs from the decomposed diff");
    if (!padded && steps == 0) {
      ValueRange converted = adaptor.getODSOperands(0).front();
      if (converted.size() != 1)
        return failure();
      rewriter.replaceOp(op, converted);
      return success();
    }

    // The decomposition emits one slice pair and one subtraction per step, so
    // a large n on a long dim would expand without bound. An empty result needs
    // no steps; reject the rest above a small limit.
    constexpr int64_t maxDiffSteps = 64;
    bool emptyResult = extent - steps == 0;
    if (!emptyResult && steps > maxDiffSteps)
      return rewriter.notifyMatchFailure(
          op, "requires an order of at most 64 for a non-empty result");

    Location loc = op.getLoc();
    Value value = self;
    if (padded) {
      SmallVector<int64_t> sizes(selfType.getSizes());
      sizes[dim] = extent;
      Value list = Torch::PrimListConstructOp::create(
          rewriter, loc, tensorListType(rewriter.getContext()), parts);
      value =
          Torch::AtenCatOp::create(rewriter, loc, withSizes(selfType, sizes),
                                   list, torchInt(rewriter, loc, dim));
    }
    if (emptyResult) {
      rewriter.replaceOp(op, narrow(rewriter, loc, value, dim, 0, 0));
      return success();
    }
    for (int64_t step = 0; step < steps; ++step) {
      int64_t length = extent - step - 1;
      Value upper = narrow(rewriter, loc, value, dim, 1, length);
      Value lower = narrow(rewriter, loc, value, dim, 0, length);
      auto resultType = cast<Torch::ValueTensorType>(upper.getType());
      if (selfType.getDtype().isInteger(1))
        value = Torch::AtenLogicalXorOp::create(rewriter, loc, resultType,
                                                upper, lower);
      else
        value =
            Torch::AtenSubTensorOp::create(rewriter, loc, resultType, upper,
                                           lower, torchInt(rewriter, loc, 1));
    }
    rewriter.replaceOp(op, value);
    return success();
  }
};

} // namespace

llvm::ArrayRef<llvm::StringLiteral>
mlir::hip::pytorch::getLoweredTorchOperators() {
  return loweredTorchOperators;
}

bool mlir::hip::pytorch::isAtenOperator(Torch::OperatorOp op,
                                        llvm::StringRef name) {
  llvm::StringRef actual = op.getName();
  actual.consume_front("torch.");
  return actual == name && llvm::is_contained(loweredTorchOperators, name);
}

void mlir::hip::pytorch::populateOperatorDecompositionPatterns(
    RewritePatternSet &patterns, const TypeConverter &converter) {
  patterns.add<ConcatOperatorLowering, WeightNormOperatorLowering,
               DiffOperatorLowering>(converter, patterns.getContext());
}

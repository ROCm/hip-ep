/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// An unregistered composite ATen op arrives from the importer as
// `torch.operator "torch.aten.<name>"`. The ops concat, _weight_norm, diff and
// _native_batch_norm_legit_no_training (names listed in TorchOperators.cpp) are
// rewritten here into registered Torch ops, and the dialect conversion then
// legalizes those ops with their existing lowerings. Dtype and shape checks
// therefore stay in one place; if any created op is rejected, the rewrite is
// rolled back and the original `torch.operator` is reported as not legalized.
//
// Before / after, for diff with n = 1 on dim 1 of a 4x5 tensor:
//   %0 = torch.operator "torch.aten.diff"(%x, %n, %dim, %none, %none)
//   -->
//   %upper = torch.aten.slice.Tensor %x, %dim, %c1, %c5, %c1
//   %lower = torch.aten.slice.Tensor %x, %dim, %c0, %c4, %c1
//   %0 = torch.aten.sub.Tensor %upper, %lower, %c1

#include "Conversion/TorchToHip/Patterns.h"

#include "mlir/Dialect/Traits.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/IR/TorchTypes.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"
#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <functional>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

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
    if (!hip::pytorch::matchAtenOperator(op, "aten.concat", 2, 1))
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
    if (!hip::pytorch::matchAtenOperator(op, "aten._weight_norm", 3, 1))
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
    bool widen = vType.getDtype().isF16() || vType.getDtype().isBF16();
    Type f32 = rewriter.getF32Type();
    auto asWork = [&](Torch::ValueTensorType type) {
      return widen ? Torch::ValueTensorType::get(type.getContext(),
                                                 type.getSizes(), f32)
                   : type;
    };
    // ScalarType codes: 5 is Half, 6 is Float, 15 is BFloat16.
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
      out = toDtype(out, resultType, vType.getDtype().isBF16() ? 15 : 5);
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
    if (!hip::pytorch::matchAtenOperator(op, "aten.diff", 5, 1))
      return failure();
    Value self = op->getOperand(0);
    auto selfType = staticTorchTensor(self);
    if (!selfType)
      return rewriter.notifyMatchFailure(op, "requires a static self");
    int64_t order, dim;
    if (!matchPattern(op->getOperand(1), Torch::m_TorchConstantInt(&order)) ||
        !matchPattern(op->getOperand(2), Torch::m_TorchConstantInt(&dim)))
      return rewriter.notifyMatchFailure(op, "requires constant n and dim");
    int64_t rank = selfType.getSizes().size();
    dim = Torch::toPositiveDim(dim, rank);
    if (!Torch::isValidDim(dim, rank))
      return rewriter.notifyMatchFailure(op, "dim is out of range");

    // ATen returns self unchanged for n == 0, ignoring prepend and append.
    if (order == 0) {
      ValueRange converted = adaptor.getODSOperands(0).front();
      if (converted.size() != 1)
        return failure();
      rewriter.replaceOp(op, converted);
      return success();
    }

    // Operands 3 and 4 are prepend and append; each is none or a tensor that
    // ATen requires to match self everywhere except along dim.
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
            op, "requires static prepend/append of self's dtype and rank");
      parts.push_back(operand);
      padded = true;
    }
    int64_t extent = 0;
    for (Value part : parts)
      extent += cast<Torch::ValueTensorType>(part.getType()).getSizes()[dim];

    // Each step shortens dim by one and a dim of extent zero cannot shorten
    // further, so the result has extent max(extent - n, 0).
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

    Location loc = op.getLoc();
    // An empty result needs no steps: one zero-length slice of self gives it
    // without concatenating prepend and append.
    if (resultSizes[dim] == 0) {
      rewriter.replaceOp(op, narrow(rewriter, loc, self, dim, 0, 0));
      return success();
    }

    // The decomposition emits one slice pair and one subtraction per step, so
    // a large n on a long dim would expand without bound; reject it above a
    // small limit.
    constexpr int64_t maxDiffSteps = 64;
    if (steps > maxDiffSteps)
      return rewriter.notifyMatchFailure(
          op, "requires an order of at most 64 for a non-empty result");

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

// Inference batch norm with supplied statistics is aten.native_batch_norm with
// training = false; rewriting to it keeps the dtype and shape checks of
// BatchNormLowering in one place.
class BatchNormNoTrainingOperatorLowering
    : public OpConversionPattern<Torch::OperatorOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::OperatorOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!hip::pytorch::matchAtenOperator(
            op, "aten._native_batch_norm_legit_no_training", 7, 3))
      return failure();
    rewriter.replaceOpWithNewOp<Torch::AtenNativeBatchNormOp>(
        op, op->getResultTypes(), op->getOperand(0), op->getOperand(1),
        op->getOperand(2), op->getOperand(3), op->getOperand(4),
        torchBool(rewriter, op.getLoc(), false), op->getOperand(5),
        op->getOperand(6));
    return success();
  }
};

Value intList(ConversionPatternRewriter &rewriter, Location loc,
              ArrayRef<int64_t> values);

// An index vector viewed along `dim` and expanded to `sizes`: the same-rank
// index that scatter takes.
Value expandIndexAlongDim(ConversionPatternRewriter &rewriter, Location loc,
                          Value index, Torch::ValueTensorType indexType,
                          ArrayRef<int64_t> sizes, int64_t dim) {
  SmallVector<int64_t> viewSizes(sizes.size(), 1);
  viewSizes[dim] = indexType.getSizes()[0];
  Value viewed =
      Torch::AtenViewOp::create(rewriter, loc, withSizes(indexType, viewSizes),
                                index, intList(rewriter, loc, viewSizes));
  return Torch::AtenExpandOp::create(rewriter, loc, withSizes(indexType, sizes),
                                     viewed, intList(rewriter, loc, sizes),
                                     torchBool(rewriter, loc, false));
}

// index_add(x, dim, index, source, alpha) and index_copy(x, dim, index, source)
// with a vector index are scatter_add and scatter with that index viewed along
// dim and expanded to the shape of source, the same-rank form scatter takes.
template <bool Add>
class IndexAlongDimOperatorLowering
    : public OpConversionPattern<Torch::OperatorOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::OperatorOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!hip::pytorch::matchAtenOperator(
            op, Add ? "aten.index_add" : "aten.index_copy", Add ? 5 : 4, 1))
      return failure();
    Value self = op->getOperand(0), index = op->getOperand(2);
    Value source = op->getOperand(3);
    auto sourceType = staticTorchTensor(source);
    auto indexType = staticTorchTensor(index);
    int64_t dim;
    if (!sourceType || !indexType || sourceType.getSizes().empty() ||
        indexType.getSizes().size() != 1 ||
        !matchPattern(op->getOperand(1), Torch::m_TorchConstantInt(&dim)))
      return rewriter.notifyMatchFailure(
          op, "requires a static vector index, source and constant dim");
    int64_t rank = sourceType.getSizes().size();
    dim = Torch::toPositiveDim(dim, rank);
    if (!Torch::isValidDim(dim, rank) ||
        indexType.getSizes()[0] != sourceType.getSizes()[dim])
      return rewriter.notifyMatchFailure(
          op, "index length must match the source along dim");

    Location loc = op.getLoc();
    Value expanded = expandIndexAlongDim(rewriter, loc, index, indexType,
                                         sourceType.getSizes(), dim);
    Type resultType = op->getResult(0).getType();
    Value dimValue = torchInt(rewriter, loc, dim);
    if constexpr (Add) {
      int64_t unit;
      Value alpha = op->getOperand(4);
      if (!matchPattern(alpha, Torch::m_TorchConstantInt(&unit)) || unit != 1)
        source = Torch::AtenMulScalarOp::create(rewriter, loc, sourceType,
                                                source, alpha);
      rewriter.replaceOpWithNewOp<Torch::AtenScatterAddOp>(
          op, resultType, self, dimValue, expanded, source);
    } else {
      rewriter.replaceOpWithNewOp<Torch::AtenScatterSrcOp>(
          op, resultType, self, dimValue, expanded, source);
    }
    return success();
  }
};

// _unsafe_view differs from view only in how autograd treats it.
class UnsafeViewLowering
    : public OpConversionPattern<Torch::Aten_UnsafeViewOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::Aten_UnsafeViewOp op, OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<Torch::AtenViewOp>(op, op.getType(),
                                                   op.getSelf(), op.getSize());
    return success();
  }
};

// squeeze(x, dims) drops each listed dim whose extent is one and leaves the
// others, so it is a chain of squeeze.dim from the highest dim down.
class SqueezeDimsOperatorLowering
    : public OpConversionPattern<Torch::OperatorOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::OperatorOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!hip::pytorch::matchAtenOperator(op, "aten.squeeze.dims", 2, 1))
      return failure();
    auto type = staticTorchTensor(op->getOperand(0));
    SmallVector<int64_t> dims;
    if (!type || !matchPattern(op->getOperand(1),
                               Torch::m_TorchListOfConstantInts(dims)))
      return rewriter.notifyMatchFailure(
          op, "requires a static input and constant dims");
    int64_t rank = type.getSizes().size();
    for (int64_t &dim : dims) {
      dim = Torch::toPositiveDim(dim, rank);
      if (!Torch::isValidDim(dim, rank))
        return rewriter.notifyMatchFailure(op, "dim is out of range");
    }
    llvm::sort(dims, std::greater<int64_t>());
    dims.erase(std::unique(dims.begin(), dims.end()), dims.end());

    Location loc = op.getLoc();
    Value current = op->getOperand(0);
    SmallVector<int64_t> sizes(type.getSizes());
    for (int64_t dim : dims) {
      if (sizes[dim] != 1)
        continue;
      sizes.erase(sizes.begin() + dim);
      current = Torch::AtenSqueezeDimOp::create(rewriter, loc,
                                                withSizes(type, sizes), current,
                                                torchInt(rewriter, loc, dim));
    }
    rewriter.replaceOp(op, current);
    return success();
  }
};

// vstack stacks inputs of rank two or more along dim 0, which is cat; a rank-1
// input is a row and would first need a leading axis.
class VstackOperatorLowering : public OpConversionPattern<Torch::OperatorOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::OperatorOp op, OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!hip::pytorch::matchAtenOperator(op, "aten.vstack", 1, 1))
      return failure();
    auto list = op->getOperand(0).getDefiningOp<Torch::PrimListConstructOp>();
    if (!list || list.getElements().empty() ||
        llvm::any_of(list.getElements(), [](Value element) {
          auto type = staticTorchTensor(element);
          return !type || type.getSizes().size() < 2;
        }))
      return rewriter.notifyMatchFailure(
          op, "requires static inputs of rank two or more");
    rewriter.replaceOpWithNewOp<Torch::AtenCatOp>(
        op, op->getResult(0).getType(), op->getOperand(0),
        torchInt(rewriter, op.getLoc(), 0));
    return success();
  }
};

// hstack joins along dim 1, or dim 0 for rank-1 inputs.
class HstackLowering : public OpConversionPattern<Torch::AtenHstackOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenHstackOp op, OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto list = op.getTensors().getDefiningOp<Torch::PrimListConstructOp>();
    if (!list || list.getElements().empty())
      return rewriter.notifyMatchFailure(op, "requires a literal tensor list");
    auto first = staticTorchTensor(list.getElements().front());
    if (!first || first.getSizes().empty())
      return rewriter.notifyMatchFailure(op, "requires static inputs");
    rewriter.replaceOpWithNewOp<Torch::AtenCatOp>(
        op, op.getType(), op.getTensors(),
        torchInt(rewriter, op.getLoc(), first.getSizes().size() == 1 ? 0 : 1));
    return success();
  }
};

// repeat_interleave(x, r, dim) repeats every slice of dim r times in a row:
// the slice axis gets a new axis after it, which is expanded to r and merged
// back. The expand is the only kernel; the views before and after are free.
class RepeatInterleaveLowering
    : public OpConversionPattern<Torch::AtenRepeatInterleaveSelfIntOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenRepeatInterleaveSelfIntOp op,
                  OneToNOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value self = op.getSelf();
    auto type = staticTorchTensor(self);
    auto resultType = staticTorchTensor(op.getResult());
    int64_t repeats, dim = 0;
    bool flatten = isa<Torch::NoneType>(op.getDim().getType());
    if (!type || !resultType ||
        !matchPattern(op.getRepeats(), Torch::m_TorchConstantInt(&repeats)) ||
        repeats < 1 ||
        (!flatten &&
         !matchPattern(op.getDim(), Torch::m_TorchConstantInt(&dim))))
      return rewriter.notifyMatchFailure(
          op, "requires a static input and a constant repeat count and dim");
    Location loc = op.getLoc();
    auto sizeList = [&](ArrayRef<int64_t> sizes) -> Value {
      SmallVector<Value> values;
      for (int64_t size : sizes)
        values.push_back(torchInt(rewriter, loc, size));
      return Torch::PrimListConstructOp::create(
          rewriter, loc, intListType(rewriter.getContext()), values);
    };
    SmallVector<int64_t> sizes(type.getSizes());
    if (flatten) {
      int64_t count = 1;
      for (int64_t size : sizes)
        count *= size;
      sizes = {count};
      self = Torch::AtenViewOp::create(rewriter, loc, withSizes(type, sizes),
                                       self, sizeList(sizes));
    } else {
      dim = Torch::toPositiveDim(dim, sizes.size());
      if (!Torch::isValidDim(dim, sizes.size()))
        return rewriter.notifyMatchFailure(op, "dim is out of range");
    }
    SmallVector<int64_t> withAxis(sizes);
    withAxis.insert(withAxis.begin() + dim + 1, 1);
    Value inserted =
        Torch::AtenUnsqueezeOp::create(rewriter, loc, withSizes(type, withAxis),
                                       self, torchInt(rewriter, loc, dim + 1));
    withAxis[dim + 1] = repeats;
    Value expanded = Torch::AtenExpandOp::create(
        rewriter, loc, withSizes(type, withAxis), inserted, sizeList(withAxis),
        torchBool(rewriter, loc, false));
    rewriter.replaceOpWithNewOp<Torch::AtenViewOp>(
        op, op.getType(), expanded, sizeList(resultType.getSizes()));
    return success();
  }
};

Value intList(ConversionPatternRewriter &rewriter, Location loc,
              ArrayRef<int64_t> values) {
  SmallVector<Value> items;
  for (int64_t value : values)
    items.push_back(torchInt(rewriter, loc, value));
  return Torch::PrimListConstructOp::create(
      rewriter, loc, intListType(rewriter.getContext()), items);
}

// Reduction axes of a `dim` operand that is a constant list, or all axes when
// it is none or empty. Fails on a repeated or out-of-range axis.
FailureOr<SmallVector<int64_t>> constantReductionAxes(Value dims,
                                                      int64_t rank) {
  SmallVector<int64_t> axes;
  if (!isa<Torch::NoneType>(dims.getType()) &&
      !matchPattern(dims, Torch::m_TorchListOfConstantInts(axes)))
    return failure();
  if (axes.empty())
    llvm::append_range(axes, llvm::seq<int64_t>(0, rank));
  for (int64_t &axis : axes) {
    axis = Torch::toPositiveDim(axis, rank);
    if (!Torch::isValidDim(axis, rank))
      return failure();
  }
  SmallVector<int64_t> sorted(axes);
  llvm::sort(sorted);
  if (llvm::adjacent_find(sorted) != sorted.end())
    return failure();
  return axes;
}

SmallVector<int64_t> reducedSizes(ArrayRef<int64_t> sizes,
                                  ArrayRef<int64_t> axes, bool keepdim) {
  SmallVector<int64_t> result;
  for (auto [axis, size] : llvm::enumerate(sizes)) {
    if (!llvm::is_contained(axes, static_cast<int64_t>(axis)))
      result.push_back(size);
    else if (keepdim)
      result.push_back(1);
  }
  return result;
}

enum class Spread { Var, Std, VarMean };

// var, std and var_mean as the two-pass form
//   sum((x - mean(x))^2) / (count - correction)
// over the reduced axes. The `.dim` spellings carry a boolean `unbiased`
// (correction 1 or 0); the `.correction` spellings a scalar or none (1).
template <typename TorchOp, Spread Kind, bool HasCorrection>
class SpreadLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value self = op.getSelf();
    auto type = staticTorchTensor(self);
    auto resultType = staticTorchTensor(op->getResult(0));
    bool keepdim;
    if (!type || !resultType || !type.getDtype().isF32() ||
        !matchPattern(op.getKeepdim(), Torch::m_TorchConstantBool(&keepdim)))
      return rewriter.notifyMatchFailure(
          op, "requires a static FP32 input and constant keepdim");
    auto axes = constantReductionAxes(
        op.getDim(), static_cast<int64_t>(type.getSizes().size()));
    if (failed(axes))
      return rewriter.notifyMatchFailure(
          op, "requires constant distinct in-range dimensions");
    double correction = 1;
    if constexpr (HasCorrection) {
      Value scalar = op.getCorrection();
      int64_t integer;
      double real;
      if (isa<Torch::NoneType>(scalar.getType()))
        correction = 1;
      else if (matchPattern(scalar, Torch::m_TorchConstantInt(&integer)))
        correction = static_cast<double>(integer);
      else if (matchPattern(scalar, Torch::m_TorchConstantFloat(&real)))
        correction = real;
      else
        return rewriter.notifyMatchFailure(op, "requires constant correction");
    } else {
      bool unbiased;
      if (!matchPattern(op.getUnbiased(),
                        Torch::m_TorchConstantBool(&unbiased)))
        return rewriter.notifyMatchFailure(op, "requires constant unbiased");
      correction = unbiased ? 1 : 0;
    }
    int64_t count = 1;
    for (int64_t axis : *axes)
      count *= type.getSizes()[axis];
    double denominator = static_cast<double>(count) - correction;
    if (denominator <= 0)
      return rewriter.notifyMatchFailure(
          op, "correction must be smaller than the reduction count");

    Location loc = op.getLoc();
    SmallVector<int64_t> keptSizes = reducedSizes(type.getSizes(), *axes, true);
    SmallVector<int64_t> outSizes =
        reducedSizes(type.getSizes(), *axes, keepdim);
    auto kept = withSizes(type, keptSizes);
    Value dims = intList(rewriter, loc, *axes);
    Value none = torchNone(rewriter, loc);
    // The mean reduction takes only adjacent axes; the sum takes any.
    SmallVector<int64_t> sorted(*axes);
    llvm::sort(sorted);
    bool adjacent = sorted.back() - sorted.front() + 1 ==
                    static_cast<int64_t>(sorted.size());
    Value mean;
    if (adjacent) {
      mean = Torch::AtenMeanDimOp::create(rewriter, loc, kept, self, dims,
                                          torchBool(rewriter, loc, true), none);
    } else {
      Value total = Torch::AtenSumDimIntListOp::create(
          rewriter, loc, kept, self, dims, torchBool(rewriter, loc, true),
          none);
      mean = Torch::AtenDivScalarOp::create(
          rewriter, loc, kept, total,
          Torch::ConstantFloatOp::create(
              rewriter, loc,
              rewriter.getF64FloatAttr(static_cast<double>(count))));
    }
    Value centered = Torch::AtenSubTensorOp::create(
        rewriter, loc, type, self, mean, torchInt(rewriter, loc, 1));
    Value squared =
        Torch::AtenMulTensorOp::create(rewriter, loc, type, centered, centered);
    Value spread = Torch::AtenSumDimIntListOp::create(
        rewriter, loc, withSizes(type, outSizes), squared, dims,
        torchBool(rewriter, loc, keepdim), none);
    if (denominator != 1.0)
      spread = Torch::AtenDivScalarOp::create(
          rewriter, loc, spread.getType(), spread,
          Torch::ConstantFloatOp::create(
              rewriter, loc, rewriter.getF64FloatAttr(denominator)));
    if constexpr (Kind != Spread::Var) {
      if (Kind == Spread::Std)
        spread =
            Torch::AtenSqrtOp::create(rewriter, loc, spread.getType(), spread);
    }
    if constexpr (Kind == Spread::VarMean) {
      Value meanOut = mean;
      if (!keepdim)
        meanOut =
            Torch::AtenViewOp::create(rewriter, loc, withSizes(type, outSizes),
                                      mean, intList(rewriter, loc, outSizes));
      rewriter.replaceOp(op, ValueRange{spread, meanOut});
    } else {
      rewriter.replaceOp(op, spread);
    }
    return success();
  }
};

// logsumexp(x) = max + log(sum(exp(x - max))), with the maximum replaced by 0
// where it is infinite so that infinite inputs give an infinite result instead
// of NaN.
class LogsumexpLowering : public OpConversionPattern<Torch::AtenLogsumexpOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenLogsumexpOp op, OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value self = op.getSelf();
    auto type = staticTorchTensor(self);
    auto resultType = staticTorchTensor(op.getResult());
    bool keepdim;
    if (!type || !resultType || !type.getDtype().isF32() ||
        !matchPattern(op.getKeepdim(), Torch::m_TorchConstantBool(&keepdim)))
      return rewriter.notifyMatchFailure(
          op, "requires a static FP32 input and constant keepdim");
    auto axes = constantReductionAxes(
        op.getDim(), static_cast<int64_t>(type.getSizes().size()));
    if (failed(axes))
      return rewriter.notifyMatchFailure(
          op, "requires constant distinct in-range dimensions");
    Location loc = op.getLoc();
    SmallVector<int64_t> keptSizes = reducedSizes(type.getSizes(), *axes, true);
    auto kept = withSizes(type, keptSizes);
    auto mask = Torch::ValueTensorType::get(rewriter.getContext(), keptSizes,
                                            rewriter.getI1Type());
    Value dims = intList(rewriter, loc, *axes);
    Value none = torchNone(rewriter, loc);
    Value maximum = Torch::AtenAmaxOp::create(rewriter, loc, kept, self, dims,
                                              torchBool(rewriter, loc, true));
    Value magnitude = Torch::AtenAbsOp::create(rewriter, loc, kept, maximum);
    Value infinite = Torch::AtenEqScalarOp::create(
        rewriter, loc, mask, magnitude,
        Torch::ConstantFloatOp::create(
            rewriter, loc,
            rewriter.getF64FloatAttr(std::numeric_limits<double>::infinity())));
    Value shift = Torch::AtenMaskedFillScalarOp::create(
        rewriter, loc, kept, maximum, infinite,
        Torch::ConstantFloatOp::create(rewriter, loc,
                                       rewriter.getF64FloatAttr(0.0)));
    Value shifted = Torch::AtenSubTensorOp::create(
        rewriter, loc, type, self, shift, torchInt(rewriter, loc, 1));
    Value exponential = Torch::AtenExpOp::create(rewriter, loc, type, shifted);
    Value total = Torch::AtenSumDimIntListOp::create(
        rewriter, loc, kept, exponential, dims, torchBool(rewriter, loc, true),
        none);
    Value logarithm = Torch::AtenLogOp::create(rewriter, loc, kept, total);
    Value result = Torch::AtenAddTensorOp::create(
        rewriter, loc, kept, logarithm, shift, torchInt(rewriter, loc, 1));
    if (!keepdim)
      result = Torch::AtenViewOp::create(
          rewriter, loc, resultType, result,
          intList(rewriter, loc, resultType.getSizes()));
    rewriter.replaceOp(op, result);
    return success();
  }
};

// any(x) is not(all(not x)), reusing the all reduction. A non-boolean input is
// first compared against zero.
template <typename TorchOp, bool OverDim>
class AnyLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value self = op.getSelf();
    auto type = staticTorchTensor(self);
    auto resultType = staticTorchTensor(op->getResult(0));
    if (!type || !resultType)
      return rewriter.notifyMatchFailure(op, "requires static shapes");
    Location loc = op.getLoc();
    auto bools = Torch::ValueTensorType::get(
        rewriter.getContext(), type.getSizes(), rewriter.getI1Type());
    Value truth = self;
    if (!type.getDtype().isInteger(1))
      truth = Torch::AtenNeScalarOp::create(rewriter, loc, bools, self,
                                            torchInt(rewriter, loc, 0));
    Value negated =
        Torch::AtenLogicalNotOp::create(rewriter, loc, bools, truth);
    Value all;
    if constexpr (OverDim)
      all = Torch::AtenAllDimOp::create(rewriter, loc, resultType, negated,
                                        op.getDim(), op.getKeepdim());
    else
      all = Torch::AtenAllOp::create(rewriter, loc, resultType, negated);
    rewriter.replaceOpWithNewOp<Torch::AtenLogicalNotOp>(op, resultType, all);
    return success();
  }
};

// argmax and argmin without a dimension select over the flattened tensor.
template <typename TorchOp>
class FlattenedArgExtremumLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value self = op.getSelf();
    auto type = staticTorchTensor(self);
    auto resultType = staticTorchTensor(op.getResult());
    bool keepdim;
    if (!isa<Torch::NoneType>(op.getDim().getType()) || !type || !resultType ||
        !resultType.getSizes().empty() ||
        !matchPattern(op.getKeepdim(), Torch::m_TorchConstantBool(&keepdim)) ||
        keepdim)
      return rewriter.notifyMatchFailure(
          op, "requires a static input and no dim or keepdim");
    int64_t count = 1;
    for (int64_t size : type.getSizes())
      count *= size;
    Location loc = op.getLoc();
    Value flat =
        Torch::AtenViewOp::create(rewriter, loc, withSizes(type, {count}), self,
                                  intList(rewriter, loc, {count}));
    rewriter.replaceOpWithNewOp<TorchOp>(op, resultType, flat,
                                         torchInt(rewriter, loc, 0),
                                         torchBool(rewriter, loc, false));
    return success();
  }
};

// Per-channel statistics over the spatial extent are group_norm with one
// group per channel. Running statistics would be updated in place, so only the
// form without them is rewritten.
class InstanceNormLowering
    : public OpConversionPattern<Torch::AtenInstanceNormOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenInstanceNormOp op, OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type = staticTorchTensor(op.getInput());
    bool useInputStats;
    if (!type || type.getSizes().size() < 3 ||
        !isa<Torch::NoneType>(op.getRunningMean().getType()) ||
        !isa<Torch::NoneType>(op.getRunningVar().getType()) ||
        !matchPattern(op.getUseInputStats(),
                      Torch::m_TorchConstantBool(&useInputStats)) ||
        !useInputStats)
      return rewriter.notifyMatchFailure(
          op, "requires a static input normalized by its own statistics");
    Location loc = op.getLoc();
    rewriter.replaceOpWithNewOp<Torch::AtenGroupNormOp>(
        op, op.getType(), op.getInput(),
        torchInt(rewriter, loc, type.getSizes()[1]), op.getWeight(),
        op.getBias(), op.getEps(), op.getCudnnEnabled());
    return success();
  }
};

bool constantScalar(Value value, double &result) {
  int64_t integer;
  if (matchPattern(value, Torch::m_TorchConstantInt(&integer)))
    result = static_cast<double>(integer);
  else if (!matchPattern(value, Torch::m_TorchConstantFloat(&result)))
    return false;
  return std::isfinite(result);
}

// baddbmm(self, a, b, beta, alpha) = beta * self + alpha * bmm(a, b). A zero
// beta drops self, as torch does even for non-finite values in it.
class BaddbmmLowering : public OpConversionPattern<Torch::AtenBaddbmmOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenBaddbmmOp op, OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType = staticTorchTensor(op.getResult());
    auto selfType = staticTorchTensor(op.getSelf());
    double beta, alpha;
    if (!resultType || !selfType || !constantScalar(op.getBeta(), beta) ||
        !constantScalar(op.getAlpha(), alpha))
      return rewriter.notifyMatchFailure(
          op, "requires static shapes and constant alpha and beta");
    Location loc = op.getLoc();
    auto scale = [&](Value tensor, Torch::ValueTensorType type,
                     double factor) -> Value {
      if (factor == 1.0)
        return tensor;
      return Torch::AtenMulScalarOp::create(
          rewriter, loc, type, tensor,
          Torch::ConstantFloatOp::create(rewriter, loc,
                                         rewriter.getF64FloatAttr(factor)));
    };
    Value product = Torch::AtenBmmOp::create(rewriter, loc, resultType,
                                             op.getBatch1(), op.getBatch2());
    product = scale(product, resultType, alpha);
    if (beta == 0.0) {
      rewriter.replaceOp(op, product);
      return success();
    }
    Value addend = scale(op.getSelf(), selfType, beta);
    rewriter.replaceOpWithNewOp<Torch::AtenAddTensorOp>(
        op, resultType, product, addend, torchInt(rewriter, loc, 1));
    return success();
  }
};

// Contraction of two tensors whose dimensions carry integer labels, as
// permute + view to [batch, M, K] x [batch, K, N], one matmul, then view and
// permute to `out`. A label in both operands and not in `out` is contracted;
// a label in only one operand must appear in `out`.
FailureOr<Value> contractLabeled(ConversionPatternRewriter &rewriter,
                                 Location loc, Value a,
                                 ArrayRef<int64_t> labelsA, Value b,
                                 ArrayRef<int64_t> labelsB,
                                 ArrayRef<int64_t> out) {
  auto typeA = staticTorchTensor(a), typeB = staticTorchTensor(b);
  if (!typeA || !typeB || typeA.getDtype() != typeB.getDtype() ||
      typeA.getSizes().size() != labelsA.size() ||
      typeB.getSizes().size() != labelsB.size())
    return failure();
  auto has = [](ArrayRef<int64_t> labels, int64_t label) {
    return llvm::is_contained(labels, label);
  };
  auto distinct = [](ArrayRef<int64_t> labels) {
    SmallVector<int64_t> sorted(labels);
    llvm::sort(sorted);
    return llvm::adjacent_find(sorted) == sorted.end();
  };
  // A rank-0 result is declined: the 1x1 product collapsed to rank 0 fails the
  // runtime output-shape check.
  if (out.empty() || !distinct(labelsA) || !distinct(labelsB) || !distinct(out))
    return failure();
  auto sizeOf = [&](int64_t label) -> int64_t {
    for (auto [l, s] : llvm::zip(labelsA, typeA.getSizes()))
      if (l == label)
        return s;
    for (auto [l, s] : llvm::zip(labelsB, typeB.getSizes()))
      if (l == label)
        return s;
    return -1;
  };
  SmallVector<int64_t> batch, contracted, onlyA, onlyB;
  for (int64_t label : labelsA) {
    if (has(labelsB, label)) {
      if (typeA.getSizes()[llvm::find(labelsA, label) - labelsA.begin()] !=
          typeB.getSizes()[llvm::find(labelsB, label) - labelsB.begin()])
        return failure();
      (has(out, label) ? batch : contracted).push_back(label);
    } else {
      if (!has(out, label))
        return failure();
      onlyA.push_back(label);
    }
  }
  for (int64_t label : labelsB)
    if (!has(labelsA, label)) {
      if (!has(out, label))
        return failure();
      onlyB.push_back(label);
    }
  if (batch.size() + onlyA.size() + onlyB.size() != out.size())
    return failure();

  auto product = [&](ArrayRef<int64_t> labels) {
    int64_t count = 1;
    for (int64_t label : labels)
      count *= sizeOf(label);
    return count;
  };
  auto sizesOf = [&](ArrayRef<int64_t> labels) {
    SmallVector<int64_t> sizes;
    for (int64_t label : labels)
      sizes.push_back(sizeOf(label));
    return sizes;
  };
  // Permutes `value` (labelled `labels`) into `order`, skipping the identity.
  auto arrange = [&](Value value, Torch::ValueTensorType type,
                     ArrayRef<int64_t> labels,
                     ArrayRef<int64_t> order) -> Value {
    SmallVector<int64_t> permutation;
    for (int64_t label : order)
      permutation.push_back(llvm::find(labels, label) - labels.begin());
    if (llvm::equal(permutation, llvm::seq<int64_t>(0, permutation.size())))
      return value;
    return Torch::AtenPermuteOp::create(rewriter, loc,
                                        withSizes(type, sizesOf(order)), value,
                                        intList(rewriter, loc, permutation));
  };
  auto reshape = [&](Value value, Torch::ValueTensorType type,
                     ArrayRef<int64_t> sizes) -> Value {
    if (llvm::equal(cast<Torch::ValueTensorType>(value.getType()).getSizes(),
                    sizes))
      return value;
    return Torch::AtenViewOp::create(rewriter, loc, withSizes(type, sizes),
                                     value, intList(rewriter, loc, sizes));
  };

  SmallVector<int64_t> orderA = batch, orderB = batch;
  orderA.append(onlyA);
  orderA.append(contracted);
  orderB.append(contracted);
  orderB.append(onlyB);
  const int64_t B = product(batch), M = product(onlyA), K = product(contracted),
                N = product(onlyB);
  const bool batched = !batch.empty();
  Value left = reshape(arrange(a, typeA, labelsA, orderA), typeA,
                       batched ? SmallVector<int64_t>{B, M, K}
                               : SmallVector<int64_t>{M, K});
  Value right = reshape(arrange(b, typeA, labelsB, orderB), typeA,
                        batched ? SmallVector<int64_t>{B, K, N}
                                : SmallVector<int64_t>{K, N});
  SmallVector<int64_t> matrixSizes =
      batched ? SmallVector<int64_t>{B, M, N} : SmallVector<int64_t>{M, N};
  Value matrix;
  if (batched)
    matrix = Torch::AtenBmmOp::create(
        rewriter, loc, withSizes(typeA, matrixSizes), left, right);
  else
    matrix = Torch::AtenMmOp::create(
        rewriter, loc, withSizes(typeA, matrixSizes), left, right);
  SmallVector<int64_t> natural = batch;
  natural.append(onlyA);
  natural.append(onlyB);
  Value unflattened = reshape(matrix, typeA, sizesOf(natural));
  return arrange(unflattened, typeA, natural, out);
}

// einsum over one or two operands with an explicit constant equation, no
// ellipsis and no repeated label within an operand.
class EinsumLowering : public OpConversionPattern<Torch::AtenEinsumOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenEinsumOp op, OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::string equation;
    SmallVector<Value> operands;
    auto list = op.getTensors().getDefiningOp<Torch::PrimListConstructOp>();
    auto resultType = staticTorchTensor(op.getResult());
    if (!matchPattern(op.getEquation(), Torch::m_TorchConstantStr(equation)) ||
        !list || !resultType || list.getElements().empty() ||
        list.getElements().size() > 2 ||
        equation.find('.') != std::string::npos)
      return rewriter.notifyMatchFailure(
          op, "requires a constant equation over one or two operands");
    llvm::append_range(operands, list.getElements());
    equation.erase(std::remove(equation.begin(), equation.end(), ' '),
                   equation.end());
    size_t arrow = equation.find("->");
    std::string inputs = equation.substr(0, arrow);
    SmallVector<SmallVector<int64_t>> labels(1);
    for (char c : inputs) {
      if (c == ',')
        labels.emplace_back();
      else if (std::isalpha(static_cast<unsigned char>(c)))
        labels.back().push_back(c);
      else
        return rewriter.notifyMatchFailure(op, "unsupported equation");
    }
    if (labels.size() != operands.size())
      return rewriter.notifyMatchFailure(op, "operand count mismatch");
    SmallVector<int64_t> out;
    if (arrow == std::string::npos) {
      // Implicit output: labels used once, in alphabetical order.
      SmallVector<int64_t> all;
      for (auto &operandLabels : labels)
        llvm::append_range(all, operandLabels);
      llvm::sort(all);
      for (int64_t label : all)
        if (llvm::count(all, label) == 1)
          out.push_back(label);
    } else {
      for (char c : equation.substr(arrow + 2))
        out.push_back(c);
    }
    Location loc = op.getLoc();
    Value result;
    if (operands.size() == 2) {
      auto contracted = contractLabeled(rewriter, loc, operands[0], labels[0],
                                        operands[1], labels[1], out);
      if (failed(contracted))
        return rewriter.notifyMatchFailure(op, "unsupported contraction");
      result = *contracted;
    } else {
      auto type = staticTorchTensor(operands[0]);
      SmallVector<int64_t> sorted(labels[0]);
      llvm::sort(sorted);
      if (!type || llvm::adjacent_find(sorted) != sorted.end() ||
          type.getSizes().size() != labels[0].size())
        return rewriter.notifyMatchFailure(op, "unsupported single operand");
      SmallVector<int64_t> dropped, kept;
      for (auto [axis, label] : llvm::enumerate(labels[0]))
        (llvm::is_contained(out, label) ? kept : dropped).push_back(axis);
      result = operands[0];
      SmallVector<int64_t> keptLabels;
      for (int64_t axis : kept)
        keptLabels.push_back(labels[0][axis]);
      if (!dropped.empty()) {
        SmallVector<int64_t> sizes;
        for (int64_t axis : kept)
          sizes.push_back(type.getSizes()[axis]);
        result = Torch::AtenSumDimIntListOp::create(
            rewriter, loc, withSizes(type, sizes), result,
            intList(rewriter, loc, dropped), torchBool(rewriter, loc, false),
            torchNone(rewriter, loc));
      }
      if (keptLabels.size() != out.size())
        return rewriter.notifyMatchFailure(op, "output label not in input");
      SmallVector<int64_t> permutation;
      for (int64_t label : out) {
        auto it = llvm::find(keptLabels, label);
        if (it == keptLabels.end())
          return rewriter.notifyMatchFailure(op, "output label not in input");
        permutation.push_back(it - keptLabels.begin());
      }
      if (!llvm::equal(permutation, llvm::seq<int64_t>(0, permutation.size())))
        result =
            Torch::AtenPermuteOp::create(rewriter, loc, resultType, result,
                                         intList(rewriter, loc, permutation));
    }
    if (!llvm::equal(cast<Torch::ValueTensorType>(result.getType()).getSizes(),
                     resultType.getSizes()))
      return rewriter.notifyMatchFailure(op, "result shape mismatch");
    rewriter.replaceOp(op, result);
    return success();
  }
};

// tensordot(a, b, dims_a, dims_b): contract the listed dimensions; the result
// is the free dimensions of a followed by those of b.
class TensordotOperatorLowering
    : public OpConversionPattern<Torch::OperatorOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::OperatorOp op, OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!hip::pytorch::matchAtenOperator(op, "aten.tensordot", 4, 1))
      return failure();
    Value a = op->getOperand(0), b = op->getOperand(1);
    auto typeA = staticTorchTensor(a), typeB = staticTorchTensor(b);
    auto resultType = staticTorchTensor(op->getResult(0));
    SmallVector<int64_t> dimsA, dimsB;
    if (!typeA || !typeB || !resultType ||
        !matchPattern(op->getOperand(2),
                      Torch::m_TorchListOfConstantInts(dimsA)) ||
        !matchPattern(op->getOperand(3),
                      Torch::m_TorchListOfConstantInts(dimsB)) ||
        dimsA.size() != dimsB.size())
      return rewriter.notifyMatchFailure(op, "requires constant dims lists");
    int64_t rankA = typeA.getSizes().size(), rankB = typeB.getSizes().size();
    for (int64_t &d : dimsA)
      d = Torch::toPositiveDim(d, rankA);
    for (int64_t &d : dimsB)
      d = Torch::toPositiveDim(d, rankB);
    if (llvm::any_of(dimsA,
                     [&](int64_t d) { return !Torch::isValidDim(d, rankA); }) ||
        llvm::any_of(dimsB,
                     [&](int64_t d) { return !Torch::isValidDim(d, rankB); }))
      return rewriter.notifyMatchFailure(op, "dim out of range");
    SmallVector<int64_t> labelsA(rankA), labelsB(rankB), out;
    int64_t next = 0;
    for (int64_t axis : llvm::seq<int64_t>(0, rankA))
      labelsA[axis] = next++;
    for (int64_t axis : llvm::seq<int64_t>(0, rankB))
      labelsB[axis] = next++;
    for (auto [da, db] : llvm::zip(dimsA, dimsB))
      labelsB[db] = labelsA[da];
    for (int64_t axis : llvm::seq<int64_t>(0, rankA))
      if (!llvm::is_contained(dimsA, axis))
        out.push_back(labelsA[axis]);
    for (int64_t axis : llvm::seq<int64_t>(0, rankB))
      if (!llvm::is_contained(dimsB, axis))
        out.push_back(labelsB[axis]);
    auto result =
        contractLabeled(rewriter, op.getLoc(), a, labelsA, b, labelsB, out);
    if (failed(result) ||
        !llvm::equal(cast<Torch::ValueTensorType>(result->getType()).getSizes(),
                     resultType.getSizes()))
      return rewriter.notifyMatchFailure(op, "unsupported contraction");
    rewriter.replaceOp(op, *result);
    return success();
  }
};

// Adaptive pooling over bins of equal size is an ordinary pool whose kernel and
// stride are the bin. Uneven bins overlap and are left unlowered. This covers
// the 1-D forms and the max form for dtypes the dedicated 2-D lowering skips.
template <typename TorchOp, unsigned Dimensions, bool Max>
class AdaptivePoolLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type = staticTorchTensor(op.getSelf());
    auto resultType = staticTorchTensor(op->getResult(0));
    SmallVector<int64_t> bins;
    if (!type || !resultType || type.getSizes().size() != Dimensions + 2 ||
        !matchPattern(op.getOutputSize(),
                      Torch::m_TorchListOfConstantInts(bins)) ||
        bins.size() != Dimensions)
      return rewriter.notifyMatchFailure(
          op, "requires a static input and constant output size");
    SmallVector<int64_t> kernel;
    for (auto [axis, bin] : llvm::enumerate(bins)) {
      int64_t extent = type.getSizes()[axis + 2];
      if (bin < 1 || extent % bin)
        return rewriter.notifyMatchFailure(op, "bins are not of equal size");
      kernel.push_back(extent / bin);
    }
    Location loc = op.getLoc();
    Value window = intList(rewriter, loc, kernel);
    Value padding = intList(rewriter, loc, SmallVector<int64_t>(Dimensions, 0));
    Value no = torchBool(rewriter, loc, false);
    Value pooled;
    if constexpr (Max) {
      if (!op->getResult(1).use_empty())
        return rewriter.notifyMatchFailure(op, "requires unused indices");
      Value dilation =
          intList(rewriter, loc, SmallVector<int64_t>(Dimensions, 1));
      if constexpr (Dimensions == 1)
        pooled = Torch::AtenMaxPool1dOp::create(rewriter, loc, resultType,
                                                op.getSelf(), window, window,
                                                padding, dilation, no);
      else
        pooled = Torch::AtenMaxPool2dOp::create(rewriter, loc, resultType,
                                                op.getSelf(), window, window,
                                                padding, dilation, no);
      rewriter.replaceOpWithMultiple(op, {ValueRange{pooled}, ValueRange{}});
    } else {
      pooled = Torch::AtenAvgPool1dOp::create(
          rewriter, loc, resultType, op.getSelf(), window, window, padding, no,
          torchBool(rewriter, loc, true));
      rewriter.replaceOp(op, pooled);
    }
    return success();
  }
};

// pixel_unshuffle(x, r) folds r x r blocks of each plane into channels:
// [.., C, H*r, W*r] -> [.., C, H, r, W, r] -> permute -> [.., C*r*r, H, W].
class PixelUnshuffleLowering
    : public OpConversionPattern<Torch::AtenPixelUnshuffleOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenPixelUnshuffleOp op, OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type = staticTorchTensor(op.getSelf());
    auto resultType = staticTorchTensor(op.getResult());
    int64_t r;
    if (!type || !resultType || type.getSizes().size() < 3 ||
        !matchPattern(op.getDownscaleFactor(), Torch::m_TorchConstantInt(&r)) ||
        r < 1)
      return rewriter.notifyMatchFailure(
          op, "requires a static rank 3 or higher input and constant factor");
    int64_t lead = type.getSizes().size() - 3;
    int64_t channels = type.getSizes()[lead];
    int64_t height = type.getSizes()[lead + 1] / r;
    int64_t width = type.getSizes()[lead + 2] / r;
    if (type.getSizes()[lead + 1] % r || type.getSizes()[lead + 2] % r)
      return rewriter.notifyMatchFailure(op, "extents must divide by factor");
    if (r == 1) {
      rewriter.replaceOp(op, op.getSelf());
      return success();
    }
    Location loc = op.getLoc();
    SmallVector<int64_t> split(type.getSizes().take_front(lead));
    split.append({channels, height, r, width, r});
    Value blocks =
        Torch::AtenViewOp::create(rewriter, loc, withSizes(type, split),
                                  op.getSelf(), intList(rewriter, loc, split));
    // (.., C, H, r, W, r) -> (.., C, r, r, H, W)
    SmallVector<int64_t> order, permuted(type.getSizes().take_front(lead));
    for (int64_t axis : llvm::seq<int64_t>(0, lead))
      order.push_back(axis);
    for (int64_t axis : {0, 2, 4, 1, 3})
      order.push_back(lead + axis);
    permuted.append({channels, r, r, height, width});
    Value moved =
        Torch::AtenPermuteOp::create(rewriter, loc, withSizes(type, permuted),
                                     blocks, intList(rewriter, loc, order));
    rewriter.replaceOpWithNewOp<Torch::AtenViewOp>(
        op, op.getType(), moved, intList(rewriter, loc, resultType.getSizes()));
    return success();
  }
};

Value torchFloat(ConversionPatternRewriter &rewriter, Location loc,
                 double value) {
  return Torch::ConstantFloatOp::create(rewriter, loc,
                                        rewriter.getF64FloatAttr(value));
}

// asin(x) = atan(x / sqrt(1 - x^2)) and acos(x) = pi/2 - asin(x). At |x| = 1
// the quotient is infinite and the atan gives the exact limit; beyond it the
// square root is NaN, as for torch.
template <typename TorchOp, bool Acos>
class InverseSineLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value self = op.getSelf();
    auto type = staticTorchTensor(self);
    auto resultType = staticTorchTensor(op.getResult());
    if (!type || !resultType || !type.getDtype().isF32() ||
        !llvm::equal(type.getSizes(), resultType.getSizes()))
      return rewriter.notifyMatchFailure(op, "requires a static FP32 tensor");
    Location loc = op.getLoc();
    Value squared =
        Torch::AtenMulTensorOp::create(rewriter, loc, type, self, self);
    Value complement = Torch::AtenRsubScalarOp::create(
        rewriter, loc, type, squared, torchInt(rewriter, loc, 1),
        torchInt(rewriter, loc, 1));
    Value root = Torch::AtenSqrtOp::create(rewriter, loc, type, complement);
    Value ratio =
        Torch::AtenDivTensorOp::create(rewriter, loc, type, self, root);
    Value angle = Torch::AtenAtanOp::create(rewriter, loc, type, ratio);
    if constexpr (Acos)
      rewriter.replaceOpWithNewOp<Torch::AtenRsubScalarOp>(
          op, resultType, angle, torchFloat(rewriter, loc, 1.5707963267948966),
          torchInt(rewriter, loc, 1));
    else
      rewriter.replaceOp(op, angle);
    return success();
  }
};

// trunc(x) rounds toward zero: ceil below zero, floor otherwise.
Value truncated(ConversionPatternRewriter &rewriter, Location loc, Value self,
                Torch::ValueTensorType type) {
  auto bools = Torch::ValueTensorType::get(
      rewriter.getContext(), type.getSizes(), rewriter.getI1Type());
  Value negative = Torch::AtenLtScalarOp::create(rewriter, loc, bools, self,
                                                 torchInt(rewriter, loc, 0));
  Value up = Torch::AtenCeilOp::create(rewriter, loc, type, self);
  Value down = Torch::AtenFloorOp::create(rewriter, loc, type, self);
  return Torch::AtenWhereSelfOp::create(rewriter, loc, type, negative, up,
                                        down);
}

template <typename TorchOp, bool Fraction>
class TruncLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type = staticTorchTensor(op.getSelf());
    if (!type || !type.getDtype().isF32())
      return rewriter.notifyMatchFailure(op, "requires a static FP32 tensor");
    Location loc = op.getLoc();
    Value whole = truncated(rewriter, loc, op.getSelf(), type);
    if constexpr (Fraction)
      rewriter.replaceOpWithNewOp<Torch::AtenSubTensorOp>(
          op, op.getType(), op.getSelf(), whole, torchInt(rewriter, loc, 1));
    else
      rewriter.replaceOp(op, whole);
    return success();
  }
};

// remainder(a, b) = a - floor(a / b) * b, which takes the sign of b.
template <typename TorchOp, bool ScalarDivisor>
class RemainderLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type = staticTorchTensor(op.getSelf());
    auto resultType = staticTorchTensor(op.getResult());
    if (!type || !resultType || !type.getDtype().isF32() ||
        !llvm::equal(type.getSizes(), resultType.getSizes()))
      return rewriter.notifyMatchFailure(op, "requires a static FP32 tensor");
    Location loc = op.getLoc();
    Value quotient, scaled;
    if constexpr (ScalarDivisor) {
      double divisor;
      if (!constantScalar(op.getOther(), divisor) || divisor == 0)
        return rewriter.notifyMatchFailure(op, "requires a constant divisor");
      quotient = Torch::AtenDivScalarOp::create(rewriter, loc, type,
                                                op.getSelf(), op.getOther());
      Value floored = Torch::AtenFloorOp::create(rewriter, loc, type, quotient);
      scaled = Torch::AtenMulScalarOp::create(rewriter, loc, type, floored,
                                              op.getOther());
    } else {
      auto otherType = staticTorchTensor(op.getOther());
      if (!otherType || !otherType.getDtype().isF32() ||
          !llvm::equal(otherType.getSizes(), type.getSizes()))
        return rewriter.notifyMatchFailure(
            op, "requires operands of one static shape");
      quotient = Torch::AtenDivTensorOp::create(rewriter, loc, type,
                                                op.getSelf(), op.getOther());
      Value floored = Torch::AtenFloorOp::create(rewriter, loc, type, quotient);
      scaled = Torch::AtenMulTensorOp::create(rewriter, loc, type, floored,
                                              op.getOther());
    }
    rewriter.replaceOpWithNewOp<Torch::AtenSubTensorOp>(
        op, resultType, op.getSelf(), scaled, torchInt(rewriter, loc, 1));
    return success();
  }
};

// cosine_similarity(a, b, dim, eps) = sum(a * b) / (max(|a|, eps) * max(|b|,
// eps)) over dim, for operands of one shape.
class CosineSimilarityLowering
    : public OpConversionPattern<Torch::AtenCosineSimilarityOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenCosineSimilarityOp op, OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type = staticTorchTensor(op.getX1());
    auto otherType = staticTorchTensor(op.getX2());
    auto resultType = staticTorchTensor(op.getResult());
    int64_t dim;
    double eps;
    if (!type || !otherType || !resultType || !type.getDtype().isF32() ||
        !llvm::equal(type.getSizes(), otherType.getSizes()) ||
        !matchPattern(op.getDim(), Torch::m_TorchConstantInt(&dim)) ||
        !constantScalar(op.getEps(), eps))
      return rewriter.notifyMatchFailure(
          op, "requires FP32 operands of one static shape and constant dim");
    int64_t rank = type.getSizes().size();
    dim = Torch::toPositiveDim(dim, rank);
    if (!Torch::isValidDim(dim, rank))
      return rewriter.notifyMatchFailure(op, "dim is out of range");
    Location loc = op.getLoc();
    Value dims = intList(rewriter, loc, {dim});
    Value none = torchNone(rewriter, loc);
    Value no = torchBool(rewriter, loc, false);
    auto reduced = [&](Value tensor) -> Value {
      return Torch::AtenSumDimIntListOp::create(rewriter, loc, resultType,
                                                tensor, dims, no, none);
    };
    auto length = [&](Value tensor) -> Value {
      Value norm = Torch::AtenLinalgVectorNormOp::create(
          rewriter, loc, resultType, tensor, torchInt(rewriter, loc, 2), dims,
          no, none);
      return Torch::AtenClampMinOp::create(rewriter, loc, resultType, norm,
                                           torchFloat(rewriter, loc, eps));
    };
    Value product = Torch::AtenMulTensorOp::create(rewriter, loc, type,
                                                   op.getX1(), op.getX2());
    Value dot = reduced(product);
    Value scale = Torch::AtenMulTensorOp::create(
        rewriter, loc, resultType, length(op.getX1()), length(op.getX2()));
    rewriter.replaceOpWithNewOp<Torch::AtenDivTensorOp>(op, resultType, dot,
                                                        scale);
    return success();
  }
};

// log_softmax over a dimension that is not the last, which the softmax kernel
// has no log form for: x - max - log(sum(exp(x - max))).
class LogSoftmaxAxisLowering
    : public OpConversionPattern<Torch::AtenLogSoftmaxIntOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenLogSoftmaxIntOp op, OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type = staticTorchTensor(op.getSelf());
    auto resultType = staticTorchTensor(op.getResult());
    int64_t dim;
    if (!type || !resultType || !type.getDtype().isF32() ||
        !isa<Torch::NoneType>(op.getDtype().getType()) ||
        !matchPattern(op.getDim(), Torch::m_TorchConstantInt(&dim)))
      return rewriter.notifyMatchFailure(
          op, "requires a static FP32 tensor and constant dim");
    int64_t rank = type.getSizes().size();
    dim = Torch::toPositiveDim(dim, rank);
    if (!Torch::isValidDim(dim, rank))
      return rewriter.notifyMatchFailure(op, "dim is out of range");
    Location loc = op.getLoc();
    SmallVector<int64_t> keptSizes(type.getSizes());
    keptSizes[dim] = 1;
    auto kept = withSizes(type, keptSizes);
    Value dims = intList(rewriter, loc, {dim});
    Value maximum =
        Torch::AtenAmaxOp::create(rewriter, loc, kept, op.getSelf(), dims,
                                  torchBool(rewriter, loc, true));
    Value one = torchInt(rewriter, loc, 1);
    Value shifted = Torch::AtenSubTensorOp::create(rewriter, loc, type,
                                                   op.getSelf(), maximum, one);
    Value exponential = Torch::AtenExpOp::create(rewriter, loc, type, shifted);
    Value total = Torch::AtenSumDimIntListOp::create(
        rewriter, loc, kept, exponential, dims, torchBool(rewriter, loc, true),
        torchNone(rewriter, loc));
    Value logarithm = Torch::AtenLogOp::create(rewriter, loc, kept, total);
    rewriter.replaceOpWithNewOp<Torch::AtenSubTensorOp>(op, resultType, shifted,
                                                        logarithm, one);
    return success();
  }
};

// take_along_dim(x, indices, dim) is gather when the index agrees with x off
// dim, the form gather takes.
class TakeAlongDimOperatorLowering
    : public OpConversionPattern<Torch::OperatorOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::OperatorOp op, OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!hip::pytorch::matchAtenOperator(op, "aten.take_along_dim", 3, 1))
      return failure();
    auto type = staticTorchTensor(op->getOperand(0));
    auto indexType = staticTorchTensor(op->getOperand(1));
    int64_t dim;
    if (!type || !indexType ||
        type.getSizes().size() != indexType.getSizes().size() ||
        !matchPattern(op->getOperand(2), Torch::m_TorchConstantInt(&dim)))
      return rewriter.notifyMatchFailure(
          op, "requires static same-rank operands and a constant dim");
    int64_t rank = type.getSizes().size();
    dim = Torch::toPositiveDim(dim, rank);
    if (!Torch::isValidDim(dim, rank))
      return rewriter.notifyMatchFailure(op, "dim is out of range");
    for (int64_t axis : llvm::seq<int64_t>(0, rank))
      if (axis != dim && type.getSizes()[axis] != indexType.getSizes()[axis])
        return rewriter.notifyMatchFailure(
            op, "the index must match the input off dim");
    rewriter.replaceOpWithNewOp<Torch::AtenGatherOp>(
        op, op->getResult(0).getType(), op->getOperand(0),
        torchInt(rewriter, op.getLoc(), dim), op->getOperand(1),
        torchBool(rewriter, op.getLoc(), false));
    return success();
  }
};

// index_put with one vector index along a dimension is index_copy (or
// index_add when accumulating), so it takes the scatter path of those.
template <typename TorchOp>
class IndexPutVectorLowering : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;
  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto list =
        op.getIndices().template getDefiningOp<Torch::PrimListConstructOp>();
    auto type = staticTorchTensor(op.getSelf());
    auto valueType = staticTorchTensor(op.getValues());
    bool accumulate;
    if (!list || !type || !valueType ||
        !matchPattern(op.getAccumulate(),
                      Torch::m_TorchConstantBool(&accumulate)))
      return rewriter.notifyMatchFailure(
          op, "requires an index list and static operands");
    int64_t dim = -1;
    Value index;
    for (auto [axis, element] : llvm::enumerate(list.getElements())) {
      if (isa<Torch::NoneType>(element.getType()))
        continue;
      if (index)
        return rewriter.notifyMatchFailure(op, "requires one index tensor");
      index = element;
      dim = axis;
    }
    auto indexType =
        index ? staticTorchTensor(index) : Torch::ValueTensorType();
    if (!indexType || indexType.getSizes().size() != 1 ||
        !isa<IntegerType>(indexType.getDtype()) ||
        indexType.getDtype().isInteger(1) ||
        valueType.getDtype() != type.getDtype())
      return rewriter.notifyMatchFailure(op, "requires a vector integer index");
    SmallVector<int64_t> expected(type.getSizes());
    expected[dim] = indexType.getSizes()[0];
    if (!llvm::equal(expected, valueType.getSizes()))
      return rewriter.notifyMatchFailure(
          op, "values must have the shape of the indexed selection");
    Location loc = op.getLoc();
    Value expanded = expandIndexAlongDim(rewriter, loc, index, indexType,
                                         valueType.getSizes(), dim);
    Value dimValue = torchInt(rewriter, loc, dim);
    if (accumulate)
      rewriter.replaceOpWithNewOp<Torch::AtenScatterAddOp>(
          op, op.getType(), op.getSelf(), dimValue, expanded, op.getValues());
    else
      rewriter.replaceOpWithNewOp<Torch::AtenScatterSrcOp>(
          op, op.getType(), op.getSelf(), dimValue, expanded, op.getValues());
    return success();
  }
};

// diagonal of a matrix is a strided slice of its flattening: the element
// (i, i + offset) sits at i * (cols + 1) + offset.
class DiagonalLowering : public OpConversionPattern<Torch::AtenDiagonalOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenDiagonalOp op, OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type = staticTorchTensor(op.getSelf());
    auto resultType = staticTorchTensor(op.getResult());
    int64_t offset, dim1, dim2;
    if (!type || !resultType || type.getSizes().size() != 2 ||
        !matchPattern(op.getOffset(), Torch::m_TorchConstantInt(&offset)) ||
        !matchPattern(op.getDim1(), Torch::m_TorchConstantInt(&dim1)) ||
        !matchPattern(op.getDim2(), Torch::m_TorchConstantInt(&dim2)))
      return rewriter.notifyMatchFailure(
          op, "requires a static matrix and constant offset and dims");
    dim1 = Torch::toPositiveDim(dim1, 2);
    dim2 = Torch::toPositiveDim(dim2, 2);
    if (dim1 != 0 || dim2 != 1)
      return rewriter.notifyMatchFailure(op, "requires dims 0 and 1");
    int64_t rows = type.getSizes()[0], cols = type.getSizes()[1];
    int64_t count = offset >= 0 ? std::min(rows, cols - offset)
                                : std::min(rows + offset, cols);
    if (count < 1 || resultType.getSizes().size() != 1 ||
        resultType.getSizes()[0] != count)
      return rewriter.notifyMatchFailure(op, "the diagonal is empty");
    int64_t start = offset >= 0 ? offset : -offset * cols;
    int64_t step = cols + 1;
    Location loc = op.getLoc();
    Value flat = Torch::AtenViewOp::create(
        rewriter, loc, withSizes(type, {rows * cols}), op.getSelf(),
        intList(rewriter, loc, {rows * cols}));
    rewriter.replaceOpWithNewOp<Torch::AtenSliceTensorOp>(
        op, resultType, flat, torchInt(rewriter, loc, 0),
        torchInt(rewriter, loc, start),
        torchInt(rewriter, loc, start + (count - 1) * step + 1),
        torchInt(rewriter, loc, step));
    return success();
  }
};

// matmul of two tensors of rank 4 or more with identical batch dimensions
// folds those into one and uses bmm: [.., M, K] x [.., K, N] becomes
// [B, M, K] x [B, K, N]. Attention scores over [batch, heads, ...] are this.
class BatchedMatmulLowering : public OpConversionPattern<Torch::AtenMatmulOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenMatmulOp op, OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto a = staticTorchTensor(op.getSelf());
    auto b = staticTorchTensor(op.getOther());
    auto resultType = staticTorchTensor(op.getResult());
    if (!a || !b || !resultType || a.getSizes().size() < 4 ||
        a.getSizes().size() != b.getSizes().size() ||
        a.getDtype() != b.getDtype())
      return rewriter.notifyMatchFailure(
          op, "requires static operands of equal rank above three");
    int64_t rank = a.getSizes().size();
    int64_t batch = 1;
    for (int64_t axis : llvm::seq<int64_t>(0, rank - 2)) {
      if (a.getSizes()[axis] != b.getSizes()[axis])
        return rewriter.notifyMatchFailure(op,
                                           "batch dimensions must be equal");
      batch *= a.getSizes()[axis];
    }
    int64_t m = a.getSizes()[rank - 2], k = a.getSizes()[rank - 1];
    int64_t n = b.getSizes()[rank - 1];
    if (b.getSizes()[rank - 2] != k)
      return rewriter.notifyMatchFailure(op, "inner dimensions differ");
    Location loc = op.getLoc();
    Value left = Torch::AtenViewOp::create(
        rewriter, loc, withSizes(a, {batch, m, k}), op.getSelf(),
        intList(rewriter, loc, {batch, m, k}));
    Value right = Torch::AtenViewOp::create(
        rewriter, loc, withSizes(b, {batch, k, n}), op.getOther(),
        intList(rewriter, loc, {batch, k, n}));
    Value product = Torch::AtenBmmOp::create(
        rewriter, loc, withSizes(a, {batch, m, n}), left, right);
    rewriter.replaceOpWithNewOp<Torch::AtenViewOp>(
        op, op.getType(), product,
        intList(rewriter, loc, resultType.getSizes()));
    return success();
  }
};

// masked_fill whose mask broadcasts the input to a larger result: broadcast
// the input first, then fill.
class MaskedFillBroadcastLowering
    : public OpConversionPattern<Torch::AtenMaskedFillScalarOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenMaskedFillScalarOp op, OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type = staticTorchTensor(op.getSelf());
    auto resultType = staticTorchTensor(op.getResult());
    if (!type || !resultType ||
        llvm::equal(type.getSizes(), resultType.getSizes()))
      return rewriter.notifyMatchFailure(op, "the input is not broadcast");
    Location loc = op.getLoc();
    Value expanded = Torch::AtenExpandOp::create(
        rewriter, loc, withSizes(type, resultType.getSizes()), op.getSelf(),
        intList(rewriter, loc, resultType.getSizes()),
        torchBool(rewriter, loc, false));
    rewriter.replaceOpWithNewOp<Torch::AtenMaskedFillScalarOp>(
        op, op.getType(), expanded, op.getMask(), op.getValue());
    return success();
  }
};

} // namespace

void mlir::hip::pytorch::populateOperatorDecompositionPatterns(
    RewritePatternSet &patterns, const TypeConverter &converter) {
  patterns.add<
      ConcatOperatorLowering, WeightNormOperatorLowering, DiffOperatorLowering,
      BatchNormNoTrainingOperatorLowering, IndexAlongDimOperatorLowering<true>,
      IndexAlongDimOperatorLowering<false>, UnsafeViewLowering,
      SqueezeDimsOperatorLowering, VstackOperatorLowering, HstackLowering,
      RepeatInterleaveLowering, LogsumexpLowering,
      AnyLowering<Torch::AtenAnyOp, false>,
      AnyLowering<Torch::AtenAnyDimOp, true>,
      FlattenedArgExtremumLowering<Torch::AtenArgmaxOp>,
      FlattenedArgExtremumLowering<Torch::AtenArgminOp>, InstanceNormLowering,
      BaddbmmLowering, EinsumLowering, TensordotOperatorLowering,
      PixelUnshuffleLowering, InverseSineLowering<Torch::AtenAsinOp, false>,
      InverseSineLowering<Torch::AtenAcosOp, true>,
      TruncLowering<Torch::AtenTruncOp, false>,
      TruncLowering<Torch::AtenFracOp, true>,
      RemainderLowering<Torch::AtenRemainderTensorOp, false>,
      RemainderLowering<Torch::AtenRemainderScalarOp, true>,
      CosineSimilarityLowering, TakeAlongDimOperatorLowering, DiagonalLowering>(
      converter, patterns.getContext());
  // Lower benefit: the dedicated lowerings for the same ops go first.
  patterns.add<LogSoftmaxAxisLowering, BatchedMatmulLowering,
               MaskedFillBroadcastLowering,
               IndexPutVectorLowering<Torch::AtenIndexPutOp>,
               IndexPutVectorLowering<Torch::AtenIndexPutHackedTwinOp>,
               AdaptivePoolLowering<Torch::AtenAdaptiveAvgPool1dOp, 1, false>,
               AdaptivePoolLowering<Torch::AtenAdaptiveMaxPool1dOp, 1, true>,
               AdaptivePoolLowering<Torch::AtenAdaptiveMaxPool2dOp, 2, true>>(
      converter, patterns.getContext(), PatternBenefit(0));
  // Lower benefit: the literal-input variance folds in Reductions.cpp go first.
  patterns.add<
      SpreadLowering<Torch::AtenVarDimOp, Spread::Var, false>,
      SpreadLowering<Torch::AtenStdDimOp, Spread::Std, false>,
      SpreadLowering<Torch::AtenVarMeanDimOp, Spread::VarMean, false>,
      SpreadLowering<Torch::AtenVarCorrectionOp, Spread::Var, true>,
      SpreadLowering<Torch::AtenStdCorrectionOp, Spread::Std, true>,
      SpreadLowering<Torch::AtenVarMeanCorrectionOp, Spread::VarMean, true>>(
      converter, patterns.getContext(), PatternBenefit(0));
}

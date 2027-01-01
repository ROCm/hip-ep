/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Conversion/TorchToHip/CompileDevice.h"
#include "Conversion/TorchToHip/Patterns.h"

#include "Conversion/TorchToHip/TorchShape.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Transforms/DialectConversion.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/CheckedArithmetic.h"

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

template <typename TorchOp, typename ArithOp>
class IntegerArithmetic : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ValueRange args = adaptor.getOperands();
    rewriter.template replaceOpWithNewOp<ArithOp>(op, args[0], args[1]);
    return success();
  }
};

template <typename TorchOp, arith::CmpIPredicate Predicate>
class IntegerComparison : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ValueRange args = adaptor.getOperands();
    rewriter.template replaceOpWithNewOp<arith::CmpIOp>(op, Predicate, args[0],
                                                        args[1]);
    return success();
  }
};

class FloorDivide : public OpConversionPattern<Torch::AtenFloordivIntOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenFloordivIntOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value lhs = adaptor.getOperands()[0];
    Value rhs = adaptor.getOperands()[1];
    int64_t divisor;
    if (!matchPattern(op->getOperand(1), Torch::m_TorchConstantInt(&divisor))) {
      // A run-time divisor (a size ratio) cannot be checked here: a zero
      // divisor traps in the host code exactly as it raises in PyTorch.
      rewriter.replaceOpWithNewOp<arith::FloorDivSIOp>(op, lhs, rhs);
      return success();
    }
    if (divisor == 0 || divisor == -1)
      return rewriter.notifyMatchFailure(
          op, "requires a safe nonzero constant divisor");

    Value quotient = arith::DivSIOp::create(rewriter, loc, lhs, rhs);
    Value remainder = arith::RemSIOp::create(rewriter, loc, lhs, rhs);
    Value zero = arith::ConstantIntOp::create(rewriter, loc, 0, 64);
    auto predicate =
        divisor > 0 ? arith::CmpIPredicate::slt : arith::CmpIPredicate::sgt;
    Value adjust =
        arith::CmpIOp::create(rewriter, loc, predicate, remainder, zero);
    Value adjustment =
        arith::ExtUIOp::create(rewriter, loc, lhs.getType(), adjust);
    rewriter.replaceOpWithNewOp<arith::SubIOp>(op, quotient, adjustment);
    return success();
  }
};

template <typename TorchOp, typename ArithOp>
class IntegerExtremum : public OpConversionPattern<TorchOp> {
  using Base = OpConversionPattern<TorchOp>;
  using Base::Base;

  LogicalResult
  matchAndRewrite(TorchOp op, typename Base::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ValueRange args = adaptor.getOperands();
    rewriter.template replaceOpWithNewOp<ArithOp>(op, args[0], args[1]);
    return success();
  }
};

/// Python's `%`: the result takes the sign of the divisor.
class IntegerRemainder : public OpConversionPattern<Torch::AtenRemainderIntOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Torch::AtenRemainderIntOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value lhs = adaptor.getOperands()[0];
    Value rhs = adaptor.getOperands()[1];
    Value quotient = arith::FloorDivSIOp::create(rewriter, loc, lhs, rhs);
    Value product = arith::MulIOp::create(rewriter, loc, quotient, rhs);
    rewriter.replaceOpWithNewOp<arith::SubIOp>(op, lhs, product);
    return success();
  }
};

class IntToBool : public OpConversionPattern<Torch::AtenBoolIntOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenBoolIntOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value zero = arith::ConstantIntOp::create(rewriter, op.getLoc(), 0, 64);
    rewriter.replaceOpWithNewOp<arith::CmpIOp>(
        op, arith::CmpIPredicate::ne, adaptor.getOperands().front(), zero);
    return success();
  }
};

class BoolToInt : public OpConversionPattern<Torch::AtenIntBoolOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenIntBoolOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<arith::ExtUIOp>(op, rewriter.getI64Type(),
                                                adaptor.getOperands().front());
    return success();
  }
};

class SizeInt : public OpConversionPattern<Torch::AtenSizeIntOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenSizeIntOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto input =
        dyn_cast<RankedTensorType>(adaptor.getOperands().front().getType());
    int64_t axis;
    if (!input ||
        !matchPattern(op->getOperand(1), Torch::m_TorchConstantInt(&axis)))
      return rewriter.notifyMatchFailure(op, "requires a constant axis");
    if (axis < 0)
      axis += input.getRank();
    if (axis < 0 || axis >= input.getRank())
      return rewriter.notifyMatchFailure(op, "axis out of range");
    if (input.isDynamicDim(axis)) {
      // The size is read from the tensor at run time. Keeping it an index cast
      // of the dim lets the shape proofs see which dim it is.
      Value dim = tensor::DimOp::create(rewriter, op.getLoc(),
                                        adaptor.getOperands().front(), axis);
      rewriter.replaceOpWithNewOp<arith::IndexCastOp>(op, rewriter.getI64Type(),
                                                      dim);
      return success();
    }
    rewriter.replaceOpWithNewOp<arith::ConstantIntOp>(
        op, input.getDimSize(axis), 64);
    return success();
  }
};

class FoldItem : public OpConversionPattern<Torch::AtenItemOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenItemOp op, OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto literal = op.getSelf().getDefiningOp<Torch::ValueTensorLiteralOp>();
    auto data = literal ? dyn_cast<DenseIntElementsAttr>(literal.getValue())
                        : DenseIntElementsAttr();
    if (!data || data.getNumElements() != 1 ||
        !isa<Torch::IntType>(op.getResult().getType()) ||
        !cast<IntegerType>(data.getElementType()).isSigned() ||
        cast<IntegerType>(data.getElementType()).getWidth() > 64)
      return rewriter.notifyMatchFailure(
          op, "requires one constant signed integer element");
    int64_t value = (*data.getValues<APInt>().begin()).getSExtValue();
    rewriter.replaceOpWithNewOp<arith::ConstantIntOp>(op, value, 64);
    return success();
  }
};

class AssertScalar : public OpConversionPattern<Torch::Aten_AssertScalarOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::Aten_AssertScalarOp op, OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    bool condition;
    int64_t integer;
    if (!matchPattern(op.getSelf(), Torch::m_TorchConstantBool(&condition))) {
      // Assertions on shape symbols that hold for every admitted size were
      // erased by attachSymbolicShapes; any other one is unproven.
      if (!matchPattern(op.getSelf(), Torch::m_TorchConstantInt(&integer)))
        return rewriter.notifyMatchFailure(op,
                                           "cannot prove the scalar assertion");
      condition = integer != 0;
    }
    if (!condition) {
      auto message = op.getAssertMsg().getDefiningOp();
      if (message)
        if (auto str = message->getAttrOfType<StringAttr>("value"))
          return op.emitOpError(str.getValue());
      return op.emitOpError("constant scalar assertion failed");
    }
    rewriter.eraseOp(op);
    return success();
  }
};

class AssertTensorMetadata
    : public OpConversionPattern<Torch::Aten_AssertTensorMetadataOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::Aten_AssertTensorMetadataOp op, OneToNOpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type = dyn_cast<Torch::ValueTensorType>(op.getA().getType());
    // Every tensor of the graph lives on the compile device: inputs are bound
    // there and a creation op placed elsewhere is refused. So an asserted
    // device holds when it names the compile device, and cannot otherwise.
    if (!type || !type.hasSizes() || !type.hasDtype() ||
        !hip::pytorch::isCompileDevice(op.getDevice(),
                                       /*noneInheritsInput=*/true))
      return rewriter.notifyMatchFailure(
          op, "cannot prove requested device metadata");

    if (!isa<Torch::NoneType>(op.getStride().getType())) {
      SmallVector<int64_t> strides;
      if (!isa<BlockArgument>(op.getA()) ||
          !matchPattern(op.getStride(),
                        Torch::m_TorchListOfConstantInts(strides)) ||
          strides.size() != type.getSizes().size())
        return rewriter.notifyMatchFailure(
            op, "can only prove strides at a dense tensor boundary");
      int64_t expected = 1;
      for (size_t axis = strides.size(); axis > 0; --axis) {
        int64_t extent = type.getSizes()[axis - 1];
        if (extent <= 0 || strides[axis - 1] != expected)
          return op.emitOpError("cannot prove asserted boundary strides");
        auto next = llvm::checkedMul(expected, extent);
        if (!next)
          return op.emitOpError("cannot prove asserted boundary strides");
        expected = *next;
      }
    }

    if (!isa<Torch::NoneType>(op.getSize().getType())) {
      SmallVector<int64_t> sizes;
      if (!matchPattern(op.getSize(),
                        Torch::m_TorchListOfConstantInts(sizes)) ||
          llvm::any_of(sizes, [](int64_t size) { return size < 0; }) ||
          sizes != type.getSizes())
        return op.emitOpError("cannot prove asserted tensor size");
    }
    if (!isa<Torch::NoneType>(op.getDtype().getType())) {
      Type dtype = type.getDtype();
      int64_t asserted;
      if (!(dtype.isF16() || dtype.isF32() || dtype.isF64() || dtype.isBF16() ||
            dtype.isSignedInteger(32) || dtype.isSignedInteger(64) ||
            dtype.isSignlessInteger(1)) ||
          !matchPattern(op.getDtype(), Torch::m_TorchConstantInt(&asserted)) ||
          asserted != static_cast<int64_t>(Torch::getScalarTypeForType(dtype)))
        return op.emitOpError("cannot prove asserted tensor dtype");
    }
    if (!isa<Torch::NoneType>(op.getLayout().getType())) {
      int64_t layout;
      // Every value tensor of the frontend is strided, so the strided layout
      // holds for any value, not only a graph input; PyTorch asserts it on the
      // result of a cast too.
      if (!matchPattern(op.getLayout(), Torch::m_TorchConstantInt(&layout)) ||
          layout != 0)
        return rewriter.notifyMatchFailure(
            op, "cannot prove asserted tensor layout");
    }
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void hip::pytorch::populateStaticScalarPatterns(
    RewritePatternSet &patterns, const TypeConverter &converter) {
  patterns.add<IntegerArithmetic<Torch::AtenAddIntOp, arith::AddIOp>,
               IntegerArithmetic<Torch::AtenSubIntOp, arith::SubIOp>,
               IntegerArithmetic<Torch::AtenMulIntOp, arith::MulIOp>,
               IntegerComparison<Torch::AtenEqIntOp, arith::CmpIPredicate::eq>,
               IntegerComparison<Torch::AtenGeIntOp, arith::CmpIPredicate::sge>,
               IntegerComparison<Torch::AtenLeIntOp, arith::CmpIPredicate::sle>,
               IntegerExtremum<Torch::PrimMaxIntOp, arith::MaxSIOp>,
               IntegerExtremum<Torch::PrimMinIntOp, arith::MinSIOp>,
               IntegerRemainder, FloorDivide, IntToBool, BoolToInt, SizeInt,
               FoldItem, AssertScalar, AssertTensorMetadata>(
      converter, patterns.getContext());
}

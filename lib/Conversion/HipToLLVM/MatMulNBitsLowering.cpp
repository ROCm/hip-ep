/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"

#include <array>
#include <optional>

namespace mlir {
namespace hip {
namespace {

//===----------------------------------------------------------------------===//
// MatMulNBits Lowering
//===----------------------------------------------------------------------===//

struct MatMulNBitsOpLowering : public ConvertOpToLLVMPattern<MatMulNBitsOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(MatMulNBitsOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();

    auto createI64Const = [&](int64_t value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(value));
    };

    Value statePtr = adaptor.getHandle();
    Value APtr = extractContiguousMemRefPtr(adaptor.getA(), rewriter, loc);
    Value BPtr = extractContiguousMemRefPtr(adaptor.getB(), rewriter, loc);
    Value scalesPtr =
        extractContiguousMemRefPtr(adaptor.getScales(), rewriter, loc);
    Value zeroPointsPtr =
        extractOptionalMemRefPtr(adaptor.getZeroPoints(), rewriter, loc);
    Value gIdxPtr = extractOptionalMemRefPtr(adaptor.getGIdx(), rewriter, loc);
    Value biasPtr = extractOptionalMemRefPtr(adaptor.getBias(), rewriter, loc);
    Value outputPtr =
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc);

    // Skip row_offset whole weight rows; the verifier guarantees static
    // shapes whose element counts are multiples of B's row count.
    if (int64_t rowOffset = op.getRowOffset()) {
      int64_t rows = cast<MemRefType>(op.getB().getType()).getDimSize(0);
      auto skipRows = [&](Value ptr, Value weight) -> Value {
        if (!weight)
          return ptr;
        auto type = cast<MemRefType>(weight.getType());
        int64_t rowBytes =
            type.getNumElements() / rows * type.getElementTypeBitWidth() / 8;
        return LLVM::GEPOp::create(
                   rewriter, loc, ptrType, rewriter.getI8Type(), ptr,
                   ValueRange{createI64Const(rowOffset * rowBytes)},
                   LLVM::GEPNoWrapFlags::inbounds)
            .getResult();
      };
      BPtr = skipRows(BPtr, op.getB());
      scalesPtr = skipRows(scalesPtr, op.getScales());
      zeroPointsPtr = skipRows(zeroPointsPtr, op.getZeroPoints());
      biasPtr = skipRows(biasPtr, op.getBias());
    }

    auto AType = cast<MemRefType>(op.getA().getType());
    int64_t ARank = AType.getRank();
    Type activationType = AType.getElementType();
    if (!activationType.isF16() && !activationType.isF32() &&
        !activationType.isBF16())
      return rewriter.notifyMatchFailure(
          op, "unsupported MatMulNBits activation dtype");
    if (cast<MemRefType>(op.getOutput().getType()).getElementType() !=
            activationType ||
        (op.getBias() &&
         cast<MemRefType>(op.getBias().getType()).getElementType() !=
             activationType))
      return rewriter.notifyMatchFailure(
          op, "MatMulNBits activation, bias and output dtype mismatch");

    // A shape: [..., M, K] — M is the second-to-last dim
    Value m = (ARank >= 2) ? getMemRefDimSize(AType, ARank - 2, adaptor.getA(),
                                              rewriter, loc)
                           : createI64Const(1);
    // batch_count = product of all leading dimensions before M
    Value batch = createI64Const(1);
    for (int64_t i = 0; i < ARank - 2; ++i) {
      batch = LLVM::MulOp::create(
          rewriter, loc, batch,
          getMemRefDimSize(AType, i, adaptor.getA(), rewriter, loc));
    }

    Value n = createI64Const(op.getN());
    Value k = createI64Const(op.getK());
    Value bits = createI64Const(op.getBits());
    Value blockSize = createI64Const(op.getBlockSize());
    Value dataTypeVal = createI64Const(getHipdnnDataType(activationType));
    Value zpElemSizeVal = createI64Const(op.getZpElemSize());
    auto scalesType =
        cast<MemRefType>(op.getScales().getType()).getElementType();
    if ((!scalesType.isF16() && !scalesType.isBF16() && !scalesType.isF32()) ||
        getHipdnnDataType(scalesType) != op.getScaleDataType())
      return rewriter.notifyMatchFailure(op,
                                         "MatMulNBits scale dtype mismatch");
    Value scaleDataTypeVal = createI64Const(op.getScaleDataType());

    SmallVector<Type, 18> paramTypes = {
        ptrType, // state
        i32Type, // op_state_slot
        ptrType, // A
        ptrType, // B
        ptrType, // scales
        ptrType, // zero_points (nullable)
        ptrType, // g_idx (nullable)
        ptrType, // bias (nullable)
        ptrType, // output
        i64Type, // M
        i64Type, // N
        i64Type, // K
        i64Type, // batch_count
        i64Type, // bits
        i64Type, // block_size
        i64Type, // data_type
        i64Type, // zp_elem_size
        i64Type  // scale_data_type
    };

    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapMatMulNBits, paramTypes, i32Type);
    if (failed(funcOp)) {
      return failure();
    }

    SmallVector<Value, 18> args = {statePtr,
                                   getOpStateSlotValue(op, rewriter, loc),
                                   APtr,
                                   BPtr,
                                   scalesPtr,
                                   zeroPointsPtr,
                                   gIdxPtr,
                                   biasPtr,
                                   outputPtr,
                                   m,
                                   n,
                                   k,
                                   batch,
                                   bits,
                                   blockSize,
                                   dataTypeVal,
                                   zpElemSizeVal,
                                   scaleDataTypeVal};

    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// MatMulNBitsGroup Lowering
//===----------------------------------------------------------------------===//

struct MatMulNBitsGroupOpLowering
    : public ConvertOpToLLVMPattern<MatMulNBitsGroupOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  static constexpr int kMaxSegments = 4;

  LogicalResult
  matchAndRewrite(MatMulNBitsGroupOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();

    auto createI64Const = [&](int64_t value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(value));
    };

    ValueRange weights = adaptor.getWeights();
    ValueRange scales = adaptor.getScales();
    ValueRange zeroPoints = adaptor.getZeroPoints();
    ValueRange outputs = adaptor.getOutputs();
    ArrayAttr nAttr = op.getN();
    int64_t nseg = static_cast<int64_t>(weights.size());
    if (nseg < 1 || nseg > kMaxSegments)
      return rewriter.notifyMatchFailure(op, "unsupported segment count");
    auto AType = cast<MemRefType>(op.getA().getType());
    Type activationType = AType.getElementType();
    if (!activationType.isF16() && !activationType.isF32())
      return op.emitOpError(
          "grouped MatMulNBits byte-size ABI requires f16 or f32 activation");
    for (Value output : op.getOutputs())
      if (cast<MemRefType>(output.getType()).getElementType() != activationType)
        return op.emitOpError("grouped MatMulNBits output dtype mismatch");
    for (Value scale : op.getScales()) {
      Type type = cast<MemRefType>(scale.getType()).getElementType();
      if ((!type.isF16() && !type.isF32()) ||
          type.getIntOrFloatBitWidth() / 8 != op.getScaleElemSize())
        return op.emitOpError(
            "grouped MatMulNBits scales must match f16/f32 scale_elem_size");
    }
    if (op.getAQuant() &&
        (!activationType.isF16() ||
         !cast<MemRefType>(op.getAQuant().getType())
              .getElementType()
              .isInteger(8) ||
         !cast<MemRefType>(op.getAScale().getType()).getElementType().isF32()))
      return op.emitOpError(
          "grouped MatMulNBits prequantized inputs require f16 activation, "
          "i8 a_quant and f32 a_scale");

    // Bytes per weight row of each per-member operand, for row_offsets.
    int64_t kBlocks = (op.getK() + op.getBlockSize() - 1) / op.getBlockSize();
    int64_t rowBytes[3] = {kBlocks * op.getBlockSize() * op.getBits() / 8,
                           kBlocks * op.getScaleElemSize(),
                           (kBlocks * op.getBits() + 7) / 8};
    std::optional<ArrayRef<int64_t>> rowOffsets = op.getRowOffsets();
    Type i8Type = rewriter.getI8Type();
    auto segmentPtr = [&](ValueRange vals, int64_t i, int operand) -> Value {
      Value ptr = extractOptionalMemRefPtr(
          i < static_cast<int64_t>(vals.size()) ? vals[i] : Value(), rewriter,
          loc);
      if (operand >= 3 || !rowOffsets || i >= nseg ||
          i >= static_cast<int64_t>(vals.size()) || (*rowOffsets)[i] == 0)
        return ptr;
      // An SSA index: a constant GEPArg holds only 29 signed bits, which a
      // row offset into a large weight can exceed.
      return LLVM::GEPOp::create(rewriter, loc, ptrType, i8Type, ptr,
                                 ArrayRef<LLVM::GEPArg>{createI64Const(
                                     (*rowOffsets)[i] * rowBytes[operand])},
                                 LLVM::GEPNoWrapFlags::inbounds);
    };

    int64_t ARank = AType.getRank();
    int64_t elemSize = AType.getElementType().getIntOrFloatBitWidth() / 8;
    Value m = (ARank >= 2) ? getMemRefDimSize(AType, ARank - 2, adaptor.getA(),
                                              rewriter, loc)
                           : createI64Const(1);
    Value batch = createI64Const(1);
    for (int64_t i = 0; i < ARank - 2; ++i) {
      batch = LLVM::MulOp::create(
          rewriter, loc, batch,
          getMemRefDimSize(AType, i, adaptor.getA(), rewriter, loc));
    }

    SmallVector<Type, 24> paramTypes = {ptrType, i32Type, ptrType, i64Type};
    SmallVector<Value, 24> args = {
        adaptor.getHandle(), getOpStateSlotValue(op, rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getA(), rewriter, loc),
        createI64Const(nseg)};
    for (auto [operand, vals] : llvm::enumerate(
             std::array<ValueRange, 4>{weights, scales, zeroPoints, outputs})) {
      for (int64_t i = 0; i < kMaxSegments; ++i) {
        paramTypes.push_back(ptrType);
        args.push_back(segmentPtr(vals, i, static_cast<int>(operand)));
      }
    }
    for (int64_t i = 0; i < kMaxSegments; ++i) {
      paramTypes.push_back(i64Type);
      args.push_back(
          createI64Const(i < nseg ? cast<IntegerAttr>(nAttr[i]).getInt() : 0));
    }
    // M, K, batch_count, bits, block_size, elem_size, scale_elem_size,
    // epilogue
    paramTypes.append(8, i64Type);
    args.append({m, createI64Const(op.getK()), batch,
                 createI64Const(op.getBits()),
                 createI64Const(op.getBlockSize()), createI64Const(elemSize),
                 createI64Const(op.getScaleElemSize()),
                 createI64Const(op.getEpilogue())});
    // a_quant, a_scale
    paramTypes.append(2, ptrType);
    args.push_back(
        extractOptionalMemRefPtr(adaptor.getAQuant(), rewriter, loc));
    args.push_back(
        extractOptionalMemRefPtr(adaptor.getAScale(), rewriter, loc));

    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapMatMulNBitsGroup, paramTypes, i32Type);
    if (failed(funcOp))
      return failure();

    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// The runtime treats every leading dim of A as one row axis, so rows is the
// product of all dims but the last.
struct MatMulNBitsHcPreMixOpLowering
    : public ConvertOpToLLVMPattern<MatMulNBitsHcPreMixOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(MatMulNBitsHcPreMixOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();
    Type f32Type = rewriter.getF32Type();
    auto i64Const = [&](int64_t value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(value));
    };

    auto aType = cast<MemRefType>(op.getA().getType());
    Value rows = i64Const(1);
    for (int64_t i = 0; i + 1 < aType.getRank(); ++i)
      rows = LLVM::MulOp::create(
          rewriter, loc, rows,
          getMemRefDimSize(aType, i, adaptor.getA(), rewriter, loc));

    SmallVector<Type> paramTypes = {ptrType, i32Type, ptrType, ptrType, ptrType,
                                    ptrType, ptrType, i64Type, i64Type, i64Type,
                                    i64Type, i64Type, i64Type, i64Type, i64Type,
                                    i64Type, f32Type, ptrType, ptrType};
    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapMatMulNBitsHcPreMix, paramTypes, i32Type);
    if (failed(funcOp))
      return failure();

    SmallVector<Value> args = {
        adaptor.getHandle(),
        getOpStateSlotValue(op, rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getA(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getB(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getScales(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getStreams(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc),
        rows,
        i64Const(op.getN()),
        i64Const(op.getK()),
        i64Const(op.getBits()),
        i64Const(op.getBlockSize()),
        i64Const(aType.getElementType().getIntOrFloatBitWidth() / 8),
        i64Const(op.getScaleElemSize()),
        i64Const(op.getBranches()),
        i64Const(op.getHidden()),
        LLVM::ConstantOp::create(rewriter, loc, f32Type,
                                 op.getReductionScaleAttr())};
    ValueRange quant = adaptor.getQuantOutputs();
    args.push_back(extractOptionalMemRefPtr(quant.empty() ? Value() : quant[0],
                                            rewriter, loc));
    args.push_back(extractOptionalMemRefPtr(quant.empty() ? Value() : quant[1],
                                            rewriter, loc));
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateMatMulNBitsLoweringPatterns(const LLVMTypeConverter &converter,
                                         RewritePatternSet &patterns) {
  patterns.add<MatMulNBitsOpLowering, MatMulNBitsGroupOpLowering,
               MatMulNBitsHcPreMixOpLowering>(converter);
}

} // namespace hip
} // namespace mlir

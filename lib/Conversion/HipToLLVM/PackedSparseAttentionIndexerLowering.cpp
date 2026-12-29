/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"

#include "llvm/ADT/Sequence.h"

namespace mlir {
namespace hip {
namespace {

struct PackedSparseAttentionIndexerOpLowering
    : public ConvertOpToLLVMPattern<PackedSparseAttentionIndexerOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(PackedSparseAttentionIndexerOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();
    Type f32Type = rewriter.getF32Type();

    auto createI64Const = [&](int64_t value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(value));
    };
    auto createF32Const = [&](float value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, f32Type,
                                      rewriter.getF32FloatAttr(value));
    };
    auto ptr = [&](Value v) -> Value {
      return extractContiguousMemRefPtr(v, rewriter, loc);
    };
    auto dim = [&](Value original, Value converted, int64_t i) -> Value {
      return getMemRefDimSize(cast<MemRefType>(original.getType()), i,
                              converted, rewriter, loc);
    };

    auto queryType = cast<MemRefType>(op.getQuery().getType());
    auto cosType = cast<MemRefType>(op.getCosCache().getType());
    const int64_t cosRank = cosType.getRank();
    const bool packedKey = !op.getKey();
    const int64_t headSize = 128;
    const int64_t numHeads =
        queryType.getDimSize(1) / headSize - (packedKey ? 1 : 0);

    SmallVector<Value, 48> args = {
        adaptor.getCtx(),
        ptr(adaptor.getQuery()),
        adaptor.getKey()
            ? ptr(adaptor.getKey())
            : LLVM::ZeroOp::create(rewriter, loc, ptrType).getResult(),
        ptr(adaptor.getQueryNormWeight()),
        ptr(adaptor.getKeyNormWeight()),
        ptr(adaptor.getCosCache()),
        ptr(adaptor.getSinCache()),
        ptr(adaptor.getCumulativeSequenceLengths()),
        ptr(adaptor.getPastSequenceLengths()),
        ptr(adaptor.getPastKeyState()),
        ptr(adaptor.getPastKvBuffer()),
        ptr(adaptor.getPastStateLengths()),
        ptr(adaptor.getSelectedIndices()),
        ptr(adaptor.getSelectedCounts()),
        ptr(adaptor.getPresentKeyState()),
        ptr(adaptor.getPresentKvBuffer()),
        ptr(adaptor.getPresentStateLengths()),
    };
    constexpr int kNumPtrArgs = 17;

    const bool batched = cosRank == 3;
    args.push_back(dim(op.getQuery(), adaptor.getQuery(), 0));
    args.push_back(dim(op.getPastKeyState(), adaptor.getPastKeyState(), 0));
    args.push_back(createI64Const(numHeads));
    args.push_back(createI64Const(headSize));
    args.push_back(createI64Const(packedKey ? 1 : 0));
    args.push_back(createI64Const(cosType.getDimSize(cosRank - 1)));
    args.push_back(dim(op.getCosCache(), adaptor.getCosCache(), cosRank - 2));
    args.push_back(createI64Const(batched ? 1 : 0));
    args.push_back(batched ? dim(op.getCosCache(), adaptor.getCosCache(), 0)
                           : createI64Const(0));
    args.push_back(batched ? dim(op.getSinCache(), adaptor.getSinCache(), 0)
                           : createI64Const(0));
    args.push_back(dim(op.getSinCache(), adaptor.getSinCache(), cosRank - 2));
    args.push_back(dim(op.getCumulativeSequenceLengths(),
                       adaptor.getCumulativeSequenceLengths(), 0));
    args.push_back(
        dim(op.getPastSequenceLengths(), adaptor.getPastSequenceLengths(), 0));
    args.push_back(dim(op.getPastKeyState(), adaptor.getPastKeyState(), 1));
    args.push_back(
        dim(op.getPresentKeyState(), adaptor.getPresentKeyState(), 0));
    args.push_back(
        dim(op.getPresentKeyState(), adaptor.getPresentKeyState(), 1));
    args.push_back(dim(op.getPastKvBuffer(), adaptor.getPastKvBuffer(), 0));
    args.push_back(
        dim(op.getPresentKvBuffer(), adaptor.getPresentKvBuffer(), 0));
    args.push_back(
        dim(op.getPastStateLengths(), adaptor.getPastStateLengths(), 0));
    args.push_back(
        dim(op.getPresentStateLengths(), adaptor.getPresentStateLengths(), 0));
    args.push_back(createI64Const(op.getCompressRatio()));
    args.push_back(createI64Const(op.getTokenBudget()));
    args.push_back(createI64Const(queryType.getElementTypeBitWidth() / 8));
    const int numI64Args = static_cast<int>(args.size()) - kNumPtrArgs;
    args.push_back(createF32Const(op.getEpsilon().convertToFloat()));
    args.push_back(createF32Const(op.getScale().convertToFloat()));

    SmallVector<Type, 48> paramTypes(kNumPtrArgs, ptrType);
    paramTypes.append(numI64Args, i64Type);
    paramTypes.append(2, f32Type);

    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapPackedSparseAttentionIndexer, paramTypes,
        i32Type);
    if (failed(funcOp)) {
      return failure();
    }
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populatePackedSparseAttentionIndexerLoweringPatterns(
    const LLVMTypeConverter &converter, RewritePatternSet &patterns) {
  patterns.add<PackedSparseAttentionIndexerOpLowering>(converter);
}

} // namespace hip
} // namespace mlir

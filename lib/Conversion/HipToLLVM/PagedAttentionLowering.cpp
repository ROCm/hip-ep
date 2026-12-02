/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"

#include <cmath>

namespace mlir {
namespace hip {
namespace {

template <typename PageOp, bool Mrope = false>
struct PagedAttentionOpLowering : public ConvertOpToLLVMPattern<PageOp> {
  using ConvertOpToLLVMPattern<PageOp>::ConvertOpToLLVMPattern;
  using OpAdaptor = typename PageOp::Adaptor;

  LogicalResult
  matchAndRewrite(PageOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Bufferization and view folding may expose strided DPS inputs. The
    // ordinary promotion pass normalizes them before pointer-ABI lowering;
    // imposing this condition in the op verifier prevents that pass from
    // running. Inits are not promoted, so check every forwarded buffer here
    // before emitting any IR or dropping descriptor offsets and strides.
    SmallVector<Value> computeBuffers = {
        op.getQuery(),        op.getKey(),
        op.getValue(),        op.getKeyCache(),
        op.getValueCache(),   op.getCumulativeSequenceLength(),
        op.getPastSeqlens(),  op.getBlockTable(),
        op.getCosCache(),     op.getSinCache(),
        op.getOutput(),       op.getKeyCacheOut(),
        op.getValueCacheOut()};
    if constexpr (Mrope)
      computeBuffers.push_back(op.getPositionIds());
    for (Value value : computeBuffers) {
      if (!value)
        continue;
      auto type = dyn_cast<MemRefType>(value.getType());
      if (!type || !type.getLayout().isIdentity())
        return op.emitOpError("requires identity-layout compute memrefs after "
                              "strided operand promotion");
    }

    Location loc = op.getLoc();
    ModuleOp module = op->template getParentOfType<ModuleOp>();
    Type ptrType = this->getPtrType();
    Type i64Type = rewriter.getI64Type();
    Type i32Type = rewriter.getI32Type();
    Type f32Type = rewriter.getF32Type();

    auto queryTy = cast<MemRefType>(op.getQuery().getType());

    auto createI64Const = [&](int64_t value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(value));
    };
    auto createF32Const = [&](float value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, f32Type,
                                      rewriter.getF32FloatAttr(value));
    };

    Value statePtr = adaptor.getCtx();
    Value queryPtr =
        extractContiguousMemRefPtr(adaptor.getQuery(), rewriter, loc);
    Value keyPtr = extractOptionalMemRefPtr(adaptor.getKey(), rewriter, loc);
    Value valuePtr =
        extractOptionalMemRefPtr(adaptor.getValue(), rewriter, loc);
    Value keyCachePtr =
        extractContiguousMemRefPtr(adaptor.getKeyCache(), rewriter, loc);
    Value valueCachePtr =
        extractContiguousMemRefPtr(adaptor.getValueCache(), rewriter, loc);
    Value cumSeqPtr = extractContiguousMemRefPtr(
        adaptor.getCumulativeSequenceLength(), rewriter, loc);
    Value pastSeqlensPtr =
        extractContiguousMemRefPtr(adaptor.getPastSeqlens(), rewriter, loc);
    Value blockTablePtr =
        extractContiguousMemRefPtr(adaptor.getBlockTable(), rewriter, loc);
    Value cosPtr =
        extractOptionalMemRefPtr(adaptor.getCosCache(), rewriter, loc);
    Value sinPtr =
        extractOptionalMemRefPtr(adaptor.getSinCache(), rewriter, loc);
    Value outputPtr =
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc);
    Value keyCacheOutPtr =
        extractContiguousMemRefPtr(adaptor.getKeyCacheOut(), rewriter, loc);
    Value valueCacheOutPtr =
        extractContiguousMemRefPtr(adaptor.getValueCacheOut(), rewriter, loc);

    Value numHeads = createI64Const(op.getNumHeads());
    Value kvNumHeads = createI64Const(op.getKvNumHeads());
    int64_t rotary = 0, interleaved = 0;
    if constexpr (!Mrope) {
      rotary = op.getDoRotary();
      interleaved = op.getRotaryInterleaved();
    }
    Value doRotary = createI64Const(rotary);
    Value rotaryInterleaved = createI64Const(interleaved);
    Value localWindowSize =
        createI64Const(op.getLocalWindowSizeAttr().getInt());

    MemRefDescriptor qDesc(adaptor.getQuery());
    Value numTokens = queryTy.isDynamicDim(0)
                          ? qDesc.size(rewriter, loc, 0)
                          : createI64Const(queryTy.getDimSize(0));
    Value queryDim1 = queryTy.isDynamicDim(1)
                          ? qDesc.size(rewriter, loc, 1)
                          : createI64Const(queryTy.getDimSize(1));
    Value elemSizeBytes =
        createI64Const(queryTy.getElementType().getIntOrFloatBitWidth() / 8);

    auto dimAt = [&](MemRefType type, MemRefDescriptor descriptor,
                     unsigned index) -> Value {
      if (type.isDynamicDim(index))
        return descriptor.size(rewriter, loc, index);
      return createI64Const(type.getDimSize(index));
    };
    auto cacheTy = cast<MemRefType>(op.getKeyCache().getType());
    MemRefDescriptor cacheDesc(adaptor.getKeyCache());
    auto pastTy = cast<MemRefType>(op.getPastSeqlens().getType());
    MemRefDescriptor pastDesc(adaptor.getPastSeqlens());
    auto tableTy = cast<MemRefType>(op.getBlockTable().getType());
    MemRefDescriptor tableDesc(adaptor.getBlockTable());
    Value batch = dimAt(pastTy, pastDesc, 0);
    Value numBlocks = dimAt(cacheTy, cacheDesc, 0);
    Value blockSize = dimAt(cacheTy, cacheDesc, 1);
    Value headSize = dimAt(cacheTy, cacheDesc, 3);
    Value maxBlocks = dimAt(tableTy, tableDesc, 1);

    auto dim = [&](Value original, Value converted, unsigned index) {
      return dimAt(cast<MemRefType>(original.getType()),
                   MemRefDescriptor(converted), index);
    };
    Value valid;
    auto equal = [&](Value left, Value right) {
      Value comparison = LLVM::ICmpOp::create(
          rewriter, loc, LLVM::ICmpPredicate::eq, left, right);
      valid = valid ? LLVM::AndOp::create(rewriter, loc, valid, comparison)
                          .getResult()
                    : comparison;
    };
    // The compact upstream ABI carries the common dimensions once. Check
    // every independent live extent before passing it, including graph output
    // buffers. A mismatch reaches the ordinary runtime error path before any
    // cache copy or kernel write; the session consumes that error at
    // completion.
    const Value queryWidth =
        LLVM::MulOp::create(rewriter, loc, numHeads, headSize);
    const Value kvWidth =
        LLVM::MulOp::create(rewriter, loc, kvNumHeads, headSize);
    equal(queryDim1, queryWidth);
    for (auto pair : {std::make_pair(op.getKey(), adaptor.getKey()),
                      std::make_pair(op.getValue(), adaptor.getValue())}) {
      equal(dim(pair.first, pair.second, 0), numTokens);
      equal(dim(pair.first, pair.second, 1), kvWidth);
    }
    equal(dim(op.getOutput(), adaptor.getOutput(), 0), numTokens);
    equal(dim(op.getOutput(), adaptor.getOutput(), 1), queryWidth);
    equal(dim(op.getKeyCache(), adaptor.getKeyCache(), 2), kvNumHeads);
    for (auto pair :
         {std::make_pair(op.getValueCache(), adaptor.getValueCache()),
          std::make_pair(op.getKeyCacheOut(), adaptor.getKeyCacheOut()),
          std::make_pair(op.getValueCacheOut(), adaptor.getValueCacheOut())}) {
      equal(dim(pair.first, pair.second, 0), numBlocks);
      equal(dim(pair.first, pair.second, 1), blockSize);
      equal(dim(pair.first, pair.second, 2), kvNumHeads);
      equal(dim(pair.first, pair.second, 3), headSize);
    }
    equal(dim(op.getBlockTable(), adaptor.getBlockTable(), 0), batch);
    equal(dim(op.getCumulativeSequenceLength(),
              adaptor.getCumulativeSequenceLength(), 0),
          LLVM::AddOp::create(rewriter, loc, batch, createI64Const(1)));
    if constexpr (Mrope) {
      auto positions = cast<MemRefType>(op.getPositionIds().getType());
      equal(dim(op.getPositionIds(), adaptor.getPositionIds(),
                positions.getRank() - 1),
            numTokens);
      equal(dim(op.getPositionIds(), adaptor.getPositionIds(), 0),
            createI64Const(3));
      if (positions.getRank() == 3)
        equal(dim(op.getPositionIds(), adaptor.getPositionIds(), 1),
              createI64Const(1));
      equal(dim(op.getCosCache(), adaptor.getCosCache(), 0),
            dim(op.getSinCache(), adaptor.getSinCache(), 0));
      equal(dim(op.getCosCache(), adaptor.getCosCache(), 1),
            createI64Const(op.getRotaryDim() / 2));
      equal(dim(op.getSinCache(), adaptor.getSinCache(), 1),
            createI64Const(op.getRotaryDim() / 2));
    }
    numTokens = LLVM::SelectOp::create(rewriter, loc, valid, numTokens,
                                       createI64Const(-1));

    // scale == 0 selects 1 / sqrt(head_size). Fold it when head_size is
    // static. Otherwise the runtime resolves it from the actual head size.
    float scaleValue = op.getScale().convertToFloat();
    if (scaleValue == 0.0f && !cacheTy.isDynamicDim(3))
      scaleValue = 1.0f / std::sqrt(static_cast<float>(cacheTy.getDimSize(3)));
    Value scale = createF32Const(scaleValue);

    SmallVector<Type, 32> paramTypes = {
        ptrType,                                     // state
        ptrType, ptrType, ptrType, ptrType, ptrType, // query..value_cache
        ptrType, ptrType, ptrType,                   // cu, past, block_table
        ptrType, ptrType,                            // cos, sin
        ptrType, ptrType, ptrType,                   // outputs
        i64Type, i64Type, i64Type, i64Type, i64Type, // heads, kv heads, rotary,
                                                     // interleaved, window
        f32Type,                                     // scale
        i64Type, i64Type, i64Type, // num_tokens, query_dim1, elem size
        i64Type, i64Type, i64Type, i64Type, i64Type // batch, blocks, block,
                                                    // head, cols
    };

    SmallVector<Value, 32> args = {
        statePtr,        queryPtr,
        keyPtr,          valuePtr,
        keyCachePtr,     valueCachePtr,
        cumSeqPtr,       pastSeqlensPtr,
        blockTablePtr,   cosPtr,
        sinPtr,          outputPtr,
        keyCacheOutPtr,  valueCacheOutPtr,
        numHeads,        kvNumHeads,
        doRotary,        rotaryInterleaved,
        localWindowSize, scale,
        numTokens,       queryDim1,
        elemSizeBytes,   batch,
        numBlocks,       blockSize,
        headSize,        maxBlocks,
    };

    StringRef wrapper = kWrapPagedAttention;
    if constexpr (Mrope) {
      wrapper = "wrap_paged_attention_mrope_v3";
      Value positions =
          extractContiguousMemRefPtr(adaptor.getPositionIds(), rewriter, loc);
      args = {statePtr,
              queryPtr,
              keyPtr,
              valuePtr,
              keyCachePtr,
              valueCachePtr,
              cumSeqPtr,
              pastSeqlensPtr,
              blockTablePtr,
              cosPtr,
              sinPtr,
              positions,
              outputPtr,
              keyCacheOutPtr,
              valueCacheOutPtr,
              numHeads,
              kvNumHeads,
              localWindowSize,
              scale,
              numTokens,
              queryDim1,
              batch,
              numBlocks,
              blockSize,
              headSize,
              maxBlocks,
              dim(op.getCosCache(), adaptor.getCosCache(), 0),
              createI64Const(op.getRotaryDim())};
      for (Attribute section : op.getMropeSection())
        args.push_back(createI64Const(cast<IntegerAttr>(section).getInt()));
      args.push_back(createI64Const(op.getMropeLayout()));
      args.push_back(createF32Const(op.getMropeScale().convertToFloat()));
      paramTypes.clear();
      for (Value argument : args)
        paramTypes.push_back(argument.getType());
    }
    FailureOr<LLVM::LLVMFuncOp> funcOp =
        LLVM::lookupOrCreateFn(rewriter, module, wrapper, paramTypes, i32Type);
    if (failed(funcOp))
      return failure();
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populatePagedAttentionLoweringPatterns(const LLVMTypeConverter &converter,
                                            RewritePatternSet &patterns) {
  patterns.add<PagedAttentionOpLowering<PagedAttentionOp>,
               PagedAttentionOpLowering<PagedMropeAttentionOp, true>>(
      converter);
}

} // namespace hip
} // namespace mlir

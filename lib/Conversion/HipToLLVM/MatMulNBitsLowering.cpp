/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"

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

    auto AType = cast<MemRefType>(op.getA().getType());
    int64_t ARank = AType.getRank();
    int64_t elemSize = AType.getElementType().getIntOrFloatBitWidth() / 8;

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
    Value elemSizeVal = createI64Const(elemSize);
    Value zpElemSizeVal = createI64Const(op.getZpElemSize());
    Value scaleElemSizeVal = createI64Const(op.getScaleElemSize());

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
        i64Type, // elem_size
        i64Type, // zp_elem_size
        i64Type  // scale_elem_size
    };

    // A member of a shared-activation group (kActQuantLeaderSlotAttr, set by
    // annotateSharedActivationQuant) calls wrap_matmul_nbits_q with the
    // group leader's slot after its own.
    auto leader = op->getAttrOfType<IntegerAttr>(kActQuantLeaderSlotAttr);
    if (leader)
      paramTypes.insert(paramTypes.begin() + 2, i32Type);
    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, leader ? kWrapMatMulNBitsQ : kWrapMatMulNBits,
        paramTypes, i32Type);
    if (failed(funcOp)) {
      return failure();
    }

    SmallVector<Value, 19> args = {statePtr,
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
                                   elemSizeVal,
                                   zpElemSizeVal,
                                   scaleElemSizeVal};
    if (leader)
      args.insert(
          args.begin() + 2,
          LLVM::ConstantOp::create(rewriter, loc, i32Type,
                                   rewriter.getI32IntegerAttr(
                                       static_cast<int32_t>(leader.getInt()))));

    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateMatMulNBitsLoweringPatterns(const LLVMTypeConverter &converter,
                                         RewritePatternSet &patterns) {
  patterns.add<MatMulNBitsOpLowering>(converter);
}

// Several int4 fp16 matmul_nbits in one block reading the same activation
// with the same K and block size quantize it identically on the dp4a path.
// Each member records the slot of the first one, which keeps its
// quantization for the others (wrap_matmul_nbits_q). Block order is
// execution order, and the activation stays live, unmodified, until the last
// member has run.
void annotateSharedActivationQuant(ModuleOp module) {
  module.walk([](Block *block) {
    llvm::DenseMap<std::tuple<Value, int64_t, int64_t>, MatMulNBitsOp> leaders;
    for (auto op : block->getOps<MatMulNBitsOp>()) {
      auto slot = op->getAttrOfType<IntegerAttr>("hip.op_state_slot");
      auto aType = dyn_cast<MemRefType>(op.getA().getType());
      if (!slot || !aType || !aType.getElementType().isF16() ||
          op.getBits() != 4)
        continue;
      auto key = std::make_tuple(op.getA(), op.getK(), op.getBlockSize());
      auto [it, inserted] = leaders.try_emplace(key, op);
      if (inserted)
        continue;
      auto leaderSlot =
          it->second->getAttrOfType<IntegerAttr>("hip.op_state_slot");
      it->second->setAttr(kActQuantLeaderSlotAttr, leaderSlot);
      op->setAttr(kActQuantLeaderSlotAttr, leaderSlot);
    }
  });
}

} // namespace hip
} // namespace mlir

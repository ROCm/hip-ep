/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"

namespace mlir {
namespace hip {
namespace {

// ===== hipBLASLt ops =========================================================

// hip.hipblaslt.matmul(handle) ins(A, B) outs(C)
//   -> hip_hipblaslt_matmul(handle, A, B, C, rankA, rankB, batch, M, K, N)
// Rank-generic: batch from A if 3D, B broadcast if rankB < rankA.
struct MatmulOpLowering : public ConvertOpToLLVMPattern<MatmulOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(MatmulOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // A bias lowers to wrap_gemm (GemmLowering.cpp).
    if (op.getBias())
      return rewriter.notifyMatchFailure(op, "bias; lowered as a gemm");
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();

    // Helper: create i64 constant
    auto createI64Const = [&](int64_t value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(value));
    };

    // The runtime takes one data_type for A, B and the output; MatmulOp::verify
    // guarantees they share it. Pass the type, not its byte size: f16 and bf16
    // are both 2 bytes.
    auto AType = cast<MemRefType>(op.getA().getType());
    auto BType = cast<MemRefType>(op.getB().getType());
    Type elemType = AType.getElementType();
    int64_t dataType = getHipdnnDataType(elemType);
    if (dataType < 0)
      return rewriter.notifyMatchFailure(op, "unsupported element type");

    // Extract pointers
    Value statePtr = adaptor.getCtx();
    Value APtr = extractContiguousMemRefPtr(adaptor.getA(), rewriter, loc);
    Value BPtr = extractContiguousMemRefPtr(adaptor.getB(), rewriter, loc);
    Value outputPtr =
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc);

    // Get memref types and shapes
    int64_t ARank = AType.getRank();
    int64_t BRank = BType.getRank();
    int64_t transA = op.getTransA();
    int64_t transB = op.getTransB();

    // === DYNAMIC SHAPE SUPPORT ===
    // For dynamic shapes, we compute dimensions at runtime
    MemRefDescriptor ADesc(adaptor.getA());
    MemRefDescriptor BDesc(adaptor.getB());

    // Compute logical M, K, N from runtime dimensions.
    // A: [..., M, K] or [..., K, M] when transA; B: [..., K, N] or [..., N, K]
    // when transB.
    Value M = (ARank >= 2) ? (transA ? ADesc.size(rewriter, loc, ARank - 1)
                                     : ADesc.size(rewriter, loc, ARank - 2))
                           : createI64Const(1);
    Value K = transA ? ADesc.size(rewriter, loc, ARank - 2)
                     : ADesc.size(rewriter, loc, ARank - 1);
    Value N = transB ? BDesc.size(rewriter, loc, BRank - 2)
                     : BDesc.size(rewriter, loc, BRank - 1);

    // A single A shared by a batched B: A has no leading dims, or only static
    // unit ones, while B's leading dims hold more than one matrix (or may, when
    // they are dynamic). The output's batch is then B's, which the general path
    // below cannot express -- it takes the batch from A and always steps A by
    // M*K -- so this shape gets the strided entry point with A's batch stride
    // 0 and B's K*N. A 1x1 convolution rewritten to `[Cout, Cin] x [N, Cin, P]`
    // is the producer that needs it. The runtime takes only f32 and f16 by
    // element size, so only those element types take this path; any other
    // type keeps the path below, where i32 rejects the shape it cannot run.
    //
    // Before:
    //   hip.matmul ins(%W, %X : memref<64x32xf16>, memref<?x32x3136xf16>)
    //              outs(%Y : memref<?x64x3136xf16>)
    // After:
    //   %batch = <product of %X's leading sizes>
    //   llvm.call @wrap_hipblasLtMatmulStrided(..., %batch, %c2 /*elem_size*/,
    //                                          %c0 /*A*/, %KN /*B*/, ...)
    auto isUnitDim = [](int64_t d) { return d == 1; };
    const bool aIsOneMatrix =
        llvm::all_of(AType.getShape().drop_back(2), isUnitDim);
    const bool bIsOneMatrix =
        llvm::all_of(BType.getShape().drop_back(2), isUnitDim);
    Type aElemType = AType.getElementType();
    if (aIsOneMatrix && !bIsOneMatrix &&
        (aElemType.isF32() || aElemType.isF16())) {
      Value bBatch = createI64Const(1);
      for (int64_t i : llvm::seq<int64_t>(0, BRank - 2))
        bBatch = LLVM::MulOp::create(rewriter, loc, bBatch,
                                     BDesc.size(rewriter, loc, i))
                     .getRes();
      Value bStride = LLVM::MulOp::create(rewriter, loc, K, N).getRes();
      SmallVector<Type, 14> stridedParams = {
          ptrType, i32Type, ptrType, ptrType, ptrType, i64Type, i64Type,
          i64Type, i64Type, i64Type, i64Type, i64Type, i64Type, i64Type};
      FailureOr<LLVM::LLVMFuncOp> stridedFn =
          LLVM::lookupOrCreateFn(rewriter, module, kWrapHipblasltMatmulStrided,
                                 stridedParams, i32Type);
      if (failed(stridedFn))
        return failure();
      SmallVector<Value, 14> stridedArgs = {
          statePtr,
          getOpStateSlotValue(op, rewriter, loc),
          APtr,
          BPtr,
          outputPtr,
          M,
          N,
          K,
          bBatch,
          createI64Const(aElemType.getIntOrFloatBitWidth() / 8),
          createI64Const(0),
          bStride,
          createI64Const(transA),
          createI64Const(transB)};
      LLVM::CallOp::create(rewriter, loc, *stridedFn, stridedArgs);
      rewriter.eraseOp(op);
      return success();
    }

    // Compute batch count from leading dimensions of A
    Value batchCount;
    if (ARank == 2) {
      batchCount = createI64Const(1);
    } else {
      batchCount = ADesc.size(rewriter, loc, 0);
      for (int64_t i = 1; i < ARank - 2; ++i) {
        Value dim = ADesc.size(rewriter, loc, i);
        batchCount = LLVM::MulOp::create(rewriter, loc, batchCount, dim);
      }
    }

    Value dataTypeVal = createI64Const(dataType);

    // b_batch_stride: the per-batch stride (in elements) for hipBLASLt's
    // STRIDED_BATCH_OFFSET on layA when batch_count > 1. Two distinct B
    // memref shapes both reach this site with batch_count > 1 and need
    // DIFFERENT strides:
    //   * Rank-2 broadcast weight `[K, N]` → one matrix shared across all
    //     batches → stride = 0.
    //   * Rank-N per-batch weight `[d_0, ..., d_{N-3}, K, N]` whose leading
    //     dims hold more than one matrix → stride = K * N.
    //   * Rank-N weight whose leading dims multiply to 1 (e.g. `[1, K, N]`,
    //     `[1, 1, K, N]`) → still ONE matrix; stride = 0.
    // Previously encoded as a `b_batched` bool keyed on `BRank > 2`. That
    // misclassified the `[1, K, N]` leading-one case as per-batch, causing
    // OOB reads of `K*N` elements past the end of the weight on every batch
    // beyond the first.
    //
    // Leading-dim product is computed at compile time when all leading dims
    // are static (the common case for shipping models). When any leading dim
    // is dynamic we emit a runtime `select` over the leading-product so the
    // descriptor cache picks the right pre-built layout per call.
    //
    // Before:
    //   hip.matmul ins(%A, %B : memref<2x128x4096xf16>,
    //   memref<1x4096x1024xf16>)
    // After:
    //   %stride = llvm.mlir.constant(0 : i64) : i64   // leading product is 1
    //   llvm.call @wrap_hipblasLtMatmul(..., %stride) : (...) -> i32
    Value bBatchStride;
    if (BRank == 2) {
      bBatchStride = createI64Const(0);
    } else {
      bool allLeadingStatic = true;
      int64_t staticLeadingProduct = 1;
      for (int64_t i : llvm::seq<int64_t>(0, BRank - 2)) {
        if (BType.isDynamicDim(i)) {
          allLeadingStatic = false;
          break;
        }
        staticLeadingProduct *= BType.getDimSize(i);
      }
      if (allLeadingStatic) {
        bBatchStride = (staticLeadingProduct <= 1)
                           ? createI64Const(0)
                           : LLVM::MulOp::create(rewriter, loc, K, N).getRes();
      } else {
        Value one = createI64Const(1);
        Value zero = createI64Const(0);
        Value leadingProduct = one;
        for (int64_t i : llvm::seq<int64_t>(0, BRank - 2)) {
          Value dim = BDesc.size(rewriter, loc, i);
          leadingProduct =
              LLVM::MulOp::create(rewriter, loc, leadingProduct, dim).getRes();
        }
        Value isBroadcast = LLVM::ICmpOp::create(
            rewriter, loc, LLVM::ICmpPredicate::sle, leadingProduct, one);
        Value kn = LLVM::MulOp::create(rewriter, loc, K, N).getRes();
        bBatchStride =
            LLVM::SelectOp::create(rewriter, loc, isBroadcast, zero, kn)
                .getRes();
      }
    }

    // hipBLASLt reads a 4-byte element as f32. An i32 matmul has to take the
    // integer kernel instead, or the bits are interpreted as floats. The
    // kernel still needs B's batch stride: 0 reuses one matrix, K*N steps
    // to the next. Omitting it made a rank-2 B look batch-contiguous.
    if (elemType.isInteger(32)) {
      if (transA || transB)
        return op.emitError("hip.matmul of i32 does not support transpose");
      // The integer kernel takes its batch count from A and has no A batch
      // stride, so a shared A against a batched B would compute only B's
      // first matrix and leave the rest of the output unwritten. Only a B
      // whose static leading sizes multiply past 1 is provably batched. A B
      // with a dynamic batch still lowers here and is correct only when it
      // runs with batch 1, which existing i32 graphs may rely on.
      int64_t bStaticBatch = 1;
      for (int64_t i : llvm::seq<int64_t>(0, BRank - 2))
        if (!BType.isDynamicDim(i))
          bStaticBatch *= BType.getDimSize(i);
      if (aIsOneMatrix && bStaticBatch > 1)
        return op.emitError("hip.matmul of i32 does not support a shared A "
                            "against a batched B: the integer kernel takes "
                            "its batch count from A");
      SmallVector<Type, 9> i32Params = {ptrType, ptrType, ptrType,
                                        ptrType, i64Type, i64Type,
                                        i64Type, i64Type, i64Type};
      FailureOr<LLVM::LLVMFuncOp> i32Fn = LLVM::lookupOrCreateFn(
          rewriter, module, kWrapMatmulI32, i32Params, i32Type);
      if (failed(i32Fn))
        return failure();
      SmallVector<Value, 9> i32Args = {
          statePtr, APtr, BPtr, outputPtr, M, N, K, batchCount, bBatchStride};
      LLVM::CallOp::create(rewriter, loc, *i32Fn, i32Args);
      rewriter.eraseOp(op);
      return success();
    }

    // Runtime signature:
    // int wrap_hipblasLtMatmul(RuntimeState* state,
    //                          const void* A, const void* B, void* output,
    //                          int64_t M, int64_t N, int64_t K,
    //                          int64_t batch_count, int64_t data_type,
    //                          int64_t b_batch_stride, int64_t transA,
    //                          int64_t transB, int op_state_slot)
    SmallVector<Type, 13> paramTypes = {
        ptrType, // state
        i32Type, // op_state_slot
        ptrType, // A
        ptrType, // B
        ptrType, // output
        i64Type, // M
        i64Type, // N
        i64Type, // K
        i64Type, // batch_count
        i64Type, // data_type
        i64Type, // b_batch_stride
        i64Type, // transA
        i64Type  // transB
    };

    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapHipblasltMatmul, paramTypes, i32Type);
    if (failed(funcOp))
      return failure();

    SmallVector<Value, 13> args = {statePtr,
                                   getOpStateSlotValue(op, rewriter, loc),
                                   APtr,
                                   BPtr,
                                   outputPtr,
                                   M,
                                   N,
                                   K,
                                   batchCount,
                                   dataTypeVal,
                                   bBatchStride,
                                   createI64Const(transA),
                                   createI64Const(transB)};

    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateMatmulLoweringPatterns(const LLVMTypeConverter &converter,
                                    RewritePatternSet &patterns) {
  patterns.add<MatmulOpLowering>(converter);
}

} // namespace hip
} // namespace mlir

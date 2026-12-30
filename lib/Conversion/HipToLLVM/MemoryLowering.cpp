/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"
#include "hip/Dialect/Hip/Transforms/BufferUtils.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "llvm/Support/MathExtras.h"

namespace mlir {
namespace hip {
namespace {

/// If module metadata is present, verify callback rank matches the ONNX
/// output shape recorded at compile time (hipdnn.output_shapes). Metadata
/// describes @main_graph only — auxiliary funcs in the same module are skipped.
/// Uses FunctionOpInterface because FuncToLLVM moves the body into llvm.func
/// before nested hip.alloc_output ops are visited in applyPartialConversion.
static LogicalResult verifyCallbackRankAgainstMetadata(
    ModuleOp module, FunctionOpInterface parentFunc, int64_t outIdx,
    int64_t callbackRank, Location loc) {
  if (!parentFunc)
    return emitError(loc)
           << "hip.alloc_output must be nested inside a function";
  if (parentFunc.getName() != "main_graph")
    return success();
  if (!module || !module->hasAttr("hipdnn.output_shapes"))
    return success();
  auto outputShapes = module->getAttrOfType<ArrayAttr>("hipdnn.output_shapes");
  if (!outputShapes)
    return emitError(loc)
           << "hipdnn.output_shapes attribute must be an ArrayAttr";
  if (outIdx < 0 || outIdx >= static_cast<int64_t>(outputShapes.size()))
    return emitError(loc) << "hip.alloc_output out_idx " << outIdx
                          << " is out of bounds for hipdnn.output_shapes (size "
                          << outputShapes.size() << ")";
  auto shapeAttr = dyn_cast<DenseI64ArrayAttr>(outputShapes[outIdx]);
  if (!shapeAttr)
    return emitError(loc) << "hipdnn.output_shapes[" << outIdx
                          << "] must be a DenseI64ArrayAttr";
  if (static_cast<int64_t>(shapeAttr.size()) != callbackRank)
    return emitError(loc) << "hip.alloc_output callback rank " << callbackRank
                          << " does not match hipdnn.output_shapes[" << outIdx
                          << "] rank " << shapeAttr.size();
  return success();
}

// --- AllocOp: hip.alloc(%ctx, %dyn...) -> hipMalloc(bytes) + memref descriptor
struct AllocOpLowering : public ConvertOpToLLVMPattern<AllocOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(AllocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    MemRefType memRefType = op.getMemref().getType();

    if (!isConvertibleAndHasIdentityMaps(memRefType))
      return rewriter.notifyMatchFailure(op, "incompatible memref type");

    // Declare hipMalloc(size: i64) -> ptr
    Type indexType = getIndexType();
    Type ptrType = getPtrType();
    FailureOr<LLVM::LLVMFuncOp> mallocFn = LLVM::lookupOrCreateFn(
        rewriter, module, kHipMalloc, indexType, ptrType);
    if (failed(mallocFn))
      return failure();

    // Compute sizes and sizeBytes (dynamic sizes are after the ctx).
    SmallVector<Value, 4> sizes;
    SmallVector<Value, 4> strides;
    Value sizeBytes;
    getMemRefDescriptorSizes(loc, memRefType, adaptor.getDynamicSizes(),
                             rewriter, sizes, strides, sizeBytes, true);

    Value allocatedPtr =
        LLVM::CallOp::create(rewriter, loc, *mallocFn, sizeBytes).getResult();

    // Cast to memref address space if needed
    Type elementPtrType = getElementPtrType(memRefType);
    if (!elementPtrType)
      return rewriter.notifyMatchFailure(op,
                                         "could not compute element ptr type");
    FailureOr<unsigned> addrSpace =
        getTypeConverter()->getMemRefAddressSpace(memRefType);
    if (failed(addrSpace))
      return failure();
    if (cast<LLVM::LLVMPointerType>(allocatedPtr.getType()).getAddressSpace() !=
        *addrSpace)
      allocatedPtr = LLVM::AddrSpaceCastOp::create(
          rewriter, loc,
          LLVM::LLVMPointerType::get(rewriter.getContext(), *addrSpace),
          allocatedPtr);

    MemRefDescriptor desc = createMemRefDescriptor(
        loc, memRefType, allocatedPtr, allocatedPtr, sizes, strides, rewriter);
    rewriter.replaceOp(op, {desc});
    return success();
  }
};

// --- FreeOp: hip.free(%ctx, %memref) -> llvm.call @hipFree(allocated_ptr)
struct FreeOpLowering : public ConvertOpToLLVMPattern<FreeOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(FreeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type voidType = getVoidType();
    Type ptrType = getPtrType();

    FailureOr<LLVM::LLVMFuncOp> funcOp =
        LLVM::lookupOrCreateFn(rewriter, module, kHipFree, ptrType, voidType);
    if (failed(funcOp))
      return failure();

    Value memrefDesc = adaptor.getMemref();
    Value allocatedPtr =
        MemRefDescriptor(memrefDesc).allocatedPtr(rewriter, loc);
    // hipFree expects void*; if memref is in non-default address space, cast
    auto ptrTy = allocatedPtr.getType();
    if (cast<LLVM::LLVMPointerType>(ptrTy).getAddressSpace() != 0)
      allocatedPtr =
          LLVM::AddrSpaceCastOp::create(rewriter, loc, ptrType, allocatedPtr);

    LLVM::CallOp::create(rewriter, loc, *funcOp, allocatedPtr);
    rewriter.eraseOp(op);
    return success();
  }
};

// --- GetPoolOp:
//     hip.get_pool(%ctx, %pool_size) {domain_id = N} : memref<?xi8>
//       -> llvm.call @hipdnn_ep_get_pool_base(state, N, size) + memref desc.
//
// The domain_id attribute (default 0) is materialized as an i32 constant
// argument so the runtime can select the right per-domain pool slot.
// Single-domain models emit `domain_id = 0` and round-trip identically to
// the pre-multi-domain IR (printer elides the default).
struct GetPoolOpLowering : public ConvertOpToLLVMPattern<GetPoolOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(GetPoolOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();
    MemRefType memRefType = cast<MemRefType>(op.getPool().getType());

    // Runtime ABI: hipdnn_ep_get_pool_base(state: ptr, domain_id: i32,
    // needed_size: i64) -> ptr.
    FailureOr<LLVM::LLVMFuncOp> funcOp =
        LLVM::lookupOrCreateFn(rewriter, module, kHipGetPoolBase,
                               {ptrType, i32Type, i64Type}, ptrType);
    if (failed(funcOp))
      return failure();

    Value poolSize = adaptor.getPoolSize();
    Value domainIdVal = LLVM::ConstantOp::create(
        rewriter, loc, i32Type,
        rewriter.getI32IntegerAttr(static_cast<int32_t>(op.getDomainId())));
    Value rawPtr = LLVM::CallOp::create(
                       rewriter, loc, *funcOp,
                       ValueRange{adaptor.getCtx(), domainIdVal, poolSize})
                       .getResult();

    FailureOr<unsigned> addrSpace =
        getTypeConverter()->getMemRefAddressSpace(memRefType);
    if (failed(addrSpace))
      return failure();

    Value gpuPtr = rawPtr;
    if (cast<LLVM::LLVMPointerType>(rawPtr.getType()).getAddressSpace() !=
        *addrSpace)
      gpuPtr = LLVM::AddrSpaceCastOp::create(
          rewriter, loc,
          LLVM::LLVMPointerType::get(rewriter.getContext(), *addrSpace),
          rawPtr);

    Value stride1 = LLVM::ConstantOp::create(
        rewriter, loc, rewriter.getI64Type(), rewriter.getI64IntegerAttr(1));

    MemRefDescriptor desc = createMemRefDescriptor(
        loc, memRefType, gpuPtr, gpuPtr, {poolSize}, {stride1}, rewriter);
    rewriter.replaceOp(op, {desc});
    return success();
  }
};

// --- DeclarePoolOp: hip.declare_pool(%ctx, %bound) {domain_id = N}
//     -> llvm.call @hipdnn_ep_declare_pool_bound(state, N, bound)
struct DeclarePoolOpLowering : public ConvertOpToLLVMPattern<DeclarePoolOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(DeclarePoolOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type i32Type = rewriter.getI32Type();
    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, op->getParentOfType<ModuleOp>(), kHipDeclarePoolBound,
        {getPtrType(), i32Type, rewriter.getI64Type()}, getVoidType());
    if (failed(funcOp)) {
      return failure();
    }
    Value domainId = LLVM::ConstantOp::create(
        rewriter, loc, i32Type,
        rewriter.getI32IntegerAttr(static_cast<int32_t>(op.getDomainId())));
    LLVM::CallOp::create(
        rewriter, loc, *funcOp,
        ValueRange{adaptor.getCtx(), domainId, adaptor.getBound()});
    rewriter.eraseOp(op);
    return success();
  }
};

// --- GetHostScratchOp: hip.get_host_scratch(%ctx, %scratch_size) :memref<?xi8>
//     -> llvm.call @hipdnn_ep_get_host_scratch_base(state, size) + descriptor.
// The runtime returns hipHostMalloc(hipHostMallocMapped) memory, which is
// accessible from both host and device. The result memref uses the default
// address space (AS 0) — so host stores from materialized scalars work, and
// downstream GPU ops that consume it via hip-promote-strided-operands /
// memref.view see the same pointer.
struct GetHostScratchOpLowering
    : public ConvertOpToLLVMPattern<GetHostScratchOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(GetHostScratchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i64Type = rewriter.getI64Type();
    MemRefType memRefType = cast<MemRefType>(op.getScratch().getType());

    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kHipGetHostScratch, {ptrType, i64Type}, ptrType);
    if (failed(funcOp))
      return failure();

    Value scratchSize = adaptor.getScratchSize();
    Value rawPtr =
        LLVM::CallOp::create(rewriter, loc, *funcOp,
                             ValueRange{adaptor.getCtx(), scratchSize})
            .getResult();

    FailureOr<unsigned> addrSpace =
        getTypeConverter()->getMemRefAddressSpace(memRefType);
    if (failed(addrSpace))
      return failure();

    Value hostPtr = rawPtr;
    if (cast<LLVM::LLVMPointerType>(rawPtr.getType()).getAddressSpace() !=
        *addrSpace)
      hostPtr = LLVM::AddrSpaceCastOp::create(
          rewriter, loc,
          LLVM::LLVMPointerType::get(rewriter.getContext(), *addrSpace),
          rawPtr);

    Value stride1 = LLVM::ConstantOp::create(
        rewriter, loc, rewriter.getI64Type(), rewriter.getI64IntegerAttr(1));

    MemRefDescriptor desc = createMemRefDescriptor(
        loc, memRefType, hostPtr, hostPtr, {scratchSize}, {stride1}, rewriter);
    rewriter.replaceOp(op, {desc});
    return success();
  }
};

// --- AllocOutputOp: hip.alloc_output(%ctx, %dyn...) {out_idx} : memref<...>
//     -> llvm.call @hipdnn_ep_alloc_output(state, out_idx, shape, rank,
//        elem_size) + a memref descriptor over the returned device pointer.
//
// The op obtains a graph-output buffer from the EP output allocator at the
// point where the output shape is known. The runtime callback shape uses the
// func.return / ONNX ABI rank when it differs from the internal memref (e.g. a
// rank-3 compute buffer returned through collapse_shape as rank-2). That rank
// mismatch is recorded by hip-use-output-allocator as the discardable attrs
// `hipdnn.abi_shape` / `hipdnn.abi_groups` (see stampAbiReshapeAttrs) -- read
// here to re-derive each external dim from the internal alloc sizes (which
// dominate this alloc site). The memref descriptor handed to downstream compute
// ops still uses the op's own (internal) type.
//
// Before (internal rank 3, ONNX return rank 2; abi_groups=[2,1]):
//   %out = hip.alloc_output(%ctx, %d0, %d1)
//            {out_idx = 0,
//             hipdnn.abi_shape  = array<i64: kDynamic, 2560>,
//             hipdnn.abi_groups = array<i64: 2, 1>} : memref<?x?x2560xf16>
//
// After (callback shape rank 2, ext dim0 = %d0 * %d1):
//   %shape = llvm.alloca ... x !llvm.array<2 x i64>
//   %p0    = llvm.mul %d0, %d1
//   llvm.store %p0,    %shape[0]
//   llvm.store %c2560, %shape[1]
//   %p = llvm.call @hipdnn_ep_alloc_output(..., %shape, %c2_rank, ...)
struct AllocOutputOpLowering : public ConvertOpToLLVMPattern<AllocOutputOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(AllocOutputOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    MemRefType memRefType = cast<MemRefType>(op.getMemref().getType());

    if (!isConvertibleAndHasIdentityMaps(memRefType))
      return rewriter.notifyMatchFailure(op, "incompatible memref type");

    Type ptrType = getPtrType();
    Type i64Type = rewriter.getI64Type();
    Type i32Type = rewriter.getI32Type();

    Type elemType = memRefType.getElementType();
    if (!elemType.isIntOrFloat())
      return rewriter.notifyMatchFailure(op, "unsupported element type");
    int64_t elemSizeBytes = getElementSizeBytes(elemType);
    if (elemSizeBytes <= 0)
      return rewriter.notifyMatchFailure(op, "unsupported element bit width");

    int64_t rank = memRefType.getRank();

    // internalSizes[] interleave static dims (type constants) with the
    // dynamic-size operands (in type order); strides[] are row-major. They
    // build the memref descriptor the downstream compute ops consume, so they
    // always describe the op's own (internal) type. All are i64 (index lowers
    // to i64), materialized here, so they dominate the callback arithmetic
    // below.
    SmallVector<Value, 4> internalSizes;
    SmallVector<Value, 4> strides;
    Value sizeBytes;
    getMemRefDescriptorSizes(loc, memRefType, adaptor.getDynamicSizes(),
                             rewriter, internalSizes, strides, sizeBytes, true);

    // Runtime callback shape: the ONNX / func.return output shape when it
    // differs from the internal memref rank. hip-use-output-allocator stamps
    // `hipdnn.abi_shape` (external shape) + `hipdnn.abi_groups`:
    //   * collapse (internal rank > external): groups[e] = # internal dims
    //     folded into external dim e; dynamic external dims = product of those
    //     internal sizes.
    //   * expand (internal rank < external): groups[i] = # external dims
    //     expanded from internal dim i; static dims come from the attr, and
    //     the group's one dynamic external dim is the internal size divided
    //     by the group's static extents (internal [B*5, N] -> external
    //     [B, 5, N] reports B).
    //   * static (no groups): both shapes static; the external dims are the
    //     attr's constants.
    // Absent / malformed attrs -> internal rank/sizes verbatim.
    auto abiShapeAttr = op->getAttrOfType<DenseI64ArrayAttr>(kAbiShapeAttrName);
    auto abiGroupsAttr =
        op->getAttrOfType<DenseI64ArrayAttr>(kAbiGroupsAttrName);

    SmallVector<Value, 4> callbackSizes;
    int64_t callbackRank = rank;
    if (abiShapeAttr && abiGroupsAttr) {
      ArrayRef<int64_t> abiShape = abiShapeAttr.asArrayRef();
      ArrayRef<int64_t> abiGroups = abiGroupsAttr.asArrayRef();
      int64_t extRank = static_cast<int64_t>(abiShape.size());
      int64_t groupsRank = static_cast<int64_t>(abiGroups.size());
      bool ok = false;

      // Static: no groups, every external dim a constant spanning the same
      // elements as the static internal shape.
      if (groupsRank == 0 && memRefType.hasStaticShape() &&
          llvm::none_of(abiShape, ShapedType::isDynamic) &&
          ShapedType::getNumElements(abiShape) == memRefType.getNumElements()) {
        for (int64_t extent : abiShape)
          callbackSizes.push_back(LLVM::ConstantOp::create(
              rewriter, loc, i64Type, rewriter.getI64IntegerAttr(extent)));
        callbackRank = extRank;
        ok = true;
      }

      // Collapse: one group entry per external dim.
      if (!ok && groupsRank == extRank && extRank < rank) {
        int64_t internalDim = 0;
        ok = true;
        for (int64_t e : llvm::seq<int64_t>(0, extRank)) {
          int64_t cnt = abiGroups[e];
          if (cnt <= 0 || internalDim + cnt > rank) {
            ok = false;
            break;
          }
          Value dim;
          if (!ShapedType::isDynamic(abiShape[e])) {
            dim = LLVM::ConstantOp::create(
                rewriter, loc, i64Type,
                rewriter.getI64IntegerAttr(abiShape[e]));
          } else {
            dim = internalSizes[internalDim];
            for (int64_t j : llvm::seq<int64_t>(1, cnt))
              dim = LLVM::MulOp::create(rewriter, loc, dim,
                                        internalSizes[internalDim + j]);
          }
          callbackSizes.push_back(dim);
          internalDim += cnt;
        }
        if (ok && internalDim != rank)
          ok = false;
        if (ok)
          callbackRank = extRank;
      }

      // Expand: one group entry per internal dim.
      if (!ok && groupsRank == rank && extRank > rank) {
        int64_t externalDim = 0;
        ok = true;
        for (int64_t i : llvm::seq<int64_t>(0, rank)) {
          int64_t cnt = abiGroups[i];
          if (cnt <= 0 || externalDim + cnt > extRank) {
            ok = false;
            break;
          }
          // The one dynamic external dim of a group is the internal size
          // divided by the group's static external dims, e.g. internal
          // [B*5, N] expanded to external [B, 5, N] reports B, not B*5.
          // An overflowing product takes the fallback below, like a zero one.
          int64_t staticProduct = 1;
          bool productOverflow = false;
          for (int64_t j : llvm::seq<int64_t>(0, cnt))
            if (!ShapedType::isDynamic(abiShape[externalDim + j]))
              productOverflow |= llvm::MulOverflow(
                  staticProduct, abiShape[externalDim + j], staticProduct);
          bool usedInternal = false;
          for (int64_t j : llvm::seq<int64_t>(0, cnt)) {
            int64_t e = externalDim + j;
            if (!ShapedType::isDynamic(abiShape[e])) {
              callbackSizes.push_back(LLVM::ConstantOp::create(
                  rewriter, loc, i64Type,
                  rewriter.getI64IntegerAttr(abiShape[e])));
            } else {
              if (usedInternal || productOverflow || staticProduct <= 0) {
                ok = false;
                break;
              }
              Value size = internalSizes[i];
              if (staticProduct != 1)
                size = LLVM::SDivOp::create(
                    rewriter, loc, size,
                    LLVM::ConstantOp::create(
                        rewriter, loc, i64Type,
                        rewriter.getI64IntegerAttr(staticProduct)));
              callbackSizes.push_back(size);
              usedInternal = true;
            }
          }
          if (!ok)
            break;
          externalDim += cnt;
        }
        if (ok && externalDim != extRank)
          ok = false;
        if (ok)
          callbackRank = extRank;
      }

      if (!ok)
        callbackSizes.clear();
    }
    if (callbackSizes.empty()) {
      callbackSizes.assign(internalSizes.begin(), internalSizes.end());
      callbackRank = rank;
    }

    auto parentFunc = op->getParentOfType<FunctionOpInterface>();
    if (failed(verifyCallbackRankAgainstMetadata(
            module, parentFunc, op.getOutIdx(), callbackRank, loc)))
      return failure();

    // Stack-allocate the i64[callbackRank] shape array for the runtime ABI.
    Value oneI64 = LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                            rewriter.getI64IntegerAttr(1));
    auto shapeArrayType =
        LLVM::LLVMArrayType::get(i64Type, callbackRank > 0 ? callbackRank : 1);
    Value shapeAlloca = LLVM::AllocaOp::create(
        rewriter, loc, ptrType, shapeArrayType, oneI64, /*alignment=*/8);
    for (int64_t i : llvm::seq<int64_t>(0, callbackRank)) {
      Value idx = LLVM::ConstantOp::create(rewriter, loc, i32Type,
                                           rewriter.getI32IntegerAttr(i));
      Value gep = LLVM::GEPOp::create(rewriter, loc, ptrType, i64Type,
                                      shapeAlloca, idx);
      LLVM::StoreOp::create(rewriter, loc, callbackSizes[i], gep);
    }

    Value outIdxVal = LLVM::ConstantOp::create(
        rewriter, loc, i64Type, rewriter.getI64IntegerAttr(op.getOutIdx()));
    Value rankVal = LLVM::ConstantOp::create(
        rewriter, loc, i64Type, rewriter.getI64IntegerAttr(callbackRank));
    Value elemSizeVal = LLVM::ConstantOp::create(
        rewriter, loc, i64Type, rewriter.getI64IntegerAttr(elemSizeBytes));

    // void* hipdnn_ep_alloc_output(void* state, int64_t out_idx,
    //                              const int64_t* shape, int64_t rank,
    //                              int64_t elem_size)
    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kHipAllocOutput,
        {ptrType, i64Type, ptrType, i64Type, i64Type}, ptrType);
    if (failed(funcOp))
      return failure();

    Value rawPtr =
        LLVM::CallOp::create(rewriter, loc, *funcOp,
                             ValueRange{adaptor.getCtx(), outIdxVal,
                                        shapeAlloca, rankVal, elemSizeVal})
            .getResult();

    // The runtime returns a generic (AS 0) pointer; cast to the memref's
    // address space if it differs (mirrors GetConstant / AllocOp).
    FailureOr<unsigned> addrSpace =
        getTypeConverter()->getMemRefAddressSpace(memRefType);
    if (failed(addrSpace))
      return failure();

    Value dataPtr = rawPtr;
    if (cast<LLVM::LLVMPointerType>(rawPtr.getType()).getAddressSpace() !=
        *addrSpace)
      dataPtr = LLVM::AddrSpaceCastOp::create(
          rewriter, loc,
          LLVM::LLVMPointerType::get(rewriter.getContext(), *addrSpace),
          rawPtr);

    MemRefDescriptor desc = createMemRefDescriptor(
        loc, memRefType, dataPtr, dataPtr, internalSizes, strides, rewriter);
    rewriter.replaceOp(op, {desc});
    return success();
  }
};

//===----------------------------------------------------------------------===//
// GetConstantOp Lowering
//===----------------------------------------------------------------------===//

struct GetConstantOpLowering : public ConvertOpToLLVMPattern<GetConstantOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(GetConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext(), 0);
    Type i64Type = IntegerType::get(rewriter.getContext(), 64);
    MemRefType memRefType = op.getResult().getType();

    SmallVector<Type, 2> paramTypes = {ptrType, i64Type};

    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kHipGetConstant, paramTypes, ptrType);
    if (failed(funcOp))
      return failure();

    SmallVector<Value, 2> args = {adaptor.getCtx(), adaptor.getIndex()};
    auto callOp = LLVM::CallOp::create(rewriter, loc, *funcOp, args);

    // The runtime always returns a generic pointer (AS 0).  Cast to the
    // memref's address space (e.g. AS 1 = AMDGPU global memory) if needed.
    FailureOr<unsigned> addrSpace =
        getTypeConverter()->getMemRefAddressSpace(memRefType);
    if (failed(addrSpace))
      return failure();

    Value dataPtr = callOp.getResult();
    if (*addrSpace != 0)
      dataPtr = LLVM::AddrSpaceCastOp::create(
          rewriter, loc,
          LLVM::LLVMPointerType::get(rewriter.getContext(), *addrSpace),
          dataPtr);

    auto shape = memRefType.getShape();
    SmallVector<Value, 4> sizes;
    SmallVector<Value, 4> strides;

    for (int64_t dim : shape) {
      Value size = LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                            rewriter.getI64IntegerAttr(dim));
      sizes.push_back(size);
    }

    int64_t stride = 1;
    for (int i = shape.size() - 1; i >= 0; --i) {
      Value strideVal = LLVM::ConstantOp::create(
          rewriter, loc, i64Type, rewriter.getI64IntegerAttr(stride));
      strides.insert(strides.begin(), strideVal);
      stride *= shape[i];
    }

    MemRefDescriptor desc = createMemRefDescriptor(
        loc, memRefType, dataPtr, dataPtr, sizes, strides, rewriter);

    rewriter.replaceOp(op, {desc});
    return success();
  }
};

// --- memref.alloc -> hip_device_malloc (produced by bufferization for
// tensor.empty)
struct MemRefAllocOpLowering : public ConvertOpToLLVMPattern<memref::AllocOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(memref::AllocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    MemRefType memRefType = op.getType();

    if (!isConvertibleAndHasIdentityMaps(memRefType))
      return rewriter.notifyMatchFailure(op, "incompatible memref type");

    Type indexType = getIndexType();
    Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext(), 0);
    FailureOr<LLVM::LLVMFuncOp> mallocFn = LLVM::lookupOrCreateFn(
        rewriter, module, kHipMalloc, indexType, ptrType);
    if (failed(mallocFn))
      return failure();

    SmallVector<Value, 4> sizes;
    SmallVector<Value, 4> strides;
    Value sizeBytes;
    getMemRefDescriptorSizes(loc, memRefType, adaptor.getDynamicSizes(),
                             rewriter, sizes, strides, sizeBytes, true);

    Value allocatedPtr =
        LLVM::CallOp::create(rewriter, loc, *mallocFn, sizeBytes).getResult();

    MemRefDescriptor desc = createMemRefDescriptor(
        loc, memRefType, allocatedPtr, allocatedPtr, sizes, strides, rewriter);
    rewriter.replaceOp(op, {desc});
    return success();
  }
};

// --- memref.dealloc -> hip_device_free (produced by bufferization)
struct MemRefDeallocOpLowering
    : public ConvertOpToLLVMPattern<memref::DeallocOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(memref::DeallocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type voidType = LLVM::LLVMVoidType::get(rewriter.getContext());
    Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext(), 0);

    FailureOr<LLVM::LLVMFuncOp> funcOp =
        LLVM::lookupOrCreateFn(rewriter, module, kHipFree, ptrType, voidType);
    if (failed(funcOp))
      return failure();

    // Must use allocatedPtr (not alignedPtr) -- hipFree requires the original
    // allocation base.  With memref.view, alignedPtr points into the pool
    // interior while allocatedPtr is the pool base.
    Value allocatedPtr =
        MemRefDescriptor(adaptor.getMemref()).allocatedPtr(rewriter, loc);
    if (cast<LLVM::LLVMPointerType>(allocatedPtr.getType()).getAddressSpace() !=
        0)
      allocatedPtr =
          LLVM::AddrSpaceCastOp::create(rewriter, loc, ptrType, allocatedPtr);
    LLVM::CallOp::create(rewriter, loc, *funcOp, allocatedPtr);
    rewriter.eraseOp(op);
    return success();
  }
};

/// Effective static strides in elements for identity or strided memref types.
/// A dynamic stride on a statically-singleton dimension is immaterial to the
/// addressed element set, so canonicalize it from the adjacent inner stride
/// when the inner extents are static. This occurs in rank-expanding output
/// subviews whose statically-singleton outer dimension retains a dynamic
/// stride.
static FailureOr<SmallVector<int64_t>> tryStaticStridesElems(MemRefType ty) {
  ArrayRef<int64_t> shape = ty.getShape();
  unsigned rank = ty.getRank();

  MemRefLayoutAttrInterface layout = ty.getLayout();
  if (layout.isIdentity()) {
    SmallVector<int64_t> out(rank);
    int64_t running = 1;
    for (int i = static_cast<int>(rank) - 1; i >= 0; --i) {
      out[static_cast<unsigned>(i)] = running;
      if (ShapedType::isDynamic(shape[i]))
        return failure();
      running *= shape[i];
    }
    return out;
  }

  if (auto sl = dyn_cast<StridedLayoutAttr>(layout)) {
    auto strides = llvm::to_vector(sl.getStrides());
    if (strides.size() != rank)
      return failure();

    for (int i = static_cast<int>(rank) - 1; i >= 0; --i) {
      unsigned dim = static_cast<unsigned>(i);
      if (ShapedType::isDynamic(strides[dim])) {
        if (shape[dim] != 1)
          return failure();
        strides[dim] = dim + 1 < rank ? strides[dim + 1] * shape[dim + 1] : 1;
      }
      if (ShapedType::isDynamic(shape[dim]))
        return failure();
    }
    return strides;
  }

  return failure();
}

static FailureOr<int64_t> tryElemSizeBytes(Type elemTy) {
  if (!elemTy.isIntOrFloat())
    return failure();
  unsigned bits = elemTy.getIntOrFloatBitWidth();
  // i1 is stored as one byte; other sub-byte types are packed and not copyable
  // as whole bytes.
  if (bits != 1 && bits % 8 != 0)
    return failure();
  return getElementSizeBytes(elemTy);
}

/// Lowers memref.copy on GPU memrefs to wrap_hipMemcpyAsync /
/// wrap_hipMemcpy2DAsync when strides are statically known, plus the flat case
/// where both sides are identity-layout but their extents are dynamic.
/// Otherwise leaves conversion to the default MemRef→LLVM copy lowering
/// (benefit 1).
struct MemRefCopyOpLowering : public ConvertOpToLLVMPattern<memref::CopyOp> {
  MemRefCopyOpLowering(const LLVMTypeConverter &converter)
      : ConvertOpToLLVMPattern(converter, PatternBenefit(10)) {}

  LogicalResult
  matchAndRewrite(memref::CopyOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    auto llvmFn = op->getParentOfType<LLVM::LLVMFuncOp>();
    if (!llvmFn)
      return rewriter.notifyMatchFailure(op, "expected parent llvm.func");

    auto srcTy = dyn_cast<MemRefType>(op.getSource().getType());
    auto dstTy = dyn_cast<MemRefType>(op.getTarget().getType());
    if (!srcTy || !dstTy)
      return rewriter.notifyMatchFailure(op, "expected ranked memrefs");

    // memref.copy requires equal runtime extents, so a dimension that is
    // dynamic on one side and static on the other has the static extent.
    // Refining both types to the merged shape keeps copies such as
    // memref<?x100x91xf32> -> memref<1x100x91xf32> on the device path; the
    // default lowering would emit a host memcpy on device pointers.
    if (srcTy.getShape() != dstTy.getShape()) {
      if (srcTy.getRank() != dstTy.getRank())
        return rewriter.notifyMatchFailure(op, "copy rank mismatch");
      SmallVector<int64_t> merged;
      for (auto [s, d] : llvm::zip_equal(srcTy.getShape(), dstTy.getShape())) {
        if (!ShapedType::isDynamic(s) && !ShapedType::isDynamic(d) && s != d)
          return rewriter.notifyMatchFailure(op, "copy shape mismatch");
        merged.push_back(ShapedType::isDynamic(s) ? d : s);
      }
      srcTy = MemRefType::get(merged, srcTy.getElementType(), srcTy.getLayout(),
                              srcTy.getMemorySpace());
      dstTy = MemRefType::get(merged, dstTy.getElementType(), dstTy.getLayout(),
                              dstTy.getMemorySpace());
    }

    FailureOr<int64_t> elemBytesOr = tryElemSizeBytes(srcTy.getElementType());
    if (failed(elemBytesOr))
      return rewriter.notifyMatchFailure(op, "unsupported element type");
    int64_t elemBytes = *elemBytesOr;

    FailureOr<SmallVector<int64_t>> srcStridesOr = tryStaticStridesElems(srcTy);
    FailureOr<SmallVector<int64_t>> dstStridesOr = tryStaticStridesElems(dstTy);
    // An identity layout is contiguous whatever its extents are, so a copy
    // between two of them stays a single flat transfer when the shape is only
    // known at runtime; just the byte count has to come from the descriptor.
    // Bailing out would hand the op to the default MemRef->LLVM lowering, whose
    // host memcpy faults on device pointers.
    const bool needStaticStrides = failed(srcStridesOr) || failed(dstStridesOr);
    const bool dynamicContiguous = needStaticStrides &&
                                   srcTy.getLayout().isIdentity() &&
                                   dstTy.getLayout().isIdentity();
    if (needStaticStrides && !dynamicContiguous)
      return rewriter.notifyMatchFailure(op, "need static strides/layout");

    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = LLVM::LLVMPointerType::get(rewriter.getContext(), 0);
    Type i64Type = rewriter.getI64Type();
    Type i32Type = rewriter.getI32Type();

    Value statePtr = llvmFn.getArgument(0);
    Value srcPtr = extractMemRefDataPtr(adaptor.getSource(), srcTy,
                                        getTypeConverter(), rewriter, loc);
    Value dstPtr = extractMemRefDataPtr(adaptor.getTarget(), dstTy,
                                        getTypeConverter(), rewriter, loc);
    if (!srcPtr || !dstPtr)
      return failure();

    int64_t rank = srcTy.getRank();
    ArrayRef<int64_t> shape = srcTy.getShape();

    auto i64Const = [&](int64_t v) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(v));
    };

    auto emitFlatCopy = [&](Value totalBytes) -> LogicalResult {
      FailureOr<LLVM::LLVMFuncOp> memcpyFn =
          LLVM::lookupOrCreateFn(rewriter, module, kWrapHipMemcpyAsync,
                                 {ptrType, ptrType, ptrType, i64Type}, i32Type);
      if (failed(memcpyFn))
        return failure();

      LLVM::CallOp::create(rewriter, loc, *memcpyFn,
                           ValueRange{statePtr, dstPtr, srcPtr, totalBytes});
      rewriter.eraseOp(op);
      return success();
    };

    if (dynamicContiguous) {
      MemRefDescriptor srcDesc(adaptor.getSource());
      Value totalBytes = i64Const(elemBytes);
      for (int64_t i = 0; i < rank; ++i)
        totalBytes = LLVM::MulOp::create(
            rewriter, loc, totalBytes,
            srcDesc.size(rewriter, loc, static_cast<unsigned>(i)));
      return emitFlatCopy(totalBytes);
    }

    ArrayRef<int64_t> srcStrides = *srcStridesOr;
    ArrayRef<int64_t> dstStrides = *dstStridesOr;

    // Single D2D memcpy when each side stores its elements without holes. The
    // two sides' strides need not match: both walk the same row-major order,
    // and a differing stride on a dimension of extent 1 moves nothing.
    // Leaving such a copy to the default MemRef->LLVM lowering would emit host
    // loads and stores, which fault on these device pointers.
    if (hasFlatRuntimeCopyLowering(srcTy, dstTy)) {
      int64_t numElems = 1;
      for (int64_t d : shape)
        numElems *= d;
      return emitFlatCopy(i64Const(numElems * elemBytes));
    }

    // Pitched 2D copy: last dim contiguous (stride 1) on BOTH sides, and a
    // common contiguous suffix exists (computed below as splitDim). Either
    // side may be a strided subview into a parent allocation -- the canonical
    // case is Concat / insert_slice, which bufferizes to a memref.subview on
    // the destination side: the slice's outer strides inherit the parent's
    // (larger) pitch, while the inner suffix [axis..rank-1] is still
    // contiguous. The splitDim finder + outer-collapse loop below cover both
    // src-strided and dst-strided shapes, so we do NOT require either side to
    // be dense row-major here.
    //
    // Before (a Concat axis=1 of two halves bufferizes to a strided-dst copy):
    //   %parent = memref.alloc() : memref<1x256x64x64xf16>
    //   %slice  = memref.subview %parent[0,0,0,0] [1,128,64,64] [1,1,1,1]
    //       : memref<1x256x64x64xf16>
    //         to memref<1x128x64x64xf16, strided<[1048576,4096,64,1]>>
    //   memref.copy %in, %slice
    //       : memref<1x128x64x64xf16>
    //         to memref<1x128x64x64xf16, strided<[1048576,4096,64,1]>>
    //   // dst is NOT dense row-major (outer stride 1048576 keeps the parent
    //   // pitch, dense would be 524288) -> old code rejected this copy.
    //
    // After (splitDim=1: row = contiguous suffix [1..3] = 128*64*64 elems,
    // height = dim 0 = 1, dst pitch = dstStrides[0] = 1048576 elems):
    //   llvm.call @wrap_hipMemcpy2DAsync(%state, %dstPtr, %dstPitchBytes,
    //       %srcPtr, %srcPitchBytes, %widthBytes, %height) : ...
    if (rank < 2)
      return rewriter.notifyMatchFailure(
          op, "rank-1 non-uniform stride needs different lowering");

    if (srcStrides[static_cast<unsigned>(rank - 1)] != 1 ||
        dstStrides[static_cast<unsigned>(rank - 1)] != 1)
      return rewriter.notifyMatchFailure(op,
                                         "last dimension must be contiguous");

    // To express this copy as a single hipMemcpy2DAsync we need to split the
    // dims into two groups:
    //   * a "width" group: a contiguous suffix [splitDim..rank-1] whose total
    //     size equals one row, requires
    //         stride[i] == stride[i+1] * shape[i+1]   for i in
    //         [splitDim..rank-2)
    //     (and stride[rank-1] == 1, already verified above);
    //   * a "height" group: the prefix [0..splitDim) whose dim sizes multiply
    //     into `height`. Because hipMemcpy2DAsync only takes ONE srcPitch /
    //     dstPitch, these prefix dims must themselves be collapsible, i.e.
    //         stride[i] == stride[i+1] * shape[i+1]   for i in [0..splitDim-1).
    // If neither condition holds we cannot lower with a single 2D pitched
    // copy and must bail out (a future ND/loop lowering can pick this up).
    for (int64_t i = 0; i < rank; ++i) {
      if (ShapedType::isDynamic(shape[static_cast<unsigned>(i)]))
        return rewriter.notifyMatchFailure(op, "need static shape");
    }

    // Find the longest contiguous suffix that holds on BOTH src and dst.
    int64_t splitDim = rank - 1;
    for (int64_t i = rank - 2; i >= 0; --i) {
      int64_t expectSrc = srcStrides[static_cast<unsigned>(i + 1)] *
                          shape[static_cast<unsigned>(i + 1)];
      int64_t expectDst = dstStrides[static_cast<unsigned>(i + 1)] *
                          shape[static_cast<unsigned>(i + 1)];
      if (srcStrides[static_cast<unsigned>(i)] != expectSrc ||
          dstStrides[static_cast<unsigned>(i)] != expectDst)
        break;
      splitDim = i;
    }

    // splitDim == 0 means the whole thing is dense; that case is already
    // handled by the d2d memcpy path above, so we should never reach here.
    if (splitDim == 0)
      return rewriter.notifyMatchFailure(
          op, "fully dense copy should use plain memcpy");

    // Outer dims [0..splitDim) must also collapse into a single height pitch.
    for (int64_t i = 0; i + 1 < splitDim; ++i) {
      int64_t expectSrc = srcStrides[static_cast<unsigned>(i + 1)] *
                          shape[static_cast<unsigned>(i + 1)];
      int64_t expectDst = dstStrides[static_cast<unsigned>(i + 1)] *
                          shape[static_cast<unsigned>(i + 1)];
      if (srcStrides[static_cast<unsigned>(i)] != expectSrc ||
          dstStrides[static_cast<unsigned>(i)] != expectDst)
        return rewriter.notifyMatchFailure(
            op, "non-collapsible outer strides; needs ND copy lowering");
    }

    int64_t widthElems = 1;
    for (int64_t i = splitDim; i < rank; ++i)
      widthElems *= shape[static_cast<unsigned>(i)];
    int64_t widthBytes = widthElems * elemBytes;

    int64_t height = 1;
    for (int64_t i = 0; i < splitDim; ++i)
      height *= shape[static_cast<unsigned>(i)];

    int64_t srcPitchElems = srcStrides[static_cast<unsigned>(splitDim - 1)];
    int64_t dstPitchElems = dstStrides[static_cast<unsigned>(splitDim - 1)];
    int64_t srcPitchBytes = srcPitchElems * elemBytes;
    int64_t dstPitchBytes = dstPitchElems * elemBytes;

    // Degenerate pitched-2D: very thin rows (few bytes) over many rows make
    // hipMemcpy2DAsync pathological -- the copy engine processes each row as a
    // separate tiny transfer, so the copy serializes into `height`
    // micro-transfers. The canonical trigger is an interleave (e.g. sinusoidal
    // position embedding's Concat(unsqueeze(sin), unsqueeze(cos), axis=last)),
    // which bufferizes to a strided-dst copy with widthElems=1 and a very large
    // height. A single parallel strided-copy kernel launch (one thread per
    // element) is far faster. Wide rows keep the DMA path, where
    // hipMemcpy2DAsync issues efficient contiguous bursts.
    //
    // Before:
    //   memref.copy %sin, %dst_even
    //       : memref<...x64x1xf16>
    //         to memref<...x64x1xf16, strided<[...,2,1]>>
    //   // splitDim picks widthElems=1, height=40000, dstPitch=2 elems
    //   //   -> wrap_hipMemcpy2DAsync(width=2B, height=40000)  (slow)
    // After:
    //   wrap_strided_copy(%state, %dst, %src, elem=2, height=40000,
    //                     srcPitch=1, dstPitch=2, row=1)       (one kernel)
    constexpr int64_t kThinRowBytesMax = 256;
    constexpr int64_t kManyRowsMin = 256;
    if (widthBytes <= kThinRowBytesMax && height >= kManyRowsMin) {
      FailureOr<LLVM::LLVMFuncOp> stridedFn =
          LLVM::lookupOrCreateFn(rewriter, module, kWrapStridedCopy,
                                 {ptrType, ptrType, ptrType, i64Type, i64Type,
                                  i64Type, i64Type, i64Type},
                                 i32Type);
      if (failed(stridedFn))
        return failure();

      LLVM::CallOp::create(
          rewriter, loc, *stridedFn,
          ValueRange{statePtr, dstPtr, srcPtr, i64Const(elemBytes),
                     i64Const(height), i64Const(srcPitchElems),
                     i64Const(dstPitchElems), i64Const(widthElems)});
      rewriter.eraseOp(op);
      return success();
    }

    FailureOr<LLVM::LLVMFuncOp> memcpy2dFn = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapHipMemcpy2DAsync,
        {ptrType, ptrType, i64Type, ptrType, i64Type, i64Type, i64Type},
        i32Type);
    if (failed(memcpy2dFn))
      return failure();

    LLVM::CallOp::create(rewriter, loc, *memcpy2dFn,
                         ValueRange{statePtr, dstPtr, i64Const(dstPitchBytes),
                                    srcPtr, i64Const(srcPitchBytes),
                                    i64Const(widthBytes), i64Const(height)});
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

bool hasFlatRuntimeCopyLowering(MemRefType source, MemRefType target) {
  if (!source || !target || source.getShape() != target.getShape() ||
      failed(tryElemSizeBytes(source.getElementType())))
    return false;
  auto sourceStrides = tryStaticStridesElems(source);
  auto targetStrides = tryStaticStridesElems(target);
  if (failed(sourceStrides) || failed(targetStrides))
    return source.getLayout().isIdentity() && target.getLayout().isIdentity();
  return isContiguousRowMajor(source.getShape(), *sourceStrides) &&
         isContiguousRowMajor(target.getShape(), *targetStrides);
}

// hip.packed_view shifts the base aligned pointer by element_offset and
// publishes an identity descriptor, so a bare-pointer lowering addresses the
// span. The source offset is added too: a pool view keeps it at zero and
// carries its shift in the aligned pointer, while a strided source keeps the
// shift in the descriptor.
struct PackedViewOpLowering : public ConvertOpToLLVMPattern<PackedViewOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(PackedViewOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto resultType = cast<MemRefType>(op.getResult().getType());
    if (!resultType.getLayout().isIdentity())
      return rewriter.notifyMatchFailure(op, "result is not identity");

    Type llvmElemTy = typeConverter->convertType(resultType.getElementType());
    if (!llvmElemTy)
      return rewriter.notifyMatchFailure(op, "element type did not convert");

    MemRefDescriptor source(adaptor.getSource());
    Value aligned = source.alignedPtr(rewriter, loc);
    Value allocated = source.allocatedPtr(rewriter, loc);
    Value baseOffset = source.offset(rewriter, loc);
    Value shift = LLVM::AddOp::create(rewriter, loc, baseOffset,
                                      adaptor.getElementOffset());
    Value dataPtr = LLVM::GEPOp::create(rewriter, loc, aligned.getType(),
                                        llvmElemTy, aligned, shift)
                        .getResult();

    SmallVector<Value, 4> sizes;
    SmallVector<Value, 4> strides;
    Value sizeBytes;
    getMemRefDescriptorSizes(loc, resultType, /*dynamicSizes=*/{}, rewriter,
                             sizes, strides, sizeBytes, /*sizeInBytes=*/false);
    MemRefDescriptor desc = createMemRefDescriptor(
        loc, resultType, allocated, dataPtr, sizes, strides, rewriter);
    rewriter.replaceOp(op, {desc});
    return success();
  }
};

/// First element of \p source's view: alignedPtr + offset.
static Value emitViewDataPtr(OpBuilder &b, Location loc, MemRefDescriptor desc,
                             Type llvmElemTy) {
  Value aligned = desc.alignedPtr(b, loc);
  return LLVM::GEPOp::create(b, loc, aligned.getType(), llvmElemTy, aligned,
                             desc.offset(b, loc))
      .getResult();
}

struct IsContiguousOpLowering : public ConvertOpToLLVMPattern<IsContiguousOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(IsContiguousOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto sourceType = cast<MemRefType>(op.getSource().getType());
    Type llvmElemTy = typeConverter->convertType(sourceType.getElementType());
    if (!llvmElemTy)
      return rewriter.notifyMatchFailure(op, "element type did not convert");

    Type indexTy = getIndexType();
    auto indexConst = [&](int64_t v) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, indexTy,
                                      rewriter.getIntegerAttr(indexTy, v));
    };
    MemRefDescriptor desc(adaptor.getSource());
    Value one = indexConst(1);
    Value dense = LLVM::ConstantOp::create(rewriter, loc, rewriter.getI1Type(),
                                           rewriter.getBoolAttr(true));
    Value expected = one;
    for (int64_t i = sourceType.getRank() - 1; i >= 0; --i) {
      unsigned dim = static_cast<unsigned>(i);
      Value size = desc.size(rewriter, loc, dim);
      Value unit = LLVM::ICmpOp::create(rewriter, loc, LLVM::ICmpPredicate::eq,
                                        size, one);
      Value packed =
          LLVM::ICmpOp::create(rewriter, loc, LLVM::ICmpPredicate::eq,
                               desc.stride(rewriter, loc, dim), expected);
      Value ok = LLVM::OrOp::create(rewriter, loc, unit, packed);
      dense = LLVM::AndOp::create(rewriter, loc, dense, ok);
      expected = LLVM::MulOp::create(rewriter, loc, expected, size);
    }

    Value dataPtr = emitViewDataPtr(rewriter, loc, desc, llvmElemTy);
    Value address = LLVM::PtrToIntOp::create(rewriter, loc, indexTy, dataPtr);
    Value misalign = LLVM::AndOp::create(
        rewriter, loc, address,
        indexConst(static_cast<int64_t>(op.getAlignment()) - 1));
    Value aligned = LLVM::ICmpOp::create(rewriter, loc, LLVM::ICmpPredicate::eq,
                                         misalign, indexConst(0));
    rewriter.replaceOp(op, LLVM::AndOp::create(rewriter, loc, dense, aligned));
    return success();
  }
};

struct ContiguousAliasOpLowering
    : public ConvertOpToLLVMPattern<ContiguousAliasOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(ContiguousAliasOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto resultType = cast<MemRefType>(op.getResult().getType());
    Type llvmElemTy = typeConverter->convertType(resultType.getElementType());
    if (!llvmElemTy)
      return rewriter.notifyMatchFailure(op, "element type did not convert");

    MemRefDescriptor source(adaptor.getSource());
    int64_t rank = resultType.getRank();
    SmallVector<Value, 4> sizes(rank);
    SmallVector<Value, 4> strides(rank);
    Value running =
        LLVM::ConstantOp::create(rewriter, loc, getIndexType(),
                                 rewriter.getIntegerAttr(getIndexType(), 1));
    for (int64_t i = rank - 1; i >= 0; --i) {
      unsigned dim = static_cast<unsigned>(i);
      sizes[dim] = source.size(rewriter, loc, dim);
      strides[dim] = running;
      running = LLVM::MulOp::create(rewriter, loc, running, sizes[dim]);
    }
    MemRefDescriptor desc = createMemRefDescriptor(
        loc, resultType, source.allocatedPtr(rewriter, loc),
        emitViewDataPtr(rewriter, loc, source, llvmElemTy), sizes, strides,
        rewriter);
    rewriter.replaceOp(op, {desc});
    return success();
  }
};

void populateMemoryLoweringPatterns(const LLVMTypeConverter &converter,
                                    RewritePatternSet &patterns) {
  patterns.add<
      AllocOpLowering, FreeOpLowering, GetPoolOpLowering, DeclarePoolOpLowering,
      GetHostScratchOpLowering, AllocOutputOpLowering, GetConstantOpLowering,
      MemRefAllocOpLowering, MemRefDeallocOpLowering, PackedViewOpLowering,
      IsContiguousOpLowering, ContiguousAliasOpLowering>(converter);
  patterns.add<MemRefCopyOpLowering>(converter);
}

} // namespace hip
} // namespace mlir

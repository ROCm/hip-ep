/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Lowers a compiled hip.matmul_packed to wrap_packed_matmul
// (lib/Loom/Runtime/packed_matmul.cpp). A compiler backend has attached the
// image (`hip.packed.image`, an LLVM global) and the host grid function
// (`hip.packed.grid`); without them the operation stays illegal. The
// packed-matmul provider contributes these patterns to convert-hip-to-llvm in
// builds with HIP_EP_ENABLE_LOOM (Compiler/PackedMatmulProvider.cpp).

#include "PackedMatmulLowering.h"

#include "HipToLLVMUtils.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"

namespace mlir::hip {
namespace {

struct PackedMatmulLowering : ConvertOpToLLVMPattern<PackedMatmulOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(PackedMatmulOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto module = op->getParentOfType<ModuleOp>();
    auto imageRef = op->getAttrOfType<FlatSymbolRefAttr>("hip.packed.image");
    auto gridRef = op->getAttrOfType<FlatSymbolRefAttr>("hip.packed.grid");
    if (!imageRef || !gridRef)
      return rewriter.notifyMatchFailure(
          op, "not compiled: no hip.packed.image and hip.packed.grid");
    auto image = module.lookupSymbol<LLVM::GlobalOp>(imageRef.getValue());
    auto grid = module.lookupSymbol<LLVM::LLVMFuncOp>(gridRef.getValue());
    auto imageType =
        image ? dyn_cast<LLVM::LLVMArrayType>(image.getType()) : nullptr;
    if (!imageType || !grid)
      return rewriter.notifyMatchFailure(op, "image or grid symbol missing");

    Location loc = op.getLoc();
    Type ptr = getPtrType();
    Type i64 = rewriter.getI64Type();
    Type i32 = rewriter.getI32Type();
    // (state, slot, image, image bytes, grid, activation, weights, output,
    //  activation rows, output rows) -> status
    SmallVector<Type> types{ptr, i32, ptr, i64, ptr, ptr, ptr, ptr, i64, i64};
    auto fn = LLVM::lookupOrCreateFn(rewriter, module, "wrap_packed_matmul",
                                     types, i32);
    if (failed(fn))
      return failure();

    SmallVector<Value> args{
        adaptor.getCtx(), getOpStateSlotValue(op, rewriter, loc),
        LLVM::AddressOfOp::create(rewriter, loc, image),
        LLVM::ConstantOp::create(
            rewriter, loc, i64,
            rewriter.getI64IntegerAttr(imageType.getNumElements())),
        LLVM::AddressOfOp::create(rewriter, loc, grid)};
    for (auto [source, desc] :
         llvm::zip_equal(op->getOperands().drop_front(),
                         adaptor.getOperands().drop_front()))
      args.push_back(extractMemRefDataPtr(desc,
                                          cast<MemRefType>(source.getType()),
                                          getTypeConverter(), rewriter, loc));
    args.push_back(MemRefDescriptor(adaptor.getInput()).size(rewriter, loc, 0));
    args.push_back(
        MemRefDescriptor(adaptor.getOutput()).size(rewriter, loc, 0));
    LLVM::CallOp::create(rewriter, loc, *fn, args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

} // namespace mlir::hip

namespace mlir::hip::loom {

void populatePackedMatmulLoweringPatterns(const LLVMTypeConverter &converter,
                                          RewritePatternSet &patterns) {
  patterns.add<PackedMatmulLowering>(converter);
}

} // namespace mlir::hip::loom

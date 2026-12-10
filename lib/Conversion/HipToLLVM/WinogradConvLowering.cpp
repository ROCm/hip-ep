/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/xxhash.h"

namespace mlir {
namespace hip {
namespace {

// hip.winograd_conv(ctx) ins(%x, %w[, %b]) outs(%y)
//     {code_object, kernel_name, grid_size, block_size, kernargs,
//      pointer_offsets}
//   ->
//   %args = alloca [kernargs.size() x i8]
//   memcpy(%args, @kernargs_template, kernargs.size())
//   store x_ptr, %args + pointer_offsets[0]
//   ...                                       (weights, bias, output)
//   wrap_launch_code_object(state, @code_object, @kernel_name,
//                           block_size, grid_size, %args, kernargs.size())
//
// hip-convert-conv-to-winograd packed every immediate argument at compile
// time, so the launch only adds the operand pointers.
struct WinogradConvOpLowering : public ConvertOpToLLVMPattern<WinogradConvOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  // A pointer to a module-level constant holding `bytes`. Globals are named
  // by content, so convolutions that selected the same kernel share one copy
  // of its code object. That also gives the runtime's per-code-object module
  // cache one entry per kernel.
  static Value constantBytes(ModuleOp module, RewriterBase &rewriter,
                             Location loc, StringRef prefix, StringRef bytes) {
    std::string name =
        (prefix + "_" + llvm::utohexstr(llvm::xxh3_64bits(bytes))).str();
    auto global = module.lookupSymbol<LLVM::GlobalOp>(name);
    if (!global) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(module.getBody());
      auto type = LLVM::LLVMArrayType::get(rewriter.getI8Type(), bytes.size());
      // 8-byte aligned: the code object is an ELF image and the template is
      // copied into an 8-byte aligned argument buffer.
      global = LLVM::GlobalOp::create(rewriter, loc, type, /*isConstant=*/true,
                                      LLVM::Linkage::Internal, name,
                                      rewriter.getStringAttr(bytes),
                                      /*alignment=*/8);
    }
    return LLVM::AddressOfOp::create(rewriter, loc, global);
  }

  LogicalResult
  matchAndRewrite(WinogradConvOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    Type ptrType = getPtrType();
    Type i8Type = rewriter.getI8Type();
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();
    auto i64Const = [&](int64_t value) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(value));
    };

    ArrayRef<int8_t> kernargs = op.getKernargs();
    StringRef kernargBytes(reinterpret_cast<const char *>(kernargs.data()),
                           kernargs.size());
    Value codeObject =
        constantBytes(module, rewriter, loc, "__hip_winograd_code_object",
                      op.getCodeObject());
    // NUL-terminated for the runtime's C string.
    std::string kernelName = op.getKernelName().str();
    kernelName.push_back('\0');
    Value funcName = constantBytes(module, rewriter, loc,
                                   "__hip_winograd_kernel_name", kernelName);
    Value kernargTemplate = constantBytes(
        module, rewriter, loc, "__hip_winograd_kernargs", kernargBytes);

    // The operand pointers, in pointer_offsets order. The kernel indexes
    // every operand densely from its first element.
    SmallVector<Value, 4> pointers = {
        extractContiguousMemRefPtr(adaptor.getInput(), rewriter, loc),
        extractContiguousMemRefPtr(adaptor.getWeights(), rewriter, loc)};
    if (adaptor.getBias())
      pointers.push_back(
          extractContiguousMemRefPtr(adaptor.getBias(), rewriter, loc));
    pointers.push_back(
        extractContiguousMemRefPtr(adaptor.getOutput(), rewriter, loc));

    Value size = i64Const(static_cast<int64_t>(kernargs.size()));
    auto bufferType = LLVM::LLVMArrayType::get(i8Type, kernargs.size());
    Value buffer = LLVM::AllocaOp::create(rewriter, loc, ptrType, bufferType,
                                          i64Const(1), /*alignment=*/8);
    LLVM::MemcpyOp::create(rewriter, loc, buffer, kernargTemplate, size,
                           /*isVolatile=*/false);
    for (auto [pointer, offset] :
         llvm::zip_equal(pointers, op.getPointerOffsets())) {
      Value slot = LLVM::GEPOp::create(
          rewriter, loc, ptrType, i8Type, buffer,
          ArrayRef<LLVM::GEPArg>{static_cast<int32_t>(offset)});
      LLVM::StoreOp::create(rewriter, loc, pointer, slot, /*alignment=*/8);
    }

    // wrap_launch_code_object(RuntimeState *state, const void *code_object,
    //                         const char *func_name, int64_t block_size,
    //                         int64_t grid_size, void *kernargs, size_t size)
    SmallVector<Type, 7> paramTypes = {ptrType, ptrType, ptrType, i64Type,
                                       i64Type, ptrType, i64Type};
    FailureOr<LLVM::LLVMFuncOp> launch = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapLaunchCodeObject, paramTypes, i32Type);
    if (failed(launch))
      return failure();
    SmallVector<Value, 7> args = {adaptor.getCtx(),
                                  codeObject,
                                  funcName,
                                  i64Const(op.getBlockSize()),
                                  i64Const(op.getGridSize()),
                                  buffer,
                                  size};
    LLVM::CallOp::create(rewriter, loc, *launch, args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateWinogradConvLoweringPatterns(const LLVMTypeConverter &converter,
                                          RewritePatternSet &patterns) {
  patterns.add<WinogradConvOpLowering>(converter);
}

} // namespace hip
} // namespace mlir

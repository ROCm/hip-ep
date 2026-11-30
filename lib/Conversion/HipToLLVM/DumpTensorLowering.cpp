/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"

#include <optional>

namespace mlir {
namespace hip {
namespace {

// hip.dump_tensor(ctx, memref) {stage, kernel_kind, ...}
//   ->
//   %dims    = alloca [rank x i64] ; store each size
//   %strides = alloca [rank x i64] ; store each stride
//   hipdnn_ep_dump_tensor(state, data_ptr, rank, dims, strides, elem_bytes,
//                         dtype, onnx_name, provenance, kind, kernel_id,
//                         stage, index)
//
// The data pointer is alignedPtr + offset, so a strided view dumps the logical
// first element. The runtime copies the span and gathers by stride, so the
// file always holds row-major logical order.
struct DumpElement {
  StringRef name;
  int64_t bytes;
};

// Element names the Python validator understands, and their storage width.
std::optional<DumpElement> dumpElement(Type type) {
  if (type.isF16())
    return DumpElement{"f16", 2};
  if (type.isBF16())
    return DumpElement{"bf16", 2};
  if (type.isF32())
    return DumpElement{"f32", 4};
  if (type.isF64())
    return DumpElement{"f64", 8};
  if (auto integer = dyn_cast<IntegerType>(type)) {
    bool isUnsigned = integer.isUnsigned();
    switch (integer.getWidth()) {
    case 1:
      // A memref<i1> is stored one byte per element.
      return DumpElement{"bool", 1};
    case 8:
      return DumpElement{isUnsigned ? "u8" : "i8", 1};
    case 16:
      return DumpElement{isUnsigned ? "u16" : "i16", 2};
    case 32:
      return DumpElement{isUnsigned ? "u32" : "i32", 4};
    case 64:
      return DumpElement{isUnsigned ? "u64" : "i64", 8};
    default:
      return std::nullopt;
    }
  }
  return std::nullopt;
}

// Module-level NUL-terminated string, uniqued against the module symbol table.
Value stringConstant(ModuleOp module, RewriterBase &rewriter, Location loc,
                     StringRef baseName, StringRef text) {
  std::string name = baseName.str();
  unsigned suffix = 0;
  while (module.lookupSymbol(name))
    name = (baseName + "_" + Twine(suffix++)).str();
  std::string value = text.str();
  value.push_back('\0');
  return LLVM::createGlobalString(loc, rewriter, name, value,
                                  LLVM::Linkage::Internal);
}

struct DumpTensorOpLowering : public ConvertOpToLLVMPattern<DumpTensorOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(DumpTensorOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto memrefType = dyn_cast<MemRefType>(op.getTensor().getType());
    if (!memrefType)
      return rewriter.notifyMatchFailure(op, "dump operand must be a memref");
    std::optional<DumpElement> element =
        dumpElement(memrefType.getElementType());
    if (!element)
      return rewriter.notifyMatchFailure(op, "unsupported dump element type");

    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    MLIRContext *ctx = rewriter.getContext();
    Type ptrType = LLVM::LLVMPointerType::get(ctx, 0);
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();
    int64_t rank = memrefType.getRank();

    auto i64Const = [&](int64_t v) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(v));
    };

    Value dataPtr = extractMemRefDataPtr(adaptor.getTensor(), memrefType,
                                         getTypeConverter(), rewriter, loc);
    if (!dataPtr)
      return rewriter.notifyMatchFailure(op, "dump data pointer");

    // Sizes and strides, one i64 slot per dimension. A rank-0 tensor still
    // gets one slot so the array allocation is never empty.
    MemRefDescriptor desc(adaptor.getTensor());
    int64_t slots = std::max<int64_t>(rank, 1);
    auto arrayType = LLVM::LLVMArrayType::get(i64Type, slots);
    Value dims = LLVM::AllocaOp::create(rewriter, loc, ptrType, arrayType,
                                        i64Const(1), /*alignment=*/8);
    Value strides = LLVM::AllocaOp::create(rewriter, loc, ptrType, arrayType,
                                           i64Const(1), /*alignment=*/8);
    for (int64_t i : llvm::seq<int64_t>(0, rank)) {
      Value idx = LLVM::ConstantOp::create(rewriter, loc, i32Type,
                                           rewriter.getI32IntegerAttr(i));
      Value dimSlot =
          LLVM::GEPOp::create(rewriter, loc, ptrType, i64Type, dims, idx);
      Value size =
          getMemRefDimSize(memrefType, i, adaptor.getTensor(), rewriter, loc);
      LLVM::StoreOp::create(rewriter, loc, size, dimSlot);

      Value strideSlot =
          LLVM::GEPOp::create(rewriter, loc, ptrType, i64Type, strides, idx);
      Value stride = desc.stride(rewriter, loc, i);
      LLVM::StoreOp::create(rewriter, loc, stride, strideSlot);
    }

    Value dtype = stringConstant(module, rewriter, loc, "hip_tensor_dump_dtype",
                                 element->name);
    Value onnxName = stringConstant(module, rewriter, loc,
                                    "hip_tensor_dump_name", op.getOnnxName());
    Value provenance =
        stringConstant(module, rewriter, loc, "hip_tensor_dump_provenance",
                       op.getProvenance());
    Value kind = stringConstant(module, rewriter, loc, "hip_tensor_dump_kind",
                                op.getKernelKind());
    Value kernelId = stringConstant(
        module, rewriter, loc, "hip_tensor_dump_kernel_id", op.getKernelId());
    Value stage = stringConstant(module, rewriter, loc, "hip_tensor_dump_stage",
                                 op.getStage());

    // int hipdnn_ep_dump_tensor(RuntimeState*, const void* data, int64_t rank,
    //     const int64_t* shape, const int64_t* strides, int64_t elem_bytes,
    //     const char* dtype, const char* onnx_name, const char* provenance,
    //     const char* kernel_kind, const char* kernel_id, const char* stage,
    //     int64_t tensor_index)
    SmallVector<Type, 13> paramTypes = {
        ptrType, ptrType, i64Type, ptrType, ptrType, i64Type, ptrType,
        ptrType, ptrType, ptrType, ptrType, ptrType, i64Type};
    FailureOr<LLVM::LLVMFuncOp> dumpFn = LLVM::lookupOrCreateFn(
        rewriter, module, kHipDumpTensor, paramTypes, i32Type);
    if (failed(dumpFn))
      return failure();

    SmallVector<Value, 13> args = {adaptor.getCtx(),
                                   dataPtr,
                                   i64Const(rank),
                                   dims,
                                   strides,
                                   i64Const(element->bytes),
                                   dtype,
                                   onnxName,
                                   provenance,
                                   kind,
                                   kernelId,
                                   stage,
                                   i64Const(op.getTensorIndex())};
    LLVM::CallOp::create(rewriter, loc, *dumpFn, args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateDumpTensorLoweringPatterns(const LLVMTypeConverter &converter,
                                        RewritePatternSet &patterns) {
  patterns.add<DumpTensorOpLowering>(converter);
}

} // namespace hip
} // namespace mlir

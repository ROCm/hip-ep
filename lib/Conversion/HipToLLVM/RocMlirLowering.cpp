/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"

#include "mlir/IR/SymbolTable.h"
#include "llvm/Support/raw_ostream.h"

#include <limits>
#include <string>

namespace mlir {
namespace hip {
namespace {

// hip.rocmlir(ctx) @callee ins(%in...) outs(%out...)
//   {kernel_binary, grid_size, block_size}
//     ->
//   %kernargs = alloca [N x ptr]            (N = #inputs + #outputs)
//   store in0_ptr,  kernargs[0]
//   ...
//   store outK_ptr, kernargs[N-1]
//   wrap_rocmlir_prefill(state, arg_ptr, count, bytes, pattern)  (per prefill)
//   wrap_rocmlir_debug(state, kernel_binary_str, func_name_str,
//                      block_size, grid_size, kernargs, N * sizeof(void*),
//                      tensor_spec_str)
//   (wrap_rocmlir_debug forwards to wrap_rocmlir; with HIP_EP_RMT_DUMP_DIR set
//    it also dumps the operands described by tensor_spec_str.)
//
// The compiled GPU kernel (embedded in `kernel_binary`) takes the operand data
// pointers positionally: inputs in order, then one output per kernel result,
// in result order (rocMLIR appends an output argument per func result). We
// stage those bare pointers into a contiguous kernargs buffer and hand it,
// together with the launch geometry and the module/function names, to the
// runtime wrapper.
struct RocMlirOpLowering : public ConvertOpToLLVMPattern<RocMlirOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  // Create (or reuse) a module-level global holding `value` and return a
  // pointer to its first byte. `baseName` is uniqued against the module symbol
  // table so distinct kernels never collide.
  static Value globalString(ModuleOp module, RewriterBase &rewriter,
                            Location loc, StringRef baseName, StringRef value) {
    std::string name = baseName.str();
    unsigned suffix = 0;
    while (module.lookupSymbol(name))
      name = (baseName + "_" + Twine(suffix++)).str();
    return LLVM::createGlobalString(loc, rewriter, name, value,
                                    LLVM::Linkage::Internal);
  }

  LogicalResult
  matchAndRewrite(RocMlirOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Check before any IR is created: a pattern that fails must leave the IR
    // unchanged.
    ArrayRef<int64_t> prefill = op.getPrefill();
    SmallVector<Type> operandTypes(op.getInputs().getTypes());
    llvm::append_range(operandTypes, op.getOutputs().getTypes());
    for (size_t i = 0; i < prefill.size(); i += 3) {
      auto type = dyn_cast<MemRefType>(operandTypes[prefill[i]]);
      if (!type || !type.hasStaticShape())
        return rewriter.notifyMatchFailure(
            op, "a pre-filled rocMLIR argument needs a static memref");
    }

    Location loc = op.getLoc();
    ModuleOp module = op->getParentOfType<ModuleOp>();
    MLIRContext *ctx = rewriter.getContext();

    Type ptrType = LLVM::LLVMPointerType::get(ctx, 0);
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();

    auto i64Const = [&](int64_t v) -> Value {
      return LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                      rewriter.getI64IntegerAttr(v));
    };

    // Kernel ELF blob and callee function name as module-level strings. The
    // ELF carries embedded NULs, so keep the exact byte length (createGlobal
    // string stores the StringRef's full range, no NUL-termination scan).
    StringRef callee = op.getKernel();
    Value kernelBinary =
        globalString(module, rewriter, loc, (callee + "_binary").str(),
                     op.getKernelBinary());
    // NUL-terminate the function name so a C `char*` consumer can read it.
    std::string funcNameStr = callee.str();
    funcNameStr.push_back('\0');
    Value funcName = globalString(module, rewriter, loc,
                                  (callee + "_name").str(), funcNameStr);

    // Operand data pointers, in kernel-arg order: inputs first, then outputs.
    // Inputs stay identity-layout (hip-promote-strided-operands). An output
    // may be a packed subview of a concat buffer: the kernel stores densely
    // from the first element, so the pointer has to be alignedPtr + offset.
    SmallVector<Value> argPtrs;
    for (Value in : adaptor.getInputs())
      argPtrs.push_back(extractContiguousMemRefPtr(in, rewriter, loc));
    for (auto [out, outDesc] :
         llvm::zip_equal(op.getOutputs(), adaptor.getOutputs())) {
      Value outPtr =
          extractMemRefDataPtr(outDesc, cast<MemRefType>(out.getType()),
                               getTypeConverter(), rewriter, loc);
      if (!outPtr)
        return rewriter.notifyMatchFailure(op, "rocmlir output pointer");
      argPtrs.push_back(outPtr);
    }

    // Read names preserved on the fused operation, not names guessed from
    // its generated kernel symbol. Tensor descriptors keep argument order.
    auto nameFor = [&](char role, size_t localIndex) -> std::pair<std::string, std::string> {
      StringRef namesKey = role == 'I' ? "rmt.dump.input_names" : "rmt.dump.output_names";
      StringRef sourcesKey = role == 'I' ? "rmt.dump.input_sources" : "rmt.dump.output_sources";
      auto names = op->getAttrOfType<ArrayAttr>(namesKey);
      auto sources = op->getAttrOfType<ArrayAttr>(sourcesKey);
      if (!names || !sources || localIndex >= names.size() ||
          localIndex >= sources.size())
        return {"UNKNOWN", "unresolved"};
      auto name = dyn_cast<StringAttr>(names[localIndex]);
      auto source = dyn_cast<StringAttr>(sources[localIndex]);
      if (!name || !source)
        return {"UNKNOWN", "unresolved"};
      return {name.getValue().str(), source.getValue().str()};
    };
    auto safeField = [](std::string s) {
      for (char &c : s)
        if (c == '|' || c == '\n' || c == '\r' || c == '\t')
          c = '_';
      return s;
    };
    // Tensor description for wrap_rocmlir_debug (RMT boundary dump), one line
    // per operand: <I|O>|<kernel arg index>|<element type>|<bytes>|<dims>.
    // Only static, byte-aligned memrefs are described; any other operand is
    // left out (so it is not dumped) rather than failing the lowering.
    std::string tensorSpec;
    auto addSpec = [&](Value operand, char role, size_t index,
                       size_t localIndex) -> LogicalResult {
      auto mt = dyn_cast<MemRefType>(operand.getType());
      if (!mt || !mt.hasStaticShape())
        return failure();
      Type et = mt.getElementType();
      if (!et.isIntOrFloat() || et.getIntOrFloatBitWidth() % 8 != 0)
        return failure();
      const int64_t n = mt.getNumElements();
      const int64_t elemBytes = et.getIntOrFloatBitWidth() / 8;
      if (n < 0 || elemBytes <= 0 ||
          n > std::numeric_limits<int64_t>::max() / elemBytes)
        return failure();
      std::string dtype;
      llvm::raw_string_ostream os(dtype);
      et.print(os);
      os.flush();
      tensorSpec += role;
      tensorSpec += "|" + std::to_string(index) + "|" + dtype + "|" +
                    std::to_string(n * elemBytes) + "|";
      for (int64_t i = 0; i < mt.getRank(); ++i) {
        if (i != 0)
          tensorSpec += ",";
        tensorSpec += std::to_string(mt.getDimSize(i));
      }
      auto identity = nameFor(role, localIndex);
      tensorSpec += "|" + safeField(identity.first) + "|" +
                    safeField(identity.second);
      tensorSpec += "\n";
      return success();
    };
    for (auto [i, value] : llvm::enumerate(op.getInputs()))
      (void)addSpec(value, 'I', i, i); // unsupported tensor omitted
    for (auto [i, value] : llvm::enumerate(op.getOutputs()))
      (void)addSpec(value, 'O', op.getInputs().size() + i, i); // omitted if unsupported

    // alloc(kernargs, size): stack buffer of N pointer slots.
    int64_t numArgs = static_cast<int64_t>(argPtrs.size());
    auto arrayTy = LLVM::LLVMArrayType::get(ptrType, numArgs);
    Value kernargs = LLVM::AllocaOp::create(rewriter, loc, ptrType, arrayTy,
                                            i64Const(1), /*alignment=*/8);

    // set_value(kernargs, ptr): store each operand pointer into its slot.
    for (int64_t i : llvm::seq<int64_t>(0, numArgs)) {
      Value idx = LLVM::ConstantOp::create(rewriter, loc, i32Type,
                                           rewriter.getI32IntegerAttr(i));
      Value slot =
          LLVM::GEPOp::create(rewriter, loc, ptrType, ptrType, kernargs, idx);
      LLVM::StoreOp::create(rewriter, loc, argPtrs[i], slot);
    }

    // Byte size of the kernargs buffer (N * sizeof(void*)).
    Value kernargsSize = i64Const(numArgs * 8);
    Value statePtr = adaptor.getCtx();

    // wrap_rocmlir_prefill(state, buffer, count, element_bytes, pattern) for
    // each argument the kernel needs filled before it runs, on the same
    // stream, so the fill completes before the launch.
    if (!prefill.empty()) {
      SmallVector<Type, 5> fillParams = {ptrType, ptrType, i64Type, i64Type,
                                         i64Type};
      FailureOr<LLVM::LLVMFuncOp> fillFn = LLVM::lookupOrCreateFn(
          rewriter, module, kWrapRocMlirPrefill, fillParams, i32Type);
      if (failed(fillFn))
        return failure();
      for (size_t i = 0; i < prefill.size(); i += 3) {
        auto type = cast<MemRefType>(operandTypes[prefill[i]]);
        SmallVector<Value, 5> fillArgs = {
            statePtr, argPtrs[prefill[i]], i64Const(type.getNumElements()),
            i64Const(prefill[i + 1]), i64Const(prefill[i + 2])};
        LLVM::CallOp::create(rewriter, loc, *fillFn, fillArgs);
      }
    }

    // wrap_rocmlir_debug(RuntimeState* state, const char* kernel_binary,
    //                    char* func_name, int64_t block_size,
    //                    int64_t grid_size, void* kernargs, size_t size,
    //                    const char* tensor_spec)
    // Behaves exactly like wrap_rocmlir unless HIP_EP_RMT_DUMP_DIR is set at
    // run time, in which case it also dumps the operands listed in tensor_spec.
    std::string specWithNul = tensorSpec;
    specWithNul.push_back('\0');
    Value specPtr = globalString(module, rewriter, loc,
                                 (callee + "_tensor_spec").str(), specWithNul);
    SmallVector<Type, 8> paramTypes = {ptrType, ptrType, ptrType, i64Type,
                                       i64Type, ptrType, i64Type, ptrType};
    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, kWrapRocMlirDebug, paramTypes, i32Type);
    if (failed(funcOp))
      return failure();

    SmallVector<Value, 8> args = {statePtr,
                                  kernelBinary,
                                  funcName,
                                  i64Const(op.getBlockSize()),
                                  i64Const(op.getGridSize()),
                                  kernargs,
                                  kernargsSize,
                                  specPtr};
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateRocMlirLoweringPatterns(const LLVMTypeConverter &converter,
                                     RewritePatternSet &patterns) {
  patterns.add<RocMlirOpLowering>(converter);
}

} // namespace hip
} // namespace mlir

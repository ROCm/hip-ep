/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipToLLVMUtils.h"

#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/SymbolTable.h"

#include <optional>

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
//   wrap_rocmlir(state, kernel_binary_str, func_name_str,
//                block_size, grid_size, kernargs, N * sizeof(void*))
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

    // wrap_rocmlir(RuntimeState* state, const char* kernel_binary,
    //              char* func_name, int64_t block_size, int64_t grid_size,
    //              void* kernargs, size_t size)
    SmallVector<Type, 7> paramTypes = {ptrType, ptrType, ptrType, i64Type,
                                       i64Type, ptrType, i64Type};
    // annotateRocMlirAnyOrderLaunches cleared this kernel to overlap the
    // kernels launched since the last ordinary launch.
    bool anyOrder = prefill.empty() && op->hasAttr(kRocMlirAnyOrderAttr);
    FailureOr<LLVM::LLVMFuncOp> funcOp = LLVM::lookupOrCreateFn(
        rewriter, module, anyOrder ? kWrapRocMlirAnyOrder : kWrapRocMlir,
        paramTypes, i32Type);
    if (failed(funcOp))
      return failure();

    SmallVector<Value, 7> args = {statePtr,
                                  kernelBinary,
                                  funcName,
                                  i64Const(op.getBlockSize()),
                                  i64Const(op.getGridSize()),
                                  kernargs,
                                  kernargsSize};
    LLVM::CallOp::create(rewriter, loc, *funcOp, args);
    rewriter.eraseOp(op);
    return success();
  }
};

// --- any-order launches ------------------------------------------------------
//
// On one stream every kernel normally waits for the previous one. A kernel
// launched with hipExtAnyOrderLaunch does not, while the next ordinary launch
// still waits for everything before it. So consecutive hip.rocmlir ops form a
// group that starts with an ordinary launch; a later op may join the group --
// and overlap its members -- if it touches no bytes a member writes and writes
// no bytes a member reads. (A fire module's two expand convolutions, which
// read the same squeeze output and write the two halves of one concat, are
// the typical case.) Byte ranges come from the bufferized views of each
// operand; anything that cannot be resolved conflicts with everything.

struct RocMlirAccess {
  const void *root = nullptr; // identity of the underlying buffer
  int64_t begin = 0;          // byte range [begin, end) within root
  int64_t end = 0;
  bool write = false;
  bool unknown = false;
};

static std::optional<int64_t> memrefElementBytes(MemRefType type) {
  Type element = type.getElementType();
  if (element.isIndex())
    return 8;
  if (!element.isIntOrFloat())
    return std::nullopt;
  return (element.getIntOrFloatBitWidth() + 7) / 8;
}

// Byte range the kernel touches through `value`: rocMLIR kernels read and
// write their operands densely from the first element.
static RocMlirAccess resolveRocMlirAccess(Value value, bool write) {
  RocMlirAccess access;
  access.write = write;
  access.unknown = true;
  auto type = dyn_cast<MemRefType>(value.getType());
  if (!type || !type.hasStaticShape())
    return access;
  std::optional<int64_t> bytes = memrefElementBytes(type);
  SmallVector<int64_t> strides;
  int64_t offset = 0;
  if (!bytes || failed(type.getStridesAndOffset(strides, offset)) ||
      ShapedType::isDynamic(offset))
    return access;
  int64_t begin = offset * *bytes;
  // Walk to the buffer: memref.view and hip.packed_view move the aligned
  // pointer (their sources have no offset of their own); the other views keep
  // it and carry their offset in the result type, already counted above.
  Value v = value;
  while (true) {
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      access.root = arg.getAsOpaquePointer();
      break;
    }
    Operation *def = v.getDefiningOp();
    auto noOffset = [](Value src) {
      auto t = dyn_cast<MemRefType>(src.getType());
      SmallVector<int64_t> s;
      int64_t o = 0;
      return t && succeeded(t.getStridesAndOffset(s, o)) && o == 0;
    };
    if (auto view = dyn_cast<memref::ViewOp>(def)) {
      std::optional<int64_t> shift = getConstantIntValue(view.getByteShift());
      if (!shift || !noOffset(view.getSource()))
        return access;
      begin += *shift;
      v = view.getSource();
    } else if (auto packed = dyn_cast<PackedViewOp>(def)) {
      std::optional<int64_t> elems =
          getConstantIntValue(packed.getElementOffset());
      auto srcType = dyn_cast<MemRefType>(packed.getSource().getType());
      std::optional<int64_t> srcBytes =
          srcType ? memrefElementBytes(srcType) : std::nullopt;
      if (!elems || !srcBytes || !noOffset(packed.getSource()))
        return access;
      begin += *elems * *srcBytes;
      v = packed.getSource();
    } else if (isa<memref::ReinterpretCastOp, memref::SubViewOp, memref::CastOp,
                   memref::CollapseShapeOp, memref::ExpandShapeOp>(def)) {
      v = def->getOperand(0);
    } else if (auto meta = dyn_cast<memref::ExtractStridedMetadataOp>(def)) {
      if (v != meta.getBaseBuffer())
        return access;
      v = meta.getSource();
    } else if (auto pool = dyn_cast<GetPoolOp>(def)) {
      // One pool per domain, however many hip.get_pool ops name it. Odd
      // values never collide with the (aligned) pointers used for others.
      access.root = reinterpret_cast<const void *>(
          static_cast<uintptr_t>(pool.getDomainId()) * 2 + 1);
      break;
    } else if (isa<GetConstantOp, AllocOutputOp>(def)) {
      access.root = v.getAsOpaquePointer();
      break;
    } else {
      return access;
    }
  }
  access.unknown = false;
  access.begin = begin;
  access.end = begin + type.getNumElements() * *bytes;
  return access;
}

static bool rocMlirAccessesConflict(const RocMlirAccess &a,
                                    const RocMlirAccess &b) {
  if (a.unknown || b.unknown)
    return true;
  if (a.root != b.root || (!a.write && !b.write))
    return false;
  return a.begin < b.end && b.begin < a.end;
}

} // namespace

void annotateRocMlirAnyOrderLaunches(ModuleOp module) {
  MLIRContext *ctx = module.getContext();
  module.walk([&](func::FuncOp func) {
    for (Block &block : func.getBody()) {
      SmallVector<RocMlirAccess> group;
      bool open = false;
      for (Operation &op : block) {
        if (auto rocmlir = dyn_cast<RocMlirOp>(op)) {
          SmallVector<RocMlirAccess> accesses;
          for (Value in : rocmlir.getInputs())
            accesses.push_back(resolveRocMlirAccess(in, /*write=*/false));
          for (Value out : rocmlir.getOutputs())
            accesses.push_back(resolveRocMlirAccess(out, /*write=*/true));
          // A pre-filled kernel must not overlap the fill queued before it.
          bool joins =
              open && rocmlir.getPrefill().empty() &&
              llvm::none_of(accesses, [&](const RocMlirAccess &a) {
                return llvm::any_of(group, [&](const RocMlirAccess &b) {
                  return rocMlirAccessesConflict(a, b);
                });
              });
          if (joins) {
            rocmlir->setAttr(kRocMlirAnyOrderAttr, UnitAttr::get(ctx));
            group.append(accesses);
          } else {
            rocmlir->removeAttr(kRocMlirAnyOrderAttr);
            group = std::move(accesses);
            open = true;
          }
          continue;
        }
        // Address arithmetic and views queue no GPU work and leave the group
        // open; any other op may, so the next kernel starts a new group.
        if (isa<memref::ViewOp, PackedViewOp, memref::ReinterpretCastOp,
                memref::SubViewOp, memref::CastOp, memref::CollapseShapeOp,
                memref::ExpandShapeOp, memref::ExtractStridedMetadataOp,
                GetConstantOp, AllocOutputOp>(op) ||
            isa<arith::ArithDialect>(op.getDialect()))
          continue;
        group.clear();
        open = false;
      }
    }
  });
}

void populateRocMlirLoweringPatterns(const LLVMTypeConverter &converter,
                                     RewritePatternSet &patterns) {
  patterns.add<RocMlirOpLowering>(converter);
}

} // namespace hip
} // namespace mlir

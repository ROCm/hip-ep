/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Entry points of the Loom backend: which encodings it compiles, and the pass
// that compiles each hip.matmul_packed into a packed-matmul image and host
// grid function before the HIP-to-LLVM lowering.

#include "hip/Loom/Loom.h"

#include "DeviceTarget.h"
#include "HostLaunchLowering.h"
#include "PackedCompiler.h"
#include "PackedToolchain.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSwitch.h"

#include <map>
#include <optional>
#include <tuple>

namespace mlir::hip::loom {
#define GEN_PASS_DECL_LOOMCOMPILEPACKEDMATMUL
#define GEN_PASS_DEF_LOOMCOMPILEPACKEDMATMUL
#include "LoomPasses.h.inc"
} // namespace mlir::hip::loom

namespace mlir::hip::loom {
namespace {

namespace fs = std::filesystem;

/// The only arithmetic the recipes implement.
constexpr Arithmetic kArithmetic = Arithmetic::F16OperandsF32AccumulateReassoc;

/// The encoding's GGUF type id, which the recipes switch on, or nullopt when
/// no recipe decodes it.
std::optional<int64_t> decoderFormat(StringRef encoding) {
  return llvm::StringSwitch<std::optional<int64_t>>(encoding)
#define HIP_LOOM_PACKED_DECODER(NAME, TYPE, BYTES, ELEMENTS, PAIRED)           \
  .Case(NAME, TYPE)
#include "Formats.def"
#undef HIP_LOOM_PACKED_DECODER
      .Default(std::nullopt);
}

bool hasDenseRows(MemRefType type) {
  SmallVector<int64_t> strides;
  int64_t offset;
  return succeeded(type.getStridesAndOffset(strides, offset)) &&
         strides.size() == 2 && strides[1] == 1 &&
         strides[0] == type.getDimSize(1);
}

/// Symbols of one compiled (encoding, N, K, storage) product.
struct CompiledSymbols {
  std::string image, grid;
};

/// Compiles |op|'s projection and adds the image global and the host grid
/// function to |module|.
FailureOr<CompiledSymbols> compileProjection(PackedMatmulOp op, ModuleOp module,
                                             const DeviceTarget &device,
                                             int64_t format, StringRef storage,
                                             unsigned sequence,
                                             const fs::path &package) {
  int64_t blockElements = op.getGroupSize();
  int64_t n = op.getN(), k = op.getK();
  int64_t rowBytes = cast<MemRefType>(op.getPacked().getType()).getDimSize(1);
  // The op verifier has checked the row size against the encoding and N * row
  // bytes for overflow.
  ProjectionSpec spec{device.processor,
                      storage.str(),
                      device.computeUnits,
                      format,
                      n,
                      k,
                      blockElements,
                      rowBytes / (k / blockElements),
                      n * rowBytes};
  auto compiled = compilePackedProjection(package, spec);
  if (!compiled) {
    op.emitOpError("Loom compilation failed: ")
        << llvm::toString(compiled.takeError());
    return failure();
  }

  // The symbol table renames either symbol if the module already has it.
  SymbolTable table(module);
  OpBuilder builder(module.getContext());
  builder.setInsertionPointToStart(module.getBody());
  const std::string base = "__hip_packed_" + std::to_string(sequence);
  auto grid =
      lowerHostLaunch(compiled->host, builder, op.getLoc(), base + "_grid");
  if (failed(grid))
    return op.emitOpError("cannot lower the Loom host launch function");
  grid->setLinkage(LLVM::Linkage::Internal);
  auto bytes = builder.getStringAttr(
      llvm::toStringRef(llvm::ArrayRef<uint8_t>(compiled->image)));
  auto image = LLVM::GlobalOp::create(
      builder, op.getLoc(),
      LLVM::LLVMArrayType::get(builder.getI8Type(), bytes.size()),
      /*isConstant=*/true, LLVM::Linkage::Internal, base + "_image", bytes,
      /*alignment=*/16);
  CompiledSymbols symbols;
  symbols.grid = table.insert(*grid).str();
  symbols.image = table.insert(image).str();
  return symbols;
}

struct CompilePackedMatmulPass
    : impl::LoomCompilePackedMatmulBase<CompilePackedMatmulPass> {
  using LoomCompilePackedMatmulBase::LoomCompilePackedMatmulBase;

  FailureOr<DeviceTarget> target(ModuleOp module) {
    if (!processor.empty()) {
      if (computeUnits <= 0)
        return module.emitError("loom-compile-packed-matmul: processor ")
               << processor << " needs a positive compute-units";
      return DeviceTarget{processor, computeUnits};
    }
    auto device = queryCurrentDevice();
    if (!device)
      return module.emitError("loom-compile-packed-matmul: ")
             << llvm::toString(device.takeError());
    return *device;
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<PackedMatmulOp> ops;
    module.walk([&](PackedMatmulOp op) { ops.push_back(op); });
    if (ops.empty())
      return;

    auto device = target(module);
    if (failed(device))
      return signalPassFailure();
    if (auto err = checkPackedProcessor(device->processor)) {
      module.emitError("loom-compile-packed-matmul: ")
          << llvm::toString(std::move(err));
      return signalPassFailure();
    }

    // One product per (encoding, N, K, storage bits).
    using Key = std::tuple<std::string, int64_t, int64_t, unsigned>;
    std::map<Key, CompiledSymbols> products;
    std::optional<fs::path> package;
    for (PackedMatmulOp op : ops) {
      auto input = dyn_cast<MemRefType>(op.getInput().getType());
      auto output = dyn_cast<MemRefType>(op.getOutput().getType());
      auto weights = dyn_cast<MemRefType>(op.getPacked().getType());
      if (!input || !output || !weights || !hasDenseRows(input) ||
          !hasDenseRows(output) || !hasDenseRows(weights)) {
        op.emitOpError("Loom requires bufferized operands with dense rows");
        return signalPassFailure();
      }
      // The runtime keeps one launch state per operation, so the operation
      // must run in a public top-level function nothing else calls.
      auto entry = dyn_cast<func::FuncOp>(op->getParentOp());
      if (!entry || entry->getParentOp() != module.getOperation() ||
          entry.isPrivate() ||
          !SymbolTable::symbolKnownUseEmpty(entry, module)) {
        op.emitOpError("Loom compiles only operations in an entry function");
        return signalPassFailure();
      }
      if (op.getArithmetic() != kArithmetic ||
          input.getElementType() != output.getElementType()) {
        op.emitOpError("Loom requires arithmetic ")
            << stringifyArithmetic(kArithmetic)
            << " and matching activation and output storage";
        return signalPassFailure();
      }
      std::optional<int64_t> format = decoderFormat(op.getEncoding());
      if (!format) {
        op.emitOpError("no Loom recipe decodes encoding ") << op.getEncoding();
        return signalPassFailure();
      }

      unsigned bits = input.getElementTypeBitWidth();
      Key key{op.getEncoding().str(), op.getN(), op.getK(), bits};
      auto it = products.find(key);
      if (it == products.end()) {
        if (!package) {
          auto installed = verifiedCompilerPackage();
          if (!installed) {
            op.emitOpError() << llvm::toString(installed.takeError());
            return signalPassFailure();
          }
          package = std::move(*installed);
        }
        auto symbols = compileProjection(op, module, *device, *format,
                                         bits == 16 ? "f16" : "f32",
                                         products.size(), *package);
        if (failed(symbols))
          return signalPassFailure();
        it = products.emplace(key, std::move(*symbols)).first;
      }
      op->setAttr("hip.packed.image",
                  FlatSymbolRefAttr::get(&getContext(), it->second.image));
      op->setAttr("hip.packed.grid",
                  FlatSymbolRefAttr::get(&getContext(), it->second.grid));
    }
  }
};

} // namespace

std::vector<std::string> getAcceptedEncodings() {
  // Accept nothing unless the package compiles for the current device (Loom
  // recipes for its family and a toolchain target) and its CU count is
  // readable; the frontend then keeps its native path.
  auto device = queryCurrentDevice();
  if (!device) {
    llvm::consumeError(device.takeError());
    return {};
  }
  if (auto err = checkPackedProcessor(device->processor)) {
    llvm::consumeError(std::move(err));
    return {};
  }
  return {
#define HIP_LOOM_PACKED_DECODER(NAME, TYPE, BYTES, ELEMENTS, PAIRED) NAME,
#include "Formats.def"
#undef HIP_LOOM_PACKED_DECODER
  };
}

std::unique_ptr<Pass> createCompilePackedMatmulPass() {
  return std::make_unique<CompilePackedMatmulPass>();
}

std::string getPackageIdentity() { return HIP_LOOM_PACKAGE_ID; }

} // namespace mlir::hip::loom

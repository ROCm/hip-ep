/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip-fold-qdq-to-quant-types reads Q/DQ parameters from memory-address
// hip.constants only when created programmatically with resolveMemorySources
// (the in-process compile). Textual IR cannot hold a live address, so this is
// a C++ test: the constants point at buffers of this process. Plain main()
// (no GTest), GPU-free.

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Quant/IR/Quant.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"

#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <string>

namespace {

int g_failures = 0;

void check(bool cond, llvm::StringRef what) {
  if (cond) {
    llvm::outs() << "[ OK ] " << what << "\n";
  } else {
    llvm::errs() << "[FAIL] " << what << "\n";
    ++g_failures;
  }
}

// Per-axis f32 scales and a packed u4 zero point (1, 2, 3, 4 as 0x21, 0x43),
// both larger than inline constants the importer would keep, so they arrive as
// memory addresses.
const float kScales[4] = {0.5f, 0.25f, 0.125f, 1.0f};
const uint8_t kPackedZeroPoints[2] = {0x21, 0x43};

/// Two functions, so that a multi-threaded pass manager clones the pass and
/// the clone must keep resolveMemorySources.
std::string buildModule() {
  std::string function = llvm::formatv(
      R"mlir(
func.func @NAME(%ctx: !hip.context, %a: tensor<1x8xf32>, %w: tensor<8x4xui8>) -> tensor<1x4xf32> {
  %s = hip.constant {memory_address = {0} : i64, size = 16 : i64} : tensor<4xf32>
  %z = hip.constant {memory_address = {1} : i64, size = 2 : i64} : tensor<4xui8>
  %d_e = tensor.empty() : tensor<8x4xf32>
  %d = hip.dequantize_linear(%ctx)
      ins(%w, %s : tensor<8x4xui8>, tensor<4xf32>)
      zero_point(%z : tensor<4xui8>)
      outs(%d_e : tensor<8x4xf32>)
      {{axis = 1 : i64, block_size = 0 : i64, packed_int4} : tensor<8x4xf32>
  %e = tensor.empty() : tensor<1x4xf32>
  %m = hip.matmul(%ctx) ins(%a, %d : tensor<1x8xf32>, tensor<8x4xf32>) outs(%e : tensor<1x4xf32>) : tensor<1x4xf32>
  return %m : tensor<1x4xf32>
}
)mlir",
      static_cast<int64_t>(reinterpret_cast<uintptr_t>(kScales)),
      static_cast<int64_t>(reinterpret_cast<uintptr_t>(kPackedZeroPoints)));
  std::string module;
  for (llvm::StringRef name : {"weights_a", "weights_b"}) {
    std::string copy = function;
    copy.replace(copy.find("NAME"), 4, name.str());
    module += copy;
  }
  return module;
}

/// The fold's result on a fresh copy of the module: the printed IR, or empty
/// if parsing or the pass failed.
std::string runFold(mlir::MLIRContext &ctx, bool resolveMemorySources) {
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(buildModule(), &ctx);
  if (!module)
    return {};
  mlir::PassManager pm(&ctx);
  mlir::hip::FoldQdqToGraphDialectPassOptions options;
  options.foldPerAxisAndBlocked = true;
  pm.addNestedPass<mlir::func::FuncOp>(
      mlir::hip::createFoldQdqToGraphDialectPass(options,
                                                 resolveMemorySources));
  if (mlir::failed(pm.run(*module)))
    return {};
  std::string ir;
  llvm::raw_string_ostream os(ir);
  module->print(os);
  return ir;
}

} // namespace

int main() {
  mlir::DialectRegistry registry;
  registry.insert<mlir::hip::HipDialect, mlir::quant::QuantDialect,
                  mlir::func::FuncDialect, mlir::tensor::TensorDialect>();
  mlir::MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();
  check(ctx.isMultithreadingEnabled(),
        "the context runs functions in parallel (cloned passes)");

  constexpr llvm::StringLiteral kFolded =
      "tensor<8x4x!quant.uniform<u4:f32:1, "
      "{5.000000e-01:1,2.500000e-01:2,1.250000e-01:3,1.000000e+00:4}>>";

  std::string resolved = runFold(ctx, /*resolveMemorySources=*/true);
  check(!resolved.empty(), "resolving: the pass runs");
  check(llvm::StringRef(resolved).count(kFolded) >= 2,
        "resolving: scales and packed zero points read from memory, in "
        "both functions");
  check(!llvm::StringRef(resolved).contains("hip.dequantize_linear"),
        "resolving: the DQ folds away");

  std::string unresolved = runFold(ctx, /*resolveMemorySources=*/false);
  check(!unresolved.empty(), "not resolving: the pass runs");
  check(llvm::StringRef(unresolved).contains("hip.dequantize_linear") &&
            !llvm::StringRef(unresolved).contains("hip.storage_cast"),
        "not resolving: memory addresses are left alone");

  if (g_failures) {
    llvm::errs() << g_failures << " check(s) failed\n";
    return 1;
  }
  return 0;
}

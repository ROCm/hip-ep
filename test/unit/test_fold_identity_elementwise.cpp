/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip-fold-identity-elementwise with read-memory-constants reads
// memory_address carriers, which LIT cannot give a live address. Each case
// points a carrier at a buffer owned here and counts what the pass leaves.

#include "hip/Dialect/IR/HipDialect.h"
#include "hip/Dialect/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"

#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <string>
#include <vector>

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

struct Counts {
  bool ok = false;
  int adds = 0;
  int muls = 0;
  int constants = 0;
};

/// `op` is "add" or "mul"; the carrier holds `bytes` and is the rhs.
Counts run(llvm::StringRef op, const void *bytes, int64_t size,
           llvm::StringRef type, bool readMemory) {
  mlir::MLIRContext ctx;
  ctx.loadDialect<mlir::hip::HipDialect, mlir::func::FuncDialect,
                  mlir::tensor::TensorDialect>();
  std::string address =
      std::to_string(static_cast<int64_t>(reinterpret_cast<uintptr_t>(bytes)));
  std::string ir =
      "func.func @f(%ctx: !hip.context, %x: " + type.str() + ") -> " +
      type.str() + " {\n" + "  %c = hip.constant {memory_address = " + address +
      " : i64, size = " + std::to_string(size) + " : i64} : " + type.str() +
      "\n" + "  %e = tensor.empty() : " + type.str() + "\n" + "  %y = hip." +
      op.str() + "(%ctx) ins(%x, %c : " + type.str() + ", " + type.str() +
      ") outs(%e : " + type.str() + ") -> " + type.str() + "\n" +
      "  return %y : " + type.str() + "\n}\n";
  Counts counts;
  auto module = mlir::parseSourceString<mlir::ModuleOp>(ir, &ctx);
  if (!module) {
    llvm::errs() << "failed to parse IR\n" << ir;
    return counts;
  }
  mlir::PassManager pm(&ctx);
  mlir::hip::FoldIdentityElementwisePassOptions options;
  options.readMemoryConstants = readMemory;
  pm.addNestedPass<mlir::func::FuncOp>(
      mlir::hip::createFoldIdentityElementwisePass(options));
  counts.ok = mlir::succeeded(pm.run(*module));
  module->walk([&](mlir::Operation *o) {
    counts.adds += mlir::isa<mlir::hip::AddOp>(o);
    counts.muls += mlir::isa<mlir::hip::MulOp>(o);
    counts.constants += mlir::isa<mlir::hip::ConstantOp>(o);
  });
  return counts;
}

void testZeroBufferFoldsAdd() {
  std::vector<float> zeros(64 * 64, 0.0f);
  Counts c = run("add", zeros.data(), 64 * 64 * 4, "tensor<64x64xf32>", true);
  check(c.ok, "zeros: pass succeeds");
  check(c.adds == 0, "zeros: the add is dropped");
  check(c.constants == 0, "zeros: the unused carrier is erased");
}

void testLastElementNonZeroKeepsAdd() {
  std::vector<float> almost(64 * 64, 0.0f);
  almost.back() = 1.0f;
  Counts c = run("add", almost.data(), 64 * 64 * 4, "tensor<64x64xf32>", true);
  check(c.ok && c.adds == 1 && c.constants == 1,
        "one non-zero element: the add stays");
}

void testOnesBufferFoldsMul() {
  // f16 1.0 is 0x3C00.
  std::vector<uint16_t> ones(8 * 32, 0x3C00);
  Counts c = run("mul", ones.data(), 8 * 32 * 2, "tensor<8x32xf16>", true);
  check(c.ok && c.muls == 0, "f16 ones: the mul is dropped");
}

void testIntegerZerosFoldAdd() {
  std::vector<int64_t> zeros(16, 0);
  Counts c = run("add", zeros.data(), 16 * 8, "tensor<16xi64>", true);
  check(c.ok && c.adds == 0, "i64 zeros: the add is dropped");
}

void testUnreadWithoutOption() {
  std::vector<float> zeros(16, 0.0f);
  Counts c = run("add", zeros.data(), 16 * 4, "tensor<16xf32>", false);
  check(c.ok && c.adds == 1, "option off: the carrier is not read");
}

} // namespace

int main() {
  testZeroBufferFoldsAdd();
  testLastElementNonZeroKeepsAdd();
  testOnesBufferFoldsMul();
  testIntegerZerosFoldAdd();
  testUnreadWithoutOption();

  if (g_failures == 0) {
    llvm::outs() << "All hip-fold-identity-elementwise unit tests passed.\n";
    return 0;
  }
  llvm::errs() << g_failures << " check(s) failed.\n";
  return 1;
}

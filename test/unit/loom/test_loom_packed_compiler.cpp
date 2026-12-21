/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Compiles one packed matmul with the installed Loom package
// (<prefix>/share/hip-ep/loom next to this binary) and checks the image with
// the runtime's structural checks. Prints the first error and exits 1 on
// failure. Usage: test-loom-packed-compiler <processor> <storage> <format>
//                 <n> <k> <block elements> <block bytes>
//                 [<compute units> <output directory>]
// With an output directory, also writes the image (image.bin) and the host
// grid function as an LLVM-dialect module (grid.mlir, function @packed_grid)
// for the on-device test (loom_device_numerics.py).
//
// test-loom-packed-compiler check-processor <processor> [<target>...] prints
// "ok" when the package compiles for the processor, else the reason and exits
// 77 (a skip for the GPU tests); with targets, they stand in for the
// toolchain's (checkPackedProcessor).

#include "HostLaunchLowering.h"
#include "PackedCompiler.h"
#include "packed_matmul_image.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdlib>
#include <filesystem>
#include <string>

namespace {

/// Writes the image and the grid function for the on-device test.
bool writeProducts(const mlir::hip::loom::CompiledProjection &compiled,
                   const std::filesystem::path &directory) {
  std::error_code ec;
  llvm::raw_fd_ostream image((directory / "image.bin").string(), ec);
  if (ec)
    return false;
  image.write(reinterpret_cast<const char *>(compiled.image.data()),
              compiled.image.size());

  mlir::MLIRContext context;
  context.loadDialect<mlir::LLVM::LLVMDialect>();
  mlir::OpBuilder builder(&context);
  auto location = builder.getUnknownLoc();
  mlir::OwningOpRef<mlir::ModuleOp> module(mlir::ModuleOp::create(location));
  builder.setInsertionPointToStart(module->getBody());
  if (failed(mlir::hip::loom::lowerHostLaunch(compiled.host, builder, location,
                                              "packed_grid")))
    return false;
  llvm::raw_fd_ostream grid((directory / "grid.mlir").string(), ec);
  if (ec)
    return false;
  module->print(grid);
  return !image.has_error() && !grid.has_error();
}

} // namespace

int main(int argc, char **argv) {
  if (argc >= 3 && std::string(argv[1]) == "check-processor") {
    llvm::SmallVector<llvm::StringRef> targets(argv + 3, argv + argc);
    llvm::Error err =
        argc == 3 ? mlir::hip::loom::checkPackedProcessor(argv[2])
                  : mlir::hip::loom::checkPackedProcessor(argv[2], targets);
    if (err) {
      llvm::errs() << llvm::toString(std::move(err)) << "\n";
      return 77;
    }
    llvm::outs() << "ok\n";
    return 0;
  }
  if (argc != 8 && argc != 10)
    return 2;
  auto number = [&](int i) { return std::atoll(argv[i]); };
  const int64_t computeUnits = argc == 10 ? number(8) : 40;
  mlir::hip::loom::ProjectionSpec spec{
      argv[1],   argv[2],   computeUnits,
      number(3), number(4), number(5),
      number(6), number(7), number(4) * (number(5) / number(6)) * number(7)};
  auto package = mlir::hip::loom::verifiedCompilerPackage();
  if (!package) {
    llvm::errs() << llvm::toString(package.takeError()) << "\n";
    return 1;
  }
  auto compiled = mlir::hip::loom::compilePackedProjection(*package, spec);
  if (!compiled) {
    llvm::errs() << llvm::toString(compiled.takeError()) << "\n";
    return 1;
  }
  const auto *image = hip::packed::verifyImage(
      compiled->image.data(), static_cast<int64_t>(compiled->image.size()));
  if (!image || image->processor()->str() != spec.processor ||
      image->compute_units() != computeUnits || image->n() != spec.n ||
      image->k() != spec.k) {
    llvm::errs() << "compiled image fails the runtime's checks\n";
    return 1;
  }
  if (argc == 10 && !writeProducts(*compiled, argv[9])) {
    llvm::errs() << "cannot write the image or grid function\n";
    return 1;
  }
  llvm::outs() << "dispatches " << image->dispatches()->size() << " results "
               << image->result_count() << " tables " << image->tables()->size()
               << " host "
               << (compiled->host.getArray("results") ? "ok" : "missing")
               << "\n";
  return compiled->host.getArray("results") ? 0 : 1;
}

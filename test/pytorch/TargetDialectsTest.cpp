/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "TargetDialects.h"
#include "Passes.h"
#include "SourceDialects.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include <iterator>

int main(int argc, char **argv) {
  if (argc == 2 && llvm::StringRef(argv[1]) == "--capabilities") {
    auto document =
        llvm::json::parse(mlir::hip::pytorch::buildTorchCapabilityDocument());
    if (!document) {
      llvm::errs() << llvm::toString(document.takeError()) << '\n';
      return 1;
    }
    auto *root = document->getAsObject();
    if (!root || root->getInteger("schema") != 3)
      return 1;
    auto *lowered = root->getArray("lowered");
    auto *keepWhole = root->getArray("keep_whole");
    auto hash = root->getString("keep_whole_sha256");
    if (!lowered || lowered->empty() || !keepWhole || keepWhole->size() != 1 ||
        keepWhole->front().getAsString() !=
            "aten.scaled_dot_product_attention" ||
        !hash || hash->size() != 64)
      return 1;
    auto *operators = root->getArray("operators");
    const llvm::StringRef expectedOperators[] = {
        "aten._weight_norm", "aten.concat", "aten.diff",
        "aten.upsample_linear1d", "aten.upsample_linear1d.vec"};
    if (!operators || operators->size() != std::size(expectedOperators))
      return 1;
    for (auto [actual, expected] : llvm::zip(*operators, expectedOperators))
      if (actual.getAsString() != expected)
        return 1;
    llvm::StringSet<> loweredNames;
    for (const auto &op : *lowered)
      if (auto name = op.getAsString())
        loweredNames.insert(*name);
    for (llvm::StringRef required :
         {"aten.scaled_dot_product_attention", "aten.logical_xor",
          "aten.bitwise_xor.Tensor"})
      if (!loweredNames.contains(required))
        return 1;
    return 0;
  }
  if (argc < 2 || argc > 4) {
    llvm::errs() << "expected an MLIR fixture and optional diagnostic\n";
    return 1;
  }

  auto fixture = llvm::MemoryBuffer::getFile(argv[1]);
  if (!fixture) {
    llvm::errs() << argv[1] << ": " << fixture.getError().message() << '\n';
    return 1;
  }

  mlir::DialectRegistry registry;
  mlir::hip::pytorch::registerSourceDialects(registry);
  mlir::hip::pytorch::registerTargetDialects(registry);
  mlir::MLIRContext context(registry);
  llvm::SmallString<256> diagnostics;
  llvm::raw_svector_ostream messages(diagnostics);
  mlir::ScopedDiagnosticHandler handler(&context, [&](mlir::Diagnostic &diag) {
    messages << diag << '\n';
    return mlir::success();
  });

  mlir::ParserConfig config(&context);
  auto module = mlir::parseSourceString<mlir::ModuleOp>((*fixture)->getBuffer(),
                                                        config, argv[1]);
  if (argc == 4 && module) {
    context.getOrLoadDialect<mlir::hip::HipDialect>();
    for (auto function : module->getOps<mlir::func::FuncOp>())
      if (mlir::failed(function.insertArgument(
              0, mlir::hip::ContextType::get(&context), {}, function.getLoc())))
        return 1;

    mlir::PassManager pipeline(&context);
    pipeline.addPass(mlir::hip::pytorch::createConvertTorchToHipPass());
    if (mlir::succeeded(pipeline.run(*module))) {
      bool found = false;
      module->walk([&](mlir::Operation *op) {
        found |= op->getName().getStringRef() == argv[3];
      });
      if (llvm::StringRef(argv[2]) == "--lower" && found)
        return 0;
    } else if (llvm::StringRef(argv[2]) == "--reject-lowering" &&
               messages.str().contains(argv[3])) {
      return 0;
    }
  }
  if (argc == 2 && module)
    return 0;
  if (argc == 3 && !module && messages.str().contains(argv[2]))
    return 0;

  llvm::errs() << "Unexpected parse result for " << argv[1] << '\n'
               << messages.str();
  return 1;
}

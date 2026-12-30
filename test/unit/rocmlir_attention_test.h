/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Checks shared by the unit tests that take an attention from the rocMLIR
// fusion to its kernel binary.

#ifndef HIP_TEST_UNIT_ROCMLIR_ATTENTION_TEST_H
#define HIP_TEST_UNIT_ROCMLIR_ATTENTION_TEST_H

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"
#include "hip/Dialect/Hip/Transforms/Pipelines.h"
#include "hip/RocMlir/Transforms/Passes.h"
#include "hip/RocMlir/Transforms/Pipelines.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <functional>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const llvm::Twine &what) {
  if (cond) {
    llvm::outs() << "[ OK ] " << what << "\n";
    return;
  }
  llvm::errs() << "[FAIL] " << what << "\n";
  ++g_failures;
}

struct Counts {
  int dispatches = 0;
  int dispatchesWithBinary = 0;
  int kernels = 0;
};

Counts count(mlir::ModuleOp module) {
  Counts counts;
  module.walk([&](mlir::Operation *op) {
    if (auto dispatch = llvm::dyn_cast<mlir::hip::RocMlirOp>(op)) {
      ++counts.dispatches;
      if (!dispatch.getKernelBinary().empty())
        ++counts.dispatchesWithBinary;
    }
    if (auto func = llvm::dyn_cast<mlir::func::FuncOp>(op))
      if (func->hasAttr("rock.kernel"))
        ++counts.kernels;
  });
  return counts;
}

unsigned countOps(mlir::Operation *root, llvm::StringRef name) {
  unsigned count = 0;
  root->walk([&](mlir::Operation *op) {
    if (op->getName().getStringRef() == name)
      ++count;
  });
  return count;
}

// Whether the function `kernel` is what convert-hip-to-tosa leaves of an
// attention kernel: no hip op, no rock op, and one tosa.custom op, which is
// the attention.
bool isTosaAttentionKernel(mlir::Operation *kernel) {
  bool pure = true;
  kernel->walk([&](mlir::Operation *op) {
    llvm::StringRef dialect = op->getName().getDialectNamespace();
    pure &= dialect != "hip" && dialect != "rock";
  });
  return pure && countOps(kernel, "tosa.custom") == 1;
}

// What main_graph returns, as text that does not depend on SSA names or on
// the order of independent ops: each value is its main_graph argument, or
// the operation that defines it with its attributes, operands and type. Two
// graphs with equal text compute their results with the same ops.
std::string printGraph(mlir::ModuleOp module) {
  auto main = module.lookupSymbol<mlir::func::FuncOp>("main_graph");
  if (!main)
    return "";
  llvm::DenseMap<mlir::Value, std::string> printed;
  std::function<const std::string &(mlir::Value)> print =
      [&](mlir::Value value) -> const std::string & {
    auto found = printed.find(value);
    if (found != printed.end())
      return found->second;
    std::string text;
    llvm::raw_string_ostream os(text);
    if (auto argument = llvm::dyn_cast<mlir::BlockArgument>(value)) {
      os << "arg" << argument.getArgNumber();
    } else {
      mlir::Operation *op = value.getDefiningOp();
      os << op->getName() << op->getAttrDictionary() << "(";
      for (mlir::Value operand : op->getOperands())
        os << print(operand) << ", ";
      os << ") -> " << value.getType();
    }
    return printed[value] = text;
  };
  std::string text;
  for (mlir::Value result :
       main.getBody().front().getTerminator()->getOperands())
    text += print(result) + "\n";
  return text;
}

mlir::OwningOpRef<mlir::ModuleOp> fuse(mlir::MLIRContext &context,
                                       llvm::StringRef text, bool attention) {
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(text, &context);
  if (!module)
    return nullptr;
  mlir::hip::FuseRocMlirAnchorPassOptions options;
  options.arch = "gfx1151";
  options.attention = attention;
  mlir::PassManager pm(&context);
  mlir::hip::addRocMlirFusionPasses(pm, options);
  if (mlir::failed(pm.run(*module)))
    return nullptr;
  return module;
}

/// The embed stamps a binary on each dispatch. A comparison of the ops of two
/// graphs drops it.
void dropBinaries(mlir::ModuleOp module) {
  module.walk([](mlir::hip::RocMlirOp dispatch) {
    for (const char *attribute : {"kernel_binary", "grid_size", "block_size"})
      dispatch->removeAttr(attribute);
  });
}

/// Whether the `attribute = [...]` list of the high-level IR holds exactly
/// `expected`, in any order.
bool holdsFusions(llvm::StringRef ir, llvm::StringRef attribute,
                  std::vector<const char *> expected) {
  std::vector<std::string> found;
  size_t at = ir.find((attribute + " = [").str());
  if (at != llvm::StringRef::npos) {
    llvm::StringRef list = ir.substr(at).split('[').second.split(']').first;
    llvm::SmallVector<llvm::StringRef> names;
    list.split(names, ',', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
    for (llvm::StringRef name : names)
      found.push_back(name.trim(" \"").str());
  }
  std::vector<std::string> wanted(expected.begin(), expected.end());
  std::sort(found.begin(), found.end());
  std::sort(wanted.begin(), wanted.end());
  if (found != wanted)
    llvm::errs() << attribute << " holds [" << llvm::join(found, ", ") << "]\n";
  return found == wanted;
}

} // namespace

#endif // HIP_TEST_UNIT_ROCMLIR_ATTENTION_TEST_H

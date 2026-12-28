/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// Lowers host launch graphs (the launch.json hip-loom-prepare exports) to
// LLVM-dialect functions, JIT-compiles them, and checks the results they
// compute: grid words for several row counts, the i1 boolean operations, and
// the graphs the lowering must refuse.
#include "HostLaunchLowering.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

namespace {

// The host launch function's C ABI (HostLaunchLowering.h).
using HostLaunch = int32_t (*)(const int64_t *, size_t, uint64_t *, size_t);

// A lowered and JIT-compiled host launch graph.
struct Compiled {
  mlir::MLIRContext context;
  std::unique_ptr<mlir::ExecutionEngine> engine;
  HostLaunch function = nullptr;
};

llvm::json::Object parseGraph(const std::string &text) {
  auto parsed = llvm::json::parse(text);
  if (!parsed || !parsed->getAsObject()) {
    llvm::consumeError(parsed.takeError());
    llvm::errs() << "test graph is not a JSON object\n";
    std::exit(1);
  }
  return std::move(*parsed->getAsObject());
}

// Lowers |text| to function @grid. Returns false when the lowering refuses
// it; with |quiet|, without printing the expected diagnostic. With |compiled|,
// also JIT-compiles the function.
bool lower(const std::string &text, bool quiet, Compiled *compiled) {
  auto graph = parseGraph(text);
  Compiled local;
  Compiled &target = compiled ? *compiled : local;
  mlir::MLIRContext &context = target.context;
  context.loadDialect<mlir::LLVM::LLVMDialect>();
  mlir::registerBuiltinDialectTranslation(context);
  mlir::registerLLVMDialectTranslation(context);
  mlir::OpBuilder builder(&context);
  auto location = builder.getUnknownLoc();
  mlir::OwningOpRef<mlir::ModuleOp> module(mlir::ModuleOp::create(location));
  builder.setInsertionPointToStart(module->getBody());
  std::optional<mlir::ScopedDiagnosticHandler> silence;
  if (quiet)
    silence.emplace(&context,
                    [](mlir::Diagnostic &) { return mlir::success(); });
  if (failed(
          mlir::hip::loom::lowerHostLaunch(graph, builder, location, "grid")))
    return false;
  if (!compiled)
    return true;
  auto engine = mlir::ExecutionEngine::create(*module);
  if (!engine) {
    llvm::errs() << "JIT compilation failed: "
                 << llvm::toString(engine.takeError()) << "\n";
    std::exit(1);
  }
  target.engine = std::move(*engine);
  auto symbol = target.engine->lookup("grid");
  if (!symbol) {
    llvm::errs() << "no @grid: " << llvm::toString(symbol.takeError()) << "\n";
    std::exit(1);
  }
  target.function = reinterpret_cast<HostLaunch>(*symbol);
  return true;
}

// Two dispatches, as hip-loom-prepare exports them for a packed matmul: a row
// kernel for M < 16 with grid (64, M, 1), otherwise a matrix kernel with grid
// (ceil(M / 64), 4, 1). The unselected dispatch gets an empty grid. M must be
// in [1, 2^31 - 1].
constexpr const char *kTwoDispatchGrid = R"({"schema_version":1,
  "semantics":"bounded-index64","inputs":["index"],
  "predicates":[{"kind":"range","arguments":[{"value":0},{"constant":1},
                                              {"constant":2147483647}]}],
  "operations":[
  {"op":"constant","operands":[],"results":["index"],"value":16},
  {"op":"cmp","operands":[0,1],"results":["i1"],"comparison":"ult"},
  {"op":"constant","operands":[],"results":["index"],"value":0},
  {"op":"select","operands":[2,0,3],"results":["index"]},
  {"op":"select","operands":[2,3,0],"results":["index"]},
  {"op":"constant","operands":[],"results":["index"],"value":63},
  {"op":"add","operands":[5,6],"results":["index"]},
  {"op":"constant","operands":[],"results":["index"],"value":6},
  {"op":"shrui","operands":[7,8],"results":["index"]},
  {"op":"constant","operands":[],"results":["index"],"value":64},
  {"op":"constant","operands":[],"results":["index"],"value":1},
  {"op":"constant","operands":[],"results":["index"],"value":4}],
  "results":[10,4,11,9,12,11]})";

std::array<uint64_t, 6> expectedGrid(uint64_t m) {
  if (m < 16)
    return {64, m, 1, 0, 4, 1};
  return {64, 0, 1, (m + 63) / 64, 4, 1};
}

bool checkGrid() {
  Compiled compiled;
  if (!lower(kTwoDispatchGrid, /*quiet=*/false, &compiled)) {
    llvm::errs() << "the two-dispatch grid was rejected\n";
    return false;
  }
  for (int64_t m : {1, 2, 15, 16, 17, 64, 65, 1000, 70000, 2147483647}) {
    std::array<uint64_t, 6> words{};
    const int32_t status = compiled.function(&m, 1, words.data(), words.size());
    if (status != 0 || words != expectedGrid(static_cast<uint64_t>(m))) {
      llvm::errs() << "grid for M = " << m << " is wrong (status " << status
                   << "):";
      for (uint64_t word : words)
        llvm::errs() << " " << word;
      llvm::errs() << "\n";
      return false;
    }
  }
  // Inputs outside the range predicate are refused and leave the results.
  for (int64_t m : {int64_t(0), int64_t(-1), int64_t(2147483648)}) {
    std::array<uint64_t, 6> words;
    words.fill(7);
    const int32_t status = compiled.function(&m, 1, words.data(), words.size());
    for (uint64_t word : words)
      if (status == 0 || word != 7) {
        llvm::errs() << "M = " << m << " was not refused cleanly\n";
        return false;
      }
  }
  return true;
}

// Two index inputs a and b; values 2 and 3 are a < b and a <= b. |logic| is
// appended as value 4 and selected to an index result 1 or 0.
std::string booleanGraph(llvm::StringRef logic) {
  return (llvm::Twine(R"({"schema_version":1,"semantics":"bounded-index64",
  "inputs":["index","index"],"predicates":[],"operations":[
  {"op":"cmp","operands":[0,1],"results":["i1"],"comparison":"slt"},
  {"op":"cmp","operands":[0,1],"results":["i1"],"comparison":"sle"},)") +
          logic + R"(,
  {"op":"constant","operands":[],"results":["index"],"value":1},
  {"op":"constant","operands":[],"results":["index"],"value":0},
  {"op":"select","operands":[4,5,6],"results":["index"]}],
  "results":[7]})")
      .str();
}

// |name| applied to (a < b, a <= b) for (a, b) = (1, 2), (2, 2) and (3, 2),
// whose operand pairs are (1, 1), (0, 1) and (0, 0).
bool checkBoolean(llvm::StringRef name, std::array<uint64_t, 3> expected) {
  Compiled compiled;
  auto logic = (llvm::Twine(R"({"op":")") + name +
                R"(","operands":[2,3],"results":["i1"]})")
                   .str();
  if (!lower(booleanGraph(logic), /*quiet=*/false, &compiled)) {
    llvm::errs() << "i1 " << name << " was rejected\n";
    return false;
  }
  const std::array<std::array<int64_t, 2>, 3> inputs{{{1, 2}, {2, 2}, {3, 2}}};
  for (size_t i = 0; i < inputs.size(); ++i) {
    uint64_t result = 99;
    if (compiled.function(inputs[i].data(), 2, &result, 1) != 0 ||
        result != expected[i]) {
      llvm::errs() << "i1 " << name << " of case " << i << " gave " << result
                   << ", expected " << expected[i] << "\n";
      return false;
    }
  }
  return true;
}

bool expectRejected(llvm::StringRef what, llvm::StringRef logic) {
  if (lower(booleanGraph(logic.str()), /*quiet=*/true, nullptr)) {
    llvm::errs() << what << " was accepted\n";
    return false;
  }
  return true;
}

} // namespace

int main() {
  llvm::InitializeNativeTarget();
  llvm::InitializeNativeTargetAsmPrinter();
  bool ok =
      checkGrid() && checkBoolean("andi", {1, 0, 0}) &&
      checkBoolean("ori", {1, 1, 0}) && checkBoolean("xori", {0, 1, 0}) &&
      // Index ori/xori are not part of the vocabulary.
      expectRejected("index ori",
                     R"({"op":"ori","operands":[0,1],"results":["index"]})") &&
      expectRejected("index xori",
                     R"({"op":"xori","operands":[0,1],"results":["index"]})") &&
      // An i1 result needs i1 inputs.
      expectRejected("i1 andi of index inputs",
                     R"({"op":"andi","operands":[0,1],"results":["i1"]})") &&
      expectRejected("i1 ori of mixed inputs",
                     R"({"op":"ori","operands":[2,0],"results":["i1"]})");
  if (!ok)
    return 1;
  llvm::outs() << "host launch lowering: ok\n";
  return 0;
}

/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Unit test for the constant-exponent rule (classifyConstPow / emitConstPow in
// HipConversionUtils): one case per exponent class, checking the emitted HIP
// op sequence. Plain main() (no GTest), like the other MLIR-side unit tests.

#include "hip/Conversion/HipConversionUtils.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include <cmath>
#include <string>

using namespace mlir;
using hip::ConstPowKind;

static int failures = 0;

static void check(bool cond, const std::string &what) {
  if (!cond) {
    llvm::errs() << "FAIL: " << what << "\n";
    ++failures;
  }
}

/// Emit x^exponent into a fresh function and return the names of the HIP ops
/// emitted, in order (tensor.empty / tensor.dim are skipped). Returns false in
/// \p ok when emitConstPow fails.
static std::string emit(MLIRContext &ctx, RankedTensorType type,
                        double exponent, bool &ok, bool &identity) {
  OpBuilder b(&ctx);
  Location loc = b.getUnknownLoc();
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  b.setInsertionPointToEnd(module->getBody());
  auto fn = func::FuncOp::create(
      b, loc, "f",
      b.getFunctionType({hip::ContextType::get(&ctx), type}, {type}));
  Block *entry = fn.addEntryBlock();
  b.setInsertionPointToEnd(entry);
  Value x = entry->getArgument(1);

  FailureOr<Value> result =
      hip::emitConstPow(b, loc, entry->getArgument(0), x, exponent, type);
  ok = succeeded(result);
  if (!ok)
    return "";
  identity = *result == x;
  func::ReturnOp::create(b, loc, *result);

  std::string names;
  for (Operation &op : entry->without_terminator()) {
    if (isa<tensor::EmptyOp, tensor::DimOp, arith::ConstantOp>(op))
      continue;
    if (!names.empty())
      names += ",";
    names += op.getName().getStringRef().str();
  }
  return names;
}

int main() {
  MLIRContext ctx;
  ctx.loadDialect<hip::HipDialect, func::FuncDialect, tensor::TensorDialect,
                  arith::ArithDialect>();
  auto type = RankedTensorType::get({4, 8}, Float32Type::get(&ctx));
  auto dynType =
      RankedTensorType::get({ShapedType::kDynamic, 8}, Float32Type::get(&ctx));

  struct Case {
    double exponent;
    ConstPowKind kind;
    const char *ops;
  } cases[] = {
      {1.0, ConstPowKind::Identity, ""},
      {2.0, ConstPowKind::MulChain, "hip.mul"},
      {3.0, ConstPowKind::MulChain, "hip.mul,hip.mul"},
      {16.0, ConstPowKind::MulChain,
       "hip.mul,hip.mul,hip.mul,hip.mul,hip.mul,hip.mul,hip.mul,hip.mul,"
       "hip.mul,hip.mul,hip.mul,hip.mul,hip.mul,hip.mul,hip.mul"},
      {0.5, ConstPowKind::Sqrt, "hip.sqrt"},
      {-1.0, ConstPowKind::Reciprocal, "hip.reciprocal"},
      {-0.5, ConstPowKind::RsqrtChain, "hip.sqrt,hip.reciprocal"},
      {-2.0, ConstPowKind::NegMulChain, "hip.mul,hip.reciprocal"},
      {-3.0, ConstPowKind::NegMulChain, "hip.mul,hip.mul,hip.reciprocal"},
      {17.0, ConstPowKind::Pow, "hip.pow"},
      {-17.0, ConstPowKind::Pow, "hip.pow"},
      {0.25, ConstPowKind::Pow, "hip.pow"},
      {0.0, ConstPowKind::Pow, "hip.pow"},
      {2.5, ConstPowKind::Pow, "hip.pow"},
  };
  for (const Case &c : cases) {
    std::string label = "exponent " + std::to_string(c.exponent);
    auto kind = hip::classifyConstPow(c.exponent);
    check(kind && *kind == c.kind, label + ": kind");
    bool ok = false, identity = false;
    std::string ops = emit(ctx, type, c.exponent, ok, identity);
    check(ok, label + ": emit succeeds");
    check(ops == c.ops, label + ": ops '" + ops + "' != '" + c.ops + "'");
    check(identity == (c.kind == ConstPowKind::Identity),
          label + ": identity returns x");
  }

  // Dynamic extents still emit; non-finite exponents are rejected.
  bool ok = false, identity = false;
  check(emit(ctx, dynType, 2.0, ok, identity) == "hip.mul" && ok,
        "dynamic shape: hip.mul");
  for (double bad : {std::nan(""), HUGE_VAL, -HUGE_VAL}) {
    emit(ctx, type, bad, ok, identity);
    check(!ok && !hip::classifyConstPow(bad), "non-finite exponent rejected");
  }

  if (failures) {
    llvm::errs() << failures << " failure(s)\n";
    return 1;
  }
  llvm::outs() << "PASS\n";
  return 0;
}

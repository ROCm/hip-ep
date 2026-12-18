/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

/// \file
/// Turns torch.export's shape-symbol ops into facts the conversion can use.

#include "Conversion/TorchToHip/Patterns.h"
#include "Conversion/TorchToHip/TorchShape.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinOps.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

/// torch.bind_symbolic_shape of a function argument ->
/// hip::pytorch::kSymbolicShapeArgAttr. The symbols are renumbered to the
/// function's torch.symbolic_int ops, so one symbol is one AffineSymbolExpr
/// everywhere. A binding whose symbols are not torch.symbolic_int results, or
/// whose rank does not match, is dropped: fewer facts, never a wrong one.
/// Bindings of op results are dropped too: the proofs trace a result back to
/// the arguments it is computed from.
void attachFunctionSymbols(func::FuncOp func) {
  DenseMap<Value, unsigned> symbols;
  func.walk([&](Torch::SymbolicIntOp op) {
    symbols.try_emplace(op.getResult(), symbols.size());
  });
  auto numSymbols = static_cast<unsigned>(symbols.size());
  SmallVector<Torch::BindSymbolicShapeOp> bindings;
  func.walk([&](Torch::BindSymbolicShapeOp op) { bindings.push_back(op); });
  MLIRContext *context = func.getContext();
  for (Torch::BindSymbolicShapeOp op : bindings) {
    AffineMap shape = op.getShapeExpressions().getValue();
    auto type = dyn_cast<Torch::ValueTensorType>(op.getOperand().getType());
    SmallVector<AffineExpr> renumbered;
    for (Value symbol : op.getShapeSymbols()) {
      auto it = symbols.find(symbol);
      if (it == symbols.end())
        break;
      renumbered.push_back(getAffineSymbolExpr(it->second, context));
    }
    if (!type || !type.hasSizes() || shape.getNumDims() != 0 ||
        renumbered.size() != shape.getNumSymbols() ||
        static_cast<int64_t>(type.getSizes().size()) !=
            static_cast<int64_t>(shape.getNumResults()))
      continue;
    auto argument = dyn_cast<BlockArgument>(op.getOperand());
    if (!argument || argument.getOwner() != &func.getBody().front() ||
        func.getArgAttr(argument.getArgNumber(),
                        hip::pytorch::kSymbolicShapeArgAttr))
      continue;
    func.setArgAttr(argument.getArgNumber(),
                    hip::pytorch::kSymbolicShapeArgAttr,
                    AffineMapAttr::get(shape.replaceDimsAndSymbols(
                        {}, renumbered, 0, numSymbols)));
  }
  for (Torch::BindSymbolicShapeOp op : bindings)
    op->erase();
  // The symbolic ints have no uses left; the Torch dialect is illegal, so
  // they must not survive into the conversion.
  SmallVector<Torch::SymbolicIntOp> unused;
  func.walk([&](Torch::SymbolicIntOp op) {
    if (op->use_empty())
      unused.push_back(op);
  });
  for (Torch::SymbolicIntOp op : unused)
    op->erase();
}

} // namespace

void hip::pytorch::attachSymbolicShapes(ModuleOp module) {
  module.walk([](func::FuncOp func) {
    if (func.isExternal())
      return;
    attachFunctionSymbols(func);
  });
  // torch.export guards data-dependent sizes with runtime asserts. They
  // restate input constraints that the runtime checks before every run.
  SmallVector<Torch::RuntimeAssertOp> asserts;
  module.walk([&](Torch::RuntimeAssertOp op) { asserts.push_back(op); });
  for (Torch::RuntimeAssertOp op : asserts)
    op->erase();
}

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
#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <limits>
#include <optional>

using namespace mlir;
namespace Torch = mlir::torch::Torch;

namespace {

using SymbolIndex = DenseMap<Value, unsigned>;

SymbolIndex indexSymbols(func::FuncOp func) {
  SymbolIndex symbols;
  func.walk([&](Torch::SymbolicIntOp op) {
    symbols.try_emplace(op.getResult(), symbols.size());
  });
  return symbols;
}

/// The shape of a torch.bind_symbolic_shape with its symbols renumbered to the
/// function's torch.symbolic_int ops, so one symbol is one AffineSymbolExpr
/// everywhere. A binding whose symbols are not torch.symbolic_int results, or
/// whose rank does not match, has no shape: fewer facts, never a wrong one.
std::optional<AffineMap> bindingShape(Torch::BindSymbolicShapeOp op,
                                      const SymbolIndex &symbols) {
  MLIRContext *context = op.getContext();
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
    return std::nullopt;
  return shape.replaceDimsAndSymbols({}, renumbered, 0,
                                     static_cast<unsigned>(symbols.size()));
}

/// torch.bind_symbolic_shape of a function argument ->
/// hip::pytorch::kSymbolicShapeArgAttr. Bindings of op results are dropped:
/// the proofs trace a result back to the arguments it is computed from.
void attachFunctionSymbols(func::FuncOp func) {
  SymbolIndex symbols = indexSymbols(func);
  SmallVector<Torch::BindSymbolicShapeOp> bindings;
  func.walk([&](Torch::BindSymbolicShapeOp op) { bindings.push_back(op); });
  for (Torch::BindSymbolicShapeOp op : bindings) {
    auto shape = bindingShape(op, symbols);
    auto argument = dyn_cast<BlockArgument>(op.getOperand());
    if (!shape || !argument || argument.getOwner() != &func.getBody().front() ||
        func.getArgAttr(argument.getArgNumber(),
                        hip::pytorch::kSymbolicShapeArgAttr))
      continue;
    func.setArgAttr(argument.getArgNumber(),
                    hip::pytorch::kSymbolicShapeArgAttr,
                    AffineMapAttr::get(*shape));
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

hip::pytorch::SymbolicSignature
hip::pytorch::collectSymbolicSignature(func::FuncOp func,
                                       unsigned firstTensorArg) {
  SymbolicSignature signature;
  if (func.isExternal())
    return signature;
  SymbolIndex symbols = indexSymbols(func);
  signature.symbols.resize(symbols.size());
  for (auto [value, index] : symbols) {
    auto op = cast<Torch::SymbolicIntOp>(value.getDefiningOp());
    constexpr uint64_t limit = std::numeric_limits<int64_t>::max();
    signature.symbols[index] = {
        op.getSymbolName().str(),
        static_cast<int64_t>(std::min<uint64_t>(op.getMinVal(), limit)),
        static_cast<int64_t>(std::min<uint64_t>(op.getMaxVal(), limit))};
  }
  signature.inputs.resize(func.getNumArguments() - firstTensorArg);
  func.walk([&](Torch::BindSymbolicShapeOp op) {
    auto argument = dyn_cast<BlockArgument>(op.getOperand());
    if (!argument || argument.getOwner() != &func.getBody().front() ||
        argument.getArgNumber() < firstTensorArg)
      return;
    auto &slot = signature.inputs[argument.getArgNumber() - firstTensorArg];
    if (auto shape = bindingShape(op, symbols); shape && !slot)
      slot = *shape;
  });
  signature.outputs.resize(func.getNumResults());
  func.walk([&](func::ReturnOp ret) {
    for (auto [index, operand] : llvm::enumerate(ret.getOperands()))
      for (Operation *user : operand.getUsers())
        if (auto op = dyn_cast<Torch::BindSymbolicShapeOp>(user))
          if (auto shape = bindingShape(op, symbols);
              shape && !signature.outputs[index])
            signature.outputs[index] = *shape;
  });
  return signature;
}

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

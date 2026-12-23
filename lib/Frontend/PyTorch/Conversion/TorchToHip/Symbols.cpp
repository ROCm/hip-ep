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
#include "llvm/Support/CheckedArithmetic.h"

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

//===----------------------------------------------------------------------===//
// Runtime assertions
//===----------------------------------------------------------------------===//

struct Interval {
  int64_t lo, hi;
};

/// Bounds the value of an assertion's condition over every size the export
/// admits: each shape symbol ranges over its [min_val, max_val], and sizes,
/// sums, differences, products and comparisons of them are evaluated with
/// interval arithmetic. A condition that cannot be bounded has no interval;
/// nothing is assumed about it. Correlations between symbols are ignored, so
/// the bounds are sound but may be loose.
class AssertionProver {
public:
  /// Whether `condition` (a bool, or an int read as nonzero) holds for every
  /// admitted size.
  bool provesTrue(Value condition) {
    std::optional<Interval> value = evaluate(condition, 0);
    return value && (value->lo > 0 || value->hi < 0);
  }

private:
  static constexpr unsigned kMaxDepth = 32;

  static Interval truth(bool known, bool value) {
    return known ? Interval{value, value} : Interval{0, 1};
  }

  std::optional<Interval> evaluate(Value value, unsigned depth) {
    if (depth > kMaxDepth)
      return std::nullopt;
    int64_t constant;
    bool flag;
    if (matchPattern(value, Torch::m_TorchConstantInt(&constant)))
      return Interval{constant, constant};
    if (matchPattern(value, Torch::m_TorchConstantBool(&flag)))
      return Interval{flag, flag};
    Operation *op = value.getDefiningOp();
    if (!op)
      return std::nullopt;
    if (auto symbol = dyn_cast<Torch::SymbolicIntOp>(op)) {
      constexpr uint64_t limit = std::numeric_limits<int64_t>::max();
      return Interval{
          static_cast<int64_t>(std::min<uint64_t>(symbol.getMinVal(), limit)),
          static_cast<int64_t>(std::min<uint64_t>(symbol.getMaxVal(), limit))};
    }
    if (auto size = dyn_cast<Torch::AtenSizeIntOp>(op)) {
      std::optional<int64_t> dim;
      if (int64_t index;
          matchPattern(size.getDim(), Torch::m_TorchConstantInt(&index)))
        dim = index;
      return dim ? sizeOf(size.getSelf(), *dim, depth) : std::nullopt;
    }
    if (isa<Torch::AtenIntBoolOp>(op))
      return evaluate(op->getOperand(0), depth + 1);
    if (isa<Torch::AtenBoolIntOp>(op)) {
      auto operand = evaluate(op->getOperand(0), depth + 1);
      if (!operand)
        return std::nullopt;
      const bool nonzero = operand->lo > 0 || operand->hi < 0;
      return truth(nonzero || (operand->lo == 0 && operand->hi == 0), nonzero);
    }
    if (op->getNumOperands() != 2)
      return std::nullopt;
    auto lhs = evaluate(op->getOperand(0), depth + 1);
    auto rhs = evaluate(op->getOperand(1), depth + 1);
    if (!lhs || !rhs)
      return std::nullopt;
    if (isa<Torch::AtenAddIntOp>(op))
      return add(*lhs, *rhs);
    if (isa<Torch::AtenSubIntOp>(op)) {
      auto lo = llvm::checkedSub<int64_t>(lhs->lo, rhs->hi);
      auto hi = llvm::checkedSub<int64_t>(lhs->hi, rhs->lo);
      return lo && hi ? std::optional<Interval>(Interval{*lo, *hi})
                      : std::nullopt;
    }
    if (isa<Torch::AtenMulIntOp>(op))
      return multiply(*lhs, *rhs);
    if (isa<Torch::AtenGeIntOp>(op))
      return truth(lhs->lo >= rhs->hi || lhs->hi < rhs->lo, lhs->lo >= rhs->hi);
    if (isa<Torch::AtenGtIntOp>(op))
      return truth(lhs->lo > rhs->hi || lhs->hi <= rhs->lo, lhs->lo > rhs->hi);
    if (isa<Torch::AtenLeIntOp>(op))
      return truth(lhs->hi <= rhs->lo || lhs->lo > rhs->hi, lhs->hi <= rhs->lo);
    if (isa<Torch::AtenLtIntOp>(op))
      return truth(lhs->hi < rhs->lo || lhs->lo >= rhs->hi, lhs->hi < rhs->lo);
    if (isa<Torch::AtenEqIntOp, Torch::AtenNeIntOp>(op)) {
      const bool disjoint = lhs->hi < rhs->lo || rhs->hi < lhs->lo;
      const bool same =
          lhs->lo == lhs->hi && rhs->lo == rhs->hi && lhs->lo == rhs->lo;
      const bool equal = same;
      const bool known = disjoint || same;
      return isa<Torch::AtenEqIntOp>(op) ? truth(known, equal)
                                         : truth(known, !equal);
    }
    if (isa<Torch::Aten__And__BoolOp>(op)) {
      const bool bothTrue = lhs->lo > 0 && rhs->lo > 0;
      const bool anyFalse = lhs->hi <= 0 || rhs->hi <= 0;
      return truth(bothTrue || anyFalse, bothTrue);
    }
    return std::nullopt;
  }

  static std::optional<Interval> add(Interval lhs, Interval rhs) {
    auto low = llvm::checkedAdd<int64_t>(lhs.lo, rhs.lo);
    auto high = llvm::checkedAdd<int64_t>(lhs.hi, rhs.hi);
    return low && high ? std::optional<Interval>(Interval{*low, *high})
                       : std::nullopt;
  }

  static std::optional<Interval> multiply(Interval lhs, Interval rhs) {
    std::optional<Interval> result;
    for (int64_t a : {lhs.lo, lhs.hi})
      for (int64_t b : {rhs.lo, rhs.hi}) {
        auto product = llvm::checkedMul<int64_t>(a, b);
        if (!product)
          return std::nullopt;
        result = result ? Interval{std::min(result->lo, *product),
                                   std::max(result->hi, *product)}
                        : Interval{*product, *product};
      }
    return result;
  }

  /// Dimension `dim` of a tensor: its static size, or the expression the
  /// export bound it to.
  std::optional<Interval> sizeOf(Value tensor, int64_t dim, unsigned depth) {
    auto type = dyn_cast<Torch::ValueTensorType>(tensor.getType());
    if (!type || !type.hasSizes())
      return std::nullopt;
    const int64_t rank = type.getSizes().size();
    if (dim < 0)
      dim += rank;
    if (dim < 0 || dim >= rank)
      return std::nullopt;
    if (type.getSizes()[dim] != Torch::kUnknownSize)
      return Interval{type.getSizes()[dim], type.getSizes()[dim]};
    for (Operation *user : tensor.getUsers()) {
      auto binding = dyn_cast<Torch::BindSymbolicShapeOp>(user);
      if (!binding || binding.getOperand() != tensor)
        continue;
      AffineMap shape = binding.getShapeExpressions().getValue();
      if (shape.getNumDims() != 0 ||
          static_cast<int64_t>(shape.getNumResults()) != rank)
        continue;
      SmallVector<Interval> symbols;
      for (Value symbol : binding.getShapeSymbols()) {
        auto bounds = evaluate(symbol, depth + 1);
        if (!bounds)
          return std::nullopt;
        symbols.push_back(*bounds);
      }
      return affine(shape.getResult(dim), symbols);
    }
    return std::nullopt;
  }

  static std::optional<Interval> affine(AffineExpr expr,
                                        ArrayRef<Interval> symbols) {
    switch (expr.getKind()) {
    case AffineExprKind::Constant: {
      int64_t value = cast<AffineConstantExpr>(expr).getValue();
      return Interval{value, value};
    }
    case AffineExprKind::SymbolId: {
      unsigned position = cast<AffineSymbolExpr>(expr).getPosition();
      if (position >= symbols.size())
        return std::nullopt;
      return symbols[position];
    }
    case AffineExprKind::Add:
    case AffineExprKind::Mul: {
      auto binary = cast<AffineBinaryOpExpr>(expr);
      auto lhs = affine(binary.getLHS(), symbols);
      auto rhs = affine(binary.getRHS(), symbols);
      if (!lhs || !rhs)
        return std::nullopt;
      if (expr.getKind() == AffineExprKind::Mul)
        return multiply(*lhs, *rhs);
      return add(*lhs, *rhs);
    }
    default:
      return std::nullopt;
    }
  }
};

/// Erases the scalar arithmetic and comparisons that only fed an erased
/// assertion; nothing else would lower them.
void eraseDeadCondition(Value condition) {
  SmallVector<Value> worklist{condition};
  while (!worklist.empty()) {
    Operation *op = worklist.pop_back_val().getDefiningOp();
    if (!op || !op->use_empty() ||
        !isa<Torch::AtenSizeIntOp, Torch::AtenAddIntOp, Torch::AtenSubIntOp,
             Torch::AtenMulIntOp, Torch::AtenGeIntOp, Torch::AtenGtIntOp,
             Torch::AtenLeIntOp, Torch::AtenLtIntOp, Torch::AtenEqIntOp,
             Torch::AtenNeIntOp, Torch::Aten__And__BoolOp, Torch::AtenIntBoolOp,
             Torch::AtenBoolIntOp>(op))
      continue;
    for (Value operand : op->getOperands())
      if (!llvm::is_contained(worklist, operand))
        worklist.push_back(operand);
    op->erase();
  }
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

LogicalResult hip::pytorch::attachSymbolicShapes(ModuleOp module) {
  // torch.export guards sizes with runtime asserts. The runtime checks the
  // input constraints (ranges and shared symbols) before every run, so an
  // assert that holds for every admitted size is redundant. Anything else is
  // a guard nothing would enforce: reject the graph instead of dropping it.
  // This runs while the bindings and symbols its conditions read still exist.
  AssertionProver prover;
  SmallVector<std::pair<Operation *, Value>> redundant;
  bool failed = false;
  bool flag;
  int64_t integer;
  module.walk([&](Operation *op) {
    Value condition;
    if (auto assertion = dyn_cast<Torch::RuntimeAssertOp>(op))
      condition = assertion.getCondition();
    else if (auto scalar = dyn_cast<Torch::Aten_AssertScalarOp>(op))
      condition = scalar.getSelf();
    else
      return;
    if (prover.provesTrue(condition)) {
      redundant.emplace_back(op, condition);
      return;
    }
    // A constant assertion is the scalar-assert pattern's to fold or report.
    if (isa<Torch::Aten_AssertScalarOp>(op) &&
        (matchPattern(condition, Torch::m_TorchConstantBool(&flag)) ||
         matchPattern(condition, Torch::m_TorchConstantInt(&integer))))
      return;
    op->emitError("cannot prove this assertion holds for every size the "
                  "export admits; hip-ep checks only the exported input "
                  "constraints");
    failed = true;
  });
  if (failed)
    return failure();
  for (auto [op, condition] : redundant) {
    op->erase();
    eraseDeadCondition(condition);
  }
  module.walk([](func::FuncOp func) {
    if (func.isExternal())
      return;
    attachFunctionSymbols(func);
  });
  return success();
}

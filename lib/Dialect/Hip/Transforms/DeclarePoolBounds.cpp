/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- DeclarePoolBounds.cpp - declare pool sizes at function entry -------===//
//
// A pool whose size depends on a value read back from the device is acquired
// in the middle of the graph. When that value is clamped by a dimension of a
// graph input, the pool size still has an upper bound at function entry:
//
//   %n = hip.readback_scalar(%ctx, %count : memref<i64>) -> i64
//   %i = arith.index_cast %n : i64 to index
//   %m = arith.minsi %i, %len : index        // %len = memref.dim %arg, ...
//   %s = arith.muli %m, %c4096 : index       // needs %m >= 0
//   %p = hip.get_pool(%ctx, %s) {domain_id = 1 : i64} : memref<?xi8>
//
// The pass walks each size's pure producers in block order, derives an upper
// bound for every value from its operands' bounds, and emits
// hip.declare_pool at entry for the pools that have one. Size arithmetic is
// assumed not to overflow.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/TypeSwitch.h"

namespace mlir {
namespace hip {

#define GEN_PASS_DEF_DECLAREPOOLBOUNDSPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

struct Bound {
  // Available at function entry; null when no upper bound is known.
  Value upper;
  // `upper` equals the value rather than only bounding it.
  bool exact = false;
  bool nonNegative = false;
};

class BoundAnalysis {
public:
  explicit BoundAnalysis(Block &entry) : builder(&entry, entry.begin()) {
    for (BlockArgument arg : entry.getArguments()) {
      bounds[arg] = {arg, /*exact=*/true, /*nonNegative=*/false};
    }
  }

  // Operands must have been visited before their users.
  void visit(Operation &op) {
    const bool nonNegative = isNonNegative(op);
    if (llvm::all_of(op.getOperands(),
                     [&](Value v) { return bounds.lookup(v).exact; })) {
      IRMapping mapping;
      for (Value operand : op.getOperands()) {
        mapping.map(operand, bounds.lookup(operand).upper);
      }
      Operation *clone = builder.clone(op, mapping);
      for (auto [result, cloned] :
           llvm::zip_equal(op.getResults(), clone->getResults())) {
        bounds[result] = {cloned, /*exact=*/true, nonNegative};
      }
      return;
    }
    if (op.getNumResults() == 1 && op.getResult(0).getType().isIntOrIndex()) {
      bounds[op.getResult(0)] = {upperBound(op), /*exact=*/false, nonNegative};
    }
  }

  Value getUpper(Value value) const { return bounds.lookup(value).upper; }
  OpBuilder &getBuilder() { return builder; }

private:
  static bool isWideningCast(arith::IndexCastOp op) {
    auto width = [](Type type) {
      return type.isIndex() ? 64u : type.getIntOrFloatBitWidth();
    };
    return op.getType().isIntOrIndex() &&
           width(op.getIn().getType()) <= width(op.getType());
  }

  static bool isDivisionByPositiveConstant(Operation &op) {
    if (!isa<arith::DivUIOp, arith::DivSIOp, arith::CeilDivUIOp,
             arith::CeilDivSIOp, arith::FloorDivSIOp>(op)) {
      return false;
    }
    std::optional<int64_t> divisor = getConstantIntValue(op.getOperand(1));
    return divisor && *divisor > 0;
  }

  bool isNonNegative(Operation &op) const {
    auto operand = [&](unsigned i) {
      return bounds.lookup(op.getOperand(i)).nonNegative;
    };
    if (isa<memref::DimOp>(op)) {
      return true;
    }
    if (isa<arith::ConstantOp>(op)) {
      std::optional<int64_t> value = getConstantIntValue(op.getResult(0));
      return value && *value >= 0;
    }
    if (isa<arith::AddIOp, arith::MulIOp, arith::MinSIOp, arith::MaxUIOp>(op)) {
      return operand(0) && operand(1);
    }
    if (isa<arith::MaxSIOp, arith::MinUIOp>(op)) {
      return operand(0) || operand(1);
    }
    if (isa<arith::SelectOp>(op)) {
      return operand(1) && operand(2);
    }
    if (auto cast = dyn_cast<arith::IndexCastOp>(op)) {
      return isWideningCast(cast) && operand(0);
    }
    return isDivisionByPositiveConstant(op) && operand(0);
  }

  // Null when the operands' bounds do not bound the result.
  Value upperBound(Operation &op) {
    Location loc = op.getLoc();
    auto operand = [&](unsigned i) { return bounds.lookup(op.getOperand(i)); };
    auto maxOf = [&](const Bound &a, const Bound &b) -> Value {
      if (!a.upper || !b.upper) {
        return nullptr;
      }
      return builder.createOrFold<arith::MaxSIOp>(loc, a.upper, b.upper);
    };
    auto minOf = [&](Value a, Value b) -> Value {
      if (!a || !b) {
        return a ? a : b;
      }
      return builder.createOrFold<arith::MinSIOp>(loc, a, b);
    };

    return llvm::TypeSwitch<Operation *, Value>(&op)
        .Case([&](arith::AddIOp) -> Value {
          Bound a = operand(0), b = operand(1);
          if (!a.upper || !b.upper) {
            return nullptr;
          }
          return builder.createOrFold<arith::AddIOp>(loc, a.upper, b.upper);
        })
        .Case([&](arith::SubIOp) -> Value {
          Bound a = operand(0), b = operand(1);
          if (a.upper && b.exact) {
            return builder.createOrFold<arith::SubIOp>(loc, a.upper, b.upper);
          }
          return b.nonNegative ? a.upper : nullptr;
        })
        .Case([&](arith::MulIOp) -> Value {
          Bound a = operand(0), b = operand(1);
          if (!a.upper || !b.upper || !a.nonNegative || !b.nonNegative) {
            return nullptr;
          }
          return builder.createOrFold<arith::MulIOp>(loc, a.upper, b.upper);
        })
        .Case([&](arith::MinSIOp) -> Value {
          return minOf(operand(0).upper, operand(1).upper);
        })
        .Case([&](arith::MinUIOp) -> Value {
          // A negative operand is a large unsigned value, so only a
          // non-negative side bounds the result.
          Bound a = operand(0), b = operand(1);
          return minOf(a.nonNegative ? a.upper : Value(),
                       b.nonNegative ? b.upper : Value());
        })
        .Case([&](arith::MaxSIOp) -> Value {
          return maxOf(operand(0), operand(1));
        })
        .Case([&](arith::MaxUIOp) -> Value {
          Bound a = operand(0), b = operand(1);
          return a.nonNegative && b.nonNegative ? maxOf(a, b) : Value();
        })
        .Case([&](arith::SelectOp) -> Value {
          return maxOf(operand(1), operand(2));
        })
        .Case([&](arith::IndexCastOp cast) -> Value {
          Bound a = operand(0);
          if (!a.upper || !isWideningCast(cast)) {
            return nullptr;
          }
          return builder.createOrFold<arith::IndexCastOp>(loc, cast.getType(),
                                                          a.upper);
        })
        .Default([&](Operation *) -> Value {
          Bound a = operand(0);
          if (!isDivisionByPositiveConstant(op) || !a.upper || !a.nonNegative) {
            return nullptr;
          }
          IRMapping mapping;
          mapping.map(op.getOperand(0), a.upper);
          mapping.map(op.getOperand(1), operand(1).upper);
          return builder.clone(op, mapping)->getResult(0);
        });
  }

  OpBuilder builder;
  llvm::DenseMap<Value, Bound> bounds;
};

struct DeclarePoolBoundsPass
    : public impl::DeclarePoolBoundsPassBase<DeclarePoolBoundsPass> {
  void runOnOperation() override {
    func::FuncOp func = getOperation();
    if (func.getName() != "main_graph" || !func.getBody().hasOneBlock()) {
      return;
    }
    Block &entry = func.getBody().front();
    SmallVector<GetPoolOp> pools(entry.getOps<GetPoolOp>());
    if (pools.empty()) {
      return;
    }

    llvm::SmallPtrSet<Operation *, 32> producers;
    SmallVector<Value> worklist;
    for (GetPoolOp pool : pools) {
      worklist.push_back(pool.getPoolSize());
    }
    while (!worklist.empty()) {
      Operation *def = worklist.pop_back_val().getDefiningOp();
      if (!def || def->getNumRegions() != 0 || !isPure(def) ||
          !producers.insert(def).second) {
        continue;
      }
      llvm::append_range(worklist, def->getOperands());
    }

    BoundAnalysis analysis(entry);
    for (Operation &op : entry) {
      if (producers.contains(&op)) {
        analysis.visit(op);
      }
    }
    for (GetPoolOp pool : pools) {
      if (Value upper = analysis.getUpper(pool.getPoolSize())) {
        DeclarePoolOp::create(analysis.getBuilder(), pool.getLoc(),
                              pool.getCtx(), upper, pool.getDomainId());
      }
    }
  }
};

} // namespace
} // namespace hip
} // namespace mlir

/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"
#include "hip/prefill_workspace_abi.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/Debug.h"
#include <type_traits>
#include <utility>

#define DEBUG_TYPE "hip-plan-prefill-workspace"

namespace mlir::hip {
#define GEN_PASS_DEF_PLANPREFILLWORKSPACEPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

bool available(Value v, Operation *before) {
  if (auto *op = v.getDefiningOp())
    return op->getBlock() == before->getBlock() && op->isBeforeInBlock(before);
  return v.getParentBlock() == before->getBlock();
}

Value viewExtent(Value buffer, int64_t dim) {
  auto view = buffer.getDefiningOp<memref::ViewOp>();
  if (!view || dim < 0 || dim >= view.getType().getRank() ||
      !view.getType().isDynamicDim(dim))
    return {};
  return view.getSizes()[view.getType().getDynamicDimIndex(dim)];
}

Value extentBefore(OpBuilder &b, QMoEOp first, Value buffer, int64_t dim) {
  auto type = dyn_cast<MemRefType>(buffer.getType());
  if (!type || dim < 0 || dim >= type.getRank())
    return {};
  if (!type.isDynamicDim(dim))
    return arith::ConstantIndexOp::create(b, first.getLoc(),
                                          type.getDimSize(dim));
  if (available(buffer, first))
    return b.createOrFold<memref::DimOp>(first.getLoc(), buffer, dim);
  // A pooled view may be created later even though its size is already known.
  if (Value size = viewExtent(buffer, dim); size && available(size, first))
    return size;
  return {};
}

Value queryExtentBefore(OpBuilder &b, QMoEOp first, Value buffer, int64_t dim) {
  if (Value exact = extentBefore(b, first, buffer, dim))
    return exact;
  Value size = viewExtent(buffer, dim);
  auto select =
      size ? size.getDefiningOp<arith::SelectOp>() : arith::SelectOp();
  if (!select || !available(select.getCondition(), first))
    return {};
  const bool trueIsEarly = available(select.getTrueValue(), first);
  const bool falseIsEarly = available(select.getFalseValue(), first);
  if (!trueIsEarly && !falseIsEarly)
    return {};
  // A broadcast can choose an early query dimension or a readback-derived
  // dimension. Use the exact early arm when selected. A zero query extent
  // tells the runtime to skip the forecast when the late arm is selected.
  Value unavailable = arith::ConstantIndexOp::create(b, first.getLoc(), 0);
  return b.createOrFold<arith::SelectOp>(
      first.getLoc(), select.getCondition(),
      trueIsEarly ? select.getTrueValue() : unavailable,
      falseIsEarly ? select.getFalseValue() : unavailable);
}

bool isOffloaded(ModuleOp module, QMoEOp moe) {
  auto weights =
      moe.getFc1ExpertsWeights().getDefiningOp<memref::GetGlobalOp>();
  if (!weights)
    return false;
  auto global = module.lookupSymbol<memref::GlobalOp>(weights.getName());
  auto data = global
                  ? global->getAttrOfType<DictionaryAttr>("hip.external_data")
                  : DictionaryAttr();
  return data && data.contains("disk_resident");
}

template <typename... Scalar>
constexpr unsigned forecastArity(void (*)(::RuntimeState *, Scalar...)) {
  static_assert(((std::is_same_v<Scalar, int64_t> ||
                  std::is_same_v<Scalar, uint64_t>)&&...));
  return sizeof...(Scalar);
}

template <typename RuntimeEntryPoint>
LogicalResult callRuntime(OpBuilder &b, ModuleOp module, QMoEOp first,
                          StringRef name, ValueRange dimensions) {
  if (llvm::any_of(dimensions, [](Value dim) { return !dim; })) {
    LLVM_DEBUG(llvm::dbgs()
               << name << " skipped: shape unavailable before QMoE\n");
    return success();
  }
  if (dimensions.size() != forecastArity(RuntimeEntryPoint{}))
    return first.emitError("invalid prefill workspace forecast argument count");

  const Location loc = first.getLoc();
  SmallVector<Value> args{first.getHandle()};
  for (Value dim : dimensions)
    args.push_back(
        b.createOrFold<arith::IndexCastUIOp>(loc, b.getI64Type(), dim));
  auto type = b.getFunctionType(ValueRange(args).getTypes(), {});
  auto fn = module.lookupSymbol<func::FuncOp>(name);
  if (fn && fn.getFunctionType() != type)
    return first.emitError(
               "incompatible prefill workspace forecast declaration ")
           << name;
  if (!fn) {
    if (module.lookupSymbol(name))
      return first.emitError("conflicting prefill workspace forecast symbol ")
             << name;
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToEnd(module.getBody());
    fn = func::FuncOp::create(b, loc, name, type);
    fn.setPrivate();
  }
  func::CallOp::create(b, loc, fn, args);
  return success();
}

// Collect the unsigned monotone size arithmetic generated by pooling. For
// a select, only the arms need bounds: a late condition can be bypassed by
// taking the larger of the two bounds.
bool collectSizeOps(Value value, Value width, QMoEOp first,
                    llvm::SetVector<Operation *> &ops) {
  if (value == width || available(value, first))
    return true;
  auto *op = value.getDefiningOp();
  if (!op || op->getBlock() != first->getBlock() ||
      !isa<arith::ConstantOp, arith::AddIOp, arith::MulIOp, arith::MaxUIOp,
           arith::MinUIOp, arith::DivUIOp, arith::CeilDivUIOp, arith::SelectOp>(
          op))
    return false;
  if (isa<arith::DivUIOp, arith::CeilDivUIOp>(op)) {
    auto divisor = getConstantIntValue(op->getOperand(1));
    if (!divisor || *divisor <= 0)
      return false;
  }
  if (ops.contains(op))
    return true;
  ValueRange operands = op->getOperands();
  if (isa<arith::SelectOp>(op))
    operands = operands.drop_front();
  for (Value operand : operands)
    if (!collectSizeOps(operand, width, first, ops))
      return false;
  ops.insert(op);
  return true;
}

bool isNonnegativeSliceIndex(Value value, Value dim) {
  if (value == dim || value.getDefiningOp<memref::DimOp>())
    return true;
  if (auto c = getConstantIntValue(value))
    return *c >= 0;
  if (auto max = value.getDefiningOp<arith::MaxSIOp>())
    return isNonnegativeSliceIndex(max.getLhs(), dim) ||
           isNonnegativeSliceIndex(max.getRhs(), dim);
  if (auto min = value.getDefiningOp<arith::MinSIOp>())
    return isNonnegativeSliceIndex(min.getLhs(), dim) &&
           isNonnegativeSliceIndex(min.getRhs(), dim);
  return false;
}

bool isBoundedSliceLength(Value length, Value dim) {
  if (auto ceil = length.getDefiningOp<arith::CeilDivSIOp>()) {
    auto step = getConstantIntValue(ceil.getRhs());
    if (!step || *step <= 0)
      return false;
    length = ceil.getLhs();
  }
  auto nonnegative = length.getDefiningOp<arith::MaxSIOp>();
  if (!nonnegative)
    return false;
  Value lhs = nonnegative.getLhs(), rhs = nonnegative.getRhs();
  if (getConstantIntValue(lhs) == 0)
    std::swap(lhs, rhs);
  if (getConstantIntValue(rhs) != 0)
    return false;
  auto span = lhs.getDefiningOp<arith::SubIOp>();
  if (!span || !isNonnegativeSliceIndex(span.getLhs(), dim) ||
      !isNonnegativeSliceIndex(span.getRhs(), dim))
    return false;
  if (span.getLhs() == dim || getConstantIntValue(span.getLhs()) == 0)
    return true;
  auto end = span.getLhs().getDefiningOp<arith::MinSIOp>();
  return end && (end.getLhs() == dim || end.getRhs() == dim);
}

Value boundSliceWidth(OpBuilder &b, QMoEOp first, Value width) {
  if (available(width, first))
    return width;
  auto earlyDimension = [&](Value value) -> Value {
    if (auto dim = value.getDefiningOp<memref::DimOp>()) {
      if (auto axis = dim.getConstantIndex(); axis && *axis >= 0)
        return extentBefore(b, first, dim.getSource(), *axis);
    }
    if (auto size = getConstantIntValue(value); size && *size >= 0)
      return arith::ConstantIndexOp::create(b, first.getLoc(), *size);
    return {};
  };
  if (Value early = earlyDimension(width))
    return early;
  // SliceConversion represents empty-slice capacity with a select between
  // the input extent and the clamped slice length. A SliceOp alone does not
  // constrain the size of its destination buffer.
  auto capacity = width.getDefiningOp<arith::SelectOp>();
  if (!capacity)
    return {};
  Value trueWidth = capacity.getTrueValue();
  Value falseWidth = capacity.getFalseValue();
  if (isBoundedSliceLength(falseWidth, trueWidth))
    if (Value early = earlyDimension(trueWidth))
      return early;
  if (isBoundedSliceLength(trueWidth, falseWidth))
    return earlyDimension(falseWidth);
  return {};
}

Value boundPoolSize(OpBuilder &b, QMoEOp first, GetPoolOp pool) {
  Value bytes = pool.getPoolSize();
  if (available(bytes, first))
    return bytes;

  Block &block = *first->getBlock();
  auto slices = block.getOps<SliceOp>();
  if (!llvm::hasSingleElement(slices))
    return {};
  SliceOp slice = *slices.begin();
  auto view = slice.getOutput().getDefiningOp<memref::ViewOp>();
  auto dataType = dyn_cast<MemRefType>(slice.getData().getType());
  if (!dataType || dataType.getRank() != 2 || !view ||
      view.getSource() != pool.getPool() || view.getType().getRank() != 2 ||
      !view.getType().isDynamicDim(1))
    return {};
  Value width = viewExtent(slice.getOutput(), 1);
  llvm::SetVector<Operation *> ops;
  if (!collectSizeOps(bytes, width, first, ops))
    return {};

  Value widthBound = boundSliceWidth(b, first, width);
  if (!widthBound)
    return {};
  IRMapping map;
  map.map(width, widthBound);
  auto loc = first.getLoc();
  Value maxSize = arith::ConstantIndexOp::create(b, loc, -1);
  Value one = arith::ConstantIndexOp::create(b, loc, 1);
  for (Operation *op : ops) {
    // A larger width can overflow where the actual expression would not.
    // Saturate the bound so it never wraps into a small placement budget.
    if (auto add = dyn_cast<arith::AddIOp>(op)) {
      Value lhs = map.lookupOrDefault(add.getLhs());
      Value rhs = map.lookupOrDefault(add.getRhs());
      Value sum = b.createOrFold<arith::AddIOp>(loc, lhs, rhs);
      Value overflow = b.createOrFold<arith::CmpIOp>(
          loc, arith::CmpIPredicate::ult, sum, lhs);
      map.map(add.getResult(),
              b.createOrFold<arith::SelectOp>(loc, overflow, maxSize, sum));
    } else if (auto mul = dyn_cast<arith::MulIOp>(op)) {
      Value lhs = map.lookupOrDefault(mul.getLhs());
      Value rhs = map.lookupOrDefault(mul.getRhs());
      Value product = b.createOrFold<arith::MulIOp>(loc, lhs, rhs);
      // A zero multiplier produces zero and cannot overflow. Using a
      // divisor of at least one keeps the overflow check defined.
      Value divisor = b.createOrFold<arith::MaxUIOp>(loc, rhs, one);
      Value limit = b.createOrFold<arith::DivUIOp>(loc, maxSize, divisor);
      Value overflow = b.createOrFold<arith::CmpIOp>(
          loc, arith::CmpIPredicate::ugt, lhs, limit);
      map.map(mul.getResult(),
              b.createOrFold<arith::SelectOp>(loc, overflow, maxSize, product));
    } else if (auto select = dyn_cast<arith::SelectOp>(op)) {
      Value trueBound = map.lookupOrDefault(select.getTrueValue());
      Value falseBound = map.lookupOrDefault(select.getFalseValue());
      Value condition = select.getCondition();
      Value bound =
          available(condition, first)
              ? b.createOrFold<arith::SelectOp>(loc, condition, trueBound,
                                                falseBound)
              : b.createOrFold<arith::MaxUIOp>(loc, trueBound, falseBound);
      map.map(select.getResult(), bound);
    } else {
      b.clone(*op, map);
    }
  }
  return map.lookupOrDefault(bytes);
}

LogicalResult planAttention(OpBuilder &b, ModuleOp module, QMoEOp first) {
  Block &block = *first->getBlock();
  auto dim = [&](Value buffer, unsigned axis) {
    return extentBefore(b, first, buffer, axis);
  };
  auto queryDim = [&](Value buffer, unsigned axis) {
    return queryExtentBefore(b, first, buffer, axis);
  };
  auto ix = [&](int64_t value) {
    return arith::ConstantIndexOp::create(b, first.getLoc(), value).getResult();
  };

  for (auto op : block.getOps<SparseAttentionIndexerOp>()) {
    auto key = cast<MemRefType>(op.getPastKey().getType());
    auto query = cast<MemRefType>(op.getQuery().getType());
    if (key.getRank() != 3 || query.getRank() != 3 || key.getDimSize(2) <= 0 ||
        query.getDimSize(2) <= 0)
      continue;
    const int64_t headSize = key.getDimSize(2);
    const int64_t heads = query.getDimSize(2) / headSize - 1;
    Value present = dim(op.getPresentKey(), 1);
    if (!present)
      present = ix(-1);
    if (failed(callRuntime<decltype(&hipdnn_ep_plan_indexer_workspace)>(
            b, module, first, "hipdnn_ep_plan_indexer_workspace",
            {queryDim(op.getQuery(), 0), queryDim(op.getQuery(), 1),
             dim(op.getPastKey(), 1), present, ix(heads), ix(headSize),
             ix(op.getCompressRatio()),
             ix(op.getPastSequenceLength() ? 1 : 0)})))
      return failure();
  }
  for (auto op : block.getOps<PackedSparseAttentionIndexerOp>()) {
    auto query = cast<MemRefType>(op.getQuery().getType());
    auto state = cast<MemRefType>(op.getPastKeyState().getType());
    if (query.getRank() != 2 || query.getDimSize(1) <= 0 ||
        state.getRank() != 3 || state.getDimSize(2) != 128)
      continue;
    const int64_t heads = query.getDimSize(1) / 128 - (op.getKey() ? 0 : 1);
    if (failed(callRuntime<decltype(&hipdnn_ep_plan_packed_indexer_workspace)>(
            b, module, first, "hipdnn_ep_plan_packed_indexer_workspace",
            {queryDim(op.getQuery(), 0), dim(op.getPastKeyState(), 0),
             ix(heads), dim(op.getPastKeyState(), 1)})))
      return failure();
  }
  for (auto op : block.getOps<DynamicSparseAttentionOp>()) {
    auto query = cast<MemRefType>(op.getQuery().getType());
    auto indices = cast<MemRefType>(op.getSelectedIndices().getType());
    const int64_t queryHeads = op.getKey()
                                   ? op.getNumHeads()
                                   : op.getNumHeads() + 2 * op.getKvNumHeads();
    if (query.getRank() != 3 || query.getDimSize(2) <= 0 || queryHeads <= 0 ||
        indices.getRank() != 2)
      continue;
    if (failed(callRuntime<decltype(&hipdnn_ep_plan_attention_workspace)>(
            b, module, first, "hipdnn_ep_plan_attention_workspace",
            {queryDim(op.getQuery(), 0), queryDim(op.getQuery(), 1),
             ix(op.getNumHeads()), ix(op.getKvNumHeads()),
             ix(query.getDimSize(2) / queryHeads),
             dim(op.getSelectedIndices(), 1),
             ix(op.getQNormWeight() ? 1 : 0)})))
      return failure();
  }
  return success();
}

LogicalResult planWorkspace(func::FuncOp fn) {
  if (!fn.getBody().hasOneBlock())
    return success();
  Block &block = fn.front();
  ModuleOp module = fn->getParentOfType<ModuleOp>();
  auto moes = block.getOps<QMoEOp>();
  auto firstOffloaded =
      llvm::find_if(moes, [&](QMoEOp moe) { return isOffloaded(module, moe); });
  if (firstOffloaded == moes.end())
    return success();
  QMoEOp first = *firstOffloaded;
  OpBuilder b(first);

  // Operator workspaces are independent of how the graph allocated its pools.
  if (failed(planAttention(b, module, first)))
    return failure();

  GetPoolOp latePool;
  for (auto pool : block.getOps<GetPoolOp>()) {
    if (!first->isBeforeInBlock(pool))
      continue;
    if (latePool) {
      LLVM_DEBUG(llvm::dbgs()
                 << "pool forecast skipped: multiple late pools\n");
      return success();
    }
    latePool = pool;
  }
  if (!latePool)
    return success();
  Value bound = boundPoolSize(b, first, latePool);
  if (!bound) {
    LLVM_DEBUG(llvm::dbgs() << "pool forecast skipped: no early size bound\n");
    return success();
  }
  Value domain =
      arith::ConstantIndexOp::create(b, first.getLoc(), latePool.getDomainId());
  return callRuntime<decltype(&hipdnn_ep_plan_graph_pool)>(
      b, module, first, "hipdnn_ep_plan_graph_pool", {domain, bound});
}

struct PlanPrefillWorkspacePass
    : impl::PlanPrefillWorkspacePassBase<PlanPrefillWorkspacePass> {
  void runOnOperation() override {
    if (auto fn = getOperation().lookupSymbol<func::FuncOp>("main_graph"))
      if (failed(planWorkspace(fn)))
        signalPassFailure();
  }
};
} // namespace

} // namespace mlir::hip

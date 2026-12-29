/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"
#include "hip/device_memory_budget.h"
#include "hip/matmul_nbits_workspace.h"
#include "hip/prefill_workspace_abi.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/Debug.h"
#include <functional>
#include <tuple>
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

// SliceConversion uses the source extent as the backing capacity of an
// empty slice. The other arm is a clamped length bounded by the same extent.
Value getSliceCapacityBound(Value size) {
  auto capacity = size.getDefiningOp<arith::SelectOp>();
  if (!capacity)
    return {};
  Value trueSize = capacity.getTrueValue();
  Value falseSize = capacity.getFalseValue();
  if (isBoundedSliceLength(falseSize, trueSize))
    return trueSize;
  if (isBoundedSliceLength(trueSize, falseSize))
    return falseSize;
  return {};
}

// NonZero and shape conversions clamp a nonnegative index to zero via i64.
// The round trip through i64 preserves the extent on the host.
Value getClampedIndex(Value size) {
  auto cast = size.getDefiningOp<arith::IndexCastOp>();
  if (!cast || !size.getType().isIndex() ||
      !cast.getIn().getType().isInteger(64))
    return {};
  auto clamp = cast.getIn().getDefiningOp<arith::MaxSIOp>();
  if (!clamp)
    return {};
  Value extent = clamp.getLhs(), zero = clamp.getRhs();
  if (getConstantIntValue(extent) == 0)
    std::swap(extent, zero);
  if (getConstantIntValue(zero) != 0)
    return {};
  auto widened = extent.getDefiningOp<arith::IndexCastOp>();
  return widened && widened.getIn().getType().isIndex() ? widened.getIn()
                                                        : Value{};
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
  if (Value capacity = getSliceCapacityBound(width))
    return earlyDimension(capacity);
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

// Export a shape-only calculation alongside the compute entry point. The
// loader calls it once, before the first prompt. Each retained pool is a
// separate allocation. The old per-run forecast is still used without a
// model budget. Unknown expressions produce an explicit unsupported result.
void emitModelWorkspace(func::FuncOp fn) {
  ModuleOp module = fn->getParentOfType<ModuleOp>();
  OpBuilder b(module.getContext());
  b.setInsertionPointToEnd(module.getBody());
  auto loc = fn.getLoc();
  Type ix = b.getIndexType();
  auto plan = func::FuncOp::create(b, loc, HIP_BUDGET_WORKSPACE_SYMBOL,
                                   b.getFunctionType({ix, ix, ix}, {ix}));
  auto *entry = plan.addEntryBlock();
  b.setInsertionPointToStart(entry);
  auto constant = [&](int64_t v) -> Value {
    return arith::ConstantIndexOp::create(b, loc, v);
  };
  Value zero = constant(0), one = constant(1), bad = constant(-1);
  Value batch = entry->getArgument(0), chunk = entry->getArgument(1);
  Value context = entry->getArgument(2);
  // The bound session validates positive shape limits before calling this.
  Value overflowed;
  auto arithmetic = [&](Value x, Value y, bool multiply) -> Value {
    Value result, overflow;
    if (multiply) {
      result = b.createOrFold<arith::MulIOp>(loc, x, y);
      Value divisor = b.createOrFold<arith::MaxUIOp>(loc, y, one);
      Value limit = b.createOrFold<arith::DivUIOp>(loc, bad, divisor);
      overflow = b.createOrFold<arith::CmpIOp>(loc, arith::CmpIPredicate::ugt,
                                               x, limit);
    } else {
      result = b.createOrFold<arith::AddIOp>(loc, x, y);
      overflow = b.createOrFold<arith::CmpIOp>(loc, arith::CmpIPredicate::ult,
                                               result, x);
    }
    overflowed = overflowed
                     ? b.createOrFold<arith::OrIOp>(loc, overflowed, overflow)
                     : overflow;
    return result;
  };

  llvm::DenseMap<Value, Value> bounds;
  auto inputName = [&](BlockArgument arg) -> StringRef {
    auto name =
        fn.getArgAttrOfType<StringAttr>(arg.getArgNumber(), "onnx.name");
    return name ? name.getValue() : StringRef{};
  };
  // A clamped mask slice may depend on device data. Its input is bounded
  // by context capacity. The other text inputs vary with the current chunk.
  llvm::DenseSet<Value> contextInputs;
  fn.walk([&](SparseAttentionIndexerOp op) {
    contextInputs.insert(op.getPastKey());
  });
  fn.walk([&](SliceOp op) {
    auto view = op.getOutput().getDefiningOp<memref::ViewOp>();
    if (!view || view.getType().getRank() != 2)
      return;
    Value width = viewExtent(op.getOutput(), 1);
    auto sel =
        width ? width.getDefiningOp<arith::SelectOp>() : arith::SelectOp();
    if (sel && isBoundedSliceLength(sel.getFalseValue(), sel.getTrueValue())) {
      contextInputs.insert(op.getData());
      bounds[width] = context;
    }
  });
  // NonZero writes at most one index per input element. Its indices
  // allocation already encodes this upper bound, even for an empty mask.
  llvm::DenseMap<Value, Value> readbackBounds;
  fn.walk([&](NonZeroOp op) {
    if (Value capacity = viewExtent(op.getY(), 1))
      for (Operation *user : op.getCount().getUsers())
        if (isa<ReadbackDimOp>(user))
          readbackBounds[user->getResult(0)] = capacity;
  });
  std::function<Value(Value)> bound = [&](Value v) -> Value {
    if (auto it = bounds.find(v); it != bounds.end())
      return it->second;
    if (Value capacity = readbackBounds.lookup(v))
      return bound(capacity);
    if (auto c = getConstantIntValue(v); c && *c >= 0)
      return bounds[v] = constant(*c);
    if (Value capacity = getSliceCapacityBound(v))
      return bounds[v] = bound(capacity);
    if (Value extent = getClampedIndex(v))
      return bounds[v] = bound(extent);
    if (auto dim = v.getDefiningOp<memref::DimOp>()) {
      auto index = dim.getConstantIndex();
      auto arg = dyn_cast<BlockArgument>(dim.getSource());
      if (!arg || arg.getOwner() != &fn.front() || !index)
        return {};
      StringRef name = inputName(arg);
      auto type = cast<MemRefType>(arg.getType());
      if (name == "position_ids" && type.getRank() == 3 &&
          type.getDimSize(0) == 3) {
        // Qwen multi-axis positions are [3, batch, chunk].
        if (*index == 1)
          return batch;
        if (*index == 2)
          return chunk;
      }
      if (*index == 2 && type.getRank() == 4 &&
          name.starts_with("past_key_values."))
        return context;
      if (*index == 0) {
        // Budgeted Qwen uses the text Generator, which passes an empty
        // image_features tensor. The EP checks this before executing the graph.
        if (name == "image_features" && type.getRank() == 2)
          return zero;
        return batch;
      }
      if (*index == 1)
        return contextInputs.contains(arg) ||
                       (name == "attention_mask" && type.getRank() == 2)
                   ? context
                   : chunk;
      return {};
    }
    Operation *op = v.getDefiningOp();
    if (!op ||
        !isa<arith::AddIOp, arith::MulIOp, arith::MaxUIOp, arith::MinUIOp,
             arith::DivUIOp, arith::CeilDivUIOp, arith::SelectOp>(op))
      return {};
    Value lhs = bound(op->getOperand(op->getNumOperands() - 2));
    Value rhs = bound(op->getOperand(op->getNumOperands() - 1));
    if (!lhs || !rhs)
      return {};
    Value result;
    if (isa<arith::AddIOp, arith::MulIOp>(op))
      result = arithmetic(lhs, rhs, isa<arith::MulIOp>(op));
    else if (isa<arith::MaxUIOp, arith::SelectOp>(op))
      result = b.createOrFold<arith::MaxUIOp>(loc, lhs, rhs);
    else if (isa<arith::MinUIOp>(op))
      result = b.createOrFold<arith::MinUIOp>(loc, lhs, rhs);
    else {
      auto divisor = getConstantIntValue(op->getOperand(1));
      if (!divisor || *divisor <= 0)
        return {};
      if (isa<arith::DivUIOp>(op))
        result = b.createOrFold<arith::DivUIOp>(loc, lhs, rhs);
      else
        result = b.createOrFold<arith::CeilDivUIOp>(loc, lhs, rhs);
    }
    return bounds[v] = result;
  };

  Value total = zero;
  bool supported = fn.getBody().hasOneBlock();
  llvm::SmallDenseMap<int64_t, Value> pools;
  fn.walk([&](GetPoolOp pool) {
    Value bytes = bound(pool.getPoolSize());
    if (!bytes) {
      supported = false;
      return;
    }
    Value &largest = pools[pool.getDomainId()];
    largest =
        largest ? b.createOrFold<arith::MaxUIOp>(loc, largest, bytes) : bytes;
  });
  for (const auto &pool : pools) {
    total = arithmetic(total, pool.second, false);
    total = arithmetic(total, constant(2 * HIP_BUDGET_POOL_GUARD_BYTES), false);
  }

  // Ask the same host layouts that the kernels use, once per distinct
  // shape. Each type of retained buffer has its own lifetime.
  using hipdnn_ep::nbits::Buffer;
  llvm::DenseMap<MemRefType, Value> rowBounds;
  auto workspaceRows = [&](MemRefType activation) -> Value {
    if (auto it = rowBounds.find(activation); it != rowBounds.end())
      return it->second;
    Value rows = one;
    const int64_t rank = activation.getRank();
    for (int64_t i = 0; i < rank - 1; ++i) {
      Value dim;
      if (!activation.isDynamicDim(i))
        dim = constant(activation.getDimSize(i));
      else if (rank == 2)
        dim = arithmetic(batch, chunk, true);
      else if (rank == 3)
        dim = i == 0 ? batch : chunk;
      else
        return {};
      rows = arithmetic(rows, dim, true);
    }
    return rowBounds[activation] = rows;
  };
  llvm::SmallDenseMap<uint64_t, Value> retained;
  llvm::SmallSet<std::tuple<Buffer, int64_t, int64_t, int64_t, const void *>, 8>
      seen;
  auto query = [&](Buffer kind, int64_t width, int64_t block, MemRefType type) {
    const auto element = type.getElementTypeBitWidth() / 8;
    if (width <= 0 || width > INT32_MAX || block <= 0 || block > INT32_MAX ||
        element <= 0 || element > 8) {
      supported = false;
      return;
    }
    if (!seen.insert(std::make_tuple(kind, width, block, element,
                                     type.getAsOpaquePointer()))
             .second)
      return;
    Value rows = workspaceRows(type);
    if (!rows) {
      supported = false;
      return;
    }
    const auto id = static_cast<uint64_t>(kind);
    constexpr llvm::StringLiteral name("hipdnn_ep_matmul_workspace_size");
    auto callee = module.lookupSymbol<func::FuncOp>(name);
    if (!callee) {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(module.getBody());
      callee = func::FuncOp::create(
          b, loc, name, b.getFunctionType({ix, ix, ix, ix, ix}, {ix}));
      callee.setPrivate();
    }
    auto size =
        func::CallOp::create(b, loc, callee,
                             ValueRange{constant(id), rows, constant(width),
                                        constant(block), constant(element)})
            .getResult(0);
    Value &peak = retained[id];
    peak = peak ? b.createOrFold<arith::MaxUIOp>(loc, peak, size) : size;
  };
  auto quantized = [&](auto op) {
    auto type = cast<MemRefType>(op.getA().getType());
    if (op.getBits() == 4)
      query(Buffer::QuantizedRows, op.getK(), op.getBlockSize(), type);
    return type;
  };
  fn.walk([&](MatMulNBitsOp op) { quantized(op); });
  fn.walk([&](MatMulNBitsGroupOp op) {
    auto type = quantized(op);
    // Plain projections can run independently. SiLU always needs the up
    // projection on the fallback path.
    if (op.getEpilogue() == 1 && !op.getN().empty())
      query(Buffer::Group, cast<IntegerAttr>(op.getN()[0]).getInt(), 1, type);
  });
  fn.walk([&](MatMulNBitsHcPreMixOp op) {
    query(Buffer::Gate, op.getN(), 1, quantized(op));
  });
  for (const auto &item : retained)
    total = arithmetic(total, item.second, false);

  // The text path shares past/present state. Decoder state outputs are
  // bound by the caller. Logits and the embedding/engram outputs can need
  // both an ORT tensor and a retained host-output staging buffer.
  bool moeDecoder =
      fn.getBody().hasOneBlock() && !fn.front().getOps<QMoEOp>().empty();
  auto outputNames = fn->getAttrOfType<ArrayAttr>("hip.onnx_output_names");
  fn->removeAttr("hip.onnx_output_names");
  llvm::StringMap<Type> pastStateTypes;
  for (BlockArgument arg : fn.getArguments()) {
    StringRef name = inputName(arg);
    if (name.consume_front("past_key_values."))
      pastStateTypes.try_emplace(name, arg.getType());
  }
  fn.walk([&](AllocOutputOp out) {
    if (moeDecoder && out.getOutIdx() != 0)
      return;
    auto type = cast<MemRefType>(out->getResult(0).getType());
    if (outputNames && out.getOutIdx() < outputNames.size()) {
      StringRef name =
          cast<StringAttr>(outputNames[out.getOutIdx()]).getValue();
      if (name.consume_front("present.") && pastStateTypes.lookup(name) == type)
        return;
    }
    Value size = constant((type.getElementTypeBitWidth() + 7) / 8);
    for (int64_t i = 0; i < type.getRank(); ++i) {
      Value extent =
          type.isDynamicDim(i)
              ? bound(out->getOperand(1 + type.getDynamicDimIndex(i)))
              : constant(type.getDimSize(i));
      if (!extent) {
        supported = false;
        return;
      }
      size = arithmetic(size, extent, true);
    }
    total = arithmetic(total, arithmetic(size, constant(2), true), false);
  });
  Value result = supported ? total : bad;
  if (supported && overflowed)
    result = b.createOrFold<arith::SelectOp>(loc, overflowed, bad, total);
  func::ReturnOp::create(b, loc, result);
}

struct PlanPrefillWorkspacePass
    : impl::PlanPrefillWorkspacePassBase<PlanPrefillWorkspacePass> {
  void runOnOperation() override {
    if (auto fn = getOperation().lookupSymbol<func::FuncOp>("main_graph")) {
      emitModelWorkspace(fn);
      if (failed(planWorkspace(fn)))
        signalPassFailure();
    }
  }
};
} // namespace

} // namespace mlir::hip

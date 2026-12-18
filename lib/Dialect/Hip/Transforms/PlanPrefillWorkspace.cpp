/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"

namespace mlir::hip {
#define GEN_PASS_DEF_PLANPREFILLWORKSPACEPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {
// A view carries the allocation dimensions chosen by bufferization. Read the
// existing SSA dimension, including the slice lowering's empty-slice fallback.
Value dynamicExtent(Value buffer, unsigned dim) {
  auto view = buffer.getDefiningOp<memref::ViewOp>();
  if (!view)
    return {};
  auto type = view.getType();
  if (dim >= type.getRank() || !type.isDynamicDim(dim))
    return {};
  return view.getSizes()[type.getDynamicDimIndex(dim)];
}

bool available(Value v, Operation *before) {
  if (auto *op = v.getDefiningOp())
    return op->getBlock() == before->getBlock() && op->isBeforeInBlock(before);
  return v.getParentBlock() == before->getBlock();
}

// Identify the pure scalar slice of a pool-size expression before emitting
// anything. Never move a readback, a load, or device work across the first MoE.
bool collectSizeOps(Value value, Value maskWidth, Operation *before,
                    llvm::SetVector<Operation *> &ops) {
  if (value == maskWidth || available(value, before))
    return true;
  auto *op = value.getDefiningOp();
  if (!op || op->getBlock() != before->getBlock() ||
      !isa<arith::ConstantOp, arith::IndexCastOp, arith::AddIOp, arith::SubIOp,
           arith::MulIOp, arith::MaxUIOp, arith::MaxSIOp, arith::MinUIOp,
           arith::MinSIOp, arith::CmpIOp, arith::SelectOp, arith::DivUIOp>(op))
    return false;
  if (auto div = dyn_cast<arith::DivUIOp>(op)) {
    auto divisor = getConstantIntValue(div.getRhs());
    if (!divisor || *divisor <= 0)
      return false;
  }
  if (ops.contains(op))
    return true;
  for (Value operand : op->getOperands())
    if (!collectSizeOps(operand, maskWidth, before, ops))
      return false;
  ops.insert(op);
  return true;
}

void callRuntime(OpBuilder &b, Location loc, ModuleOp module, StringRef name,
                 ValueRange args) {
  auto fn = module.lookupSymbol<func::FuncOp>(name);
  if (!fn) {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToEnd(module.getBody());
    auto type = b.getFunctionType(args.getTypes(), {});
    fn = func::FuncOp::create(b, loc, name, type);
    fn.setPrivate();
  }
  func::CallOp::create(b, loc, fn, args);
}

void planWorkspace(func::FuncOp fn) {
  if (!fn.getBody().hasOneBlock())
    return;
  Block &block = fn.front();
  auto moes = block.getOps<QMoEOp>();
  if (moes.empty())
    return;
  QMoEOp first = *moes.begin();
  ModuleOp module = fn->getParentOfType<ModuleOp>();
  auto weights =
      first.getFc1ExpertsWeights().getDefiningOp<memref::GetGlobalOp>();
  if (!weights)
    return;
  auto global = module.lookupSymbol<memref::GlobalOp>(weights.getName());
  auto data = global
                  ? global->getAttrOfType<DictionaryAttr>("hip.external_data")
                  : DictionaryAttr();
  if (!data || !data.contains("disk_resident"))
    return;
  if (llvm::count_if(block.getOps<GetPoolOp>(), [&](GetPoolOp p) {
        return first->isBeforeInBlock(p);
      }) != 1)
    return;
  Value chunk = dynamicExtent(first.getInput(), 1);
  if (!chunk || !available(chunk, first))
    return;
  // Specialize only the unambiguous one-slice, one-late-pool case. Other
  // graphs continue to compute their exact dynamic allocation at its use.
  auto slices = block.getOps<SliceOp>();
  if (!llvm::hasSingleElement(slices))
    return;
  SliceOp slice = *slices.begin();
  if (cast<MemRefType>(slice.getData().getType()).getRank() != 2)
    return;
  Value width = dynamicExtent(slice.getOutput(), 1);
  auto view = slice.getOutput().getDefiningOp<memref::ViewOp>();
  auto pool = view ? view.getSource().getDefiningOp<GetPoolOp>() : GetPoolOp();
  if (!pool || !width || !first->isBeforeInBlock(pool) ||
      available(width, first))
    return;
  llvm::SetVector<Operation *> ops;
  if (!collectSizeOps(pool.getPoolSize(), width, first, ops))
    return;

  OpBuilder b(first);
  auto loc = first.getLoc();
  IRMapping map;
  map.map(width, chunk);
  for (Operation *op : ops)
    b.clone(*op, map);
  Value expected = map.lookupOrDefault(pool.getPoolSize());
  auto ix = [&](int64_t n) {
    return arith::ConstantIndexOp::create(b, loc, n);
  };
  Value ctx = pool.getCtx();
  callRuntime(b, loc, module, "hipdnn_ep_plan_graph_pool",
              {ctx, ix(pool.getDomainId()), expected});

  // The cache tensors give the capacity already supplied by the caller.
  // Use each participating attention kernel's own sizing function.
  for (auto op : block.getOps<SparseAttentionIndexerOp>()) {
    auto key = cast<MemRefType>(op.getPastKey().getType());
    auto query = cast<MemRefType>(op.getQuery().getType());
    if (!available(op.getPastKey(), first) || key.getRank() != 3 ||
        query.getRank() != 3 || key.getDimSize(2) <= 0 ||
        query.getDimSize(2) <= 0)
      continue;
    auto dim = [&](unsigned i) -> Value {
      return b.createOrFold<memref::DimOp>(loc, op.getPastKey(), i);
    };
    auto heads = query.getDimSize(2) / key.getDimSize(2) - 1;
    callRuntime(b, loc, module, "hipdnn_ep_plan_indexer_workspace",
                {ctx, dim(0), chunk, dim(1), ix(heads), ix(key.getDimSize(2)),
                 ix(op.getCompressRatio())});
  }
  for (auto op : block.getOps<DynamicSparseAttentionOp>()) {
    auto key = cast<MemRefType>(op.getPastKey().getType());
    auto ids = cast<MemRefType>(op.getSelectedIndices().getType());
    if (!available(op.getPastKey(), first) || key.getRank() != 4 ||
        key.getDimSize(3) <= 0 || ids.getDimSize(ids.getRank() - 1) <= 0)
      continue;
    Value batch = b.createOrFold<memref::DimOp>(loc, op.getPastKey(), 0);
    callRuntime(b, loc, module, "hipdnn_ep_plan_attention_workspace",
                {ctx, batch, chunk, ix(op.getNumHeads()),
                 ix(op.getKvNumHeads()), ix(key.getDimSize(3)),
                 ix(ids.getDimSize(ids.getRank() - 1)),
                 ix(op.getQNormWeight() ? 1 : 0)});
  }

  b.setInsertionPoint(pool);
  Value matches =
      arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, width, chunk);
  // On a mismatch the readback-derived size remains authoritative.
  pool.getPoolSizeMutable().assign(
      arith::SelectOp::create(b, loc, matches, expected, pool.getPoolSize())
          .getResult());
}

struct PlanPrefillWorkspacePass
    : impl::PlanPrefillWorkspacePassBase<PlanPrefillWorkspacePass> {
  void runOnOperation() override {
    if (auto fn = getOperation().lookupSymbol<func::FuncOp>("main_graph"))
      planWorkspace(fn);
  }
};
} // namespace

} // namespace mlir::hip

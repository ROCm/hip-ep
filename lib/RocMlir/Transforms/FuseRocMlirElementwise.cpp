/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "KernelOutline.h"
#include "QLinearPlan.h"
#include "RocMlirElementwise.h"
#include "RocMlirFusionPredicates.h"

#include "hip/Conversion/HipToTosa/HipToTosaLegality.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"
#include "hip/RocMlir/Transforms/Passes.h"

#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SetVector.h>
#include <llvm/ADT/SmallVectorExtras.h>
#include <llvm/Support/Debug.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/IRMapping.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Interfaces/DestinationStyleOpInterface.h>

#include <optional>

#define DEBUG_TYPE "hip-fuse-rocmlir-elementwise"

namespace mlir::hip {

#define GEN_PASS_DEF_FUSEROCMLIRELEMENTWISEPASS
#define GEN_PASS_DEF_INLINEROCMLIRELEMENTWISEPASS
#include "hip/RocMlir/Transforms/Passes.h.inc"

void inlineRocMlirElementwise(RocMlirElementwiseOp op, RewriterBase &rewriter) {
  Block &body = op.getBody().front();
  auto yield = cast<YieldOp>(body.getTerminator());
  SmallVector<Value> arguments = {op.getCtx()};
  llvm::append_range(arguments, op.getInputs());
  rewriter.inlineBlockBefore(&body, op, arguments);
  // Read after the inline, which replaces the block arguments.
  SmallVector<Value> results(yield.getValues());
  rewriter.eraseOp(yield);
  rewriter.replaceOp(op, results);
}

namespace {

enum class Role { Compute, View, Dequantize, Quantize };

bool isStaticKernelIOValue(Value value) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  return type && type.hasStaticShape() && isKernelIOType(type);
}

// The operands an op reads as data: not the context and not a DPS init.
SmallVector<Value> getDataOperands(Operation *op) {
  auto dps = dyn_cast<DestinationStyleOpInterface>(op);
  if (!dps)
    return SmallVector<Value>(op->getOperands());
  SmallVector<Value> inputs;
  for (Value input : dps.getDpsInputs())
    if (!isa<ContextType>(input.getType()))
      inputs.push_back(input);
  return inputs;
}

// The anchor pass reads the integer operands of these dequantizes directly
// (planDequantizedConv), so they stay outside a module.
bool feedsPlannedDequantizedConv(Operation *op) {
  return isa<DequantizeLinearOp>(op) &&
         llvm::any_of(op->getUsers(), [](Operation *user) {
           return isa<ConvOp>(user) && isPlannedQLinear(user);
         });
}

// R1, R2: what a module may hold. A DPS op writes a tensor.empty init, which
// the module clones. A broadcast, a slice or a dynamic reshape gets no role
// and stays outside, as a module input. So does a rank-0 value, such as the
// dequantize of a scalar constant: the anchor pass recomputes it in the
// kernel, and as a module of its own it would take its readers away from the
// module of the anchor.
//
// `byteBool`: the module will not reach an anchor, so it also takes the ops
// with an ONNX BOOL result. It takes no op with a 64-bit integer, which
// rocMLIR can neither load nor store, constants included.
std::optional<Role> getRole(Operation *op, bool byteBool = false) {
  if (op->getNumResults() != 1 || op->getNumRegions() != 0)
    return std::nullopt;
  auto resultType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!resultType || resultType.getRank() == 0)
    return std::nullopt;
  if (byteBool && !(isStaticKernelIOValue(op->getResult(0)) &&
                    llvm::all_of(getDataOperands(op), isStaticKernelIOValue)))
    return std::nullopt;
  if (auto dps = dyn_cast<DestinationStyleOpInterface>(op)) {
    bool emptyInits = llvm::all_of(dps.getDpsInits(), [](Value init) {
      return init.getDefiningOp<tensor::EmptyOp>() != nullptr;
    });
    if (!emptyInits)
      return std::nullopt;
  }
  if (isa<TransposeOp>(op))
    return isTosaExpressiblePointwiseOp(op) ? std::optional(Role::View)
                                            : std::nullopt;
  if (isTosaLowerableReshape(op))
    return Role::View;
  if (isa<DequantizeLinearOp, QuantizeLinearOp>(op)) {
    if (!isTosaLowerableQdq(op) || feedsPlannedDequantizedConv(op))
      return std::nullopt;
    return isa<DequantizeLinearOp>(op) ? Role::Dequantize : Role::Quantize;
  }
  if (isTosaLowerableInKernel(op) || (byteBool && isTosaLowerableByteBool(op)))
    return Role::Compute;
  return std::nullopt;
}

// The ops of one module, grown from its first op in block order.
struct Module {
  SetVector<Operation *> ops;
  // The earliest op in block order; a pulled dequantize can precede the op
  // the module grew from.
  Operation *earliest = nullptr;

  void insert(Operation *op) {
    ops.insert(op);
    if (!earliest || op->isBeforeInBlock(earliest))
      earliest = op;
  }
  bool readsOutside(Operation *op) const {
    return llvm::any_of(op->getUsers(),
                        [&](Operation *user) { return !ops.contains(user); });
  }
};

class ModulePlanner {
public:
  // `byteBool`: see getRole. No anchor waits for an op any more, so such a
  // module also takes ops above it (canPull).
  explicit ModulePlanner(Block &block, bool byteBool = false)
      : block(block), byteBool(byteBool) {}

  SmallVector<Module> plan() {
    SmallVector<Module> modules;
    for (Operation &op : block) {
      if (assigned.contains(&op))
        continue;
      std::optional<Role> role = getRole(&op, byteBool);
      if (!role || !llvm::all_of(getDataOperands(&op), isStaticKernelIOValue))
        continue;
      Module module;
      module.insert(&op);
      grow(module);
      trim(module);
      if (!hasComputation(module))
        continue;
      assigned.insert_range(module.ops);
      modules.push_back(std::move(module));
    }
    return modules;
  }

private:
  void grow(Module &module) {
    bool grew = true;
    while (grew) {
      grew = false;
      SmallVector<Operation *> candidates;
      for (Operation *op : module.ops) {
        for (Operation *user : op->getUsers())
          if (user->getBlock() == &block && !module.ops.contains(user) &&
              !assigned.contains(user))
            candidates.push_back(user);
        for (Value operand : getDataOperands(op))
          if (Operation *def = operand.getDefiningOp();
              def && def->getBlock() == &block && !module.ops.contains(def) &&
              !assigned.contains(def) &&
              (byteBool || isa<DequantizeLinearOp>(def)))
            candidates.push_back(def);
      }
      llvm::sort(candidates, [](Operation *a, Operation *b) {
        return a->isBeforeInBlock(b);
      });
      candidates.erase(llvm::unique(candidates), candidates.end());
      for (Operation *candidate : candidates) {
        if (module.ops.contains(candidate))
          continue;
        // canJoin looks only at what the op reads, so an op above the module
        // (any op with `byteBool`, else a dequantize, which canJoin refuses)
        // has to pass canPull.
        bool isAbove =
            llvm::any_of(candidate->getUsers(), [&](Operation *user) {
              return module.ops.contains(user);
            });
        bool joins = !(byteBool && isAbove) && canJoin(candidate, module);
        if (!joins && !canPull(candidate, module))
          continue;
        module.insert(candidate);
        grew = true;
      }
    }
  }

  bool canJoin(Operation *op, const Module &module) const {
    std::optional<Role> role = getRole(op, byteBool);
    // R5: a dequantize only starts a module.
    if (!role || *role == Role::Dequantize)
      return false;
    auto resultType = cast<ShapedType>(op->getResult(0).getType());
    for (Value operand : getDataOperands(op)) {
      Operation *def = operand.getDefiningOp();
      if (def && module.ops.contains(def)) {
        // R5: a quantize ends a module.
        if (isa<QuantizeLinearOp>(def))
          return false;
        // R3: rocMLIR cannot invert a broadcast of an epilogue value.
        if (*role == Role::Compute &&
            cast<ShapedType>(operand.getType()).getShape() !=
                resultType.getShape())
          return false;
        continue;
      }
      // R6: what the kernel loads.
      if (!isStaticKernelIOValue(operand))
        return false;
      // R8: the module would read its own result through outside ops.
      if (dependsOnChain(operand, module.earliest, module.ops))
        return false;
    }
    return true;
  }

  // R5: a dequantize that only the module reads joins it from above, as the
  // other side of a residual add does, so the kernel loads its 8-bit input.
  // With `byteBool` any op above the module does. A compute op may also have
  // other readers, which makes its value a module result.
  bool canPull(Operation *op, const Module &module) const {
    std::optional<Role> role = getRole(op, byteBool);
    if (!role || *role == Role::Quantize ||
        (*role != Role::Dequantize && !byteBool))
      return false;
    if (module.readsOutside(op) &&
        (*role != Role::Compute || isBroadcastInside(op, module)))
      return false;
    if (byteBool && llvm::any_of(module.ops, [&](Operation *reader) {
          return readsThroughOutside(reader, op, module);
        }))
      return false;
    return llvm::all_of(getDataOperands(op), [&](Value operand) {
      return isStaticKernelIOValue(operand) &&
             !dependsOnChain(operand, module.earliest, module.ops);
    });
  }

  // R3 for an op that joins from above: whether a module op broadcasts its
  // value, or one computed from it. The kernel cannot also store such a value.
  bool isBroadcastInside(Operation *op, const Module &module) const {
    SmallVector<Operation *> worklist = {op};
    DenseSet<Operation *> visited;
    while (!worklist.empty()) {
      Operation *def = worklist.pop_back_val();
      if (!visited.insert(def).second)
        continue;
      ArrayRef<int64_t> shape =
          cast<ShapedType>(def->getResult(0).getType()).getShape();
      for (Operation *user : def->getUsers()) {
        if (!module.ops.contains(user))
          continue;
        if (getRole(user, byteBool) == Role::Compute &&
            cast<ShapedType>(user->getResult(0).getType()).getShape() != shape)
          return true;
        worklist.push_back(user);
      }
    }
    return false;
  }

  // R8 for an op that joins from above: whether `reader`, a module op, reads a
  // value that outside ops compute from the result of `op`.
  static bool readsThroughOutside(Operation *reader, Operation *op,
                                  const Module &module) {
    SetVector<Operation *> source;
    source.insert(op);
    return llvm::any_of(getDataOperands(reader), [&](Value operand) {
      Operation *def = operand.getDefiningOp();
      return def && def != op && !module.ops.contains(def) &&
             dependsOnChain(operand, op, source);
    });
  }

  // R4, R6: a value read outside is a module result, which needs a DPS init
  // and a type the kernel stores. Drop each op that breaks this, with
  // whatever in the module reads it, until none is left.
  void trim(Module &module) const {
    bool dropped = true;
    while (dropped) {
      dropped = false;
      for (Operation *op : module.ops) {
        if (!module.readsOutside(op))
          continue;
        auto type = cast<RankedTensorType>(op->getResult(0).getType());
        bool storable = isa<DestinationStyleOpInterface>(op) &&
                        isStaticKernelIOValue(op->getResult(0)) &&
                        type.getRank() > 0;
        if (storable)
          continue;
        dropWithReaders(module, op);
        dropped = true;
        break;
      }
    }
  }

  static void dropWithReaders(Module &module, Operation *root) {
    SmallVector<Operation *> worklist = {root};
    while (!worklist.empty()) {
      Operation *op = worklist.pop_back_val();
      if (!module.ops.remove(op))
        continue;
      llvm::append_range(worklist, op->getUsers());
    }
  }

  // R7: a module of views alone saves no kernel.
  bool hasComputation(const Module &module) const {
    return llvm::any_of(module.ops, [&](Operation *op) {
      return getRole(op, byteBool) != Role::View;
    });
  }

  Block &block;
  bool byteBool;
  DenseSet<Operation *> assigned;
};

// The readers of a module result that sit above the last module op, with
// whatever reads them in turn, in block order. They move below the new op.
// Returns nullopt if one feeds the module, which R8 rules out.
std::optional<SmallVector<Operation *>>
readersToMove(ArrayRef<Operation *> ops, const DenseSet<Operation *> &inModule,
              ArrayRef<Value> results) {
  DenseSet<Value> escaped(results.begin(), results.end());
  auto readsEscaped = [&](Operation *op) {
    WalkResult walk = op->walk([&](Operation *nested) {
      for (Value operand : nested->getOperands())
        if (escaped.contains(operand))
          return WalkResult::interrupt();
      return WalkResult::advance();
    });
    return walk.wasInterrupted();
  };
  SmallVector<Operation *> moved;
  if (ops.size() == 1)
    return moved;
  for (Operation &op : llvm::make_range(std::next(ops.front()->getIterator()),
                                        ops.back()->getIterator())) {
    if (inModule.contains(&op) || !readsEscaped(&op))
      continue;
    moved.push_back(&op);
    escaped.insert(op.result_begin(), op.result_end());
  }
  for (Operation *op : ops)
    for (Value operand : op->getOperands())
      if (!inModule.contains(operand.getDefiningOp()) &&
          escaped.contains(operand))
        return std::nullopt;
  return moved;
}

} // namespace

RocMlirElementwiseOp groupIntoRocMlirElementwise(ArrayRef<Operation *> opList,
                                                 RewriterBase &rewriter) {
  SmallVector<Operation *> ops(opList);
  if (ops.empty())
    return {};
  llvm::sort(ops,
             [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });
  DenseSet<Operation *> inModule(ops.begin(), ops.end());

  Value context;
  SetVector<Value> inputs;
  SmallVector<Value> results;
  for (Operation *op : ops) {
    for (Value operand : op->getOperands()) {
      if (isa<ContextType>(operand.getType())) {
        if (context && context != operand)
          return {};
        context = operand;
      }
    }
    for (Value operand : getDataOperands(op))
      if (!inModule.contains(operand.getDefiningOp()))
        inputs.insert(operand);
    if (llvm::any_of(op->getUsers(),
                     [&](Operation *user) { return !inModule.contains(user); }))
      results.push_back(op->getResult(0));
  }
  if (!context || results.empty())
    return {};
  std::optional<SmallVector<Operation *>> moved =
      readersToMove(ops, inModule, results);
  if (!moved)
    return {};

  Operation *last = ops.back();
  rewriter.setInsertionPointAfter(last);
  auto resultTypes =
      llvm::map_to_vector(results, [](Value v) { return v.getType(); });
  auto group = RocMlirElementwiseOp::create(
      rewriter, last->getLoc(), resultTypes, context, inputs.getArrayRef());
  Operation *after = group;
  for (Operation *op : *moved) {
    rewriter.moveOpAfter(op, after);
    after = op;
  }

  SmallVector<Type> argumentTypes = {context.getType()};
  SmallVector<Location> argumentLocs = {context.getLoc()};
  for (Value input : inputs) {
    argumentTypes.push_back(input.getType());
    argumentLocs.push_back(input.getLoc());
  }
  Block *body =
      rewriter.createBlock(&group.getBody(), {}, argumentTypes, argumentLocs);
  IRMapping mapping;
  mapping.map(context, body->getArgument(0));
  for (auto [input, argument] :
       llvm::zip(inputs, body->getArguments().drop_front()))
    mapping.map(input, argument);
  SmallVector<Operation *> inits;
  for (Operation *op : ops) {
    if (auto dps = dyn_cast<DestinationStyleOpInterface>(op)) {
      for (Value init : dps.getDpsInits()) {
        if (mapping.contains(init))
          continue;
        Operation *empty = init.getDefiningOp();
        rewriter.clone(*empty, mapping);
        inits.push_back(empty);
      }
    }
    rewriter.clone(*op, mapping);
  }
  YieldOp::create(
      rewriter, last->getLoc(),
      llvm::map_to_vector(results, [&](Value v) { return mapping.lookup(v); }));

  for (auto [value, replacement] : llvm::zip(results, group.getResults()))
    rewriter.replaceUsesWithIf(value, replacement, [&](OpOperand &use) {
      return !inModule.contains(use.getOwner());
    });
  for (Operation *op : llvm::reverse(ops))
    rewriter.eraseOp(op);
  for (Operation *empty : inits)
    if (empty->use_empty())
      rewriter.eraseOp(empty);
  return group;
}

bool formsElementwiseKernel(ArrayRef<Operation *> ops, ValueRange results) {
  DenseSet<Operation *> inKernel(ops.begin(), ops.end());
  int launches = 0;
  for (Operation *op : ops) {
    if (isTosaLowerableByteBool(op)) {
      ++launches;
      continue;
    }
    // rocMLIR would reject the kernel; skip the attempt, since the ops run
    // as HIP ops either way.
    if (!isSignlessSafeUnderUnsigned(op))
      return false;
    auto slice = dyn_cast<tensor::ExtractSliceOp>(op);
    if (isa<tensor::EmptyOp>(op) || isTosaLowerableReshape(op) ||
        (slice && isTosaLowerableSlice(slice)))
      continue;
    if (!isTosaLowerableInKernel(op) && !isTosaLowerableQdq(op))
      return false;
    ++launches;
  }
  if (launches < 2)
    return false;
  auto movesArgument = [&](Value result) {
    auto transpose = result.getDefiningOp<TransposeOp>();
    if (!transpose)
      return false;
    Value source = transpose.getInput();
    while (Operation *def = source.getDefiningOp()) {
      if (!inKernel.contains(def))
        break;
      if (!isTosaLowerableReshape(def))
        return false;
      source = def->getOperand(0);
    }
    return true;
  };
  return results.size() == 1 || llvm::none_of(results, movesArgument);
}

// The fusion views a ui8 argument that is a Where condition as i8 for every
// reader in the kernel. A reader that does not depend on the sign may share
// it. Any other, such as a less or a cast by value, would read 200 as -56: the
// importer types UINT8 like BOOL and the canonicalizer drops a cast between
// the two, so a condition can hold any byte.
static bool readsConditionBySign(const Module &module) {
  auto isOutsideByte = [&](Value value) {
    return getElementTypeOrSelf(value.getType()).isUnsignedInteger(8) &&
           !module.ops.contains(value.getDefiningOp());
  };
  DenseSet<Value> conditions;
  for (Operation *op : module.ops)
    if (auto where = dyn_cast<WhereOp>(op))
      if (isOutsideByte(where.getCondition()))
        conditions.insert(where.getCondition());
  return llvm::any_of(module.ops, [&](Operation *op) {
    bool neutral =
        isa<WhereOp>(op) || (isTosaLowerableByteBool(op) && !isa<LessOp>(op));
    return !neutral && llvm::any_of(getDataOperands(op), [&](Value operand) {
      return conditions.contains(operand);
    });
  });
}

// A group with a BOOL result that forms a kernel. rocMLIR takes no tensor
// without elements.
static bool makesByteBoolKernel(const Module &module) {
  SmallVector<Value> results;
  for (Operation *op : module.ops) {
    SmallVector<Value> values = getDataOperands(op);
    values.push_back(op->getResult(0));
    if (llvm::any_of(values, [](Value value) {
          return cast<ShapedType>(value.getType()).getNumElements() == 0;
        }))
      return false;
    if (module.readsOutside(op))
      results.push_back(op->getResult(0));
  }
  return llvm::any_of(module.ops, isTosaLowerableByteBool) &&
         formsElementwiseKernel(module.ops.getArrayRef(), results) &&
         !readsConditionBySign(module);
}

// Whether each of `groups` can become one op: no two or more of them feed each
// other, directly or through other ops of `block`.
static bool canGroupTogether(Block &block,
                             ArrayRef<SmallVector<Operation *>> groups) {
  // A node is a group, or one op outside every group.
  DenseMap<Operation *, unsigned> nodes;
  for (auto [index, ops] : llvm::enumerate(groups))
    for (Operation *op : ops)
      nodes[op] = index;
  unsigned count = groups.size();
  for (Operation &op : block)
    if (nodes.try_emplace(&op, count).second)
      ++count;
  SmallVector<DenseSet<unsigned>> readers(count);
  SmallVector<unsigned> waiting(count, 0);
  for (Operation &op : block) {
    unsigned node = nodes[&op];
    op.walk([&](Operation *nested) {
      for (Value operand : nested->getOperands()) {
        Operation *def = operand.getDefiningOp();
        if (!def || def->getBlock() != &block)
          continue;
        unsigned source = nodes[def];
        if (source != node && readers[source].insert(node).second)
          ++waiting[node];
      }
    });
  }
  SmallVector<unsigned> ready;
  for (unsigned node : llvm::seq(count))
    if (waiting[node] == 0)
      ready.push_back(node);
  unsigned done = 0;
  while (!ready.empty()) {
    ++done;
    for (unsigned reader : readers[ready.pop_back_val()])
      if (--waiting[reader] == 0)
        ready.push_back(reader);
  }
  return done == count;
}

void regroupWithByteBool(Block &block, RewriterBase &rewriter) {
  if (llvm::none_of(block,
                    [](Operation &op) { return isTosaLowerableByteBool(&op); }))
    return;
  SmallVector<SmallVector<Operation *>> groups;
  for (RocMlirElementwiseOp module :
       llvm::make_early_inc_range(block.getOps<RocMlirElementwiseOp>())) {
    SmallVector<Operation *> ops;
    for (Operation &op : module.getBody().front().without_terminator())
      if (!isa<tensor::EmptyOp>(op))
        ops.push_back(&op);
    groups.push_back(std::move(ops));
    rewriter.setInsertionPoint(module);
    inlineRocMlirElementwise(module, rewriter);
  }
  // All is decided before the first op moves. A new group replaces whole old
  // ones, and only when it forms a kernel and every other group still can, so
  // no kernel is lost and no launch is added.
  for (const Module &module : ModulePlanner(block, /*byteBool=*/true).plan()) {
    if (!makesByteBoolKernel(module))
      continue;
    auto isTaken = [&](Operation *op) { return module.ops.contains(op); };
    SmallVector<SmallVector<Operation *>> next;
    bool splitsGroup = false;
    for (ArrayRef<Operation *> ops : groups) {
      if (llvm::none_of(ops, isTaken))
        next.emplace_back(ops);
      else
        splitsGroup |= !llvm::all_of(ops, isTaken);
    }
    next.emplace_back(module.ops.begin(), module.ops.end());
    if (!splitsGroup && canGroupTogether(block, next))
      groups = std::move(next);
  }
  // The groups do not feed each other, so only one that nothing reads can fail
  // here, and its ops are dead.
  for (ArrayRef<Operation *> ops : groups)
    if (!groupIntoRocMlirElementwise(ops, rewriter))
      LLVM_DEBUG(llvm::dbgs() << "dead group left at " << *ops.front() << "\n");
}

namespace {

void materialize(const Module &module, RewriterBase &rewriter) {
  groupIntoRocMlirElementwise(
      SmallVector<Operation *>(module.ops.begin(), module.ops.end()), rewriter);
}

struct FuseRocMlirElementwisePass
    : public impl::FuseRocMlirElementwisePassBase<FuseRocMlirElementwisePass> {
  using impl::FuseRocMlirElementwisePassBase<
      FuseRocMlirElementwisePass>::FuseRocMlirElementwisePassBase;

  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    if (funcOp.getSymName() != "main_graph" || funcOp.isExternal())
      return;
    SmallVector<Module> modules =
        ModulePlanner(funcOp.getBody().front()).plan();
    IRRewriter rewriter(&getContext());
    for (const Module &module : modules)
      materialize(module, rewriter);
  }
};

struct InlineRocMlirElementwisePass
    : public impl::InlineRocMlirElementwisePassBase<
          InlineRocMlirElementwisePass> {
  void runOnOperation() override {
    SmallVector<RocMlirElementwiseOp> groups;
    getOperation().walk([&](RocMlirElementwiseOp op) { groups.push_back(op); });
    IRRewriter rewriter(&getContext());
    for (RocMlirElementwiseOp op : groups) {
      rewriter.setInsertionPoint(op);
      inlineRocMlirElementwise(op, rewriter);
    }
  }
};

} // namespace
} // namespace mlir::hip

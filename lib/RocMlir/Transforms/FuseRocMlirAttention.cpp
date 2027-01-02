/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Chooses the attention anchors of the rocMLIR fusion, once, and states the
// choice in the IR, where every later pass of the fusion reads it
// (isAttentionAnchor).
//
// An exporter can emit an attention as separate ops: a product of Q and K,
// ops on the scores, a softmax and a product with V. This pass wraps such
// ops in one hip.rocmlir_attention, which the anchor fusion outlines like a
// hip.multi_head_attention. The pass only collects the ops that can belong
// to an attention; whether they are one is the answer of
// describeRockAttention on the wrapped op, the one statement of that rule.
//
// A hip.multi_head_attention that a rocMLIR kernel takes gets the
// kRocMlirAnchorAttr attribute:
//
//   %r = hip.multi_head_attention(%ctx) ins(...) outs(%e) {num_heads = 4}
//
// becomes
//
//   %r = hip.multi_head_attention(%ctx) ins(...) outs(%e)
//          {hip.rocmlir_anchor, num_heads = 4}
//
// Every hip.multi_head_attention a kernel can take gets the attribute. Of the
// attentions in pieces, the pass chooses those for which the kernel pays
// (chooseAttentionKernel); a declined one keeps its ops.

#include "KernelOutline.h"
#include "RocMlirFusionPredicates.h"

#include "hip/Conversion/HipToTosa/HipToTosaLegality.h"
#include "hip/Dialect/Hip/IR/HipConstantData.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/RocMlir/Transforms/Passes.h"
#include "hip/RocMlir/Transforms/RocMlirAttentionProfit.h"
#include "hip/RocMlir/Transforms/RocMlirAttentionRegion.h"

#include <llvm/ADT/SetVector.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/JSON.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/IRMapping.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Interfaces/DestinationStyleOpInterface.h>

#include <functional>

namespace mlir::hip {

#define GEN_PASS_DEF_FUSEROCMLIRATTENTIONPASS
#define GEN_PASS_DEF_INLINEROCMLIRATTENTIONPASS
#include "hip/RocMlir/Transforms/Passes.h.inc"

void inlineRocMlirAttention(RocMlirAttentionOp op, RewriterBase &rewriter) {
  Block &body = op.getBody().front();
  auto yield = cast<YieldOp>(body.getTerminator());
  SmallVector<ConstantOp> constants(body.getOps<ConstantOp>());
  SmallVector<ReciprocalOp> reciprocals(body.getOps<ReciprocalOp>());
  SmallVector<Value> arguments = {op.getCtx()};
  llvm::append_range(arguments, op.getInputs());
  Operation *above = op->getPrevNode();
  rewriter.inlineBlockBefore(&body, op, arguments);
  // Read after the inlining, which replaced the block arguments and deleted
  // them with the block: a body may yield one of its arguments.
  Value result = yield.getValues()[0];
  rewriter.eraseOp(yield);
  rewriter.replaceOp(op, result);

  // The region took a copy of a constant that another op also reads. Two
  // carriers of one constant would also claim one serialization order.
  for (ConstantOp constant : constants) {
    for (Operation *before = above; before; before = before->getPrevNode()) {
      auto original = dyn_cast<ConstantOp>(before);
      if (!original ||
          original->getAttrDictionary() != constant->getAttrDictionary() ||
          original.getResult().getType() != constant.getResult().getType())
        continue;
      rewriter.replaceOp(constant, original.getResult());
      break;
    }
  }
  // The same for the reciprocal of such a constant, which is a scale.
  for (ReciprocalOp reciprocal : reciprocals) {
    for (Operation *before = above; before; before = before->getPrevNode()) {
      auto original = dyn_cast<ReciprocalOp>(before);
      if (!original || original.getX() != reciprocal.getX() ||
          original->getResult(0).getType() !=
              reciprocal->getResult(0).getType())
        continue;
      Value init = reciprocal.getY();
      rewriter.replaceOp(reciprocal, original->getResults());
      if (Operation *empty = init.getDefiningOp(); empty && empty->use_empty())
        rewriter.eraseOp(empty);
      break;
    }
  }
}

namespace {

DenseElementsAttr inlineValuesOf(Value value) {
  auto constant = value.getDefiningOp<ConstantOp>();
  if (!constant || !constant.getValueAttr())
    return {};
  return dyn_cast<DenseElementsAttr>(constant.getValueAttr());
}

// A constant that describeAttention reads from the body of the region: a
// scalar (a scale or a fill value), the reciprocal of one (a division by a
// constant arrives as a multiplication by it), or a causal mask. Any other
// constant, a position bias table for one, stays outside and is an input of
// the region, and then a kernel argument.
//
// A causal mask constant in the region is read as the causal mask of the
// kernel, which drops the keys behind the query after every other op on the
// scores. That is not the graph when a later op gives such a key a score
// again. With `causalInRegion` off the constant stays outside like any other
// tensor, and the region reads it in its place among the ops on the scores.
bool isCausalMaskOfRegion(Value value) {
  DenseElementsAttr values = inlineValuesOf(value);
  return values && values.getNumElements() != 1 && isCausalMaskConstant(values);
}

bool belongsInRegion(Value value, bool causalInRegion) {
  if (value.getDefiningOp<ReciprocalOp>())
    return getScalarFactor(value).has_value();
  DenseElementsAttr values = inlineValuesOf(value);
  return values && (values.getNumElements() == 1 ||
                    (causalInRegion && isCausalMaskConstant(values)));
}

// The ops of one candidate attention, collected from its softmax.
class Candidate {
public:
  explicit Candidate(MiopenSoftmaxOp softmax)
      : softmax(softmax), block(softmax->getBlock()) {}

  bool collect() {
    ops.insert(softmax);
    return collectProbabilities() && collectScores(softmax.getInput());
  }

  /// `causalInRegion`: a causal mask constant goes into the region, where
  /// it is the causal mask of the kernel; otherwise it is an input.
  RocMlirAttentionOp wrap(RewriterBase &rewriter, bool causalInRegion);

  /// Whether the last wrap took a causal mask constant into the region.
  bool tookCausalMask = false;

private:
  // A value that only the next op of the candidate reads.
  bool hasOneReaderHere(Value value) const {
    return value.hasOneUse() && value.getDefiningOp() &&
           value.getDefiningOp()->getBlock() == block;
  }

  // Down from the softmax: reshapes and casts, to the product with V.
  bool collectProbabilities() {
    Value value = softmax->getResult(0);
    while (value.hasOneUse()) {
      Operation *reader = *value.user_begin();
      if (reader->getBlock() != block)
        return false;
      ops.insert(reader);
      if (isa<MatmulOp>(reader)) {
        last = reader;
        return true;
      }
      if (!isa<CastOp>(reader) && !isTosaLowerableReshape(reader))
        return false;
      value = reader->getResult(0);
    }
    return false;
  }

  // Up from the softmax input to the product of Q and K. At an op with two
  // candidates for the scores, the first that leads to a product is taken.
  bool collectScores(Value value) {
    if (!hasOneReaderHere(value))
      return false;
    Operation *def = value.getDefiningOp();
    if (auto product = dyn_cast<MatmulOp>(def)) {
      ops.insert(def);
      // A scalar scale on Q or K that does not enlarge it joins the scale of
      // the scores, which the kernel applies behind the product. One that
      // enlarges stays in front, outside the region: the kernel takes it as
      // a prologue of that operand. Behind the product it would scale a
      // product that has already underflowed (Q = K = 2^-75 and a Q scale
      // of 2^75 give 2^-75 in the graph and 0 that way).
      for (Value operand : {product.getA(), product.getB()}) {
        Operation *scaled = operand.getDefiningOp();
        if (!scaled || !hasOneReaderHere(operand))
          continue;
        bool shrinks = false;
        if (auto mul = dyn_cast<MulOp>(scaled))
          shrinks = scalarScaleShrinks(mul.getLhs(), /*divides=*/false) ||
                    scalarScaleShrinks(mul.getRhs(), /*divides=*/false);
        else if (auto div = dyn_cast<DivOp>(scaled))
          shrinks = scalarScaleShrinks(div.getRhs(), /*divides=*/true);
        if (shrinks)
          ops.insert(scaled);
      }
      return true;
    }
    SmallVector<Value, 2> next;
    if (isTosaLowerableReshape(def)) {
      next = {def->getOperand(0)};
    } else if (auto cast = dyn_cast<CastOp>(def)) {
      next = {cast.getInput()};
    } else if (auto add = dyn_cast<AddOp>(def)) {
      next = {add.getLhs(), add.getRhs()};
    } else if (auto mul = dyn_cast<MulOp>(def)) {
      next = {mul.getLhs(), mul.getRhs()};
    } else if (auto div = dyn_cast<DivOp>(def)) {
      next = {div.getLhs()};
    } else if (auto where = dyn_cast<WhereOp>(def)) {
      next = {where.getX(), where.getY()};
    } else {
      return false;
    }
    for (Value operand : next) {
      size_t before = ops.size();
      if (collectScores(operand)) {
        ops.insert(def);
        return true;
      }
      while (ops.size() > before)
        ops.pop_back();
    }
    return false;
  }

  MiopenSoftmaxOp softmax;
  Block *block;
  // The second product, after which the region goes.
  Operation *last = nullptr;
  SetVector<Operation *> ops;
};

// Moves the candidate's ops into the body of one hip.rocmlir_attention, with
// the tensor.empty inits they write and the constants the description reads.
RocMlirAttentionOp Candidate::wrap(RewriterBase &rewriter,
                                   bool causalInRegion) {
  tookCausalMask = false;
  SmallVector<Operation *> ordered(ops.begin(), ops.end());
  llvm::sort(ordered,
             [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });

  Value context;
  SetVector<Value> inputs;
  // The inits and constants that go with the ops, each after what it reads.
  SetVector<Operation *> carried;
  std::function<void(Operation *)> carry = [&](Operation *def) {
    // Once for each producer: a producer that several paths share (the
    // dimension arithmetic of a dynamic tensor.empty) would otherwise be
    // walked once for each path, which is exponential in the depth.
    if (carried.contains(def))
      return;
    for (Value operand : def->getOperands())
      if (Operation *producer = operand.getDefiningOp())
        carry(producer);
    carried.insert(def);
  };
  for (Operation *op : ordered) {
    for (Value operand : op->getOperands()) {
      Operation *def = operand.getDefiningOp();
      if (isa<ContextType>(operand.getType())) {
        if (context && context != operand)
          return {};
        context = operand;
      } else if (def && ops.contains(def)) {
        continue;
      } else if (def && (isa<tensor::EmptyOp>(def) ||
                         belongsInRegion(operand, causalInRegion))) {
        tookCausalMask |= isCausalMaskOfRegion(operand);
        carry(def);
      } else if (isa<RankedTensorType>(operand.getType())) {
        inputs.insert(operand);
      } else {
        return {};
      }
    }
  }
  Value result = last->getResult(0);
  if (!context || !isa<RankedTensorType>(result.getType()))
    return {};
  // The region takes a copy of each carried op, and the original stays when
  // another op reads it. That is right only for an op without an effect and
  // without an input of its own: a static tensor.empty, a constant, the
  // reciprocal of one. A dynamic tensor.empty brings the producers of its
  // sizes, a call among them, which would then run twice also when the
  // region is put back. Such a candidate is left before the IR changes.
  for (Operation *def : carried)
    if (!isa<ConstantOp, ReciprocalOp>(def) &&
        !(isa<tensor::EmptyOp>(def) && def->getNumOperands() == 0))
      return {};

  rewriter.setInsertionPointAfter(last);
  auto region =
      RocMlirAttentionOp::create(rewriter, last->getLoc(), result.getType(),
                                 context, inputs.getArrayRef());
  SmallVector<Type> argumentTypes = {context.getType()};
  SmallVector<Location> argumentLocs = {context.getLoc()};
  for (Value input : inputs) {
    argumentTypes.push_back(input.getType());
    argumentLocs.push_back(input.getLoc());
  }
  Block *body =
      rewriter.createBlock(&region.getBody(), {}, argumentTypes, argumentLocs);
  IRMapping mapping;
  mapping.map(context, body->getArgument(0));
  for (auto [input, argument] :
       llvm::zip(inputs, body->getArguments().drop_front()))
    mapping.map(input, argument);
  // Each carried op goes in front of the first op that reads it.
  std::function<void(Operation *)> cloneWithCarried = [&](Operation *op) {
    for (Value operand : op->getOperands())
      if (Operation *def = operand.getDefiningOp();
          def && carried.contains(def) && !mapping.contains(operand))
        cloneWithCarried(def);
    rewriter.clone(*op, mapping);
  };
  for (Operation *op : ordered)
    cloneWithCarried(op);
  YieldOp::create(rewriter, last->getLoc(), ValueRange{mapping.lookup(result)});

  rewriter.replaceAllUsesWith(result, region.getResult());
  for (Operation *op : llvm::reverse(ordered))
    rewriter.eraseOp(op);
  for (Operation *def : llvm::reverse(carried))
    if (def->use_empty())
      rewriter.eraseOp(def);
  return region;
}

// The record of one decision, for the fusion report.
llvm::json::Object describeChoice(const AttentionDesc &desc,
                                  const AttentionTarget &target,
                                  const AttentionKernelChoice &choice) {
  std::string type;
  llvm::raw_string_ostream(type) << desc.elementType;
  return llvm::json::Object{
      {"kind", "attention"},
      {"op", desc.source->getName().getStringRef().str()},
      {"decision", choice.take ? "taken" : "declined"},
      {"reason", choice.reason},
      {"groups", desc.batch * desc.numHeads},
      {"queries", desc.seqQ},
      {"keys", desc.seqKV()},
      {"head", choice.profit.headDim},
      {"type", type},
      {"workgroups", choice.profit.workgroups},
      {"score_bytes", choice.profit.scoreBytes},
      {"compute_units", target.computeUnits},
      {"cache_bytes", target.lastLevelCacheBytes},
      {"max_f32_head", target.maxF32HeadDim},
  };
}

struct FuseRocMlirAttentionPass
    : public impl::FuseRocMlirAttentionPassBase<FuseRocMlirAttentionPass> {
  using FuseRocMlirAttentionPassBase::FuseRocMlirAttentionPassBase;

  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    if (funcOp.getSymName() != "main_graph" || funcOp.isExternal())
      return;
    Block &block = funcOp.getBody().front();
    SmallVector<MiopenSoftmaxOp> softmaxes(block.getOps<MiopenSoftmaxOp>());
    IRRewriter rewriter(&getContext());
    const AttentionTarget target{numCU, cacheBytes, maxF32HeadDim};
    std::vector<llvm::json::Object> records;
    // Whether the kernel is chosen for an attention that a kernel can take.
    auto choose = [&](const AttentionDesc &desc) {
      AttentionKernelChoice choice = chooseAttentionKernel(desc, target, force);
      records.push_back(describeChoice(desc, target, choice));
      return choice.take;
    };
    for (MiopenSoftmaxOp softmax : softmaxes) {
      // First with a causal mask constant as the causal mask of the kernel.
      // When that is not the attention of the graph (a later op gives a key
      // behind the query a score again), once more with the constant as an
      // input, which the region reads in its place among the ops.
      for (bool causalInRegion : {true, false}) {
        Candidate candidate(softmax);
        if (!candidate.collect())
          break;
        RocMlirAttentionOp region = candidate.wrap(rewriter, causalInRegion);
        if (!region)
          break;
        FailureOr<AttentionDesc> desc = describeRockAttention(region);
        if (succeeded(desc) && choose(*desc))
          break;
        // The ops go back in place; the softmax is the one of the body.
        softmax = *region.getBody().front().getOps<MiopenSoftmaxOp>().begin();
        rewriter.setInsertionPoint(region);
        inlineRocMlirAttention(region, rewriter);
        if (succeeded(desc) || !candidate.tookCausalMask)
          break;
      }
    }
    for (MultiHeadAttentionOp attention :
         block.getOps<MultiHeadAttentionOp>()) {
      AttentionDesc desc;
      if (canAnchorAttention(attention, &desc) && choose(desc))
        attention->setAttr(kRocMlirAnchorAttr, rewriter.getUnitAttr());
    }
    if (failed(writeRecords(records)))
      signalPassFailure();
  }

private:
  LogicalResult writeRecords(std::vector<llvm::json::Object> &records) {
    if (report.empty() || records.empty())
      return success();
    std::error_code error;
    std::unique_ptr<llvm::raw_fd_ostream> file;
    llvm::raw_ostream *os = &llvm::errs();
    if (report != "-") {
      file = std::make_unique<llvm::raw_fd_ostream>(report, error,
                                                    llvm::sys::fs::OF_Append);
      if (error) {
        getOperation()->emitError() << "cannot open fusion report '" << report
                                    << "': " << error.message();
        return failure();
      }
      os = file.get();
    }
    for (llvm::json::Object &record : records)
      *os << llvm::json::Value(std::move(record)) << "\n";
    os->flush();
    return success();
  }
};

struct InlineRocMlirAttentionPass
    : public impl::InlineRocMlirAttentionPassBase<InlineRocMlirAttentionPass> {
  void runOnOperation() override {
    SmallVector<RocMlirAttentionOp> regions;
    getOperation().walk([&](RocMlirAttentionOp op) { regions.push_back(op); });
    IRRewriter rewriter(&getContext());
    for (RocMlirAttentionOp op : regions) {
      rewriter.setInsertionPoint(op);
      inlineRocMlirAttention(op, rewriter);
    }
  }
};

} // namespace
} // namespace mlir::hip

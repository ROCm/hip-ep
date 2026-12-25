/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "FunctionRoles.h"
#include "GemmGemm.h"
#include "KernelOutline.h"
#include "QLinearPlan.h"
#include "QuantizedEpilogue.h"
#include "RocMlirElementwise.h"
#include "RocMlirFusionPredicates.h"

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"
#include "hip/Dialect/Hip/Transforms/RocMlirAttentionRegion.h"

#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallVectorExtras.h>
#include <llvm/Support/Debug.h>
#include <mlir/Analysis/TopologicalSortUtils.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/Dialect/UB/IR/UBOps.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/IRMapping.h>
#include <mlir/IR/PatternMatch.h>
#include <mlir/Interfaces/DestinationStyleOpInterface.h>
#include <mlir/Transforms/RegionUtils.h>

#include <functional>
#include <optional>

namespace mlir::hip {
#define GEN_PASS_DEF_FUSEROCMLIRANCHORPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

#define DEBUG_TYPE "fuse-rocmlir-anchor"

namespace {

enum class Decomposition {
  None,
  QLinearConv,
  QLinearMatMul,
  DequantizedConv,
  DequantizedMatMul,
  Int4Weights
};

void sortByBlockOrder(SmallVectorImpl<Operation *> &ops) {
  llvm::sort(ops,
             [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });
}

bool allEqual(ArrayAttr values, int64_t expected) {
  return llvm::all_of(values, [&](Attribute a) {
    return cast<IntegerAttr>(a).getInt() == expected;
  });
}

// The weights operand that an anchor's kernel can read as packed int4: the
// filter of a 1x1 convolution, or the B operand [K, N] of a matmul or gemm
// that does not transpose it.
OpOperand *getWeightOperand(Operation *anchor) {
  if (auto conv = dyn_cast<ConvOp>(anchor)) {
    if (conv.getGroup() != 1 || !allEqual(conv.getKernelShape(), 1) ||
        !allEqual(conv.getStrides(), 1) || !allEqual(conv.getPads(), 0) ||
        !allEqual(conv.getDilations(), 1))
      return nullptr;
    return &conv.getWeightsMutable();
  }
  if (auto matmul = dyn_cast<MatmulOp>(anchor))
    return matmul.getTransB() == 0 ? &matmul.getBMutable() : nullptr;
  if (auto gemm = dyn_cast<GemmOp>(anchor))
    return gemm.getTransB() == 0 ? &gemm.getInputBMutable() : nullptr;
  return nullptr;
}

// The weights dequantize that the kernel can read as 4-bit values: packed
// INT4 (signless i8 storage) or UINT4 (ui8 storage) of a constant or an
// argument. Its scale and zero point are per tensor, per output channel (a
// filter's axis 0, B's axis 1), or, for B, per block of K along axis 0. Two
// nibbles share a byte along the innermost dimension, so that extent is even.
DequantizeLinearOp getInt4Weights(Operation *anchor) {
  OpOperand *operand = getWeightOperand(anchor);
  if (!operand)
    return nullptr;
  auto dq = operand->get().getDefiningOp<DequantizeLinearOp>();
  if (!dq || !dq->hasOneUse() || !dq.getPackedInt4())
    return nullptr;
  bool filter = isa<ConvOp>(anchor);
  auto weightType = dyn_cast<RankedTensorType>(dq.getResult(0).getType());
  auto inputType = dyn_cast<RankedTensorType>(dq.getInput().getType());
  if (!weightType || !inputType || !weightType.hasStaticShape() ||
      weightType.getRank() != (filter ? 4 : 2) ||
      weightType.getDimSize(1) % 2 != 0 ||
      !isa<FloatType>(weightType.getElementType()))
    return nullptr;
  Type storage = inputType.getElementType();
  if (!storage.isSignlessInteger(8) && !storage.isUnsignedInteger(8))
    return nullptr;
  int64_t channelAxis = filter ? 0 : 1;
  int64_t channels = weightType.getDimSize(channelAxis);
  int64_t blockSize = dq.getBlockSize();
  SmallVector<int64_t> blockedShape;
  if (blockSize != 0) {
    int64_t depth = weightType.getDimSize(0);
    if (filter || dq.getAxis() != 0 || blockSize < 0 || depth % blockSize != 0)
      return nullptr;
    blockedShape = {depth / blockSize, channels};
  }
  auto isParam = [&](Value value, Type elementType) {
    auto type = dyn_cast<RankedTensorType>(value.getType());
    if (!type || !type.hasStaticShape() || type.getElementType() != elementType)
      return false;
    if (blockSize != 0)
      return type.getShape() == ArrayRef<int64_t>(blockedShape);
    return type.getNumElements() == 1 ||
           (type.getRank() == 1 && type.getDimSize(0) == channels &&
            dq.getAxis() == channelAxis);
  };
  if (!isParam(dq.getScale(), weightType.getElementType()))
    return nullptr;
  if (Value zp = dq.getZeroPoint(); zp && !isParam(zp, storage))
    return nullptr;
  Value weights = dq.getInput();
  if (!weights.getDefiningOp<ConstantOp>() && !isa<BlockArgument>(weights))
    return nullptr;
  return dq;
}

// The anchors and how each becomes the op that rocMLIR compiles. An i32
// matmul or convolution has an exact HIP kernel; outlining it asks rocMLIR to
// compile a non-quantized integer tosa op, which this pipeline does not
// establish. The i32 accumulator of a quantized anchor is its init, not an
// input. With `int4Weights`, a float convolution, matmul or gemm of packed-int4
// weights takes their dequantize into its kernel. With `attention`, an
// attention anchor (isAttentionAnchor: chosen by hip-fuse-rocmlir-attention
// and converted by convert-hip-to-tosa) is an anchor as it is: the conversion
// reads the operation itself, and its integer key padding mask is a kernel
// input.
std::optional<Decomposition> getAnchorKind(Operation *op, bool int4Weights,
                                           bool attention) {
  if (isa<MultiHeadAttentionOp, RocMlirAttentionOp>(op))
    return attention && isAttentionAnchor(op)
               ? std::optional(Decomposition::None)
               : std::nullopt;
  if (auto conv = dyn_cast<QLinearConvOp>(op))
    return conv->getNumResults() == 1 && planQLinearConv(conv)
               ? std::optional(Decomposition::QLinearConv)
               : std::nullopt;
  if (auto matmul = dyn_cast<QLinearMatMulOp>(op))
    return matmul->getNumResults() == 1 && planQLinearMatMul(matmul)
               ? std::optional(Decomposition::QLinearMatMul)
               : std::nullopt;
  if (!isAnchorOp(op))
    return std::nullopt;
  // An f64 dot stays on hipBLASLt as HIP_R_64F. rocMLIR's blockwise load
  // rejects f64.
  auto elementIsF64 = [](Type type) {
    auto shaped = dyn_cast<ShapedType>(type);
    Type element = shaped ? shaped.getElementType() : type;
    return element.isF64();
  };
  if (llvm::any_of(op->getOperandTypes(), elementIsF64) ||
      llvm::any_of(op->getResultTypes(), elementIsF64))
    return std::nullopt;
  if (auto conv = dyn_cast<ConvOp>(op); conv && planDequantizedConv(conv))
    return Decomposition::DequantizedConv;
  if (isa<MatmulOp, GemmOp>(op) && planDequantizedMatMul(op))
    return Decomposition::DequantizedMatMul;
  auto dps = cast<DestinationStyleOpInterface>(op);
  for (Value input : dps.getDpsInputs()) {
    auto shaped = dyn_cast<ShapedType>(input.getType());
    if (shaped && shaped.getElementType().isInteger(32))
      return std::nullopt;
  }
  for (Value operand : op->getOperands())
    if (auto type = dyn_cast<TensorType>(operand.getType());
        type && !type.hasStaticShape())
      return std::nullopt;
  if (int4Weights && getInt4Weights(op))
    return Decomposition::Int4Weights;
  return Decomposition::None;
}

// The activation operands a prologue may feed, as the anchor reads them once
// it is decomposed: a convolution or matmul of dequantizes reads the integer
// input.
SmallVector<std::pair<Value, bool>> getPrologueRoots(Operation *anchor,
                                                     Decomposition kind) {
  if (kind == Decomposition::DequantizedConv) {
    std::optional<DequantizedConvPlan> plan =
        planDequantizedConv(cast<ConvOp>(anchor));
    return {{plan->input, true}, {plan->weights, false}};
  }
  if (kind == Decomposition::DequantizedMatMul) {
    std::optional<DequantizedMatMulPlan> plan = planDequantizedMatMul(anchor);
    return {{plan->a, true}, {plan->b, false}};
  }
  return getInputRoots(anchor);
}

// Whether every op of `module` keeps an unsigned value's meaning when
// HipToTosa relabels the kernel to signless. Otherwise rocMLIR rejects the
// kernel; an elementwise kernel then runs as HIP ops, but a conv or gemm
// kernel has no such fallback and fails the compile.
bool keepsUnsignedMeaning(RocMlirElementwiseOp module) {
  return llvm::all_of(
      module.getBody().front().without_terminator(),
      [](Operation &op) { return isSignlessSafeUnderUnsigned(&op); });
}

bool holdsQdq(RocMlirElementwiseOp module) {
  return llvm::any_of(module.getBody().front(), [](Operation &op) {
    return isa<DequantizeLinearOp, QuantizeLinearOp>(op);
  });
}

// A static integer nearest upsample is a repeated read of the input: with
// asymmetric coordinates and floor rounding, output o copies input o / scale.
// round_prefer_floor matches that repeat only for scales 1 and 2, because a
// larger scale rounds some samples in the block to the next input pixel.
// rocMLIR convolution is 2D or 3D, and only spatial axes may grow. ResizeLayout
// rejects a resized N, and a resized C on a 5-D input, so a growth there must
// keep failing in hip.resize rather than start working through this view.
bool isNearestRepeatResize(ResizeOp resize) {
  if (!resize.getRuntimeScales().empty())
    return false;
  if (resize.getMode() != 0 || resize.getCoordTransform() != 1)
    return false;
  int64_t nearest = resize.getNearestMode();
  if (nearest != 0 && nearest != 2)
    return false;

  auto inType = dyn_cast<RankedTensorType>(resize.getInput().getType());
  auto outType = dyn_cast<RankedTensorType>(resize.getResult(0).getType());
  if (!inType || !outType || !inType.hasStaticShape() ||
      !outType.hasStaticShape() || inType.getRank() != outType.getRank())
    return false;
  if (inType.getRank() != 4 && inType.getRank() != 5)
    return false;

  bool grew = false;
  SmallVector<int64_t> ratios;
  ratios.reserve(inType.getRank());
  for (auto [axis, dims] :
       llvm::enumerate(llvm::zip(inType.getShape(), outType.getShape()))) {
    auto [inDim, outDim] = dims;
    if (inDim <= 0 || outDim < inDim || outDim % inDim != 0)
      return false;
    int64_t ratio = outDim / inDim;
    if (axis < 2 && ratio != 1)
      return false;
    if (ratio > 1)
      grew = true;
    if (nearest == 0 && ratio > 2)
      return false;
    ratios.push_back(ratio);
  }
  if (!grew)
    return false;

  // The runtime samples with the attribute scale, not out/in. A near-integer
  // value such as 2.0000004 for an 8 -> 16 resize still grows by 2, but
  // floor(o / scale) disagrees with the repeat view's o / 2, so reject it.
  if (ArrayAttr scales = resize.getScalesAttr()) {
    if (static_cast<int64_t>(scales.size()) != inType.getRank())
      return false;
    for (auto [attr, ratio] : llvm::zip(scales.getValue(), ratios)) {
      double scale = cast<FloatAttr>(attr).getValueAsDouble();
      if (scale != static_cast<double>(ratio))
        return false;
    }
  }
  return true;
}

// [N, C, H, W] -> [N, C, H, 1, W, 1] -> broadcast the new axes to the integer
// scale -> [N, C, H*scale, W*scale]. Axes with scale 1 are left unchanged.
Value buildNearestRepeatView(RewriterBase &rewriter, Location loc,
                             Value context, Value input, Type resultType) {
  auto inType = cast<RankedTensorType>(input.getType());
  auto outType = cast<RankedTensorType>(resultType);
  ArrayRef<int64_t> inShape = inType.getShape();
  ArrayRef<int64_t> outShape = outType.getShape();

  SmallVector<int64_t> splitShape;
  SmallVector<int64_t> broadcastShape;
  SmallVector<ReassociationIndices> reassoc;
  int64_t axis = 0;
  for (int64_t i = 0, rank = inType.getRank(); i < rank; ++i) {
    int64_t scale = outShape[i] / inShape[i];
    ReassociationIndices group;
    group.push_back(axis++);
    splitShape.push_back(inShape[i]);
    broadcastShape.push_back(inShape[i]);
    if (scale > 1) {
      group.push_back(axis++);
      splitShape.push_back(1);
      broadcastShape.push_back(scale);
    }
    reassoc.push_back(std::move(group));
  }

  Type elemType = inType.getElementType();
  auto splitType = RankedTensorType::get(splitShape, elemType);
  SmallVector<OpFoldResult> splitFolds;
  for (int64_t dim : splitShape)
    splitFolds.push_back(rewriter.getIndexAttr(dim));
  Value split = tensor::ExpandShapeOp::create(rewriter, loc, splitType, input,
                                              reassoc, splitFolds);

  if (splitShape == broadcastShape)
    return tensor::CollapseShapeOp::create(rewriter, loc, outType, split,
                                           reassoc);

  auto shapeType = RankedTensorType::get(
      {static_cast<int64_t>(broadcastShape.size())}, rewriter.getI64Type());
  Value shape = arith::ConstantOp::create(
      rewriter, loc, shapeType,
      DenseIntElementsAttr::get(shapeType, broadcastShape));
  Value init = tensor::EmptyOp::create(rewriter, loc, broadcastShape, elemType);
  Value expanded = ExpandOp::create(rewriter, loc, context, split, shape, init)
                       ->getResult(0);
  return tensor::CollapseShapeOp::create(rewriter, loc, outType, expanded,
                                         reassoc);
}

// One kernel: an anchor and the modules it takes.
struct KernelPlan {
  Operation *anchor;
  Decomposition kind;
  // The modules that read the anchor's results, in block order.
  SmallVector<Operation *> epilogue;
  // The modules that feed the anchor's activation operands.
  SetVector<Operation *> prologue;
};

// The ops of one rock.kernel and the values it reads from outside. The chain
// is the anchor and its epilogue ops and modules in block order; a module
// stays one op here, and is inlined only in the outlined kernel.
class KernelRegion {
public:
  // keepQdqOut: the anchor reloads its activations more than
  // kMaxPrologueLoads times, so a lone quantize or dequantize on an input
  // stays outside, as planPrologue keeps a QDQ module outside.
  KernelRegion(Operation *anchor, const SetVector<Operation *> &prologue,
               const DenseSet<Operation *> &claimed, bool keepQdqOut)
      : anchor(anchor), prologue(prologue), claimed(claimed),
        keepQdqOut(keepQdqOut) {}

  Operation *getEnd() const { return end; }
  ArrayRef<Value> getResults() const { return results; }
  Value getContext() const { return context; }
  SetVector<Value> &getOperands() { return operands; }
  SetVector<Operation *> &getOps() { return ops; }
  ArrayRef<ResizeOp> getNearestUpsamples() const { return nearestUpsamples; }

  void setChain(ArrayRef<Operation *> chain);
  // Returns why the region cannot be outlined, or null when it can; `moved`
  // then holds the readers to move below the dispatch.
  const char *complete(ArrayRef<std::pair<Value, bool>> roots,
                       SmallVector<Operation *> &moved);

private:
  bool takeContext();
  void cloneInlineScalars();
  void absorbInt4Weights();
  void absorbInputProducers(ArrayRef<std::pair<Value, bool>> roots);
  void absorbNearestUpsamples();
  void absorbOperandFreeProducers();
  void collectRemainingOperands();
  std::optional<SmallVector<Operation *>> readersToMove() const;

  Operation *anchor;
  const SetVector<Operation *> &prologue;
  // The ops that some plan takes; only this plan's prologue may be absorbed.
  const DenseSet<Operation *> &claimed;
  bool keepQdqOut;
  Operation *end = nullptr;
  SmallVector<Value> results;
  Value context;
  SetVector<Value> operands;
  SetVector<Operation *> ops;
  // What the epilogue reads from outside: the residuals, biases, and scales.
  SmallVector<Value> epilogueInputs;
  // Nearest upsamples rebuilt as a view inside the kernel. Their results stay
  // operands of the anchor in main_graph and are mapped at clone time.
  SmallVector<ResizeOp> nearestUpsamples;
};

// Each chain value read outside becomes a kernel result, in chain order.
void KernelRegion::setChain(ArrayRef<Operation *> chain) {
  SetVector<Operation *> inChain(chain.begin(), chain.end());
  for (Operation *op : chain) {
    auto dps = dyn_cast<DestinationStyleOpInterface>(op);
    SmallVector<Value> inputs = dps ? SmallVector<Value>(dps.getDpsInputs())
                                    : SmallVector<Value>(op->getOperands());
    if (op != anchor) {
      llvm::erase_if(inputs, [&](Value input) {
        return inChain.contains(input.getDefiningOp());
      });
      llvm::append_range(epilogueInputs, inputs);
    }
    operands.insert_range(inputs);
    if (dps)
      for (Value init : dps.getDpsInits())
        // An init with no producer is a block argument, which cannot be
        // cloned. It is picked up as a kernel argument later instead.
        if (Operation *initOp = init.getDefiningOp())
          ops.insert(initOp);
    ops.insert(op);
  }
  end = chain.back();
  for (Operation *op : chain)
    for (Value result : op->getResults())
      if (llvm::any_of(result.getUsers(), [&](Operation *user) {
            return !inChain.contains(user);
          }))
        results.push_back(result);
}

bool KernelRegion::takeContext() {
  if (operands.empty() || !isa<ContextType>(operands.front().getType()))
    return false;
  context = operands.front();
  operands.remove(context);
  return true;
}

// Pointwise scalar literals belong in the outlined subgraph, not the kernel
// ABI. Clone only inline constants, and for a quantized anchor the dequantizes
// and reciprocals of them its epilogue reads: a dynamic Clip bound remains an
// argument.
void KernelRegion::cloneInlineScalars() {
  SetVector<Value> kernelOperands;
  bool quantized = isQuantizedAnchor(anchor);
  for (Value operand : operands) {
    if (isInlineScalarConstant(operand) ||
        (quantized && isConstantScalarExpr(operand))) {
      collectConstantScalarExpr(operand, ops);
      continue;
    }
    kernelOperands.insert(operand);
  }
  operands = std::move(kernelOperands);
}

// A split MatMulNBits reaches its matmul anchor as unpack_int4 and a blocked
// dequantize_linear feeding hip.matmul {transB = 1}. Both belong in the rock
// kernel: HipToTosa turns them into a nibble extract, a block broadcast, and
// tosa.matmul. An inline dense zero point, including the synthesized default
// 8, is cloned with the operand-free producers. A file- or memory-backed zero
// point has no dense value to lower, so it is a kernel argument, as are the
// packed bytes and the scales.
//
// hip.dequant_bnb4 stays outside the kernel. Absorbing it makes HipToTosa
// emit a tosa.gather of the codebook over every weight element, which rocMLIR
// marks illegal. The matmul reads the dequantized weight.
void KernelRegion::absorbInt4Weights() {
  SmallVector<Value> weights;
  for (Value operand : operands) {
    auto dequant = operand.getDefiningOp<DequantizeLinearOp>();
    if (!dequant || !dequant->hasOneUse() || dequant.getPackedInt4() ||
        dequant.getBlockSize() == 0)
      continue;
    auto unpack = dequant.getInput().getDefiningOp<UnpackInt4Op>();
    if (unpack && unpack->hasOneUse())
      weights.push_back(operand);
  }
  for (Value value : weights) {
    auto dequant = value.getDefiningOp<DequantizeLinearOp>();
    auto unpack = dequant.getInput().getDefiningOp<UnpackInt4Op>();
    ops.insert(dequant);
    ops.insert(unpack);
    operands.remove(value);
    operands.insert(unpack.getPacked());
    operands.insert(dequant.getScale());
    if (Value zp = dequant.getZeroPoint(); zp && !isInlineDenseConstant(zp))
      operands.insert(zp);
  }
}

// Pulls the producers of kernel inputs into the kernel: the prologue modules
// of the plan, any input view, and on a root that permits it a unary
// pointwise op. A producer is absorbed only when the kernel is its only
// reader; one that keeps running for another reader saves nothing. The
// decomposition of a convolution of dequantizes leaves its dequantizes behind,
// dead until the pass erases them. They still read the integer input, but they
// never run, so an input view does not count them as readers.
void KernelRegion::absorbInputProducers(
    ArrayRef<std::pair<Value, bool>> roots) {
  auto onlyReadInKernel = [&](Operation *op) {
    bool view = allowsInputView(op);
    return llvm::all_of(op->getUsers(), [&](Operation *user) {
      return ops.contains(user) || (view && isOpTriviallyDead(user));
    });
  };
  SmallVector<Value> original(operands.begin(), operands.end());
  DenseMap<Value, SmallVector<Value>> replacedBy;
  SmallVector<std::pair<Value, bool>> worklist(roots.begin(), roots.end());
  for (Value input : epilogueInputs)
    worklist.push_back({input, false});

  while (!worklist.empty()) {
    auto [value, allowPointwise] = worklist.pop_back_val();
    if (!operands.contains(value))
      continue;
    Operation *producer = value.getDefiningOp();
    if (!producer || ops.contains(producer) || !onlyReadInKernel(producer) ||
        (claimed.contains(producer) && !prologue.contains(producer)))
      continue;
    std::optional<SmallVector<Value>> dataInputs =
        getDataInputs(producer, context);
    if (!dataInputs)
      continue;
    SmallVector<Value> inputs;
    for (Value input : *dataInputs)
      if (!isInlineScalarConstant(input))
        inputs.push_back(input);
    bool lonePrologueOp =
        allowPointwise && isFusablePrologue(producer) && inputs.size() == 1 &&
        !(keepQdqOut && isa<DequantizeLinearOp, QuantizeLinearOp>(producer));
    auto module = dyn_cast<RocMlirElementwiseOp>(producer);
    bool keepsMeaning = module ? keepsUnsignedMeaning(module)
                               : isSignlessSafeUnderUnsigned(producer);
    bool absorb = (prologue.contains(producer) || allowsInputView(producer) ||
                   lonePrologueOp) &&
                  keepsMeaning;
    if (!absorb || !llvm::all_of(inputs, isStaticTensor) ||
        !llvm::all_of(inputs, isKernelIOValue))
      continue;

    ops.insert(producer);
    for (Value result : producer->getResults())
      operands.remove(result);
    if (auto dps = dyn_cast<DestinationStyleOpInterface>(producer))
      for (Value init : dps.getDpsInits())
        if (Operation *initOp = init.getDefiningOp())
          ops.insert(initOp);
    for (Value input : *dataInputs) {
      if (isInlineScalarConstant(input)) {
        ops.insert(input.getDefiningOp());
        continue;
      }
      operands.insert(input);
      replacedBy[value].push_back(input);
      worklist.push_back({input, allowPointwise});
    }
  }

  // An absorbed producer's inputs take the place of the value it produced,
  // so the kernel arguments keep the order of the anchor's operands.
  SetVector<Value> ordered;
  std::function<void(Value)> place = [&](Value value) {
    if (operands.contains(value))
      ordered.insert(value);
    for (Value input : replacedBy.lookup(value))
      place(input);
  };
  for (Value value : original)
    place(value);
  assert(ordered.size() == operands.size() && "kernel argument lost");
  operands = std::move(ordered);
}

// A nearest integer upsample that only this kernel reads is a view of the
// smaller tensor. Pass that tensor in and rebuild the view inside the kernel;
// leaving hip.resize outside would still write the expanded copy. This takes
// the upsample in front of a convolution's input, and one that the epilogue
// reads, such as the upsampled operand of the Add behind a convolution. Input
// views the kernel has absorbed (a crop of the upsampled tensor, say) sit
// between the upsample and the anchor, so the candidate is the value those
// views read. Only views are walked: a resize behind a pointwise prologue or a
// module keeps its hip.resize, since the repeat view is only checked for the
// anchor's own operands.
void KernelRegion::absorbNearestUpsamples() {
  auto throughAbsorbedViews = [&](Value value) {
    while (Operation *def = value.getDefiningOp()) {
      if (!ops.contains(def) || !allowsInputView(def))
        break;
      std::optional<SmallVector<Value>> dataInputs =
          getDataInputs(def, context);
      if (!dataInputs || dataInputs->size() != 1)
        break;
      value = dataInputs->front();
    }
    return value;
  };
  SmallVector<Value> candidates;
  if (auto conv = dyn_cast<ConvOp>(anchor))
    candidates.push_back(throughAbsorbedViews(conv.getInput()));
  else if (auto conv = dyn_cast<QuantConvOp>(anchor))
    candidates.push_back(throughAbsorbedViews(conv.getInput()));
  else if (auto conv = dyn_cast<QLinearConvOp>(anchor))
    candidates.push_back(throughAbsorbedViews(conv.getInput()));
  for (Value input : epilogueInputs)
    candidates.push_back(throughAbsorbedViews(input));

  for (Value input : candidates) {
    if (!operands.contains(input))
      continue;
    auto resize = input.getDefiningOp<ResizeOp>();
    if (!resize || !resize->hasOneUse() || !isNearestRepeatResize(resize) ||
        llvm::is_contained(nearestUpsamples, resize))
      continue;
    if (!llvm::all_of(resize->getUsers(),
                      [&](Operation *user) { return ops.contains(user); }))
      continue;
    Value root = resize.getInput();
    if (!isStaticTensor(root) || !isKernelIOValue(root))
      continue;

    SmallVector<Value> ordered(operands.begin(), operands.end());
    for (Value &operand : ordered)
      if (operand == input)
        operand = root;
    operands.clear();
    operands.insert_range(ordered);
    nearestUpsamples.push_back(resize);
  }
}

// `ops` is cloned into an IsolatedFromAbove func, so every value it reads has
// to resolve inside that func: a materialised destination, such as the
// reshape of an empty that widens a 1-D convolution, travels with the ops that
// use it. Values already headed for the argument list stay there.
void KernelRegion::absorbOperandFreeProducers() {
  SmallVector<Operation *> worklist(ops.begin(), ops.end());
  while (!worklist.empty()) {
    Operation *op = worklist.pop_back_val();
    for (Value operand : op->getOperands()) {
      if (operands.contains(operand))
        continue;
      Operation *producer = operand.getDefiningOp();
      if (!producer || ops.contains(producer))
        continue;
      if (producer->getNumOperands() != 0 || !isMemoryEffectFree(producer))
        continue;
      ops.insert(producer);
      worklist.push_back(producer);
    }
  }
}

void KernelRegion::collectRemainingOperands() {
  DenseSet<Value> rewritten;
  for (ResizeOp resize : nearestUpsamples)
    rewritten.insert(resize.getResult(0));
  for (Operation *op : ops)
    for (Value operand : op->getOperands())
      if (operand != context && !rewritten.contains(operand) &&
          !ops.contains(operand.getDefiningOp()))
        operands.insert(operand);
  // Cloning follows this order, so a producer has to come before its reader.
  ops = topologicalSort(ops);
}

// The dispatch goes where the end is, so an outside reader of an earlier
// result that sits above the end has to move below the dispatch, together
// with whatever reads it in turn. Returns them in block order, or nullopt if
// one feeds the kernel.
std::optional<SmallVector<Operation *>> KernelRegion::readersToMove() const {
  SmallVector<Operation *> moved;
  DenseSet<Value> escaped;
  Operation *first = nullptr;
  for (Value result : results) {
    Operation *def = result.getDefiningOp();
    if (def == end)
      continue;
    escaped.insert(result);
    if (!first || def->isBeforeInBlock(first))
      first = def;
  }
  if (!first)
    return moved;
  auto readsEscaped = [&](Operation *op) {
    WalkResult walk = op->walk([&](Operation *nested) {
      for (Value operand : nested->getOperands())
        if (escaped.contains(operand))
          return WalkResult::interrupt();
      return WalkResult::advance();
    });
    return walk.wasInterrupted();
  };
  for (Operation &op :
       llvm::make_range(std::next(first->getIterator()), end->getIterator())) {
    if (ops.contains(&op) || !readsEscaped(&op))
      continue;
    moved.push_back(&op);
    escaped.insert(op.result_begin(), op.result_end());
  }
  for (Value operand : operands)
    if (escaped.contains(operand))
      return std::nullopt;
  return moved;
}

const char *KernelRegion::complete(ArrayRef<std::pair<Value, bool>> roots,
                                   SmallVector<Operation *> &moved) {
  if (!takeContext())
    return "first operand not hip.context";
  cloneInlineScalars();
  absorbInt4Weights();
  absorbInputProducers(roots);
  absorbNearestUpsamples();
  absorbOperandFreeProducers();
  collectRemainingOperands();
  if (!llvm::all_of(operands, isKernelIOValue) ||
      !llvm::all_of(results, isKernelIOValue))
    return "a kernel argument or result has an integer wider than 32 bits";
  std::optional<SmallVector<Operation *>> readers = readersToMove();
  if (!readers)
    return "an outside reader of a kernel result feeds the kernel";
  moved = std::move(*readers);
  return nullptr;
}

/// rocMLIR's arithmetic uses signless integers. ONNX BOOL is ui8 in the
/// importer, but a Where condition is a one-byte 0/1 mask, so the outlined
/// kernel can safely view that argument as i8. The dispatch continues to pass
/// the original ui8 buffer; only the private kernel signature is normalized.
Type getKernelArgumentType(Value operand, const SetVector<Operation *> &ops) {
  Type type = promoteRankZero(operand.getType());
  auto tensorType = dyn_cast<RankedTensorType>(type);
  if (!tensorType || !tensorType.getElementType().isUnsignedInteger(8))
    return type;
  auto isCondition = [](Value value) {
    return llvm::any_of(value.getUsers(), [&](Operation *user) {
      auto where = dyn_cast<WhereOp>(user);
      return where && where.getCondition() == value;
    });
  };
  for (Operation *op : ops) {
    auto where = dyn_cast<WhereOp>(op);
    if (where && where.getCondition() == operand)
      return tensorType.clone(IntegerType::get(type.getContext(), 8));
    // A module or an attention region reads the operand through a block
    // argument of its body.
    if (!isa<RocMlirElementwiseOp, RocMlirAttentionOp>(op))
      continue;
    for (auto [input, argument] :
         llvm::zip(op->getOperands().drop_front(),
                   op->getRegion(0).front().getArguments().drop_front()))
      if (input == operand && isCondition(argument))
        return tensorType.clone(IntegerType::get(type.getContext(), 8));
  }
  return type;
}

// The ops of one kernel, as the outline takes them: `ops` in clone order, the
// dispatch at `end`, and `moved` the outside readers to put below it.
struct KernelParts {
  Operation *end;
  Value context;
  const SetVector<Value> &operands;
  const SetVector<Operation *> &ops;
  ArrayRef<Value> results;
  ArrayRef<Operation *> moved;
  ArrayRef<ResizeOp> nearestUpsamples;
};

// `rankOneShape` is the shape operand of every rank-0 promotion in the block,
// made once by the first kernel that needs it.
RocMlirOp outline(const KernelParts &parts, bool elementwise,
                  RewriterBase &rewriter, int &counter, StringRef arch,
                  Value &rankOneShape) {
  Operation *end = parts.end;
  Value context = parts.context;
  const SetVector<Value> &operands = parts.operands;
  const SetVector<Operation *> &ops = parts.ops;
  ArrayRef<Value> results = parts.results;
  auto resultTypes =
      llvm::map_to_vector(results, [](Value v) -> Type { return v.getType(); });
  Location loc = rewriter.getUnknownLoc();

  auto parentModule = end->getParentOfType<ModuleOp>();
  func::FuncOp kernel;
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(parentModule.getBody());
    auto funcType = rewriter.getFunctionType(
        llvm::map_to_vector(
            operands, [&](Value v) { return getKernelArgumentType(v, ops); }),
        resultTypes);
    kernel = func::FuncOp::create(
        rewriter, loc,
        rocMlirKernelName(parentModule, ops.getArrayRef(), counter), funcType);
    kernel->setAttr(kRockKernelAttrName, rewriter.getUnitAttr());
    if (elementwise)
      kernel->setAttr("rock.nongemm", rewriter.getUnitAttr());
    if (!arch.empty())
      kernel->setAttr("rock.arch", rewriter.getStringAttr(arch));
    Block *body = kernel.addEntryBlock();
    rewriter.setInsertionPointToStart(body);
    IRMapping mapping;
    mapping.map(context,
                ub::PoisonOp::create(rewriter, loc, context.getType()));
    for (auto [index, operand] : llvm::enumerate(operands))
      mapping.map(operand, body->getArgument(index));
    for (ResizeOp resize : parts.nearestUpsamples) {
      Value viewed = buildNearestRepeatView(
          rewriter, resize.getLoc(), mapping.lookup(context),
          mapping.lookup(resize.getInput()), resize.getResult(0).getType());
      mapping.map(resize.getResult(0), viewed);
    }
    // The choice of an attention anchor is consumed here: in the kernel the
    // operation is the operation again.
    for (Operation *op : ops)
      rewriter.clone(*op, mapping)->removeAttr(kRocMlirAnchorAttr);
    func::ReturnOp::create(rewriter, loc,
                           llvm::map_to_vector(results, [&](Value v) {
                             return mapping.lookup(v);
                           }));
    // A cloned module can read a rank-0 operand that the signature promoted
    // to tensor<1xT> while its block argument is still tensor<T>. Inlining
    // ends that: the body's ops then read the tensor<1xT> argument, which
    // they broadcast. A rank-0 result never joins a module (getRole), and a
    // quantize or dequantize takes a one-element scale as per-tensor.
    SmallVector<RocMlirElementwiseOp> modules(
        body->getOps<RocMlirElementwiseOp>());
    for (RocMlirElementwiseOp module : modules)
      inlineRocMlirElementwise(module, rewriter);
    // An attention region stays whole: convert-hip-to-tosa describes it. Its
    // body reads each input as the kernel passes it (a byte mask as i8).
    for (RocMlirAttentionOp region : body->getOps<RocMlirAttentionOp>())
      for (auto [input, argument] :
           llvm::zip(region.getInputs(),
                     region.getBody().front().getArguments().drop_front()))
        argument.setType(input.getType());
  }

  Operation *last = end;
  for (Operation *op : parts.moved) {
    rewriter.moveOpAfter(op, last);
    last = op;
  }
  rewriter.setInsertionPointAfter(end);

  // The graph outside keeps its rank-0 value; only what crosses into the
  // kernel is reshaped, so the dispatch matches the signature built above.
  SmallVector<Value> dispatchOperands;
  for (Value operand : operands) {
    Type promoted = promoteRankZero(operand.getType());
    if (promoted == operand.getType()) {
      dispatchOperands.push_back(operand);
      continue;
    }
    if (!rankOneShape) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(end->getBlock());
      auto shapeType = RankedTensorType::get({1}, rewriter.getIndexType());
      rankOneShape = arith::ConstantOp::create(
          rewriter, loc, shapeType,
          DenseIntElementsAttr::get(shapeType, ArrayRef<int64_t>{1}));
    }
    dispatchOperands.push_back(tensor::ReshapeOp::create(
        rewriter, loc, promoted, operand, rankOneShape));
  }

  // A DPS result keeps its own init; a module result gets an empty one.
  SmallVector<Value> inits;
  for (Value result : results) {
    auto owner = cast<OpResult>(result);
    if (auto dps = dyn_cast<DestinationStyleOpInterface>(owner.getOwner())) {
      inits.push_back(dps.getTiedOpOperand(owner)->get());
      continue;
    }
    auto type = cast<RankedTensorType>(result.getType());
    inits.push_back(tensor::EmptyOp::create(rewriter, loc, type.getShape(),
                                            type.getElementType()));
  }
  auto dispatch =
      RocMlirOp::create(rewriter, loc, resultTypes, SymbolRefAttr::get(kernel),
                        context, dispatchOperands, inits);
  for (auto [value, replacement] : llvm::zip(results, dispatch.getResults()))
    rewriter.replaceUsesWithIf(value, replacement, [&](OpOperand &use) {
      return !ops.contains(use.getOwner());
    });
  for (Operation *op : llvm::reverse(ops))
    if (op->use_empty() && (!isa<ConstantOp>(op) || isOpTriviallyDead(op)))
      rewriter.eraseOp(op);
  // A pointwise epilogue replaces the module, not the convolution. Drop those
  // intermediates first so an absorbed resize is use_empty. Only a
  // tensor.empty destination is safe to drop: a side-effecting producer of
  // the outs() buffer must stay even when its result is unused.
  for (ResizeOp resize : parts.nearestUpsamples) {
    if (!resize->use_empty())
      continue;
    Value init = resize.getOutput();
    rewriter.eraseOp(resize);
    if (auto empty = init.getDefiningOp<tensor::EmptyOp>();
        empty && empty->use_empty())
      rewriter.eraseOp(empty);
  }
  rewriteQuantizedBinaryOps(kernel);
  return dispatch;
}

class AnchorPlanner {
public:
  AnchorPlanner(Block &block, bool int4Weights, bool attention)
      : block(block), int4Weights(int4Weights), attention(attention) {}

  SmallVector<KernelPlan> plan() {
    SmallVector<KernelPlan> plans;
    for (Operation &op : block)
      if (std::optional<Decomposition> kind =
              getAnchorKind(&op, int4Weights, attention))
        plans.push_back({&op, *kind, {}, {}});
    for (KernelPlan &plan : plans)
      claimInputViews(plan);
    for (KernelPlan &plan : plans)
      planEpilogue(plan);
    for (KernelPlan &plan : plans)
      planPrologue(plan);
    return plans;
  }

  const DenseSet<Operation *> &getTaken() const { return taken; }

private:
  // Whether `module` can run in the epilogue of the kernel that `kernel`
  // holds. Every value it computes from a kernel value keeps that value's
  // shape, since rocMLIR cannot invert a broadcast of an epilogue value. Only
  // a transpose or a reshape inverts. The other inputs must not depend
  // on the kernel, or the kernel would read its own result. A quantized
  // anchor writes no float value that a dequantize widened: whatever would
  // return one stays outside. An anchor that relies on split-K takes only the
  // epilogue ops that split-K keeps, and writes only f32 or f16 values.
  bool canTake(Operation *anchor, RocMlirElementwiseOp module,
               const SetVector<Operation *> &kernel,
               ArrayRef<Operation *> path) const {
    auto inKernel = [&](Operation *op) {
      return op && (kernel.contains(op) || llvm::is_contained(path, op));
    };
    if (!keepsUnsignedMeaning(module))
      return false;
    Block &body = module.getBody().front();
    DenseSet<Value> fromKernel;
    for (auto [input, argument] :
         llvm::zip(module.getInputs(), body.getArguments().drop_front())) {
      if (inKernel(input.getDefiningOp()))
        fromKernel.insert(argument);
      else if (dependsOnChain(input, anchor, kernel))
        return false;
    }
    if (fromKernel.empty())
      return false;

    bool quantized = isQuantizedAnchor(anchor);
    bool splitK = reliesOnSplitK(anchor);
    DenseSet<Value> dequantized;
    for (Operation &op : body.without_terminator()) {
      bool widened = isa<DequantizeLinearOp>(op) ||
                     (!isa<QuantizeLinearOp>(op) &&
                      llvm::any_of(op.getOperands(), [&](Value v) {
                        return dequantized.contains(v);
                      }));
      if (widened)
        dequantized.insert(op.result_begin(), op.result_end());
      auto derived = llvm::make_filter_range(
          op.getOperands(), [&](Value v) { return fromKernel.contains(v); });
      if (derived.empty())
        continue;
      fromKernel.insert(op.result_begin(), op.result_end());
      if (getFusableViewKind(&op)) {
        if (!allowsForwardView(&op))
          return false;
        continue;
      }
      if (isa<DequantizeLinearOp>(op) && !quantized)
        return false;
      if (splitK && !isSplitKEpilogueOp(op, fromKernel))
        return false;
      if (isa<PReluOp>(op) && keepsPReluOutOfEpilogue(anchor))
        return false;
      ArrayRef<int64_t> shape =
          cast<ShapedType>(op.getResult(0).getType()).getShape();
      if (llvm::any_of(derived, [&](Value v) {
            return cast<ShapedType>(v.getType()).getShape() != shape;
          }))
        return false;
    }
    if (quantized)
      for (Value value : body.getTerminator()->getOperands())
        if (dequantized.contains(value) &&
            isa<FloatType>(getElementTypeOrSelf(value.getType())))
          return false;
    if (splitK)
      for (Value value : body.getTerminator()->getOperands())
        if (fromKernel.contains(value) &&
            !getElementTypeOrSelf(value.getType()).isF32() &&
            !getElementTypeOrSelf(value.getType()).isF16())
          return false;
    return true;
  }

  // The reshapes without an init that lead from a kernel value, each read
  // only by the next, up to the op that reads the last one. The kernel cannot
  // store such a reshape, so it goes in only with that op.
  Operation *walkReshapes(Operation *op, SmallVector<Operation *> &path) const {
    path.clear();
    while (!isa<DestinationStyleOpInterface, RocMlirElementwiseOp>(op) &&
           allowsForwardView(op) && op->getNumResults() == 1 &&
           op->hasOneUse()) {
      path.push_back(op);
      op = *op->user_begin();
      if (op->getBlock() != &block || taken.contains(op) ||
          inputViews.contains(op))
        return nullptr;
    }
    return op;
  }

  // A transpose or reshape outside any module, which pass 1 leaves alone
  // because a module of views saves no kernel. Past the anchor it is free: the
  // kernel writes its result through the inverted view.
  bool canTakeView(Operation *view, const SetVector<Operation *> &kernel,
                   ArrayRef<Operation *> path) const {
    if (!isa<DestinationStyleOpInterface>(view) || !allowsForwardView(view) ||
        view->getNumResults() != 1 || !isKernelIOValue(view->getResult(0)) ||
        !isSignlessSafeUnderUnsigned(view))
      return false;
    std::optional<SmallVector<Value>> inputs = getDataInputs(view, Value());
    auto fromKernel = [&](Value v) {
      Operation *def = v.getDefiningOp();
      return isa<ContextType>(v.getType()) ||
             (def && (kernel.contains(def) || llvm::is_contained(path, def)));
    };
    return inputs && llvm::all_of(*inputs, fromKernel);
  }

  // A static crop of a kernel value that nothing else reads, such as the
  // border a ConvTranspose decomposition drops: its depth-to-space conv
  // computes one extra row and column on each side. The kernel computes the
  // uncropped tile either way; rocMLIR inverts the slice into a Pad on the
  // store, so the border is not written and the crop no longer runs as a
  // strided copy into the concat slot that reads it. With another reader the
  // kernel would store the full value as well, so that case stays outside. A
  // crop that another anchor reads as an input view (claimInputViews) never
  // gets here: that anchor reads it as an index remap at no cost.
  bool canTakeCrop(Operation *view, const SetVector<Operation *> &kernel,
                   ArrayRef<Operation *> path) const {
    // Offsets held in SSA values, even constant ones, would become kernel
    // arguments, which the outlined kernel cannot take.
    auto slice = dyn_cast<tensor::ExtractSliceOp>(view);
    if (!slice || !slice.getOffsets().empty() || !slice.getSizes().empty() ||
        !slice.getStrides().empty() || !isTosaLowerableSlice(slice) ||
        !isKernelIOValue(slice.getResult()) ||
        !isSignlessSafeUnderUnsigned(slice))
      return false;
    Value source =
        path.empty() ? slice.getSource() : path.front()->getOperand(0);
    Operation *def = source.getDefiningOp();
    return def && kernel.contains(def) && source.hasOneUse();
  }

  // The views that only this anchor reads, back from each of its operands.
  // rocMLIR reads every kernel input through transform maps, so the anchor
  // takes such a view as an index remap, and the anchor that produces the
  // value keeps its natural layout. The epilogue planning runs after this
  // claim and leaves these views alone: taken there, a transpose between two
  // anchors would make the first store through the inverted view, a strided
  // write, for a read that the second does at no cost. Only views are claimed
  // here. A module between two anchors still goes to the epilogue of the
  // first, which computes it once, and not to the prologue of the second,
  // which recomputes it on every reload (planPrologue).
  //
  // A convolution of dequantizes reads the integer inputs of the dequantizes
  // once it is decomposed. A dequantize that only this convolution reads is
  // then dead, so it counts as one of the anchor's readers; one that another
  // op reads keeps running, and so keeps reading the view.
  void claimInputViews(const KernelPlan &plan) {
    DenseSet<Operation *> readers = {plan.anchor};
    if (plan.kind == Decomposition::DequantizedConv) {
      auto conv = cast<ConvOp>(plan.anchor);
      for (Value operand : {conv.getInput(), conv.getWeights()})
        if (auto dequantize = operand.getDefiningOp<DequantizeLinearOp>();
            dequantize && dequantize->hasOneUse())
          readers.insert(dequantize);
    } else if (plan.kind == Decomposition::DequantizedMatMul) {
      for (Value operand : plan.anchor->getOperands())
        if (auto dequantize = operand.getDefiningOp<DequantizeLinearOp>();
            dequantize && dequantize->hasOneUse())
          readers.insert(dequantize);
    }
    SmallVector<Value> worklist;
    for (auto [root, allowPointwise] : getPrologueRoots(plan.anchor, plan.kind))
      worklist.push_back(root);
    while (!worklist.empty()) {
      Operation *view = worklist.pop_back_val().getDefiningOp();
      if (!view || view->getBlock() != &block || view->getNumResults() != 1 ||
          !allowsInputView(view) || inputViews.contains(view))
        continue;
      Value result = view->getResult(0);
      if (!isStaticTensor(result) || !isKernelIOValue(result) ||
          !isSignlessSafeUnderUnsigned(view) ||
          !llvm::all_of(view->getUsers(), [&](Operation *user) {
            return readers.contains(user);
          }))
        continue;
      // absorbInputProducers takes a view only when each data input that is
      // not an inline scalar is a static, kernel-typed tensor. A view it would
      // refuse must not be claimed: the transpose behind it would then be left
      // outside with no epilogue to take it. The context is not data.
      std::optional<SmallVector<Value>> inputs = getDataInputs(view, Value());
      if (!inputs || !llvm::all_of(*inputs, [](Value input) {
            return isa<ContextType>(input.getType()) ||
                   isInlineScalarConstant(input) ||
                   (isStaticTensor(input) && isKernelIOValue(input));
          }))
        continue;
      inputViews.insert(view);
      readers.insert(view);
      llvm::append_range(worklist, *inputs);
    }
  }

  // Producer anchors first: a module that one anchor takes is not available
  // to the next. A quantized anchor continues through the modules that read
  // the modules it took, past each quantize and dequantize; any other anchor
  // continues only to a crop (canTakeCrop) of what it took. The views that
  // another anchor reads stay out of it (claimInputViews).
  void planEpilogue(KernelPlan &plan) {
    SetVector<Operation *> kernel;
    kernel.insert(plan.anchor);
    bool throughModules = isQuantizedAnchor(plan.anchor);
    bool cropsOnly = false;
    bool grew = true;
    while (grew) {
      grew = false;
      SmallVector<Operation *> candidates;
      for (Operation *op : kernel)
        for (Operation *user : op->getUsers())
          if (user->getBlock() == &block && !kernel.contains(user) &&
              !taken.contains(user) && !inputViews.contains(user))
            candidates.push_back(user);
      sortByBlockOrder(candidates);
      candidates.erase(llvm::unique(candidates), candidates.end());
      SmallVector<Operation *> path;
      for (Operation *candidate : candidates) {
        if (taken.contains(candidate))
          continue;
        Operation *end = walkReshapes(candidate, path);
        if (!end)
          continue;
        auto module = dyn_cast<RocMlirElementwiseOp>(end);
        // An attention kernel keeps a crop of its result outside: storing
        // through an inverted slice is unproven for rock.attention, and the
        // cheaper form, narrowing its queries or values to the kept region,
        // belongs to the attention planning.
        bool crop =
            !module &&
            !isa<MultiHeadAttentionOp, RocMlirAttentionOp>(plan.anchor) &&
            canTakeCrop(end, kernel, path);
        if (cropsOnly && !crop)
          continue;
        if (!crop && (module ? !canTake(plan.anchor, module, kernel, path)
                             : !canTakeView(end, kernel, path)))
          continue;
        path.push_back(end);
        for (Operation *op : path) {
          kernel.insert(op);
          taken.insert(op);
          plan.epilogue.push_back(op);
        }
        grew = true;
      }
      cropsOnly = !throughModules;
    }
    sortByBlockOrder(plan.epilogue);
  }

  // A module that only this anchor reads runs as the prologue of an
  // activation operand: the anchor loads the module inputs and computes the
  // module on the fly. Views in between are absorbed with it. The anchor
  // repeats those loads and that computation on every reload of the operand,
  // so a module with several inputs joins only while the full-size loads
  // times the reloads stay small; else a separate kernel computes it once.
  // A single-input module that dequantizes or quantizes joins under the same
  // reload limit: past it, the anchor redoes the conversion on every reload
  // of a wide gemm, which costs more than one separate pass over the operand.
  // KernelRegion applies the limit to a lone quantize or dequantize too.
  void planPrologue(KernelPlan &plan) {
    int64_t reloads = estimateActivationReloads(plan.anchor);
    DenseSet<Operation *> readers = {plan.anchor};
    for (auto [root, allowPointwise] :
         getPrologueRoots(plan.anchor, plan.kind)) {
      if (!allowPointwise)
        continue;
      int64_t fullLoads = 1;
      SmallVector<Value> worklist = {root};
      while (!worklist.empty()) {
        Operation *producer = worklist.pop_back_val().getDefiningOp();
        if (!producer || producer->getBlock() != &block ||
            taken.contains(producer))
          continue;
        bool onlyReadByKernel =
            llvm::all_of(producer->getUsers(), [&](Operation *user) {
              return readers.contains(user);
            });
        if (!onlyReadByKernel)
          continue;
        if (auto module = dyn_cast<RocMlirElementwiseOp>(producer)) {
          if (!keepsUnsignedMeaning(module))
            continue;
          SmallVector<Value> inputs =
              llvm::filter_to_vector(module.getInputs(), [](Value v) {
                return !isInlineScalarConstant(v);
              });
          if (inputs.size() > 1) {
            int64_t resultSize = 0;
            for (Type type : module->getResultTypes())
              resultSize =
                  std::max(resultSize, cast<ShapedType>(type).getNumElements());
            int64_t moduleLoads = countFullSizeLoads(inputs, resultSize);
            if (!fitsPrologueLoadBudget(fullLoads, moduleLoads, reloads))
              continue;
            fullLoads += moduleLoads - 1;
          } else if (reloads > kMaxPrologueLoads && holdsQdq(module)) {
            continue;
          }
          taken.insert(module);
          plan.prologue.insert(module);
          readers.insert(module);
          llvm::append_range(worklist, inputs);
        } else if (allowsInputView(producer)) {
          readers.insert(producer);
          if (std::optional<SmallVector<Value>> inputs =
                  getDataInputs(producer, Value()))
            llvm::append_range(worklist, *inputs);
        }
      }
    }
  }

  Block &block;
  bool int4Weights;
  bool attention;
  DenseSet<Operation *> taken;
  // The views that an anchor reads as its input, which no epilogue takes. They
  // are not in `taken`: the outline absorbs them like any input view.
  DenseSet<Operation *> inputViews;
};

// The chain of `plan` on the current IR: the anchor, then its epilogue
// modules.
SmallVector<Operation *> getChain(Operation *anchor,
                                  ArrayRef<Operation *> epilogue) {
  SmallVector<Operation *> chain = {anchor};
  llvm::append_range(chain, epilogue);
  return chain;
}

// Splits the packed-int4 weights dequantize of a planned anchor into the ops
// its kernel takes, which read the 4-bit weights, and returns them:
//
//   (dequantize(w, 1) - dequantize(zp, 1)) * scale
//
// The zero point is dequantized outside the kernel, once per inference: it is
// broadcast over the weights, and rocMLIR cannot pack an i4 value that a
// broadcast reads. Both differences are of small integers, so the result is
// exactly the one rounding of (w - zp) * scale. Blocked weights [K, N] are
// viewed as [K / bs, bs, N] for the broadcast of the [K / bs, N] parameters
// and viewed back; the dequantize itself is per element.
SmallVector<Operation *> rewriteInt4Weights(Operation *anchor,
                                            RewriterBase &rewriter) {
  DequantizeLinearOp dq = getInt4Weights(anchor);
  OpOperand *operand = getWeightOperand(anchor);
  Location loc = dq.getLoc();
  Value ctx = anchor->getOperand(0);
  auto weightType = cast<RankedTensorType>(dq.getResult(0).getType());
  Type elementType = weightType.getElementType();
  bool filter = isa<ConvOp>(anchor);
  int64_t blockSize = dq.getBlockSize();
  int64_t channels = weightType.getDimSize(filter ? 0 : 1);
  rewriter.setInsertionPoint(dq);
  auto scalarType = RankedTensorType::get({}, elementType);
  Value one =
      emitConstant(rewriter, loc,
                   DenseElementsAttr::get(
                       scalarType, rewriter.getFloatAttr(elementType, 1.0)));
  auto dequantize = [&](Value input, RankedTensorType type) {
    auto op = DequantizeLinearOp::create(
        rewriter, loc, TypeRange{type}, ctx, input, one, Value(),
        emitTensorEmpty(rewriter, loc, type), dq.getAxisAttr(),
        rewriter.getI64IntegerAttr(0));
    op.setPackedInt4(true);
    return op;
  };

  // The shape the arithmetic runs in, and how a parameter broadcasts into
  // it: a filter's [C] as [C, 1, 1, 1], B's [N] as [1, N], and B's blocked
  // [K / bs, N] as [K / bs, 1, N].
  RankedTensorType computeType = weightType;
  if (blockSize != 0) {
    int64_t depth = weightType.getDimSize(0);
    computeType = RankedTensorType::get(
        {depth / blockSize, blockSize, channels}, elementType);
  }
  auto broadcastable = [&](Value value) -> Value {
    auto type = cast<RankedTensorType>(value.getType());
    if (blockSize != 0) {
      auto expanded = RankedTensorType::get({type.getDimSize(0), 1, channels},
                                            type.getElementType());
      return tensor::ExpandShapeOp::create(
          rewriter, loc, expanded, value,
          SmallVector<ReassociationIndices>{{0}, {1, 2}});
    }
    if (type.getRank() != 1 || type.getDimSize(0) != channels || channels == 1)
      return value;
    SmallVector<int64_t> shape(computeType.getRank(), 1);
    shape[filter ? 0 : 1] = channels;
    SmallVector<ReassociationIndices> groups = {
        llvm::to_vector(llvm::seq<int64_t>(computeType.getRank()))};
    return tensor::ExpandShapeOp::create(
        rewriter, loc, RankedTensorType::get(shape, type.getElementType()),
        value, groups);
  };
  SmallVector<ReassociationIndices> blockGroups = {{0, 1}, {2}};

  SmallVector<Operation *> kernelOps;
  DequantizeLinearOp weights = dequantize(dq.getInput(), weightType);
  kernelOps.push_back(weights);
  Value value = weights.getResult(0);
  if (blockSize != 0) {
    auto view = tensor::ExpandShapeOp::create(rewriter, loc, computeType, value,
                                              blockGroups);
    kernelOps.push_back(view);
    value = view.getResult();
  }
  if (Value zp = dq.getZeroPoint()) {
    auto zpType = cast<RankedTensorType>(zp.getType()).clone(elementType);
    Value zpFloat = dequantize(zp, zpType).getResult(0);
    auto sub = SubOp::create(rewriter, loc, TypeRange{computeType}, ctx, value,
                             broadcastable(zpFloat),
                             emitTensorEmpty(rewriter, loc, computeType));
    kernelOps.push_back(sub);
    value = sub.getResult(0);
  }
  auto mul = MulOp::create(rewriter, loc, TypeRange{computeType}, ctx, value,
                           broadcastable(dq.getScale()),
                           emitTensorEmpty(rewriter, loc, computeType));
  kernelOps.push_back(mul);
  value = mul.getResult(0);
  if (blockSize != 0) {
    auto back = tensor::CollapseShapeOp::create(rewriter, loc, weightType,
                                                value, blockGroups);
    kernelOps.push_back(back);
    value = back.getResult();
  }
  rewriter.modifyOpInPlace(anchor, [&] { operand->set(value); });
  rewriter.eraseOp(dq);
  return kernelOps;
}

// Replaces a planned QLinear op or convolution of dequantizes with the integer
// anchor and its requantize ops, and returns them in block order, anchor
// first.
SmallVector<Operation *> decompose(const KernelPlan &plan,
                                   RewriterBase &rewriter) {
  Operation *op = plan.anchor;
  Block *block = op->getBlock();
  Operation *before = op->getPrevNode();
  Operation *after = op->getNextNode();
  Location loc = op->getLoc();
  rewriter.setInsertionPoint(op);
  if (auto conv = dyn_cast<QLinearConvOp>(op)) {
    QLinearPlan qplan = *planQLinearConv(conv);
    auto accType = cast<RankedTensorType>(conv.getOutput().getType())
                       .clone(rewriter.getI32Type());
    Value acc =
        QuantConvOp::create(
            rewriter, loc, TypeRange{accType}, conv.getCtx(), conv.getInput(),
            conv.getWeights(), emitTensorEmpty(rewriter, loc, accType),
            conv.getKernelShape(), conv.getStrides(), conv.getPads(),
            conv.getDilations(), conv.getGroupAttr())
            .getResult(0);
    rewriter.replaceOp(op,
                       emitRequantizeEpilogue(rewriter, loc, conv.getCtx(), acc,
                                              qplan, conv.getOutput()));
  } else if (auto matmul = dyn_cast<QLinearMatMulOp>(op)) {
    QLinearPlan qplan = *planQLinearMatMul(matmul);
    auto accType = cast<RankedTensorType>(matmul.getOutput().getType())
                       .clone(rewriter.getI32Type());
    Value acc =
        QuantMatmulOp::create(rewriter, loc, TypeRange{accType},
                              matmul.getCtx(), matmul.getA(), matmul.getB(),
                              emitTensorEmpty(rewriter, loc, accType))
            .getResult(0);
    rewriter.replaceOp(op,
                       emitRequantizeEpilogue(rewriter, loc, matmul.getCtx(),
                                              acc, qplan, matmul.getOutput()));
  } else if (isa<MatmulOp, GemmOp>(op)) {
    // Before:
    //   %da = hip.dequantize_linear ins(%a, %sa) zero_point(%za)
    //   %db = hip.dequantize_linear ins(%b, %sb) zero_point(%zb) // zb == 0
    //   %g  = hip.gemm ins(%da, %db, %c) {alpha=1, beta=1, transA=0, transB=1}
    // After:
    //   %bt  = hip.transpose ins(%b) {perm = [1, 0]}   // or inline transposedB
    //   %acc = hip.quant_matmul ins(%a, %bt) -> i32
    //   %cor = hip.add ins(%acc, %z_corr)              // when a_zp != offset
    //   %f   = hip.cast ins(%cor) -> f32
    //   %s   = hip.mul ins(%f, %sa_times_sb)
    //   %y   = hip.add ins(%s, %bias)                  // when gemm has C
    DequantizedMatMulPlan mplan = *planDequantizedMatMul(op);
    Value ctx = op->getOperand(0);
    auto resultType = cast<RankedTensorType>(op->getResult(0).getType());
    auto accType = resultType.clone(rewriter.getI32Type());
    Value b = mplan.b;
    if (mplan.transposedB) {
      b = emitConstant(rewriter, loc, mplan.transposedB);
    } else if (mplan.transB) {
      // An external weight: the kernel reads this transpose as an input view,
      // so it stays out of the chain.
      auto bType = cast<RankedTensorType>(b.getType());
      auto transposedType = RankedTensorType::get(
          {bType.getDimSize(1), bType.getDimSize(0)}, bType.getElementType());
      b = TransposeOp::create(rewriter, loc, ctx, b,
                              emitTensorEmpty(rewriter, loc, transposedType),
                              rewriter.getI64ArrayAttr({1, 0}))
              ->getResult(0);
      before = b.getDefiningOp();
    }
    Value acc =
        QuantMatmulOp::create(rewriter, loc, TypeRange{accType}, ctx, mplan.a,
                              b, emitTensorEmpty(rewriter, loc, accType))
            .getResult(0);
    Value result = emitScaledAccumulator(rewriter, loc, ctx, acc,
                                         mplan.correction, mplan.multiplier);
    if (mplan.bias)
      result = AddOp::create(rewriter, loc, TypeRange{resultType}, ctx, result,
                             emitConstant(rewriter, loc, mplan.bias),
                             emitTensorEmpty(rewriter, loc, resultType))
                   .getResult(0);
    rewriter.replaceOp(op, result);
  } else {
    auto conv = cast<ConvOp>(op);
    DequantizedConvPlan dplan = *planDequantizedConv(conv);
    Value ctx = conv.getCtx();
    auto resultType = cast<RankedTensorType>(conv->getResult(0).getType());
    auto accType = resultType.clone(rewriter.getI32Type());
    Value acc = QuantConvOp::create(
                    rewriter, loc, TypeRange{accType}, ctx, dplan.input,
                    dplan.weights, emitTensorEmpty(rewriter, loc, accType),
                    conv.getKernelShape(), conv.getStrides(), conv.getPads(),
                    conv.getDilations(), conv.getGroupAttr())
                    .getResult(0);
    Value result = emitScaledAccumulator(rewriter, loc, ctx, acc,
                                         dplan.correction, dplan.multiplier);
    if (dplan.bias)
      result = AddOp::create(rewriter, loc, TypeRange{resultType}, ctx, result,
                             emitConstant(rewriter, loc, dplan.bias),
                             emitTensorEmpty(rewriter, loc, resultType))
                   .getResult(0);
    rewriter.replaceOp(op, result);
  }

  SmallVector<Operation *> chain;
  for (Operation *emitted = before ? before->getNextNode() : &block->front();
       emitted != after; emitted = emitted->getNextNode())
    if (isa<DestinationStyleOpInterface>(emitted) &&
        !isa<tensor::EmptyOp>(emitted))
      chain.push_back(emitted);
  return chain;
}

class FuseRocMlirAnchorPass
    : public impl::FuseRocMlirAnchorPassBase<FuseRocMlirAnchorPass> {
public:
  using impl::FuseRocMlirAnchorPassBase<
      FuseRocMlirAnchorPass>::FuseRocMlirAnchorPassBase;

  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    if (funcOp.getSymName() != kMainGraphName || funcOp.isExternal())
      return;
    Block &block = funcOp.getBody().front();
    IRRewriter rewriter(&getContext());
    // An attention region that is no anchor goes back to its ops first, so
    // that its products are planned as the matmul anchors they are.
    for (RocMlirAttentionOp region :
         llvm::make_early_inc_range(block.getOps<RocMlirAttentionOp>()))
      if (!getAnchorKind(region, int4Weights, attention)) {
        rewriter.setInsertionPoint(region);
        inlineRocMlirAttention(region, rewriter);
      }
    AnchorPlanner planner(block, int4Weights, attention);
    SmallVector<KernelPlan> plans = planner.plan();
    claimed = &planner.getTaken();
    rankOneShape = Value();
    // A module that no plan takes runs as HIP ops. Inlined now, its views
    // and unary ops can still be absorbed one by one into the kernels that
    // read them, which a module with several inputs or several readers
    // cannot be as a whole.
    // A module that saves a launch stays whole and becomes a kernel of its
    // own instead.
    for (RocMlirElementwiseOp module :
         llvm::make_early_inc_range(block.getOps<RocMlirElementwiseOp>()))
      if (!claimed->contains(module) && !outlinesAlone(module)) {
        rewriter.setInsertionPoint(module);
        inlineRocMlirElementwise(module, rewriter);
      }

    // The last anchor outlines first. Two kernels with the same ops therefore
    // take their suffixes in that order: the later kernel is _0.
    int counter = 0;
    for (KernelPlan &plan : llvm::reverse(plans))
      if (failed(outlinePlan(plan, rewriter, counter)))
        return signalPassFailure();

    SmallVector<RocMlirElementwiseOp> leftover(
        block.getOps<RocMlirElementwiseOp>());
    for (RocMlirElementwiseOp module : leftover) {
      if (outlinesAlone(module)) {
        module = peelBoundaryTransposes(module, rewriter);
        if (!module)
          continue;
        module = absorbInputViews(module, rewriter);
        if (!module)
          continue;
        if (outlinesAlone(module)) {
          outlineElementwise(module, rewriter, counter);
          continue;
        }
      }
      rewriter.setInsertionPoint(module);
      inlineRocMlirElementwise(module, rewriter);
    }
    // An attention region whose plan did not outline runs as its ops.
    for (RocMlirAttentionOp region :
         llvm::make_early_inc_range(block.getOps<RocMlirAttentionOp>())) {
      rewriter.setInsertionPoint(region);
      inlineRocMlirAttention(region, rewriter);
    }
    eraseDeadOps(block, rewriter);

    // hip.quant_conv, hip.quant_matmul and hip.unpack_int4 have no lowering
    // outside a rocMLIR kernel.
    WalkResult remaining = funcOp.walk([](Operation *op) {
      if (!isa<QuantConvOp, QuantMatmulOp, UnpackInt4Op, RocMlirElementwiseOp,
               RocMlirAttentionOp>(op))
        return WalkResult::advance();
      op->emitOpError("was not outlined into a rocMLIR kernel");
      return WalkResult::interrupt();
    });
    if (remaining.wasInterrupted())
      return signalPassFailure();
    // And an operation whose plan did not outline stays the operation.
    funcOp.walk([](MultiHeadAttentionOp attention) {
      attention->removeAttr(kRocMlirAnchorAttr);
    });
    fuseGemmGemmKernels(funcOp, counter, gemmGemmAccelTypes);
  }

private:
  // A plan is checked on the IR as it is when its turn comes, since an
  // earlier kernel may have moved its readers. A QLinear op or a convolution
  // of dequantizes is decomposed, and int4 weights split, only after that
  // check passes, so a declined op keeps its HIP kernels. Without the prologue
  // modules a plan may still outline; they are then inlined back with the other
  // leftovers.
  LogicalResult outlinePlan(KernelPlan &plan, IRRewriter &rewriter,
                            int &counter) {
    bool keepQdqOut =
        estimateActivationReloads(plan.anchor) > kMaxPrologueLoads;
    auto check = [&](const SetVector<Operation *> &prologue) {
      KernelRegion trial(plan.anchor, prologue, *claimed, keepQdqOut);
      trial.setChain(getChain(plan.anchor, plan.epilogue));
      SmallVector<Operation *> moved;
      const char *reason = trial.complete(getInputRoots(plan.anchor), moved);
      LLVM_DEBUG(if (reason) llvm::dbgs()
                 << "declined " << *plan.anchor << ": " << reason << "\n");
      return reason == nullptr;
    };
    if (!check(plan.prologue)) {
      plan.prologue.clear();
      if (!check(plan.prologue)) {
        if (plan.epilogue.empty())
          return success();
        plan.epilogue.clear();
        if (!check(plan.prologue))
          return success();
      }
    }

    SmallVector<Operation *> chain;
    if (plan.kind == Decomposition::Int4Weights) {
      plan.prologue.insert_range(rewriteInt4Weights(plan.anchor, rewriter));
      chain = getChain(plan.anchor, plan.epilogue);
    } else if (plan.kind == Decomposition::None) {
      chain = getChain(plan.anchor, plan.epilogue);
    } else {
      chain = decompose(plan, rewriter);
      llvm::append_range(chain, plan.epilogue);
    }
    KernelRegion region(chain.front(), plan.prologue, *claimed, keepQdqOut);
    region.setChain(chain);
    SmallVector<Operation *> moved;
    if (const char *reason =
            region.complete(getInputRoots(chain.front()), moved))
      return chain.front()->emitOpError(
                 "internal error: the plan passed the outline check, but "
                 "its kernel cannot be outlined: ")
             << reason;
    outline({region.getEnd(), region.getContext(), region.getOperands(),
             region.getOps(), region.getResults(), moved,
             region.getNearestUpsamples()},
            /*elementwise=*/false, rewriter, counter, arch, rankOneShape);
    return success();
  }

  // A module outlines alone only when it saves a launch. A static reshape is a
  // free view on the host, so the module needs two other ops, and each op must
  // lower inside a rocMLIR kernel (isTosaLowerableInKernel, the rule the
  // grouping uses): a u8 Max or Min, for one, has no HIP kernel to fall back
  // to. rocMLIR's elementwise pipeline
  // cannot store a result that only transposes a kernel argument (through
  // reshapes) next to other results; such a module stays on the host.
  bool outlinesAlone(RocMlirElementwiseOp module) const {
    if (!standaloneElementwise)
      return false;
    Block &body = module.getBody().front();
    int launches = 0;
    for (Operation &op : body.without_terminator()) {
      // rocMLIR would reject the kernel; skip the attempt, since the ops run
      // as HIP ops either way.
      if (!isSignlessSafeUnderUnsigned(&op))
        return false;
      if (isa<tensor::EmptyOp>(op) || isTosaLowerableReshape(&op) ||
          isLowerableSlice(&op))
        continue;
      if (!isTosaLowerableInKernel(&op) && !isTosaLowerableQdq(&op))
        return false;
      ++launches;
    }
    if (launches < 2)
      return false;
    auto movesArgument = [](Value result) {
      auto transpose = result.getDefiningOp<TransposeOp>();
      if (!transpose)
        return false;
      Value source = transpose.getInput();
      while (Operation *def = source.getDefiningOp()) {
        if (!isTosaLowerableReshape(def))
          return false;
        source = def->getOperand(0);
      }
      return true;
    };
    auto yield = cast<YieldOp>(body.getTerminator());
    return yield.getValues().size() == 1 ||
           llvm::none_of(yield.getValues(), movesArgument);
  }

  // rocMLIR tiles an elementwise kernel over its flattened output, so a
  // transpose that moves the innermost dimension makes one side of the kernel
  // access memory with a stride. Such a transpose at the edge of a module
  // runs as a HIP transpose instead, and the kernel keeps the layout that it
  // computes in. A peeled result transpose (with the reshapes around it) is
  // one that only the module results read; a peeled input transpose reads a
  // module input through reshapes. Returns the module that remains, or null
  // when its ops could not form one again and stay as HIP ops.
  RocMlirElementwiseOp peelBoundaryTransposes(RocMlirElementwiseOp module,
                                              IRRewriter &rewriter) {
    Block &body = module.getBody().front();
    Operation *yield = body.getTerminator();
    DenseSet<Value> yielded(yield->operand_begin(), yield->operand_end());
    // When the innermost dimension of the input or of the output is small,
    // the tile still reads or writes a few contiguous streams, and the kernel
    // beats a separate HIP transpose. The crossover goes with the element
    // count, the same for f16, f32 and i8.
    auto innermostAtLeast = [](Value value, int64_t elements) {
      int64_t size = cast<ShapedType>(value.getType()).getShape().back();
      return !ShapedType::isDynamic(size) && size >= elements;
    };
    auto movesInnermost = [&](TransposeOp transpose) {
      ArrayAttr perm = transpose.getPerm();
      int64_t last = static_cast<int64_t>(perm.size()) - 1;
      if (last <= 0 || cast<IntegerAttr>(perm[last]).getInt() == last)
        return false;
      // hip_transpose handles at most eight dimensions; a longer permutation
      // stays in the kernel.
      if (static_cast<int64_t>(perm.size()) > 8)
        return false;
      // The HIP transpose copies whole bytes, so a sub-byte element (an i1
      // mask) stays in the kernel.
      if (getElementTypeOrSelf(transpose.getInput().getType())
              .getIntOrFloatBitWidth() < 8)
        return false;
      return innermostAtLeast(transpose.getInput(), peelMinInputElements) &&
             innermostAtLeast(transpose->getResult(0), peelMinOutputElements);
    };
    auto storable = [&](Value value) {
      auto type = dyn_cast<RankedTensorType>(value.getType());
      if (!type || !type.hasStaticShape() || type.getRank() == 0)
        return false;
      if (auto intType = dyn_cast<IntegerType>(type.getElementType());
          intType && intType.getWidth() > 32)
        return false;
      return yielded.contains(value) ||
             isa_and_nonnull<DestinationStyleOpInterface>(
                 value.getDefiningOp());
    };

    DenseSet<Operation *> peel;
    for (TransposeOp transpose :
         llvm::make_early_inc_range(body.getOps<TransposeOp>())) {
      if (!movesInnermost(transpose))
        continue;
      // The reshapes between the transpose and what it reads.
      SmallVector<Operation *> above;
      Value source = transpose.getInput();
      while (Operation *def = source.getDefiningOp()) {
        if (!isTosaLowerableReshape(def))
          break;
        above.push_back(def);
        source = def->getOperand(0);
      }
      bool readsInput = isa<BlockArgument>(source);

      // The reshapes between the transpose and the yield, when only the yield
      // reads the chain.
      SmallVector<Operation *> below;
      bool onlyYielded = true;
      for (Operation *op = transpose;;) {
        if (!op->use_empty() && llvm::all_of(op->getUsers(), [&](Operation *u) {
              return u == yield;
            }))
          break;
        if (!op->hasOneUse() ||
            !isTosaLowerableReshape(*op->getUsers().begin())) {
          onlyYielded = false;
          break;
        }
        op = *op->getUsers().begin();
        below.push_back(op);
      }

      bool peelsResult = onlyYielded && (readsInput || storable(source));
      if (!peelsResult && !readsInput)
        continue;
      // A reshape that another module op also reads stays in the module, so
      // the transpose gets its own copy of the reshapes it reads through.
      if (llvm::any_of(above, [](Operation *op) { return !op->hasOneUse(); })) {
        rewriter.setInsertionPoint(transpose);
        Value copy = source;
        SmallVector<Operation *> copies;
        for (Operation *reshape : llvm::reverse(above)) {
          IRMapping mapping;
          mapping.map(reshape->getOperand(0), copy);
          Operation *clone = rewriter.clone(*reshape, mapping);
          copies.push_back(clone);
          copy = clone->getResult(0);
        }
        rewriter.modifyOpInPlace(
            transpose, [&] { transpose.getInputMutable().assign(copy); });
        above = std::move(copies);
      }
      peel.insert(transpose);
      peel.insert_range(above);
      if (peelsResult)
        peel.insert_range(below);
    }
    if (peel.empty())
      return module;

    // The remainder may end up inlined as HIP ops: when it saves no launch,
    // or when, regrouped, it no longer outlines alone (a peeled transpose can
    // become a result that only moves an argument). The HIP elementwise
    // kernels cover f16 and f32 up to rank 4 (the broadcast ABI), and hip.silu
    // has no HIP runtime entry, so a module whose remainder falls outside that
    // keeps its transposes instead.
    auto hipElementType = [](Type type) {
      auto shaped = dyn_cast<ShapedType>(type);
      return !shaped || ((shaped.getElementType().isF16() ||
                          shaped.getElementType().isF32()) &&
                         shaped.hasRank() && shaped.getRank() <= 4);
    };
    SmallVector<Operation *> kept;
    bool computes = false;
    bool hipTypes = true;
    int launches = 0;
    for (Operation &op : body.without_terminator()) {
      if (isa<tensor::EmptyOp>(op) || peel.contains(&op))
        continue;
      kept.push_back(&op);
      if (isTosaLowerableReshape(&op) || isLowerableSlice(&op))
        continue;
      ++launches;
      computes |= !isa<TransposeOp>(op);
      hipTypes &= !isa<SiluOp>(op) &&
                  llvm::all_of(op.getOperandTypes(), hipElementType) &&
                  llvm::all_of(op.getResultTypes(), hipElementType);
    }
    if (!computes || !hipTypes)
      return module;

    rewriter.setInsertionPoint(module);
    inlineRocMlirElementwise(module, rewriter);
    return groupIntoRocMlirElementwise(kept, rewriter);
  }

  static bool isLowerableSlice(Operation *op) {
    auto slice = dyn_cast<tensor::ExtractSliceOp>(op);
    return slice && isTosaLowerableSlice(slice);
  }

  // A slice that a module reads would run as a strided copy before the kernel.
  // rocMLIR folds a static slice into the kernel's loads, so each module input
  // that comes from a chain of such slices and static reshapes gets its own
  // copy of that chain in the module, which then reads the chain's source.
  // Another reader of the slice keeps the original. Returns the module that
  // remains, or null when its ops could not form one again and stay as HIP
  // ops.
  RocMlirElementwiseOp absorbInputViews(RocMlirElementwiseOp module,
                                        IRRewriter &rewriter) {
    auto loadable = [](Value value) {
      auto type = dyn_cast<RankedTensorType>(value.getType());
      if (!type || !type.hasStaticShape() || type.getRank() == 0)
        return false;
      auto intType = dyn_cast<IntegerType>(type.getElementType());
      return !intType || intType.getWidth() <= 32;
    };
    // A slice with SSA offsets, sizes or strides would read them as block
    // arguments in the module, where they are no longer constants.
    auto staticSlice = [](Operation *op) {
      auto slice = dyn_cast<tensor::ExtractSliceOp>(op);
      return slice && isTosaLowerableSlice(slice) &&
             slice.getOffsets().empty() && slice.getSizes().empty() &&
             slice.getStrides().empty();
    };
    // getKernelArgumentType views a ui8 Where condition that is a kernel
    // argument as i8; behind an absorbed view the condition stays ui8, which
    // rocMLIR's signless arithmetic rejects.
    auto feedsCondition = [&](unsigned index) {
      BlockArgument argument = module.getBody().front().getArgument(index + 1);
      return llvm::any_of(argument.getUsers(), [&](Operation *user) {
        auto where = dyn_cast<WhereOp>(user);
        return where && where.getCondition() == argument;
      });
    };
    // A chain whose uncropped source is also passed as a Where condition would
    // merge with that input, which outlining narrows to i8 while the absorbed
    // view still yields ui8.
    DenseSet<Value> conditionInputs;
    for (auto [index, input] : llvm::enumerate(module.getInputs()))
      if (feedsCondition(index))
        conditionInputs.insert(input);
    SmallVector<std::pair<Value, SmallVector<Operation *>>> chains;
    for (auto [index, input] : llvm::enumerate(module.getInputs())) {
      if (conditionInputs.contains(input))
        continue;
      SmallVector<Operation *> chain;
      bool slices = false;
      Value source = input;
      while (Operation *def = source.getDefiningOp()) {
        if (staticSlice(def))
          slices = true;
        else if (!isTosaLowerableReshape(def))
          break;
        chain.push_back(def);
        source = def->getOperand(0);
      }
      if (slices && loadable(source) && !conditionInputs.contains(source))
        chains.push_back({input, std::move(chain)});
    }
    if (chains.empty())
      return module;

    Block &body = module.getBody().front();
    SmallVector<Operation *> ops;
    for (Operation &op : body.without_terminator())
      if (!isa<tensor::EmptyOp>(op))
        ops.push_back(&op);
    DenseSet<Operation *> inBody(ops.begin(), ops.end());

    rewriter.setInsertionPoint(module);
    SmallVector<std::pair<Value, Value>> replacements;
    for (auto &[input, chain] : chains) {
      Value copy = chain.back()->getOperand(0);
      for (Operation *view : llvm::reverse(chain)) {
        IRMapping mapping;
        mapping.map(view->getOperand(0), copy);
        Operation *clone = rewriter.clone(*view, mapping);
        ops.push_back(clone);
        copy = clone->getResult(0);
      }
      replacements.push_back({input, copy});
    }
    inlineRocMlirElementwise(module, rewriter);
    for (auto [input, copy] : replacements)
      rewriter.replaceUsesWithIf(input, copy, [&](OpOperand &use) {
        return inBody.contains(use.getOwner());
      });
    return groupIntoRocMlirElementwise(ops, rewriter);
  }

  void outlineElementwise(RocMlirElementwiseOp module, IRRewriter &rewriter,
                          int &counter) {
    SetVector<Operation *> ops;
    SetVector<Value> operands;
    for (Value input : module.getInputs()) {
      if (isInlineScalarConstant(input))
        ops.insert(input.getDefiningOp());
      else
        operands.insert(input);
    }
    ops.insert(module);
    SmallVector<Value> results(module.getResults());
    outline({module, module.getCtx(), operands, ops, results, {}, {}},
            /*elementwise=*/true, rewriter, counter, arch, rankOneShape);
  }

  const DenseSet<Operation *> *claimed = nullptr;
  Value rankOneShape;

  // Ops whose only readers moved into a kernel, such as the dequantizes of a
  // decomposed convolution.
  static void eraseDeadOps(Block &block, RewriterBase &rewriter) {
    bool erased = true;
    while (erased) {
      erased = false;
      for (Operation &op : llvm::make_early_inc_range(llvm::reverse(block)))
        if (isOpTriviallyDead(&op)) {
          rewriter.eraseOp(&op);
          erased = true;
        }
    }
  }
};

} // namespace
} // namespace mlir::hip

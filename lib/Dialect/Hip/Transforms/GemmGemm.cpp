/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "GemmGemm.h"
#include "KernelOutline.h"
#include "RocMlirFusionPredicates.h"

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/Dialect/UB/IR/UBOps.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/IRMapping.h>
#include <mlir/IR/SymbolTable.h>

#include <algorithm>
#include <array>
#include <optional>

namespace mlir::hip {

// The kernel's one matmul or gemm, if it has exactly one and no convolution.
static Operation *getSoleGemmAnchor(func::FuncOp kernel) {
  Operation *anchor = nullptr;
  for (Operation &op : kernel.getBody().front()) {
    if (isa<ConvOp, QuantConvOp, QuantMatmulOp>(op))
      return nullptr;
    if (isa<MatmulOp, GemmOp>(op)) {
      if (anchor)
        return nullptr;
      anchor = &op;
    }
  }
  return anchor;
}

static OpOperand &getGemmAOperand(Operation *anchor) {
  if (auto matmul = dyn_cast<MatmulOp>(anchor))
    return matmul.getAMutable();
  return cast<GemmOp>(anchor).getInputAMutable();
}

static Value getGemmB(Operation *anchor) {
  if (auto matmul = dyn_cast<MatmulOp>(anchor))
    return matmul.getB();
  return cast<GemmOp>(anchor).getInputB();
}

static bool isGemmATransposed(Operation *anchor) {
  if (auto matmul = dyn_cast<MatmulOp>(anchor))
    return matmul.getTransA() != 0;
  return cast<GemmOp>(anchor).getTransA() != 0;
}

// (m, n, k) of `A[m, k] @ B[k, n]`, after the gemm's own transposes.
static std::optional<std::array<int64_t, 3>> getGemmDims(Operation *anchor) {
  Value a = getGemmAOperand(anchor).get();
  Value b;
  bool transA = false, transB = false;
  if (auto matmul = dyn_cast<MatmulOp>(anchor)) {
    b = matmul.getB();
    transA = matmul.getTransA() != 0;
    transB = matmul.getTransB() != 0;
  } else {
    auto gemm = cast<GemmOp>(anchor);
    b = gemm.getInputB();
    transA = gemm.getTransA() != 0;
    transB = gemm.getTransB() != 0;
  }
  auto aType = dyn_cast<RankedTensorType>(a.getType());
  auto bType = dyn_cast<RankedTensorType>(b.getType());
  if (!aType || !bType || aType.getRank() < 2 || bType.getRank() < 2)
    return std::nullopt;
  ArrayRef<int64_t> aShape = aType.getShape(), bShape = bType.getShape();
  int64_t aRows = aShape[aShape.size() - 2], aCols = aShape.back();
  int64_t bRows = bShape[bShape.size() - 2], bCols = bShape.back();
  return std::array<int64_t, 3>{transA ? aCols : aRows, transB ? bRows : bCols,
                                transA ? aRows : aCols};
}

// (batch, m, n, k) of the rank-3 tosa.matmul that HipToTosa lowers the gemm
// to. A B with only unit batch dims is shared by every batch, so A's batch
// dims fold into m; otherwise A and B must agree on them and they form the
// batch.
static std::optional<std::array<int64_t, 4>>
getTosaGemmDims(Operation *anchor) {
  std::optional<std::array<int64_t, 3>> dims = getGemmDims(anchor);
  if (!dims)
    return std::nullopt;
  auto aType = cast<RankedTensorType>(getGemmAOperand(anchor).get().getType());
  auto bType = cast<RankedTensorType>(getGemmB(anchor).getType());
  if (!aType.hasStaticShape() || !bType.hasStaticShape())
    return std::nullopt;
  auto [m, n, k] = *dims;
  ArrayRef<int64_t> aBatch = aType.getShape().drop_back(2);
  ArrayRef<int64_t> bBatch = bType.getShape().drop_back(2);
  int64_t batch = 1;
  if (llvm::all_of(bBatch, [](int64_t d) { return d == 1; })) {
    for (int64_t d : aBatch)
      m *= d;
  } else {
    if (aBatch != bBatch)
      return std::nullopt;
    for (int64_t d : aBatch)
      batch *= d;
  }
  return std::array<int64_t, 4>{batch, m, n, k};
}

// A gemm-gemm kernel without matrix acceleration for its element types falls
// back to a slow lowering, so both gemms must read types the target
// accelerates. `accelTypes` holds them as printed (f16, bf16, ...).
static bool isGemmGemmSupported(Operation *anchor,
                                ArrayRef<std::string> accelTypes) {
  Value b = getGemmB(anchor);
  auto isAccelerated = [&](Value operand) {
    std::string name;
    llvm::raw_string_ostream os(name);
    getElementTypeOrSelf(operand.getType()).print(os);
    return llvm::is_contained(accelTypes, name);
  };
  return isAccelerated(getGemmAOperand(anchor).get()) && isAccelerated(b);
}

// The shape gate for gemm0 (m x k) @ (k x n) followed by gemm1
// (m x n) @ (n x g). Fusing keeps the
// m x n intermediate on chip, which pays only for a column-vector
// intermediate or a skinny-k MLP bottom over a large batch. Both gates cap g
// at 256, so rocMLIR's LDS estimate for its conservative default perf config,
// (32*32 + 32*32 + 32*pow2ceil(g)) elements, always fits in 64 KiB.
static bool passesGemmGemmHeuristic(std::array<int64_t, 3> first, int64_t g) {
  auto [m, n, k] = first;
  if (m <= 0 || n <= 0 || k <= 0 || g <= 1)
    return false;
  if (m <= 8 && n >= 512)
    return false;
  if (n == 1 && k <= 128 && m <= 1024 && g <= 64)
    return true;
  return m >= 98304 && n >= 512 && k <= 13 && g <= 256;
}

// A reshape that only regroups the rows (batch and m) and keeps n.
static bool isRowReshape(Operation *op) {
  if (getFusableViewKind(op) != ViewKind::Reshape)
    return false;
  auto in = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
  auto out = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  return in && out && in.getRank() > 0 && out.getRank() > 0 &&
         in.getShape().back() == out.getShape().back();
}

// What may lie between the two gemms: pointwise ops and row reshapes. A
// transpose there makes the second gemm's reduction dimension disagree with
// the first gemm's n.
static bool isGemmGemmLink(Operation *op) {
  return isFusablePointwise(op) || isRowReshape(op);
}

// What may lie between the scores gemm and the softmax of an attention:
// pointwise ops and any reshape. rocMLIR folds them into rock.attention's
// pre-softmax region and input maps. Reshapes keep the row-major order, so
// the scores still hold the gemm's rows when the softmax reads them with the
// gemm's n as its last dim (checked by the caller). A transpose, slice or
// broadcast of the scores would move elements across rows.
static bool isScoreLink(Operation *op) {
  return isFusablePointwise(op) || getFusableViewKind(op) == ViewKind::Reshape;
}

// Whether only ops that `isLink` accepts lie between the anchor and the value
// the kernel returns. Views of epilogue operands (a reshaped bias) do not read
// the anchor and may sit anywhere.
static bool endsInLinks(func::FuncOp kernel, Operation *anchor,
                        function_ref<bool(Operation *)> isLink) {
  DenseSet<Value> derived(anchor->result_begin(), anchor->result_end());
  for (Operation &op : llvm::make_range(std::next(anchor->getIterator()),
                                        kernel.getBody().front().end())) {
    if (isa<func::ReturnOp>(op) ||
        llvm::none_of(op.getOperands(),
                      [&](Value v) { return derived.contains(v); }))
      continue;
    if (!isLink(&op))
      return false;
    derived.insert(op.result_begin(), op.result_end());
  }
  return true;
}

// Whether the kernel returns the gemm-elementwise result rocMLIR expects
// between the two gemms of a gemm-elementwise-gemm.
static bool endsInGemmPointwise(func::FuncOp kernel, Operation *anchor) {
  return endsInLinks(kernel, anchor, isGemmGemmLink);
}

// Whether `arg` reaches the anchor's A operand through single-use links only
// (a prologue or row reshape the second kernel absorbed).
static bool feedsGemmA(BlockArgument arg, Operation *anchor) {
  Value value = arg;
  while (value.hasOneUse()) {
    OpOperand &use = *value.use_begin();
    Operation *user = use.getOwner();
    if (user == anchor)
      return use.getOperandNumber() ==
             getGemmAOperand(anchor).getOperandNumber();
    if (!isGemmGemmLink(user) || user->getNumResults() != 1)
      return false;
    value = user->getResult(0);
  }
  return false;
}

// A reshape that only regroups the batch dims and keeps the rows and columns,
// so the second gemm's m and reduction dim stay the first gemm's m and n.
static bool isBatchReshape(Operation *op) {
  if (getFusableViewKind(op) != ViewKind::Reshape)
    return false;
  auto in = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
  auto out = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  return in && out && in.getRank() >= 2 && out.getRank() >= 2 &&
         in.getShape().take_back(2) == out.getShape().take_back(2);
}

// The chain from `arg` to the anchor's A operand when it is single-use and
// holds only batch reshapes and at most one cast, which is all rocMLIR's
// attention matcher skips between the softmax and the second gemm. A reshape
// that regroups the rows would give the two gemms different m and batch
// counts. Yields that cast, or null without one.
static FailureOr<CastOp> getProbabilitiesCast(BlockArgument arg,
                                              Operation *anchor) {
  CastOp found;
  Value value = arg;
  while (value.hasOneUse()) {
    OpOperand &use = *value.use_begin();
    Operation *user = use.getOwner();
    if (user == anchor) {
      if (use.getOperandNumber() != getGemmAOperand(anchor).getOperandNumber())
        return failure();
      return found;
    }
    if (auto cast = dyn_cast<CastOp>(user)) {
      if (found)
        return failure();
      found = cast;
    } else if (!isBatchReshape(user)) {
      return failure();
    }
    if (user->getNumResults() != 1)
      return failure();
    value = user->getResult(0);
  }
  return failure();
}

// Whether the kernel casts its anchor's result to `elementType` on the way
// to the returned value.
static bool castsResultTo(func::FuncOp kernel, Operation *anchor,
                          Type elementType) {
  DenseSet<Value> derived(anchor->result_begin(), anchor->result_end());
  for (Operation &op : llvm::make_range(std::next(anchor->getIterator()),
                                        kernel.getBody().front().end())) {
    if (llvm::none_of(op.getOperands(),
                      [&](Value v) { return derived.contains(v); }))
      continue;
    if (isa<CastOp>(op) &&
        getElementTypeOrSelf(op.getResult(0).getType()) == elementType)
      return true;
    derived.insert(op.result_begin(), op.result_end());
  }
  return false;
}

// Whether another input of `second` is computed from `first`'s result, so a
// merged kernel would read its own output. `between` holds the host ops that
// sit between the two kernels and are absorbed with them.
static bool closesCycle(RocMlirOp first, RocMlirOp second, unsigned index,
                        ArrayRef<Operation *> between) {
  SetVector<Operation *> absorbed;
  absorbed.insert(first);
  absorbed.insert(between.begin(), between.end());
  return llvm::any_of(llvm::enumerate(second.getInputs()), [&](auto other) {
    return other.index() != index &&
           dependsOnChain(other.value(), first, absorbed);
  });
}

static func::FuncOp lookupKernel(SymbolTable &symbols, RocMlirOp op) {
  return symbols.lookup<func::FuncOp>(op.getKernelAttr().getRootReference());
}

// Replace `first`, the host ops `between` and `second` with one kernel: the
// first kernel's body, then `link` applied to its result, then the second
// kernel's body reading the linked value in place of its argument `index`.
// `link` builds inside the new kernel and receives the kernel's context.
static void mergeKernels(RocMlirOp first, RocMlirOp second, unsigned index,
                         ArrayRef<Operation *> between, int &counter,
                         SymbolTable &symbols,
                         function_ref<Value(OpBuilder &, Value, Value)> link) {
  auto module = second->getParentOfType<ModuleOp>();
  func::FuncOp firstKernel = lookupKernel(symbols, first);
  func::FuncOp secondKernel = lookupKernel(symbols, second);

  OpBuilder builder(second);
  SmallVector<Value> operands(first.getInputs());
  for (auto [otherIndex, other] : llvm::enumerate(second.getInputs()))
    if (otherIndex != index)
      operands.push_back(other);

  func::FuncOp merged;
  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(module.getBody());
    // The kernel signatures, not the dispatch operands: a kernel may view a
    // ui8 Where mask as i8.
    SmallVector<Type> argTypes(firstKernel.getArgumentTypes());
    for (auto [argIndex, type] :
         llvm::enumerate(secondKernel.getArgumentTypes()))
      if (argIndex != index)
        argTypes.push_back(type);
    SmallVector<Operation *> fusedOps;
    for (Operation &op : firstKernel.getBody().front())
      fusedOps.push_back(&op);
    fusedOps.append(between.begin(), between.end());
    for (Operation &op : secondKernel.getBody().front())
      fusedOps.push_back(&op);
    merged = func::FuncOp::create(
        builder, secondKernel.getLoc(),
        rocMlirKernelName(module, fusedOps, counter),
        builder.getFunctionType(argTypes,
                                secondKernel.getFunctionType().getResults()));
    merged->setAttrs(secondKernel->getDiscardableAttrDictionary());
    symbols.insert(merged);
    Block *body = merged.addEntryBlock();
    builder.setInsertionPointToStart(body);

    IRMapping mapping;
    unsigned numFirst = first.getInputs().size();
    for (auto [arg, newArg] :
         llvm::zip(firstKernel.getArguments(),
                   body->getArguments().take_front(numFirst)))
      mapping.map(arg, newArg);
    Value intermediate;
    Value ctx;
    for (Operation &op : firstKernel.getBody().front()) {
      if (auto ret = dyn_cast<func::ReturnOp>(op)) {
        intermediate = mapping.lookup(ret.getOperand(0));
        break;
      }
      Operation *clone = builder.clone(op, mapping);
      if (!ctx && clone->getNumResults() == 1 &&
          isa<ContextType>(clone->getResult(0).getType()))
        ctx = clone->getResult(0);
    }
    if (!ctx)
      ctx = ub::PoisonOp::create(builder, secondKernel.getLoc(),
                                 ContextType::get(builder.getContext()));
    Value linked = link(builder, intermediate, ctx);
    unsigned next = numFirst;
    for (BlockArgument arg : secondKernel.getArguments())
      mapping.map(arg, arg.getArgNumber() == index ? linked
                                                   : body->getArgument(next++));
    for (Operation &op : secondKernel.getBody().front())
      builder.clone(op, mapping);
  }

  auto fused =
      RocMlirOp::create(builder, second.getLoc(), second->getResultTypes(),
                        SymbolRefAttr::get(merged), second.getCtx(), operands,
                        SmallVector<Value>(second.getOutputs()));
  second->replaceAllUsesWith(fused);
  second->erase();
  SmallVector<Operation *> dead(llvm::reverse(between));
  dead.push_back(first);
  for (Operation *op : dead) {
    SmallVector<Value> operands(op->getOperands());
    op->erase();
    for (Value operand : operands)
      if (auto empty = operand.getDefiningOp<tensor::EmptyOp>();
          empty && empty->use_empty())
        empty->erase();
  }
  // Other dispatches may still call either kernel, and both dispatches may
  // share one.
  SmallVector<func::FuncOp, 2> kernels{firstKernel};
  if (secondKernel != firstKernel)
    kernels.push_back(secondKernel);
  for (func::FuncOp kernel : kernels)
    if (SymbolTable::symbolKnownUseEmpty(kernel, module))
      symbols.erase(kernel);
}

// Gemm-pointwise-gemm: merge two outlined kernels when the first kernel's
// only result feeds the second kernel's gemm A operand, so rocMLIR lowers the
// pair to one rock.gemm_elementwise_gemm. Convolutions stay out.
//
// Before:
//   %h = hip.rocmlir @mlir_matmul_sigmoid_0 ins(%x, %w0) outs(%e0)
//   %y = hip.rocmlir @mlir_matmul_1 ins(%h, %w1) outs(%e1)
// After:
//   %y = hip.rocmlir @mlir_matmul_sigmoid_matmul_2 ins(%x, %w0, %w1) outs(%e1)
static bool fuseGemmGemmPair(RocMlirOp second, int &counter,
                             SymbolTable &symbols,
                             ArrayRef<std::string> accelTypes) {
  func::FuncOp secondKernel = lookupKernel(symbols, second);
  if (!secondKernel)
    return false;
  Operation *secondAnchor = getSoleGemmAnchor(secondKernel);
  if (!secondAnchor || !isGemmGemmSupported(secondAnchor, accelTypes))
    return false;

  for (auto [index, input] : llvm::enumerate(second.getInputs())) {
    auto first = input.getDefiningOp<RocMlirOp>();
    if (!first || first->getNumResults() != 1 || !input.hasOneUse() ||
        first->getBlock() != second->getBlock())
      continue;
    func::FuncOp firstKernel = lookupKernel(symbols, first);
    if (!firstKernel)
      continue;
    Operation *firstAnchor = getSoleGemmAnchor(firstKernel);
    if (!firstAnchor || !endsInGemmPointwise(firstKernel, firstAnchor) ||
        !isGemmGemmSupported(firstAnchor, accelTypes))
      continue;
    if (!feedsGemmA(secondKernel.getArgument(index), secondAnchor))
      continue;
    std::optional<std::array<int64_t, 3>> firstDims = getGemmDims(firstAnchor);
    std::optional<std::array<int64_t, 3>> secondDims =
        getGemmDims(secondAnchor);
    if (!firstDims || !secondDims ||
        !passesGemmGemmHeuristic(*firstDims, (*secondDims)[1]))
      continue;
    if (closesCycle(first, second, index, {}))
      continue;
    mergeKernels(
        first, second, index, {}, counter, symbols,
        [](OpBuilder &, Value intermediate, Value) { return intermediate; });
    return true;
  }
  return false;
}

// Both gemms read a floating-point type. With matrix acceleration fusing
// always pays. Without it (f32) the fused kernel is slower per flop, so it
// pays only when the score matrix is larger than `f32MinScoreBytes`, the
// target's L2 cache, and would otherwise go to memory between the unfused
// kernels. A `f32MinScoreBytes` of 0 keeps f32 without acceleration apart.
static bool isAttentionSupported(Operation *anchor,
                                 ArrayRef<std::string> accelTypes,
                                 int64_t scoreBytes, int64_t f32MinScoreBytes) {
  Type elementType =
      getElementTypeOrSelf(getGemmAOperand(anchor).get().getType());
  if (!isa<FloatType>(elementType))
    return false;
  return isGemmGemmSupported(anchor, accelTypes) ||
         (elementType.isF32() && f32MinScoreBytes > 0 &&
          scoreBytes > f32MinScoreBytes);
}

// The host ops between an attention's two gemm kernels: the reshapes from the
// first kernel's result to the softmax, the softmax, and the batch reshapes
// from the softmax to the second kernel, each the only reader of the value
// before it. A reshape after the softmax that regroups the rows would give the
// two gemms different m and batch counts.
struct SoftmaxLink {
  RocMlirOp first;
  MiopenSoftmaxOp softmax;
  // Program order, softmax included.
  SmallVector<Operation *> ops;
};

static std::optional<SoftmaxLink> getSoftmaxLink(Value input, Block *block) {
  SmallVector<Operation *> after;
  Value value = input;
  Operation *def = value.getDefiningOp();
  while (def && !isa<MiopenSoftmaxOp>(def)) {
    if (!isBatchReshape(def) || !value.hasOneUse())
      return std::nullopt;
    after.push_back(def);
    value = def->getOperand(0);
    def = value.getDefiningOp();
  }
  auto softmax = dyn_cast_if_present<MiopenSoftmaxOp>(def);
  if (!softmax || softmax->getNumResults() != 1 || !value.hasOneUse() ||
      softmax->getBlock() != block)
    return std::nullopt;
  SmallVector<Operation *> before;
  value = softmax.getInput();
  def = value.getDefiningOp();
  while (def && !isa<RocMlirOp>(def)) {
    if (getFusableViewKind(def) != ViewKind::Reshape || !value.hasOneUse())
      return std::nullopt;
    before.push_back(def);
    value = def->getOperand(0);
    def = value.getDefiningOp();
  }
  auto first = dyn_cast_if_present<RocMlirOp>(def);
  if (!first || first->getNumResults() != 1 || !value.hasOneUse() ||
      first->getBlock() != block)
    return std::nullopt;
  SoftmaxLink link{first, softmax, {}};
  link.ops.append(before.rbegin(), before.rend());
  link.ops.push_back(softmax);
  link.ops.append(after.rbegin(), after.rend());
  return link;
}

// Attention: merge a gemm kernel, the last-axis softmax that reads its only
// result, and the gemm kernel that reads the softmax as its A operand, so
// rocMLIR lowers the three to one rock.attention and the score matrix stays
// on chip. Scale, bias and cast epilogues of the first gemm ride along as its
// pointwise ops, and reshapes of the scores (a relative-position bias added
// to the scores viewed per query row and column) ride along in the first
// kernel or as host reshapes before the softmax. Between the softmax and the
// second gemm only batch reshapes and one cast may sit, and that cast must
// undo a cast to the softmax type in the first kernel, which must be f32:
// HipToTosa already wraps a half-precision softmax in casts to f32. rocMLIR
// fails to compile a merged kernel its attention matcher rejects, with no
// fallback.
//
// Before:
//   %s = hip.rocmlir @mlir_matmul_mul_0 ins(%q, %k) outs(%e0)
//   %p = hip.miopen.softmax(%ctx) ins(%s) outs(%e1)
//   %y = hip.rocmlir @mlir_matmul_1 ins(%p, %v) outs(%e2)
// After:
//   %y = hip.rocmlir @mlir_matmul_mul_miopen.softmax_matmul_2
//       ins(%q, %k, %v) outs(%e2)
static bool fuseAttentionTriple(RocMlirOp second, int &counter,
                                SymbolTable &symbols,
                                ArrayRef<std::string> accelTypes,
                                int64_t f32MinScoreBytes,
                                int64_t f32MaxHeadDim) {
  Block *block = second->getBlock();
  if (llvm::none_of(second.getInputs(), [&](Value input) {
        return getSoftmaxLink(input, block).has_value();
      }))
    return false;
  func::FuncOp secondKernel = lookupKernel(symbols, second);
  if (!secondKernel)
    return false;
  Operation *secondAnchor = getSoleGemmAnchor(secondKernel);
  if (!secondAnchor)
    return false;

  for (auto [index, input] : llvm::enumerate(second.getInputs())) {
    std::optional<SoftmaxLink> link = getSoftmaxLink(input, block);
    if (!link)
      continue;
    RocMlirOp first = link->first;
    MiopenSoftmaxOp softmax = link->softmax;
    Value probs = input;
    Value scores = softmax.getInput();
    auto scoresType = dyn_cast<RankedTensorType>(scores.getType());
    if (!scoresType || !scoresType.hasStaticShape() ||
        scoresType != softmax->getResult(0).getType())
      continue;
    func::FuncOp firstKernel = lookupKernel(symbols, first);
    if (!firstKernel)
      continue;
    int64_t scoreBytes =
        scoresType.getNumElements() *
        llvm::divideCeil(scoresType.getElementTypeBitWidth(), 8);
    Operation *firstAnchor = getSoleGemmAnchor(firstKernel);
    if (!firstAnchor || !endsInLinks(firstKernel, firstAnchor, isScoreLink) ||
        !isAttentionSupported(firstAnchor, accelTypes, scoreBytes,
                              f32MinScoreBytes) ||
        !isAttentionSupported(secondAnchor, accelTypes, scoreBytes,
                              f32MinScoreBytes))
      continue;
    // rock.attention reads Q, K and V as one element type.
    Type qType = getElementTypeOrSelf(getGemmAOperand(firstAnchor).get());
    if (getElementTypeOrSelf(getGemmB(firstAnchor)) != qType ||
        getElementTypeOrSelf(getGemmB(secondAnchor)) != qType)
      continue;
    // Transposing the probabilities would make the second gemm reduce over
    // the rows the softmax did not normalize.
    FailureOr<CastOp> probsCast =
        getProbabilitiesCast(secondKernel.getArgument(index), secondAnchor);
    if (failed(probsCast) || isGemmATransposed(secondAnchor))
      continue;
    if (*probsCast &&
        !castsResultTo(firstKernel, firstAnchor, scoresType.getElementType()))
      continue;
    // HipToTosa computes a half-precision softmax in f32 between casts of its
    // own, so that pair of casts would sit next to a second pair (f32 -> f16
    // -> f32 on both sides), which rocMLIR's attention matcher rejects.
    Type softmaxType = scoresType.getElementType();
    if (*probsCast && (softmaxType.isF16() || softmaxType.isBF16()))
      continue;
    std::optional<std::array<int64_t, 4>> firstDims =
        getTosaGemmDims(firstAnchor);
    std::optional<std::array<int64_t, 4>> secondDims =
        getTosaGemmDims(secondAnchor);
    // (batch, m, n, k) of Q @ K^T and (batch, m, g, n) of P @ V as tosa.matmul
    // sees them: k and g are head dims. rock.attention needs both gemms to
    // share batch and m and the second to reduce over the first's n. A K
    // shared across batches folds Q's batch into m where a batched V does
    // not, and a reshape before the softmax may regroup the score rows.
    if (!firstDims || !secondDims)
      continue;
    auto [qkBatch, qkRows, qkCols, qkHeadDim] = *firstDims;
    auto [pvBatch, pvRows, vHeadDim, pvReduction] = *secondDims;
    if (pvBatch != qkBatch || pvRows != qkRows || pvReduction != qkCols)
      continue;
    // Reshapes of the scores keep each softmax row one row of the gemm only
    // when the softmax normalizes over the gemm's n and no broadcast grew the
    // scores on the way.
    auto anchorType =
        dyn_cast<RankedTensorType>(firstAnchor->getResult(0).getType());
    if (!anchorType || !anchorType.hasStaticShape() ||
        scoresType.getShape().back() != qkCols ||
        scoresType.getNumElements() != anchorType.getNumElements())
      continue;
    if (qkHeadDim <= 0 || qkHeadDim > kMaxAttentionHeadDim || vHeadDim <= 0 ||
        vHeadDim > kMaxAttentionHeadDim)
      continue;
    // Without matrix acceleration an f32 chain merges through the score
    // cutoff only, and its kernel spills registers with wide heads.
    if (f32MaxHeadDim > 0 && !isGemmGemmSupported(firstAnchor, accelTypes) &&
        std::max(qkHeadDim, vHeadDim) > f32MaxHeadDim)
      continue;
    if (closesCycle(first, second, index, link->ops))
      continue;
    mergeKernels(first, second, index, link->ops, counter, symbols,
                 [&](OpBuilder &builder, Value intermediate, Value ctx) {
                   IRMapping mapping;
                   mapping.map(first->getResult(0), intermediate);
                   mapping.map(softmax.getCtx(), ctx);
                   mapping.map(
                       softmax.getOutput(),
                       tensor::EmptyOp::create(builder, softmax.getLoc(),
                                               scoresType.getShape(),
                                               scoresType.getElementType()));
                   for (Operation *op : link->ops)
                     builder.clone(*op, mapping);
                   return mapping.lookup(probs);
                 });
    return true;
  }
  return false;
}

// One pass in program order: a merged kernel holds two gemms, so it is never
// the first or second kernel of another merge, and every op a merge erases
// precedes the dispatch being visited.
void fuseAttentionKernels(func::FuncOp funcOp, int &counter,
                          ArrayRef<std::string> accelTypes,
                          int64_t f32MinScoreBytes, int64_t f32MaxHeadDim) {
  SymbolTable symbols(funcOp->getParentOfType<ModuleOp>());
  for (auto op : llvm::make_early_inc_range(funcOp.getOps<RocMlirOp>()))
    fuseAttentionTriple(op, counter, symbols, accelTypes, f32MinScoreBytes,
                        f32MaxHeadDim);
}

void fuseGemmGemmKernels(func::FuncOp funcOp, int &counter,
                         ArrayRef<std::string> accelTypes) {
  SymbolTable symbols(funcOp->getParentOfType<ModuleOp>());
  for (auto op : llvm::make_early_inc_range(funcOp.getOps<RocMlirOp>()))
    fuseGemmGemmPair(op, counter, symbols, accelTypes);
}

} // namespace mlir::hip

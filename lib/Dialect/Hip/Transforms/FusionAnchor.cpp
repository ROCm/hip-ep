/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Dialect/Hip/Transforms/FusionAnchor.h"

#include "hip/Conversion/HipToTosa/HipToTosaLegality.h"

#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallVectorExtras.h>
#include <llvm/Support/MathExtras.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/TypeUtilities.h>
#include <mlir/Interfaces/DestinationStyleOpInterface.h>
#include <mlir/Interfaces/SideEffectInterfaces.h>

namespace mlir::hip {

bool isInlineDenseConstant(Value v) {
  auto constant = v.getDefiningOp<ConstantOp>();
  return constant && constant.getValueAttr();
}

bool isInlineScalarConstant(Value v) {
  auto type = dyn_cast<RankedTensorType>(v.getType());
  if (!type || type.getRank() != 0)
    return false;
  return isInlineDenseConstant(v);
}

static constexpr unsigned kMaxKernelIntegerWidth = 32;

// RocMlirElementwiseOp::verify (HipDialect.cpp) checks the same rule; keep
// the two in step.
bool isKernelIOType(Type type) {
  Type element = getElementTypeOrSelf(type);
  if (auto intType = dyn_cast<IntegerType>(element))
    return intType.getWidth() <= kMaxKernelIntegerWidth;
  return element.isF16() || element.isBF16() || element.isF32();
}

bool isKernelIOValue(Value v) { return isKernelIOType(v.getType()); }

// A conv's filter takes no pointwise prologue: an elementwise op on it would
// rerun in every workgroup that loads it. Both matmul operands may, since in
// attention both are activations. A gemm's C is added once per output
// element, so it takes views only. An attention reads Q, K and V as
// activations, so each takes a pointwise prologue (a packed operand carries
// two or three of them). Its projection bias, key padding mask and score
// tensors are side inputs that the kernel reads through views only.
SmallVector<std::pair<Value, bool>> getInputRoots(Operation *anchor) {
  SmallVector<std::pair<Value, bool>> roots;
  if (auto conv = dyn_cast<ConvOp>(anchor)) {
    roots.push_back({conv.getInput(), true});
    roots.push_back({conv.getWeights(), false});
    if (Value bias = conv.getBias())
      roots.push_back({bias, false});
  } else if (auto matmul = dyn_cast<MatmulOp>(anchor)) {
    roots.push_back({matmul.getA(), true});
    roots.push_back({matmul.getB(), true});
  } else if (auto gemm = dyn_cast<GemmOp>(anchor)) {
    roots.push_back({gemm.getInputA(), true});
    roots.push_back({gemm.getInputB(), true});
    if (Value c = gemm.getInputC())
      roots.push_back({c, false});
  } else if (auto conv = dyn_cast<QuantConvOp>(anchor)) {
    roots.push_back({conv.getInput(), true});
    roots.push_back({conv.getWeights(), false});
  } else if (auto conv = dyn_cast<QLinearConvOp>(anchor)) {
    roots.push_back({conv.getInput(), true});
    roots.push_back({conv.getWeights(), false});
  } else if (auto matmul = dyn_cast<QuantMatmulOp>(anchor)) {
    roots.push_back({matmul.getA(), true});
    roots.push_back({matmul.getB(), false});
  } else if (auto matmul = dyn_cast<QLinearMatMulOp>(anchor)) {
    roots.push_back({matmul.getA(), true});
    roots.push_back({matmul.getB(), false});
  } else if (FailureOr<AttentionDesc> desc = describeRockAttention(anchor);
             succeeded(desc)) {
    for (Value activation : {desc->query, desc->key, desc->value})
      if (activation)
        roots.push_back({activation, true});
    for (Value side :
         {desc->projectionBias, desc->keyPaddingMask, desc->scoreScale.value})
      if (side)
        roots.push_back({side, false});
    for (const AttentionDesc::ScoreInput &term : desc->scoreTerms)
      roots.push_back({term.value, false});
  }
  return roots;
}

int64_t estimateActivationReloads(Operation *anchor) {
  constexpr int64_t kColumnTile = 128;
  // An attention kernel runs one workgroup for each tile of queries, and each
  // workgroup walks every key and value: K and V load once per query tile.
  if (isa<MultiHeadAttentionOp, RocMlirAttentionOp>(anchor)) {
    // The queries are the rows of the result: [B,S,D] or [.., S, Hv].
    ArrayRef<int64_t> result =
        cast<ShapedType>(anchor->getResult(0).getType()).getShape();
    int64_t queries = isa<MultiHeadAttentionOp>(anchor)
                          ? result[1]
                          : result[result.size() - 2];
    return std::max<int64_t>(llvm::divideCeil(queries, kColumnTile), 1);
  }
  auto getI64s = [](ArrayAttr attr) {
    return llvm::map_to_vector(
        attr, [](Attribute a) { return cast<IntegerAttr>(a).getInt(); });
  };
  SmallVector<int64_t> kernel, strides;
  Value weights;
  if (auto conv = dyn_cast<ConvOp>(anchor)) {
    weights = conv.getWeights();
    strides = getI64s(conv.getStrides());
  } else if (auto conv = dyn_cast<QLinearConvOp>(anchor)) {
    weights = conv.getWeights();
    strides = getI64s(conv.getStrides());
  }
  if (weights)
    kernel = llvm::to_vector(
        cast<ShapedType>(weights.getType()).getShape().drop_front(2));
  auto result = cast<ShapedType>(anchor->getResult(0).getType());
  int64_t columns = weights ? result.getDimSize(1) : result.getShape().back();
  int64_t reloads = llvm::divideCeil(columns, kColumnTile);
  for (auto [i, size] : llvm::enumerate(kernel))
    reloads *= llvm::divideCeil(size, i < strides.size() ? strides[i] : 1);
  return std::max<int64_t>(reloads, 1);
}

int64_t countFullSizeLoads(ArrayRef<Value> inputs, int64_t resultSize) {
  return llvm::count_if(inputs, [&](Value v) {
    return cast<ShapedType>(v.getType()).getNumElements() >= resultSize;
  });
}

bool fitsPrologueLoadBudget(int64_t fullLoads, int64_t moduleLoads,
                            int64_t reloads) {
  return (fullLoads + moduleLoads - 1) * reloads <= kMaxPrologueLoads;
}

bool isAnchorOp(Operation *op) {
  return isa<MatmulOp, ConvOp, GemmOp, QuantConvOp, QuantMatmulOp>(op) ||
         isAttentionAnchor(op);
}

bool canAnchorAttention(MultiHeadAttentionOp op, AttentionDesc *desc) {
  FailureOr<AttentionDesc> described = describeRockAttention(op);
  if (failed(described) || !op.getOutput().getDefiningOp<tensor::EmptyOp>())
    return false;
  if (desc)
    *desc = std::move(*described);
  return true;
}

bool isAttentionAnchor(Operation *op) {
  if (isa<RocMlirAttentionOp>(op))
    return succeeded(describeRockAttention(op));
  auto attention = dyn_cast<MultiHeadAttentionOp>(op);
  return attention && op->hasAttr(kRocMlirAnchorAttr) &&
         canAnchorAttention(attention);
}

// A hip.expand's target shape is not data: HipToTosa takes the broadcast from
// the result type, so the shape only has to resolve inside the kernel, and
// absorbOperandFreeProducers clones a constant one.
std::optional<SmallVector<Value>> getDataInputs(Operation *producer,
                                                Value context) {
  if (auto expand = dyn_cast<ExpandOp>(producer)) {
    Operation *shape = expand.getShape().getDefiningOp();
    if (!shape || shape->getNumOperands() != 0 || !isMemoryEffectFree(shape))
      return std::nullopt;
    return SmallVector<Value>{expand.getInput()};
  }
  auto dps = dyn_cast<DestinationStyleOpInterface>(producer);
  SmallVector<Value> inputs = dps ? SmallVector<Value>(dps.getDpsInputs())
                                  : SmallVector<Value>(producer->getOperands());
  llvm::erase(inputs, context);
  return inputs;
}

} // namespace mlir::hip

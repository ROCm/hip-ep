/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- FoldIdentityElementwise.cpp - Drop x + 0, x - 0, x * 1, x / 1 ------===//
//
//   Before:
//     %z = hip.constant {value = dense<0.0> : tensor<1x64x64xf32>}
//     %y = hip.add(%ctx) ins(%x, %z : tensor<1x64x64xf32>, tensor<1x64x64xf32>)
//            outs(%e : tensor<1x64x64xf32>) -> tensor<1x64x64xf32>
//     %p = hip.miopen.softmax(%ctx) ins(%y : tensor<1x64x64xf32>) ...
//   After:
//     %p = hip.miopen.softmax(%ctx) ins(%x : tensor<1x64x64xf32>) ...
//
// A memory_address carrier is the same constant handed over by pointer; with
// read-memory-constants its bytes decide it.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/IR/HipDialect.h"
#include "hip/Dialect/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Statistic.h"

#include <cstdint>
#include <cstring>
#include <optional>

#define DEBUG_TYPE "hip-fold-identity-elementwise"

STATISTIC(NumIdentityOpsFolded,
          "Number of elementwise ops dropped against a splat identity");

namespace mlir::hip {

#define GEN_PASS_DEF_FOLDIDENTITYELEMENTWISEPASS
#include "hip/Dialect/Transforms/Passes.h.inc"

namespace {

enum class Identity { Zero, One };

/// The identity's bit pattern in `elemType`, or nullopt for a type without
/// one (i1 and non-byte widths are not stored one element per byte group).
std::optional<APInt> identityBits(Type elemType, Identity identity) {
  if (auto floatType = dyn_cast<FloatType>(elemType)) {
    APFloat value(floatType.getFloatSemantics(),
                  identity == Identity::Zero ? 0 : 1);
    return value.bitcastToAPInt();
  }
  auto intType = dyn_cast<IntegerType>(elemType);
  if (!intType || intType.getWidth() % 8 != 0)
    return std::nullopt;
  return APInt(intType.getWidth(), identity == Identity::Zero ? 0 : 1);
}

/// True when every element of the `size` bytes at `address` is `bits`.
bool memoryIsAll(const char *address, int64_t size, const APInt &bits) {
  unsigned elemBytes = bits.getBitWidth() / 8;
  if (bits.getBitWidth() % 8 != 0 || size % elemBytes != 0)
    return false;
  SmallVector<char, 16> pattern(elemBytes);
  for (unsigned i = 0; i < elemBytes; ++i)
    pattern[i] = static_cast<char>(bits.extractBitsAsZExtValue(8, 8 * i));
  for (int64_t offset = 0; offset < size; offset += elemBytes)
    if (std::memcmp(address + offset, pattern.data(), elemBytes) != 0)
      return false;
  return true;
}

bool isIdentityConstant(Value value, Identity identity, bool readMemory) {
  auto constant = value.getDefiningOp<ConstantOp>();
  if (!constant)
    return false;
  Type elemType = constant.getResult().getType().getElementType();
  if (auto payload =
          dyn_cast_or_null<DenseElementsAttr>(constant.getValueAttr())) {
    if (!payload.isSplat())
      return false;
    if (isa<FloatType>(elemType)) {
      APFloat v = payload.getSplatValue<APFloat>();
      return identity == Identity::Zero ? v.isZero() : v.isExactlyValue(1.0);
    }
    if (isa<IntegerType>(elemType) && !elemType.isInteger(1)) {
      APInt v = payload.getSplatValue<APInt>();
      return identity == Identity::Zero ? v.isZero() : v.isOne();
    }
    return false;
  }
  if (!readMemory || constant.getSourceKind() != ConstantOp::SourceKind::Memory)
    return false;
  std::optional<APInt> bits = identityBits(elemType, identity);
  if (!bits)
    return false;
  // A packed 4-bit source holds half a byte per element.
  RankedTensorType type = constant.getResult().getType();
  int64_t size = constant.getSizeAttr().getInt();
  if (size != type.getNumElements() * (bits->getBitWidth() / 8))
    return false;
  auto *address = reinterpret_cast<const char *>(
      static_cast<uintptr_t>(constant.getMemoryAddressAttr().getInt()));
  return memoryIsAll(address, size, *bits);
}

/// True when broadcasting `constant` against `x` yields `x`'s type: equal
/// element types, and each trailing constant axis is 1 or the same static
/// extent as x's.
bool broadcastsInto(Value constant, Value x, Type result) {
  auto cType = dyn_cast<RankedTensorType>(constant.getType());
  auto xType = dyn_cast<RankedTensorType>(x.getType());
  if (!cType || !xType || xType != result ||
      cType.getElementType() != xType.getElementType() ||
      cType.getRank() > xType.getRank())
    return false;
  int64_t offset = xType.getRank() - cType.getRank();
  for (int64_t i = 0; i < cType.getRank(); ++i) {
    int64_t c = cType.getDimSize(i);
    if (c == 1)
      continue;
    if (ShapedType::isDynamic(c) || c != xType.getDimSize(offset + i))
      return false;
  }
  return true;
}

/// The operand `op` returns unchanged, or null.
template <typename OpTy>
Value keptOperand(OpTy op, Identity identity, bool commutative,
                  bool readMemory) {
  Type result = op->getResult(0).getType();
  Value lhs = op.getLhs();
  Value rhs = op.getRhs();
  // The shape test is cheap and rules out most ops before any memory scan.
  if (broadcastsInto(rhs, lhs, result) &&
      isIdentityConstant(rhs, identity, readMemory))
    return lhs;
  if (commutative && broadcastsInto(lhs, rhs, result) &&
      isIdentityConstant(lhs, identity, readMemory))
    return rhs;
  return {};
}

struct FoldIdentityElementwisePass
    : public impl::FoldIdentityElementwisePassBase<
          FoldIdentityElementwisePass> {
  using impl::FoldIdentityElementwisePassBase<
      FoldIdentityElementwisePass>::FoldIdentityElementwisePassBase;

  void runOnOperation() override {
    bool readMemory = readMemoryConstants;
    SmallVector<Operation *> candidates;
    getOperation().walk([&](Operation *op) {
      if (isa<AddOp, SubOp, MulOp, DivOp>(op))
        candidates.push_back(op);
    });

    // Candidates are visited in order, so an op whose operand an earlier fold
    // replaced sees the replacement. A constant left without uses is erased
    // here: externalization runs before the next canonicalization and would
    // still store it.
    IRRewriter rewriter(&getContext());
    for (Operation *op : candidates) {
      Value kept;
      if (auto add = dyn_cast<AddOp>(op))
        kept = keptOperand(add, Identity::Zero, true, readMemory);
      else if (auto sub = dyn_cast<SubOp>(op))
        kept = keptOperand(sub, Identity::Zero, false, readMemory);
      else if (auto mul = dyn_cast<MulOp>(op))
        kept = keptOperand(mul, Identity::One, true, readMemory);
      else
        kept = keptOperand(cast<DivOp>(op), Identity::One, false, readMemory);
      if (!kept)
        continue;
      llvm::SmallSetVector<Operation *, 2> producers;
      for (Value operand : op->getOperands())
        if (auto constant = operand.getDefiningOp<ConstantOp>())
          producers.insert(constant);
      rewriter.replaceOp(op, kept);
      ++NumIdentityOpsFolded;
      for (Operation *producer : producers)
        if (producer->use_empty())
          rewriter.eraseOp(producer);
    }
  }
};

} // namespace
} // namespace mlir::hip

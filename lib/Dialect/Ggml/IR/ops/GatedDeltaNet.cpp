/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- GatedDeltaNet.cpp - ggml.gated_delta_net -===//
//
// What the operation is and what shape its result has.
//
//===----------------------------------------------------------------------===//

#include "OpsShared.h"
#include "llvm/ADT/Sequence.h"

using namespace mlir;
using namespace mlir::ggml;
using namespace mlir::ggml::shared;

/// [Sv * H, T * B + K * Sv * B, 1, 1]: the attention rows, then K states of
/// every sequence.
LogicalResult GatedDeltaNetOp::deriveResultShape(ShapeDerivation &derivation) {
  if (!derivation.hasOperand(2))
    return emitOpError() << "expects a value operand";
  const Shape &value = derivation.operandShape(2);
  shape_expr::Arithmetic &arithmetic = derivation.arithmetic();
  const shape_expr::Expr width = arithmetic.multiply(value[0], value[1]);
  const shape_expr::Expr perSequence = arithmetic.add(
      value[2], arithmetic.scale(value[0], getStateSnapshotCount()));
  derivation.setResultShape({width, arithmetic.multiply(value[3], perSequence),
                             derivation.constant(1), derivation.constant(1)});
  return success();
}

/// What GGML asserts: the query and key alike, of the value's width, tokens
/// and sequences; the gate and beta a value head's per token; the state
/// [Sv, Sv, H, B].
void GatedDeltaNetOp::constrainOperands(ShapeConstraints &constraints) {
  const Value operands[6] = {getQuery(), getKey(),  getValue(),
                             getDecay(), getBeta(), getState()};
  const auto equate = [&](int64_t slot, unsigned dimension, int64_t other,
                          unsigned otherDimension) {
    equateCaptured(operands[slot], slot, dimension, operands[other], other,
                   otherDimension, constraints);
  };
  for (unsigned dimension : llvm::seq<unsigned>(kGgmlRank))
    equate(0, dimension, 1, dimension);
  for (unsigned dimension : {0u, 2u, 3u})
    equate(0, dimension, 2, dimension);
  for (int64_t slot : {3, 4})
    for (unsigned dimension : llvm::seq<unsigned>(1, kGgmlRank))
      equate(slot, dimension, 2, dimension);
  equate(5, 0, 2, 0);
  equate(5, 1, 2, 0);
  equate(5, 2, 2, 1);
  equate(5, 3, 2, 3);
  if (getReplay().size() != 4)
    return;
  // The pending keys and values are the key's and value's rows, of every
  // sequence; their gates the value heads'.
  const Value pending[4] = {getPendingKeys(), getPendingValues(),
                            getPendingGates(), getPendingCounts()};
  const auto equatePending = [&](int64_t index, unsigned dimension,
                                 int64_t other, unsigned otherDimension) {
    equateCaptured(pending[index], 6 + index, dimension, operands[other], other,
                   otherDimension, constraints);
  };
  for (unsigned dimension : {0u, 1u, 3u})
    equatePending(0, dimension, 1, dimension);
  for (unsigned dimension : {0u, 1u, 3u})
    equatePending(1, dimension, 2, dimension);
  equatePending(2, 1, 2, 1);
  equatePending(2, 3, 2, 3);
  equatePending(3, 0, 2, 3);
}

LogicalResult GatedDeltaNetOp::verify() {
  const std::array<RankedTensorType, 6> inputs = {
      cast<RankedTensorType>(getQuery().getType()),
      cast<RankedTensorType>(getKey().getType()),
      cast<RankedTensorType>(getValue().getType()),
      cast<RankedTensorType>(getDecay().getType()),
      cast<RankedTensorType>(getBeta().getType()),
      cast<RankedTensorType>(getState().getType())};
  auto resultType = cast<RankedTensorType>(getResult().getType());
  if (resultType.getRank() != kGgmlRank ||
      llvm::any_of(inputs, [](RankedTensorType type) {
        return type.getRank() != kGgmlRank;
      }))
    return emitOpError("requires rank-4 tensors in the raw GGML layout");
  if (!resultType.getElementType().isF32() ||
      llvm::any_of(inputs, [](RankedTensorType type) {
        return !type.getElementType().isF32();
      }))
    return emitOpError("requires f32 operands and result");
  if (getStateSnapshotCount() <= 0)
    return emitOpError("requires a positive `state_snapshot_count`");
  const auto &[query, key, value, decay, beta, state] = inputs;
  for (int64_t dimension : llvm::seq<int64_t>(kGgmlRank))
    if (!compatibleDimensions(query.getDimSize(dimension),
                              key.getDimSize(dimension)))
      return emitOpError("requires matching query and key shapes");
  // Reversed from GGML's [S, H, T, B]: [B, T, H, S].
  const int64_t sequences = value.getDimSize(0);
  const int64_t tokens = value.getDimSize(1);
  const int64_t valueHeads = value.getDimSize(2);
  const int64_t width = value.getDimSize(3);
  const int64_t keyHeads = query.getDimSize(2);
  if (!compatibleDimensions(query.getDimSize(0), sequences) ||
      !compatibleDimensions(query.getDimSize(1), tokens) ||
      !compatibleDimensions(query.getDimSize(3), width) ||
      (!ShapedType::isDynamic(valueHeads) && !ShapedType::isDynamic(keyHeads) &&
       (keyHeads <= 0 || valueHeads % keyHeads != 0)))
    return emitOpError("requires matching query, key and value widths, "
                       "tokens and sequences, and value heads a multiple of "
                       "the query's");
  const auto perValueHead = [&](RankedTensorType type) {
    return compatibleDimensions(type.getDimSize(0), sequences) &&
           compatibleDimensions(type.getDimSize(1), tokens) &&
           compatibleDimensions(type.getDimSize(2), valueHeads);
  };
  const int64_t decayWidth = decay.getDimSize(3);
  if (!perValueHead(decay) ||
      (!ShapedType::isDynamic(decayWidth) && !ShapedType::isDynamic(width) &&
       decayWidth != 1 && decayWidth != width))
    return emitOpError(
        "requires a scalar or per-channel gate per value head and token");
  if (!perValueHead(beta) || beta.getDimSize(3) != 1)
    return emitOpError("requires one beta per value head and token");
  if (!compatibleDimensions(state.getDimSize(0), sequences) ||
      !compatibleDimensions(state.getDimSize(1), valueHeads) ||
      !compatibleDimensions(state.getDimSize(2), width) ||
      !compatibleDimensions(state.getDimSize(3), width))
    return emitOpError("requires a state [Sv, Sv, H, B]");
  if (resultType.getDimSize(0) != 1 || resultType.getDimSize(1) != 1)
    return emitOpError("requires a packed result [Sv * H, rows, 1, 1]");
  return verifyReplay();
}

/// A replay's four operands together, of one snapshot: pending keys and
/// values [B, P, H, S] (reversed from GGML), their gates and betas
/// [B, 2 P, H, 1] and the counts I32 [B].
LogicalResult GatedDeltaNetOp::verifyReplay() {
  if (!hasReplay()) {
    if (getReplayTokens() != 0 || getKeepReplayed() != 0)
      return emitOpError("has replay parameters but no pending tokens");
    return success();
  }
  if (getReplay().size() != 4)
    return emitOpError("requires all four replay operands or none");
  const Value pending[4] = {getPendingKeys(), getPendingValues(),
                            getPendingGates(), getPendingCounts()};
  if (getStateSnapshotCount() != 1 || getReplayTokens() <= 0)
    return emitOpError("requires one snapshot and pending tokens to replay");
  const auto typeOf = [](Value v) {
    return cast<RankedTensorType>(v.getType());
  };
  const int64_t tokens = getReplayTokens();
  for (int64_t index : {0, 1, 2}) {
    RankedTensorType type = typeOf(pending[index]);
    if (type.getRank() != kGgmlRank || !type.getElementType().isF32())
      return emitOpError("requires f32 rank-4 pending keys, values and gates");
    if (!compatibleDimensions(type.getDimSize(1),
                              index == 2 ? 2 * tokens : tokens))
      return emitOpError("requires `replay_tokens` pending rows");
  }
  if (typeOf(pending[2]).getDimSize(3) != 1)
    return emitOpError("requires one gate per value head and pending token");
  RankedTensorType counts = typeOf(pending[3]);
  if (counts.getRank() != kGgmlRank || !counts.getElementType().isInteger(32))
    return emitOpError("requires i32 pending counts");
  return success();
}

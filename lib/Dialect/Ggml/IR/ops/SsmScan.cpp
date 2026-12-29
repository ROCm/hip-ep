/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- SsmScan.cpp - ggml.ssm_scan -===//
//
// What the operation is and what shape its result has.
//
//===----------------------------------------------------------------------===//

#include "OpsShared.h"
#include "llvm/ADT/Sequence.h"

using namespace mlir;
using namespace mlir::ggml;
using namespace mlir::ggml::shared;

/// One flat row: every output, then the snapshots of each sequence's state.
LogicalResult SsmScanOp::deriveResultShape(ShapeDerivation &derivation) {
  if (!derivation.hasOperand(0) || !derivation.hasOperand(1) ||
      !derivation.hasOperand(6))
    return emitOpError() << "expects state, x and ids operands";
  const Shape &state = derivation.operandShape(0);
  const Shape &x = derivation.operandShape(1);
  const Shape &ids = derivation.operandShape(6);
  shape_expr::Arithmetic &arithmetic = derivation.arithmetic();
  const shape_expr::Expr outputs = arithmetic.product({x[0], x[1], x[2], x[3]});
  const shape_expr::Expr states =
      arithmetic.product({state[0], state[1], state[2], ids[0]});
  derivation.setResultShape(
      {arithmetic.add(outputs,
                      arithmetic.scale(states, getStateSnapshotCount())),
       derivation.constant(1), derivation.constant(1), derivation.constant(1)});
  return success();
}

LogicalResult SsmScanOp::verify() {
  const std::array<RankedTensorType, 6> data = {
      cast<RankedTensorType>(getState().getType()),
      cast<RankedTensorType>(getX().getType()),
      cast<RankedTensorType>(getDt().getType()),
      cast<RankedTensorType>(getA().getType()),
      cast<RankedTensorType>(getB().getType()),
      cast<RankedTensorType>(getC().getType())};
  auto idsType = cast<RankedTensorType>(getIds().getType());
  auto resultType = cast<RankedTensorType>(getResult().getType());
  if (resultType.getRank() != kShapeRank || idsType.getRank() != kShapeRank ||
      llvm::any_of(data, [](RankedTensorType type) {
        return type.getRank() != kShapeRank;
      }))
    return emitOpError("requires rank-4 tensors in the raw GGML layout");
  if (!resultType.getElementType().isF32() ||
      !idsType.getElementType().isInteger(32) ||
      llvm::any_of(data, [](RankedTensorType type) {
        return !type.getElementType().isF32();
      }))
    return emitOpError("requires f32 data, i32 ids and an f32 result");
  if (getStateSnapshotCount() <= 0)
    return emitOpError("requires a positive `state_snapshot_count`");
  // The tensor types spell GGML's dimensions outermost first:
  //   state [S, D, H, rows] -> [rows, H, D, S]
  //   x     [D, H, T, B]    -> [B, T, H, D]
  //   dt    [H, T, B, 1]    -> [1, B, T, H]
  //   a     [1|S, H, 1, 1]  -> [1, 1, H, 1|S]
  //   b, c  [S, G, T, B]    -> [B, T, G, S]
  //   ids   [B, 1, 1, 1]    -> [1, 1, 1, B]
  const auto &[stateType, xType, dtType, aType, bType, cType] = data;
  const auto alike = [](int64_t lhs, int64_t rhs) {
    return ShapedType::isDynamic(lhs) || ShapedType::isDynamic(rhs) ||
           lhs == rhs;
  };
  const int64_t sequences = xType.getDimSize(0);
  const int64_t tokens = xType.getDimSize(1);
  const int64_t heads = xType.getDimSize(2);
  const int64_t width = xType.getDimSize(3);
  const int64_t stateWidth = stateType.getDimSize(3);
  for (int64_t dimension : llvm::seq<int64_t>(kShapeRank))
    if (!alike(bType.getDimSize(dimension), cType.getDimSize(dimension)))
      return emitOpError("requires B and C of one shape");
  if (!alike(stateType.getDimSize(1), heads) ||
      !alike(stateType.getDimSize(2), width) || dtType.getDimSize(0) != 1 ||
      !alike(dtType.getDimSize(1), sequences) ||
      !alike(dtType.getDimSize(2), tokens) ||
      !alike(dtType.getDimSize(3), heads) || aType.getDimSize(0) != 1 ||
      aType.getDimSize(1) != 1 || !alike(aType.getDimSize(2), heads) ||
      !alike(bType.getDimSize(0), sequences) ||
      !alike(bType.getDimSize(1), tokens) ||
      !alike(bType.getDimSize(3), stateWidth) || idsType.getDimSize(0) != 1 ||
      idsType.getDimSize(1) != 1 || idsType.getDimSize(2) != 1 ||
      !alike(idsType.getDimSize(3), sequences))
    return emitOpError("requires GGML state [S, D, H, rows], x [D, H, T, B], "
                       "dt [H, T, B], a [1|S, H], B and C [S, G, T, B] and "
                       "ids [B]");
  const int64_t decayWidth = aType.getDimSize(3);
  if (!ShapedType::isDynamic(decayWidth) && decayWidth != 1 &&
      !alike(decayWidth, stateWidth))
    return emitOpError("requires one decay a head or a state channel");
  if (resultType.getDimSize(0) != 1 || resultType.getDimSize(1) != 1 ||
      resultType.getDimSize(2) != 1)
    return emitOpError("requires one packed row");
  return success();
}

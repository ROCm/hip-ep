/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- MulMatId.cpp - ggml.mul_mat_id -===//
//
// What the operation is and what shape its result has.
//
//===----------------------------------------------------------------------===//

#include "OpsShared.h"

using namespace mlir;
using namespace mlir::ggml;
using namespace mlir::ggml::shared;

/// The weights and the activations share K, and the ids choose for the
/// activations' tokens.
void MulMatIdOp::constrainOperands(ShapeConstraints &constraints) {
  equateCaptured(getWeights(), 0, 0, getActivations(), 1, 0, constraints);
  equateCaptured(getActivations(), 1, 2, getExpertIds(), 2, 1, constraints);
}

/// One matrix per expert, selected per token:
/// weights[K, N, experts, 1] x activations[K, _, tokens, 1] chosen by
/// ids[per_token, tokens, 1, 1] -> [N, per_token, tokens, 1].
///
/// The activation's own second extent does not reach the result; how many
/// experts each token uses is what `ids` says.
LogicalResult MulMatIdOp::deriveResultShape(ShapeDerivation &derivation) {
  if (!derivation.hasOperand(0) || !derivation.hasOperand(1) ||
      !derivation.hasOperand(2))
    return emitOpError() << "expects three operands";
  const Shape &weights = derivation.operandShape(0);
  const Shape &activations = derivation.operandShape(1);
  const Shape &ids = derivation.operandShape(2);
  derivation.setResultShape(
      {weights[1], ids[0], activations[2], derivation.constant(1)});
  return success();
}

LogicalResult MulMatIdOp::verify() {
  auto weightsType = getWeights().getType();
  auto activationsType = getActivations().getType();
  auto idsType = getExpertIds().getType();
  auto resultType = getResult().getType();
  if (weightsType.getRank() != 4 || activationsType.getRank() != 4 ||
      idsType.getRank() != 4 || resultType.getRank() != 4) {
    return emitOpError("requires rank-4 tensors in the raw GGML layout");
  }
  if (!idsType.getElementType().isInteger(32)) {
    return emitOpError("requires i32 expert IDs");
  }
  if (!resultType.getElementType().isF32()) {
    return emitOpError("requires an f32 result");
  }
  if (weightsType.getDimSize(0) != 1 || activationsType.getDimSize(0) != 1 ||
      idsType.getDimSize(0) != 1 || idsType.getDimSize(1) != 1 ||
      resultType.getDimSize(0) != 1) {
    return emitOpError("requires singleton outer dimensions in the raw GGML "
                       "rank-4 representation");
  }
  if (!compatibleDimensions(weightsType.getDimSize(3),
                            activationsType.getDimSize(3)) ||
      !compatibleDimensions(activationsType.getDimSize(1),
                            idsType.getDimSize(2)) ||
      !compatibleDimensions(idsType.getDimSize(2), resultType.getDimSize(1)) ||
      !compatibleDimensions(idsType.getDimSize(3), resultType.getDimSize(2)) ||
      !compatibleDimensions(weightsType.getDimSize(2),
                            resultType.getDimSize(3))) {
    return emitOpError("has incompatible weights, activations, expert IDs, "
                       "and result dimensions");
  }
  const int64_t activationRoutes = activationsType.getDimSize(2);
  const int64_t selectedExperts = idsType.getDimSize(3);
  if (!ShapedType::isDynamic(activationRoutes) &&
      !ShapedType::isDynamic(selectedExperts) &&
      (activationRoutes <= 0 || selectedExperts % activationRoutes != 0)) {
    return emitOpError("requires selected expert count to be divisible by the "
                       "activation route count");
  }
  return success();
}

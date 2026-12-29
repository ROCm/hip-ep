/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- Repeat.cpp - ggml.repeat -===//
//
// What the operation is and what shape its result has.
//
//===----------------------------------------------------------------------===//

#include "OpsShared.h"
#include "llvm/ADT/Sequence.h"

using namespace mlir;
using namespace mlir::ggml;
using namespace mlir::ggml::shared;

/// How far a constant extent is repeated is the builder's choice, which what
/// consumes the result decides (a row repeated as many times as the step has
/// tokens); one that varies with the request is repeated once (GGML tiles
/// what a step has to a fixed count only through constants) - unless the
/// capture saw it repeated (one row of a step of one, tiled into a block).
LogicalResult RepeatOp::deriveResultShape(ShapeDerivation &derivation) {
  if (!derivation.hasOperand(0))
    return emitOpError() << "expects an operand";
  const Shape &input = derivation.operandShape(0);
  std::optional<SmallVector<int64_t, 4>> seen =
      derivation.observedOperandExtents(0);
  ArrayRef<int64_t> observed = derivation.observedResultExtents();
  Shape result;
  for (unsigned axis : llvm::seq<unsigned>(kShapeRank)) {
    const bool repeated = seen && axis < seen->size() &&
                          axis < observed.size() &&
                          (*seen)[axis] != observed[axis];
    result.push_back(shape_expr::isConstant(input[axis]) || repeated
                         ? derivation.chosenExtent(axis)
                         : input[axis]);
  }
  derivation.setResultShape(std::move(result));
  return success();
}

LogicalResult RepeatOp::verify() {
  auto input = cast<RankedTensorType>(getInput().getType());
  auto result = cast<RankedTensorType>(getResult().getType());
  if (input.getRank() != kGgmlRank || result.getRank() != kGgmlRank)
    return emitOpError("requires rank-4 tensors in the raw GGML layout");
  if (input.getElementType() != result.getElementType())
    return emitOpError("requires input and result element types to match");
  std::optional<BlockLayout> storage = getStorageLayout(getInput());
  if (storage && storage->blockElements != 1)
    return emitOpError("does not support a packed source encoding");
  for (int64_t axis : llvm::seq<int64_t>(static_cast<int64_t>(kGgmlRank))) {
    const int64_t from = input.getDimSize(axis);
    const int64_t to = result.getDimSize(axis);
    // (One broadcast as many times as the request has: a scale a row,
    // repeated a token.)
    if (ShapedType::isDynamic(from) != ShapedType::isDynamic(to) &&
        !(from == 1 && ShapedType::isDynamic(to)))
      return emitOpError("repeats a varying extent to a fixed one, or the "
                         "other way");
    if (!ShapedType::isDynamic(from) && !ShapedType::isDynamic(to) &&
        (from <= 0 || to % from != 0))
      return emitOpError("requires each result extent a multiple of the "
                         "input's");
  }
  return success();
}

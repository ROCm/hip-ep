/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- Store.cpp - ggml.store -===//
//
// What the operation is and what shape its result has.
//
//===----------------------------------------------------------------------===//

#include "OpsShared.h"

using namespace mlir;
using namespace mlir::ggml;
using namespace mlir::ggml::shared;

GGML_SAME_SHAPE_AS(StoreOp, 0)

LogicalResult StoreOp::verify() {
  auto storageType = cast<RankedTensorType>(getStorage().getType());
  auto valueType = cast<RankedTensorType>(getValue().getType());
  if (storageType.getRank() != kGgmlRank || valueType.getRank() != kGgmlRank)
    return emitOpError("requires rank-4 tensors in the raw GGML layout");
  if (storageType != cast<RankedTensorType>(getResult().getType()))
    return emitOpError("requires the result to be the storage's type");
  if (storageType.getElementType() != valueType.getElementType())
    return emitOpError("requires the value of the storage's element type");
  return success();
}

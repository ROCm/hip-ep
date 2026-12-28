/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "hip/Dialect/Hip/IR/BlockEncodings.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
using namespace mlir::hip;

LogicalResult PackedMatmulOp::verify() {
  auto input = cast<ShapedType>(getInput().getType());
  auto packed = cast<ShapedType>(getPacked().getType());
  auto output = cast<ShapedType>(getOutput().getType());
  bool tensors = isa<RankedTensorType>(input);
  if (isa<RankedTensorType>(packed) != tensors ||
      isa<RankedTensorType>(output) != tensors)
    return emitOpError("requires all tensor or all memref data operands");
  if (tensors) {
    if (getNumResults() != 1 || getResult(0).getType() != output)
      return emitOpError(
          "requires one tensor result with the destination type");
  } else {
    if (getNumResults() != 0)
      return emitOpError("memref form has no results");
    if (getInput() == getOutput() || getPacked() == getOutput())
      return emitOpError("destination must not alias an input");
  }

  if (input.getRank() != 2 || packed.getRank() != 2 || output.getRank() != 2)
    return emitOpError("requires rank-2 activation, packed weights and output");
  for (Type type : {input.getElementType(), output.getElementType()})
    if (!type.isF16() && !type.isF32())
      return emitOpError("requires f16 or f32 activation and output storage");
  Type byte = packed.getElementType();
  if (!byte.isSignlessInteger(8) && !byte.isUnsignedInteger(8))
    return emitOpError("requires i8 or ui8 packed storage");

  int64_t k = getKAttr().getInt();
  int64_t n = getNAttr().getInt();
  if (k <= 0 || n <= 0)
    return emitOpError("requires positive K and N");
  int64_t inputRows = input.getDimSize(0);
  int64_t outputRows = output.getDimSize(0);
  if (inputRows == 0 || outputRows == 0)
    return emitOpError("requires positive M");
  if (input.getDimSize(1) != k || packed.getDimSize(0) != n ||
      output.getDimSize(1) != n ||
      failed(verifyCompatibleDims({inputRows, outputRows})))
    return emitOpError(
        "requires A[M,K], packed B[N,row_bytes] and output[M,N]");

  if (getEncodingVersion() != 1)
    return emitOpError("requires encoding_version = 1");
  auto layout = getBlockEncoding(getEncoding());
  if (!layout)
    return emitOpError("unknown block encoding: ") << getEncoding();
  if (getGroupSizeAttr().getInt() != layout->blockElements ||
      k % layout->blockElements != 0)
    return emitOpError("requires group_size to match the encoding block and K "
                       "to contain whole blocks");
  int64_t rowBytes;
  if (llvm::MulOverflow(k / layout->blockElements, layout->blockBytes,
                        rowBytes))
    return emitOpError("packed row byte count overflows i64");
  int64_t packedBytes;
  if (llvm::MulOverflow(n, rowBytes, packedBytes))
    return emitOpError("packed weight byte count overflows i64");
  if (packed.getDimSize(1) != rowBytes)
    return emitOpError("packed row byte count must be ") << rowBytes;
  return success();
}

/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_CONVERSION_GGMLTOHIP_PACKEDMATMULCONVERSION_H
#define HIP_CONVERSION_GGMLTOHIP_PACKEDMATMULCONVERSION_H

#include "hip/Dialect/Ggml/IR/GgmlOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/StringSet.h"

namespace mlir::hip {

/// Rewrites a GGML matmul whose weight is a packed model constant into
/// `hip.matmul_packed` when its encoding is in `encodings` (the encodings a
/// compiler backend can lower). Fails, changing nothing and reporting why
/// through notifyMatchFailure, for any other encoding or for a weight, input
/// or output whose layout is not a dense row-major matrix; the caller then
/// uses the native lowering.
LogicalResult tryLowerPackedMatmul(ggml::MulMatOp op, PatternRewriter &rewriter,
                                   Value context,
                                   UnrealizedConversionCastOp source,
                                   const llvm::StringSet<> &encodings);

} // namespace mlir::hip

#endif // HIP_CONVERSION_GGMLTOHIP_PACKEDMATMULCONVERSION_H

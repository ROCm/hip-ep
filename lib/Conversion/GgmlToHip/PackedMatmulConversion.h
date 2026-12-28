/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_CONVERSION_GGMLTOHIP_PACKEDMATMULCONVERSION_H
#define HIP_CONVERSION_GGMLTOHIP_PACKEDMATMULCONVERSION_H

#include "hip/Conversion/GgmlToHip/MulMatProducts.h"
#include "hip/Dialect/Ggml/IR/GgmlOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/StringSet.h"

namespace mlir::hip {

/// The GGML number (ggml_prec) of a dialect precision, as the admission
/// takes it.
int32_t ggmlPrecision(ggml::ComputePrecision precision);
int32_t ggmlPrecision(ggml::SourcePrecision precision);

/// Why `op`'s precisions and hint keep its product by `weight` off the
/// lowering (MulMatProducts.h); nothing when the lowering takes it. The ggml
/// backend admits the node by the same rule.
std::optional<llvm::StringRef> mulMatRefusal(ggml::MulMatOp op,
                                             MulMatWeight weight);
std::optional<llvm::StringRef> mulMatRefusal(ggml::MulMatIdOp op,
                                             MulMatWeight weight);

/// The fastest product by `weight` that keeps `op`'s precisions
/// (selectMulMatProduct).
std::optional<MulMatProduct>
selectMulMatProduct(ggml::MulMatOp op, MulMatWeight weight, bool halfRows);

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

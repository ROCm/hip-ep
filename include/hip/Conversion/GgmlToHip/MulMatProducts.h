/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The products a GGML MUL_MAT or MUL_MAT_ID is computed by, what each does to
// the numbers, and which of them the precisions the graph asks for
// (ggml_prec_set_acc, ggml_prec_set_src) allow. The ggml backend admits a node
// (lib/HipepBackend/Ops.cpp) and the lowering picks its product
// (MatmulConversion.cpp, which hands the runtime only what it may compute:
// a weight widened where the runtime would scale rows into f16) by this one
// table, so they agree for every weight and every precision: a precision a
// model asks for later needs no change here, and a product added later
// states what it keeps once.

#ifndef HIP_CONVERSION_GGMLTOHIP_MULMATPRODUCTS_H
#define HIP_CONVERSION_GGMLTOHIP_MULMATPRODUCTS_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <optional>

namespace mlir::hip {

/// GGML's precisions (ggml_prec) as a product's op_params hold them: the
/// least its accumulation may be in (op_params[0], ggml_prec_set_acc) and the
/// least its activations may be converted to (op_params[3],
/// ggml_prec_set_src). GGML ranks them by their numbers: a larger one allows
/// every conversion a smaller one does. Undefined asks nothing.
inline constexpr int32_t kGgmlPrecUndefined = 0;
inline constexpr int32_t kGgmlPrecF32 = 10;
inline constexpr int32_t kGgmlPrecBF16 = 15;
inline constexpr int32_t kGgmlPrecF16 = 20;
inline constexpr int32_t kGgmlPrecQ8 = 30;
inline constexpr int32_t kGgmlPrecQ4 = 40;

/// The precisions GGML defines; another one is refused, not guessed at.
inline bool isKnownGgmlPrecision(int32_t precision) {
  return precision == kGgmlPrecUndefined || precision == kGgmlPrecF32 ||
         precision == kGgmlPrecBF16 || precision == kGgmlPrecF16 ||
         precision == kGgmlPrecQ8 || precision == kGgmlPrecQ4;
}

/// The weight a product reads, as the products tell weights apart.
enum class MulMatWeight { F32, F16, BF16, Quantized };

/// A product, by what it does to the numbers. Every one accumulates in f32.
enum class MulMatProduct {
  /// f32 rows by the weight as stored (or widened to f32, an f16 one by
  /// many rows before the runtime's product): an f32 result.
  F32,
  /// By an f16 weight, for many rows (wrap_dense_weight_matmul): each row
  /// divided by a power of two near its norm, rounded to f16, hipBLASLt's
  /// f16 product, multiplied back into f32. A scaled row's norm is at most
  /// one, so each output is at most its weight row's norm (Cauchy-Schwarz):
  /// nothing overflows. Within a row, though, values far below its largest
  /// (an outlier channel's) are f16's subnormals or zero: f16's range, row by
  /// row.
  ScaledF16,
  /// f16 rows and an f16 result as they are, which the ops around an
  /// encoder's product read and write themselves: f16's range.
  F16,
  /// bf16 rows and a bf16 result, likewise; an f16 weight narrowed to bf16
  /// first, as ggml-hip narrows it for such a product.
  BF16,
  /// Rows quantized to Q8_1, integer products: an f32 result.
  Q8,
};

/// The ggml_prec ranks a product converts to: its activations, and its
/// result (what its accumulation must be allowed to be).
struct MulMatProductPrecision {
  int32_t activations;
  int32_t result;
};

inline MulMatProductPrecision precisionOf(MulMatProduct product) {
  switch (product) {
  case MulMatProduct::F32:
    return {kGgmlPrecF32, kGgmlPrecF32};
  case MulMatProduct::ScaledF16:
  case MulMatProduct::F16:
    return {kGgmlPrecF16, kGgmlPrecF16};
  case MulMatProduct::BF16:
    return {kGgmlPrecBF16, kGgmlPrecBF16};
  case MulMatProduct::Q8:
    return {kGgmlPrecQ8, kGgmlPrecF32};
  }
  return {kGgmlPrecF32, kGgmlPrecF32};
}

/// The element type of the hipBLASLt product a product runs for many rows:
/// an encoder's explicit product, or the runtime's call
/// (wrap_dense_weight_matmul, a half-precision weight widened for F32). Q8
/// runs the native kernels, no hipBLASLt product.
enum class MulMatGemm { None, F32, F16, BF16 };

inline MulMatGemm gemmOf(MulMatProduct product) {
  switch (product) {
  case MulMatProduct::F32:
    return MulMatGemm::F32;
  case MulMatProduct::ScaledF16:
  case MulMatProduct::F16:
    return MulMatGemm::F16;
  case MulMatProduct::BF16:
    return MulMatGemm::BF16;
  case MulMatProduct::Q8:
    return MulMatGemm::None;
  }
  return MulMatGemm::None;
}

/// Whether `product` keeps what `accumulation` and `activations` ask for.
inline bool allowsProduct(MulMatProduct product, int32_t accumulation,
                          int32_t activations) {
  const MulMatProductPrecision precision = precisionOf(product);
  return (accumulation == kGgmlPrecUndefined ||
          precision.result <= accumulation) &&
         (activations == kGgmlPrecUndefined ||
          precision.activations <= activations);
}

/// The rows from which a product by a half-precision weight is a
/// half-precision hipBLASLt product: an encoder's explicit one, or the
/// runtime's ScaledF16 one by an f16 weight (wrap_dense_weight_matmul, one
/// matrix for every row). Fewer rows read the weight as stored, in f32.
inline constexpr int64_t kHalfProductRows = 64;

/// Whether the runtime may run its ScaledF16 product for `rows` (nothing:
/// known only at run time) by one matrix (`oneMatrix`) or a matrix a batch.
inline bool runtimeMayScaleRows(std::optional<int64_t> rows, bool oneMatrix) {
  return oneMatrix && (!rows || *rows >= kHalfProductRows);
}

/// The products by `weight`, fastest first. `halfRows`: the lowering may make
/// the product's rows f16 or bf16 itself (an encoder's product of many rows
/// by a weight of the model); without it, a product by an f16 weight is the
/// runtime's, which takes ScaledF16 for many rows and F32 for few. Every list
/// without `halfRows` is a tail of the one with it, so a product the backend
/// admits has a product wherever it is lowered.
inline llvm::ArrayRef<MulMatProduct> mulMatProducts(MulMatWeight weight,
                                                    bool halfRows) {
  using P = MulMatProduct;
  static constexpr P kF32[] = {P::F32};
  static constexpr P kHalf[] = {P::F16, P::BF16, P::ScaledF16, P::F32};
  static constexpr P kBFloat[] = {P::BF16, P::F32};
  static constexpr P kQuantized[] = {P::Q8};
  switch (weight) {
  case MulMatWeight::F32:
    return kF32;
  case MulMatWeight::F16:
    return llvm::ArrayRef(kHalf).drop_front(halfRows ? 0 : 2);
  case MulMatWeight::BF16:
    return llvm::ArrayRef(kBFloat).drop_front(halfRows ? 0 : 1);
  case MulMatWeight::Quantized:
    return kQuantized;
  }
  return {};
}

/// The fastest product by `weight` that keeps what `accumulation` and
/// `activations` ask for; nothing when none does.
inline std::optional<MulMatProduct> selectMulMatProduct(MulMatWeight weight,
                                                        bool halfRows,
                                                        int32_t accumulation,
                                                        int32_t activations) {
  for (MulMatProduct product : mulMatProducts(weight, halfRows))
    if (allowsProduct(product, accumulation, activations))
      return product;
  return std::nullopt;
}

/// Why a product by `weight` with GGML's parameters stays off the HIP
/// lowering; nothing when the lowering takes it. `hint` is MUL_MAT's
/// op_params[1] (zero for MUL_MAT_ID, which has none).
inline std::optional<llvm::StringRef> mulMatRefusal(MulMatWeight weight,
                                                    int32_t accumulation,
                                                    int32_t activations,
                                                    int64_t hint) {
  if (!isKnownGgmlPrecision(accumulation) || !isKnownGgmlPrecision(activations))
    return "a precision GGML does not define";
  if (hint != 0)
    return "a nonzero hint";
  if (!selectMulMatProduct(weight, /*halfRows=*/false, accumulation,
                           activations))
    return "no product keeps the precisions it asks for";
  return std::nullopt;
}

} // namespace mlir::hip

#endif // HIP_CONVERSION_GGMLTOHIP_MULMATPRODUCTS_H

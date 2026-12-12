/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The packed weight formats and the Q8_1 activation layout the hip.kquant_*
// operations read, as the compiler sees them (hip/kquant_abi.h).

#ifndef HIP_DIALECT_IR_HIPKQUANT_H
#define HIP_DIALECT_IR_HIPKQUANT_H

#include "hip/kquant_abi.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/MathExtras.h"

#include <cstdint>
#include <optional>

namespace mlir::hip {
namespace kquant {

enum class Format {
#define HIP_KQUANT_FORMAT_CASE(NAME, name, id, values, bytes, alignment) NAME,
  HIP_KQUANT_FORMATS(HIP_KQUANT_FORMAT_CASE)
#undef HIP_KQUANT_FORMAT_CASE
};

/// Values a K-quant block holds.
inline constexpr int64_t kBlockElements = HIP_KQUANT_BLOCK_ELEMENTS;
inline constexpr int64_t kQ8_1BlockElements = HIP_Q8_1_BLOCK_ELEMENTS;
inline constexpr int64_t kQ8_1BlockBytes = HIP_Q8_1_BLOCK_SIZE;

/// The format a name ("q4_k", "iq4_xs", ...) names.
inline std::optional<Format> parseFormat(llvm::StringRef name) {
#define HIP_KQUANT_FORMAT_CASE(NAME, name_, id, values, bytes, alignment)      \
  if (name == #name_)                                                          \
    return Format::NAME;
  HIP_KQUANT_FORMATS(HIP_KQUANT_FORMAT_CASE)
#undef HIP_KQUANT_FORMAT_CASE
  return std::nullopt;
}

/// The format of a GGML type name ("q4_K", "iq4_xs", ...): the names differ
/// from the formats' only in case.
inline std::optional<Format> parseGgmlTypeName(llvm::StringRef name) {
#define HIP_KQUANT_FORMAT_CASE(NAME, name_, id, values, bytes, alignment)      \
  if (name.equals_insensitive(#name_))                                         \
    return Format::NAME;
  HIP_KQUANT_FORMATS(HIP_KQUANT_FORMAT_CASE)
#undef HIP_KQUANT_FORMAT_CASE
  return std::nullopt;
}

inline constexpr llvm::StringLiteral getFormatName(Format format) {
  switch (format) {
#define HIP_KQUANT_FORMAT_CASE(NAME, name, id, values, bytes, alignment)       \
  case Format::NAME:                                                           \
    return #name;
    HIP_KQUANT_FORMATS(HIP_KQUANT_FORMAT_CASE)
#undef HIP_KQUANT_FORMAT_CASE
  }
  return "";
}

/// Values per block: 256 for the K-quants and I-quants, 32 for the others.
inline constexpr int64_t getBlockElements(Format format) {
  switch (format) {
#define HIP_KQUANT_FORMAT_CASE(NAME, name, id, values, bytes, alignment)       \
  case Format::NAME:                                                           \
    return values;
    HIP_KQUANT_FORMATS(HIP_KQUANT_FORMAT_CASE)
#undef HIP_KQUANT_FORMAT_CASE
  }
  return 0;
}

inline constexpr int64_t getBlockBytes(Format format) {
  switch (format) {
#define HIP_KQUANT_FORMAT_CASE(NAME, name, id, values, bytes, alignment)       \
  case Format::NAME:                                                           \
    return bytes;
    HIP_KQUANT_FORMATS(HIP_KQUANT_FORMAT_CASE)
#undef HIP_KQUANT_FORMAT_CASE
  }
  return 0;
}

/// The format's identifier in the kernels' ABI.
inline constexpr int64_t getKernelFormatId(Format format) {
  switch (format) {
#define HIP_KQUANT_FORMAT_CASE(NAME, name, id, values, bytes, alignment)       \
  case Format::NAME:                                                           \
    return id;
    HIP_KQUANT_FORMATS(HIP_KQUANT_FORMAT_CASE)
#undef HIP_KQUANT_FORMAT_CASE
  }
  return -1;
}

/// The bytes of `rows` rows of `k` values in `format`, if `k` is a whole
/// number of blocks and the product fits.
inline std::optional<int64_t> getPackedBytes(Format format, int64_t rows,
                                             int64_t k) {
  const int64_t values = getBlockElements(format);
  int64_t blocks = 0;
  int64_t bytes = 0;
  if (rows <= 0 || k <= 0 || k % values != 0 ||
      llvm::MulOverflow(rows, k / values, blocks) ||
      llvm::MulOverflow(blocks, getBlockBytes(format), bytes))
    return std::nullopt;
  return bytes;
}

/// Whether hip.kquant_swiglu_q8_1 and hip.kquant_mul_mat_id_swiglu_q8_1 have a
/// kernel for a gate and up pair: one format for both, or Q4_K with Q6_K (the
/// pair Q4_K_M files mix).
inline constexpr bool isSwiGluFormatPair(Format gate, Format up) {
  const auto q4OrQ6 = [](Format format) {
    return format == Format::Q4_K || format == Format::Q6_K;
  };
  return gate == up || (q4OrQ6(gate) && q4OrQ6(up));
}

/// The kernels' identifier (hip_kquant_glu_t) of a fused gated linear unit's
/// gate activation: "silu" or "gelu_tanh".
inline std::optional<int64_t> getGluActivationId(llvm::StringRef activation) {
  if (activation == "silu")
    return HIP_KQUANT_GLU_SILU;
  if (activation == "gelu_tanh")
    return HIP_KQUANT_GLU_GELU_TANH;
  return std::nullopt;
}

/// The rows up to which a product's quantized output that only projections
/// with its F32 values read is written (`quantized_rows`), and past which
/// those projections read the values instead (`activation_values`): a decode
/// step's few rows take the decode kernels, a prompt's MMQ's, which quantize
/// F32 rows themselves.
inline constexpr int64_t kQuantizedOutputRows = 8;

/// The kernels' identifier (hip_kquant_quantize_input_t) of
/// hip.quantize_q8_1's input_activation: "none", "silu" or "relu_sqr".
inline std::optional<int64_t>
getQuantizeActivationId(llvm::StringRef activation) {
  if (activation == "none")
    return HIP_KQUANT_QUANTIZE_INPUT_NONE;
  if (activation == "silu")
    return HIP_KQUANT_QUANTIZE_INPUT_SILU;
  if (activation == "relu_sqr")
    return HIP_KQUANT_QUANTIZE_INPUT_RELU_SQR;
  return std::nullopt;
}

/// The kernels' identifier (hip_kquant_quantize_gate_t) of
/// hip.quantize_q8_1's gate_activation: "none" or "sigmoid".
inline std::optional<int64_t> getQuantizeGateId(llvm::StringRef activation) {
  if (activation == "none")
    return HIP_KQUANT_QUANTIZE_GATE_NONE;
  if (activation == "sigmoid")
    return HIP_KQUANT_QUANTIZE_GATE_SIGMOID;
  return std::nullopt;
}

} // namespace kquant

/// The head dimensions hip.token_major_gqa has a kernel for
/// (hip_token_major_gqa_head_dimension_valid in hip_custom_kernels.h).
inline constexpr bool isTokenMajorGqaHeadDimension(int64_t headDimension) {
  return headDimension == 40 || headDimension == 64 || headDimension == 72 ||
         headDimension == 80 || headDimension == 96 || headDimension == 112 ||
         headDimension == 128 || headDimension == 256 || headDimension == 512;
}

/// The key and value widths it has one for
/// (hip_token_major_gqa_dimensions_valid): alike, or a latent attention's
/// 320-wide keys and 256-wide values.
inline constexpr bool isTokenMajorGqaDimensions(int64_t headDimension,
                                                int64_t valueDimension) {
  return valueDimension == headDimension
             ? isTokenMajorGqaHeadDimension(headDimension)
             : headDimension == 320 && valueDimension == 256;
}

} // namespace mlir::hip

#endif // HIP_DIALECT_IR_HIPKQUANT_H

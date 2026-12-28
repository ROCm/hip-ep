/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// A packed-format oracle independent of the Loom decoders: GGML's own CPU
// quantizers and dequantizers, for the encodings gguf-py cannot handle
// (test/unit/loom/ggml_reference.py binds it with ctypes). Validation only;
// never loaded by hip-ep's runtime.

#include "ggml-quants.h"
#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <vector>

namespace {

thread_local char lastError[1024];

/// Runs fn, recording an exception's message for loom_ggml_reference_error.
/// Returns 0 on success and 1 on failure.
template <class Fn> int protect(Fn fn) {
  lastError[0] = 0;
  try {
    fn();
    return 0;
  } catch (const std::exception &e) {
    std::snprintf(lastError, sizeof(lastError), "%s", e.what());
    return 1;
  }
}

ggml_type checkedType(int type) {
  if (type < 0 || type >= GGML_TYPE_COUNT ||
      !ggml_is_quantized(ggml_type(type)))
    throw std::invalid_argument("not a quantized GGML type");
  return ggml_type(type);
}

void checkShape(ggml_type type, int64_t rows, int64_t k) {
  if (rows <= 0 || k <= 0 || k % ggml_blck_size(type))
    throw std::invalid_argument("invalid packed reference shape");
}

/// Decodes one row of k values. Q8_1 has no dequantizer in GGML's type
/// traits, so it is decoded here as d * q.
void decodeRow(ggml_type type, const void *packed, float *out, int64_t k) {
  if (type == GGML_TYPE_Q8_K) {
    dequantize_row_q8_K(static_cast<const block_q8_K *>(packed), out, k);
    return;
  }
  if (type == GGML_TYPE_Q8_1) {
    const auto *blocks = static_cast<const block_q8_1 *>(packed);
    for (int64_t block = 0; block < k / QK8_1; ++block) {
      const float scale = ggml_fp16_to_fp32(blocks[block].d);
      for (int i = 0; i < QK8_1; ++i)
        out[block * QK8_1 + i] = scale * blocks[block].qs[i];
    }
    return;
  }
  const ggml_type_traits *traits = ggml_get_type_traits(type);
  if (!traits->to_float)
    throw std::invalid_argument("GGML has no dequantizer for this type");
  traits->to_float(packed, out, k);
}

} // namespace

extern "C" {

/// The message of the last failed call on this thread.
const char *loom_ggml_reference_error() { return lastError; }

/// GGML's name of a quantized type, or null for any other type.
const char *loom_ggml_reference_name(int type) {
  if (type < 0 || type >= GGML_TYPE_COUNT ||
      !ggml_is_quantized(ggml_type(type)))
    return nullptr;
  return ggml_type_name(ggml_type(type));
}

/// Values per block, or 0 for a type that is not quantized.
int64_t loom_ggml_reference_block_elements(int type) {
  int64_t result = 0;
  protect([&] { result = ggml_blck_size(checkedType(type)); });
  return result;
}

/// Bytes per block, or 0 for a type that is not quantized.
size_t loom_ggml_reference_block_bytes(int type) {
  size_t result = 0;
  protect([&] { result = ggml_type_size(checkedType(type)); });
  return result;
}

/// Quantizes rows x k values with GGML's reference quantizer into bytes of
/// packed blocks (exactly rows rows of the type's row size).
int loom_ggml_reference_quantize(int typeValue, const float *values,
                                 int64_t rows, int64_t k, void *packed,
                                 size_t bytes) {
  return protect([&] {
    const ggml_type type = checkedType(typeValue);
    checkShape(type, rows, k);
    const size_t rowBytes = ggml_row_size(type, k);
    if (!values || !packed || bytes != rowBytes * size_t(rows))
      throw std::invalid_argument("reference buffer size mismatch");
    // ggml_quantize_chunk does not quantize the activation-only types.
    if (type == GGML_TYPE_Q8_K || type == GGML_TYPE_Q8_1) {
      for (int64_t row = 0; row < rows; ++row) {
        auto *target = static_cast<uint8_t *>(packed) + row * rowBytes;
        if (type == GGML_TYPE_Q8_K)
          quantize_row_q8_K_ref(values + row * k,
                                reinterpret_cast<block_q8_K *>(target), k);
        else
          quantize_row_q8_1_ref(values + row * k,
                                reinterpret_cast<block_q8_1 *>(target), k);
      }
      return;
    }
    std::vector<float> importance(k, 1.0f);
    const size_t written = ggml_quantize_chunk(type, values, packed, 0, rows, k,
                                               importance.data());
    if (written != bytes)
      throw std::runtime_error("the quantizer did not write every block");
  });
}

/// Decodes rows rows of packed blocks (bytes in total) into rows x k floats.
int loom_ggml_reference_decode(int typeValue, const void *packed, int64_t rows,
                               int64_t k, size_t bytes, float *out) {
  return protect([&] {
    const ggml_type type = checkedType(typeValue);
    checkShape(type, rows, k);
    const size_t rowBytes = ggml_row_size(type, k);
    if (!packed || !out || bytes != rowBytes * size_t(rows))
      throw std::invalid_argument("reference buffer size mismatch");
    for (int64_t row = 0; row < rows; ++row)
      decodeRow(type, static_cast<const uint8_t *>(packed) + row * rowBytes,
                out + row * k, k);
  });
}

} // extern "C"

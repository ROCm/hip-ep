/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The block storage layouts are adapted from ggml-common.h in llama.cpp at
// commit b21e4de74567f5eef213765c9476a843c2e43f0d. llama.cpp is Copyright (c)
// 2023-2026 The ggml authors and is distributed under the MIT License; see
// lib/Runtime/Kernels/licenses/llama.cpp/LICENSE.

#ifndef HIP_KQUANT_ABI_H
#define HIP_KQUANT_ABI_H

// The packed weight block layouts (the K-quants and GGML's other block
// formats) and the Q8_1 activation layout, with the format identifiers the
// compiler, the runtime wrappers and the kquant kernels share, usable from C
// and C++.

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Every weight format: X(NAME, name, id, values a block, bytes a block, block
// alignment). `name` is the lower-case spelling of GGML's type name and of
// the block type, hip_kquant_<name>_block_t. Identifiers are stable.
#define HIP_KQUANT_FORMATS(X)                                                  \
  X(Q4_K, q4_k, 0, 256, 144, 4)                                                \
  X(Q5_K, q5_k, 1, 256, 176, 4)                                                \
  X(Q6_K, q6_k, 2, 256, 210, 2)                                                \
  X(Q8_0, q8_0, 3, 32, 34, 2)                                                  \
  X(Q4_0, q4_0, 4, 32, 18, 2)                                                  \
  X(Q4_1, q4_1, 5, 32, 20, 4)                                                  \
  X(Q5_0, q5_0, 6, 32, 22, 2)                                                  \
  X(Q5_1, q5_1, 7, 32, 24, 4)                                                  \
  X(IQ4_NL, iq4_nl, 8, 32, 18, 2)                                              \
  X(MXFP4, mxfp4, 9, 32, 17, 1)                                                \
  X(Q2_K, q2_k, 10, 256, 84, 4)                                                \
  X(Q3_K, q3_k, 11, 256, 110, 2)                                               \
  X(IQ4_XS, iq4_xs, 12, 256, 136, 2)                                           \
  X(IQ2_XXS, iq2_xxs, 13, 256, 66, 2)                                          \
  X(IQ2_XS, iq2_xs, 14, 256, 74, 2)                                            \
  X(IQ2_S, iq2_s, 15, 256, 82, 2)                                              \
  X(IQ3_XXS, iq3_xxs, 16, 256, 98, 2)                                          \
  X(IQ3_S, iq3_s, 17, 256, 110, 2)                                             \
  X(IQ1_S, iq1_s, 18, 256, 50, 2)                                              \
  X(IQ1_M, iq1_m, 19, 256, 56, 1)

typedef enum {
#define HIP_KQUANT_FORMAT_ENUMERATOR(NAME, name, id, values, bytes, alignment) \
  HIP_KQUANT_FORMAT_##NAME = id,
  HIP_KQUANT_FORMATS(HIP_KQUANT_FORMAT_ENUMERATOR)
#undef HIP_KQUANT_FORMAT_ENUMERATOR
} hip_kquant_format_t;

// The gate's activation of a fused gated linear unit: SiLU (SwiGLU) or GELU's
// tanh approximation (GEGLU).
typedef enum {
  HIP_KQUANT_GLU_SILU = 0,
  HIP_KQUANT_GLU_GELU_TANH = 1,
} hip_kquant_glu_t;

/* The elementwise work hip_quantize_q8_1_prologue does on its input before
 * the quantization, and on its gate. */
typedef enum {
  HIP_KQUANT_QUANTIZE_INPUT_NONE = 0,
  HIP_KQUANT_QUANTIZE_INPUT_SILU = 1,
  HIP_KQUANT_QUANTIZE_INPUT_RELU_SQR = 2,
} hip_kquant_quantize_input_t;

typedef enum {
  HIP_KQUANT_QUANTIZE_GATE_NONE = 0,
  HIP_KQUANT_QUANTIZE_GATE_SIGMOID = 1,
} hip_kquant_quantize_gate_t;

#define HIP_KQUANT_BLOCK_ELEMENTS 256
#define HIP_KQUANT_SMALL_BLOCK_ELEMENTS 32
#define HIP_KQUANT_Q4_K_SCALE_BYTES 12
#define HIP_KQUANT_Q4_K_BLOCK_SIZE 144
#define HIP_KQUANT_Q4_K_BLOCK_ALIGNMENT 4
#define HIP_KQUANT_Q5_K_BLOCK_SIZE 176
#define HIP_KQUANT_Q5_K_BLOCK_ALIGNMENT 4
#define HIP_KQUANT_Q6_K_BLOCK_SIZE 210
#define HIP_KQUANT_Q6_K_BLOCK_ALIGNMENT 2
#define HIP_Q8_1_BLOCK_ELEMENTS 32
#define HIP_Q8_1_BLOCK_SIZE 36
#define HIP_Q8_1_BLOCK_ALIGNMENT 4
/* The most projections hip.kquant_matmul_q8_1_parts runs in one launch. */
#define HIP_KQUANT_MAX_PARTS 4

#if defined(__cplusplus)
#define HIP_KQUANT_ALIGNAS(value) alignas(value)
#define HIP_KQUANT_ALIGNOF(type) alignof(type)
#define HIP_KQUANT_STATIC_ASSERT(condition, message)                           \
  static_assert(condition, message)
#elif defined(_MSC_VER)
#define HIP_KQUANT_ALIGNAS(value) __declspec(align(value))
#define HIP_KQUANT_ALIGNOF(type) __alignof(type)
#define HIP_KQUANT_STATIC_ASSERT(condition, message)                           \
  static_assert(condition, message)
#else
#define HIP_KQUANT_ALIGNAS(value) _Alignas(value)
#define HIP_KQUANT_ALIGNOF(type) _Alignof(type)
#define HIP_KQUANT_STATIC_ASSERT(condition, message)                           \
  _Static_assert(condition, message)
#endif

typedef struct {
  HIP_KQUANT_ALIGNAS(HIP_KQUANT_Q4_K_BLOCK_ALIGNMENT) uint16_t d;
  uint16_t dmin;
  uint8_t scales[HIP_KQUANT_Q4_K_SCALE_BYTES];
  uint8_t qs[HIP_KQUANT_BLOCK_ELEMENTS / 2];
} hip_kquant_q4_k_block_t;

typedef struct {
  HIP_KQUANT_ALIGNAS(HIP_KQUANT_Q5_K_BLOCK_ALIGNMENT) uint16_t d;
  uint16_t dmin;
  uint8_t scales[HIP_KQUANT_Q4_K_SCALE_BYTES];
  uint8_t qh[HIP_KQUANT_BLOCK_ELEMENTS / 8];
  uint8_t qs[HIP_KQUANT_BLOCK_ELEMENTS / 2];
} hip_kquant_q5_k_block_t;

typedef struct {
  uint8_t ql[HIP_KQUANT_BLOCK_ELEMENTS / 2];
  uint8_t qh[HIP_KQUANT_BLOCK_ELEMENTS / 4];
  int8_t scales[HIP_KQUANT_BLOCK_ELEMENTS / 16];
  uint16_t d;
} hip_kquant_q6_k_block_t;

#define HIP_KQUANT_BLOCK_VALUES_256 HIP_KQUANT_BLOCK_ELEMENTS
#define HIP_KQUANT_BLOCK_VALUES_32 HIP_KQUANT_SMALL_BLOCK_ELEMENTS

// Q8_0: 32 signed bytes times one binary16 scale.
typedef struct {
  HIP_KQUANT_ALIGNAS(2) uint16_t d;
  int8_t qs[HIP_KQUANT_BLOCK_VALUES_32];
} hip_kquant_q8_0_block_t;

// Q4_0: 32 four-bit quants less eight, the first sixteen in the low nibbles and
// the rest in the high ones, times one binary16 scale.
typedef struct {
  HIP_KQUANT_ALIGNAS(2) uint16_t d;
  uint8_t qs[HIP_KQUANT_BLOCK_VALUES_32 / 2];
} hip_kquant_q4_0_block_t;

// Q4_1: Q4_0's nibbles without the offset, times a binary16 scale plus a
// binary16 minimum.
typedef struct {
  HIP_KQUANT_ALIGNAS(4) uint16_t d;
  uint16_t m;
  uint8_t qs[HIP_KQUANT_BLOCK_VALUES_32 / 2];
} hip_kquant_q4_1_block_t;

// Q5_0: 32 five-bit quants less sixteen, their low four bits as Q4_0's
// nibbles and their fifth bits in `qh`, times one binary16 scale.
typedef struct {
  HIP_KQUANT_ALIGNAS(2) uint16_t d;
  uint8_t qh[4];
  uint8_t qs[HIP_KQUANT_BLOCK_VALUES_32 / 2];
} hip_kquant_q5_0_block_t;

// Q5_1: Q5_0's quants without the offset, times a binary16 scale plus a
// binary16 minimum.
typedef struct {
  HIP_KQUANT_ALIGNAS(4) uint16_t d;
  uint16_t m;
  uint8_t qh[4];
  uint8_t qs[HIP_KQUANT_BLOCK_VALUES_32 / 2];
} hip_kquant_q5_1_block_t;

// IQ4_NL: 32 four-bit codes into a fixed table of sixteen levels, nibbles as in
// Q4_0, times one binary16 scale.
typedef struct {
  HIP_KQUANT_ALIGNAS(2) uint16_t d;
  uint8_t qs[HIP_KQUANT_BLOCK_VALUES_32 / 2];
} hip_kquant_iq4_nl_block_t;

// MXFP4: one shared E8M0 exponent and 32 FP4 (E2M1) codes, nibbles as in Q4_0.
// As in GGML, a code is read as twice its E2M1 value and the exponent as half
// its power of two.
typedef struct {
  uint8_t e;
  uint8_t qs[HIP_KQUANT_BLOCK_VALUES_32 / 2];
} hip_kquant_mxfp4_block_t;

// Q2_K: two-bit quants with a four-bit scale and a four-bit minimum per
// 16 values, scaled by `d` and `dmin`.
typedef struct {
  HIP_KQUANT_ALIGNAS(4) uint8_t scales[HIP_KQUANT_BLOCK_VALUES_256 / 16];
  uint8_t qs[HIP_KQUANT_BLOCK_VALUES_256 / 4];
  uint16_t d;
  uint16_t dmin;
} hip_kquant_q2_k_block_t;

// Q3_K: two low bits in `qs` and a high bit in `hmask` per value, a six-bit
// scale per 16 values packed in `scales`, and one binary16 scale.
typedef struct {
  uint8_t hmask[HIP_KQUANT_BLOCK_VALUES_256 / 8];
  uint8_t qs[HIP_KQUANT_BLOCK_VALUES_256 / 4];
  uint8_t scales[12];
  HIP_KQUANT_ALIGNAS(2) uint16_t d;
} hip_kquant_q3_k_block_t;

// IQ4_XS: IQ4_NL's sixteen levels over 256 values, with a six-bit scale per
// 32 values (four bits in `scales_l`, two in `scales_h`) less 32.
typedef struct {
  HIP_KQUANT_ALIGNAS(2) uint16_t d;
  uint16_t scales_h;
  uint8_t scales_l[HIP_KQUANT_BLOCK_VALUES_256 / 64];
  uint8_t qs[HIP_KQUANT_BLOCK_VALUES_256 / 2];
} hip_kquant_iq4_xs_block_t;

// IQ2_XXS: eight 32-value groups of two 32-bit words: four byte indices of
// eight magnitudes each in a fixed grid, and four seven-bit sign indices with
// a four-bit scale.
typedef struct {
  HIP_KQUANT_ALIGNAS(2) uint16_t d;
  uint16_t qs[HIP_KQUANT_BLOCK_VALUES_256 / 8];
} hip_kquant_iq2_xxs_block_t;

// IQ2_XS: 32 sets of eight values, each one 16-bit word of a nine-bit grid
// index and seven sign bits whose parity supplies the eighth, and a four-bit
// scale per 16 values.
typedef struct {
  HIP_KQUANT_ALIGNAS(2) uint16_t d;
  uint16_t qs[HIP_KQUANT_BLOCK_VALUES_256 / 8];
  uint8_t scales[HIP_KQUANT_BLOCK_VALUES_256 / 32];
} hip_kquant_iq2_xs_block_t;

// IQ2_S: 32 sets of eight values, each a ten-bit grid index (eight bits in
// `qs`, two in `qh`) with its eight sign bits stored after the indices, and a
// four-bit scale per 16 values.
typedef struct {
  HIP_KQUANT_ALIGNAS(2) uint16_t d;
  uint8_t qs[HIP_KQUANT_BLOCK_VALUES_256 / 4];
  uint8_t qh[HIP_KQUANT_BLOCK_VALUES_256 / 32];
  uint8_t scales[HIP_KQUANT_BLOCK_VALUES_256 / 32];
} hip_kquant_iq2_s_block_t;

// IQ3_XXS: 64 sets of four values, each a byte indexing four magnitudes in a
// fixed grid, then one 32-bit word per 32 values: four seven-bit sign indices
// and a four-bit scale.
typedef struct {
  HIP_KQUANT_ALIGNAS(2) uint16_t d;
  uint8_t qs[3 * HIP_KQUANT_BLOCK_VALUES_256 / 8];
} hip_kquant_iq3_xxs_block_t;

// IQ3_S: 64 sets of four values, each a nine-bit grid index (eight bits in
// `qs`, one in `qh`), eight sign bits per eight values, and a four-bit scale
// per 32 values.
typedef struct {
  HIP_KQUANT_ALIGNAS(2) uint16_t d;
  uint8_t qs[HIP_KQUANT_BLOCK_VALUES_256 / 4];
  uint8_t qh[HIP_KQUANT_BLOCK_VALUES_256 / 32];
  uint8_t signs[HIP_KQUANT_BLOCK_VALUES_256 / 8];
  uint8_t scales[HIP_KQUANT_BLOCK_VALUES_256 / 64];
} hip_kquant_iq3_s_block_t;

// IQ1_S: 32 sets of eight ternary values from an eleven-bit grid index (eight
// bits in `qs`, three in `qh`); each 32 values' `qh` word also holds a
// three-bit scale and the sign of a shared offset.
typedef struct {
  HIP_KQUANT_ALIGNAS(2) uint16_t d;
  uint8_t qs[HIP_KQUANT_BLOCK_VALUES_256 / 8];
  uint16_t qh[HIP_KQUANT_BLOCK_VALUES_256 / 32];
} hip_kquant_iq1_s_block_t;

// IQ1_M: as IQ1_S, with the offset's sign per eight values, a three-bit scale
// per 16 values, and the binary16 block scale spread over the scale words'
// top nibbles.
typedef struct {
  uint8_t qs[HIP_KQUANT_BLOCK_VALUES_256 / 8];
  uint8_t qh[HIP_KQUANT_BLOCK_VALUES_256 / 16];
  uint8_t scales[HIP_KQUANT_BLOCK_VALUES_256 / 32];
} hip_kquant_iq1_m_block_t;

// A prepared Q8_1 activation's `s` holds d * sum(q) as F16, as llama.cpp's
// Q8_1 and MMQ producers store it: the minimum term of Q4_K/Q5_K then sees the
// same quantized activation as the product. An activation of a single row
// holds the exact signed sum(q) as 16-bit integer bits instead.
typedef struct {
  HIP_KQUANT_ALIGNAS(HIP_Q8_1_BLOCK_ALIGNMENT) uint16_t d;
  uint16_t s;
  int8_t qs[HIP_Q8_1_BLOCK_ELEMENTS];
} hip_q8_1_block_t;

HIP_KQUANT_STATIC_ASSERT(sizeof(hip_kquant_q4_k_block_t) ==
                             HIP_KQUANT_Q4_K_BLOCK_SIZE,
                         "Q4_K ABI block size mismatch");
HIP_KQUANT_STATIC_ASSERT(HIP_KQUANT_ALIGNOF(hip_kquant_q4_k_block_t) ==
                             HIP_KQUANT_Q4_K_BLOCK_ALIGNMENT,
                         "Q4_K ABI block alignment mismatch");
HIP_KQUANT_STATIC_ASSERT(offsetof(hip_kquant_q4_k_block_t, d) == 0,
                         "Q4_K ABI d offset mismatch");
HIP_KQUANT_STATIC_ASSERT(offsetof(hip_kquant_q4_k_block_t, dmin) == 2,
                         "Q4_K ABI dmin offset mismatch");
HIP_KQUANT_STATIC_ASSERT(offsetof(hip_kquant_q4_k_block_t, scales) == 4,
                         "Q4_K ABI scales offset mismatch");
HIP_KQUANT_STATIC_ASSERT(offsetof(hip_kquant_q4_k_block_t, qs) == 16,
                         "Q4_K ABI quants offset mismatch");

HIP_KQUANT_STATIC_ASSERT(sizeof(hip_kquant_q5_k_block_t) ==
                             HIP_KQUANT_Q5_K_BLOCK_SIZE,
                         "Q5_K ABI block size mismatch");
HIP_KQUANT_STATIC_ASSERT(HIP_KQUANT_ALIGNOF(hip_kquant_q5_k_block_t) ==
                             HIP_KQUANT_Q5_K_BLOCK_ALIGNMENT,
                         "Q5_K ABI block alignment mismatch");
HIP_KQUANT_STATIC_ASSERT(offsetof(hip_kquant_q5_k_block_t, d) == 0,
                         "Q5_K ABI d offset mismatch");
HIP_KQUANT_STATIC_ASSERT(offsetof(hip_kquant_q5_k_block_t, dmin) == 2,
                         "Q5_K ABI dmin offset mismatch");
HIP_KQUANT_STATIC_ASSERT(offsetof(hip_kquant_q5_k_block_t, scales) == 4,
                         "Q5_K ABI scales offset mismatch");
HIP_KQUANT_STATIC_ASSERT(offsetof(hip_kquant_q5_k_block_t, qh) == 16,
                         "Q5_K ABI high-quants offset mismatch");
HIP_KQUANT_STATIC_ASSERT(offsetof(hip_kquant_q5_k_block_t, qs) == 48,
                         "Q5_K ABI low-quants offset mismatch");

HIP_KQUANT_STATIC_ASSERT(sizeof(hip_kquant_q6_k_block_t) ==
                             HIP_KQUANT_Q6_K_BLOCK_SIZE,
                         "Q6_K ABI block size mismatch");
HIP_KQUANT_STATIC_ASSERT(HIP_KQUANT_ALIGNOF(hip_kquant_q6_k_block_t) ==
                             HIP_KQUANT_Q6_K_BLOCK_ALIGNMENT,
                         "Q6_K ABI block alignment mismatch");
HIP_KQUANT_STATIC_ASSERT(offsetof(hip_kquant_q6_k_block_t, ql) == 0,
                         "Q6_K ABI low-quants offset mismatch");
HIP_KQUANT_STATIC_ASSERT(offsetof(hip_kquant_q6_k_block_t, qh) == 128,
                         "Q6_K ABI high-quants offset mismatch");
HIP_KQUANT_STATIC_ASSERT(offsetof(hip_kquant_q6_k_block_t, scales) == 192,
                         "Q6_K ABI scales offset mismatch");
HIP_KQUANT_STATIC_ASSERT(offsetof(hip_kquant_q6_k_block_t, d) == 208,
                         "Q6_K ABI scale offset mismatch");

HIP_KQUANT_STATIC_ASSERT(sizeof(hip_q8_1_block_t) == HIP_Q8_1_BLOCK_SIZE,
                         "Q8_1 ABI block size mismatch");
HIP_KQUANT_STATIC_ASSERT(HIP_KQUANT_ALIGNOF(hip_q8_1_block_t) ==
                             HIP_Q8_1_BLOCK_ALIGNMENT,
                         "Q8_1 ABI block alignment mismatch");
HIP_KQUANT_STATIC_ASSERT(offsetof(hip_q8_1_block_t, d) == 0,
                         "Q8_1 ABI scale offset mismatch");
HIP_KQUANT_STATIC_ASSERT(offsetof(hip_q8_1_block_t, s) == 2,
                         "Q8_1 ABI sum offset mismatch");
HIP_KQUANT_STATIC_ASSERT(offsetof(hip_q8_1_block_t, qs) == 4,
                         "Q8_1 ABI quants offset mismatch");

#define HIP_KQUANT_FORMAT_LAYOUT_ASSERT(NAME, name, id, values, bytes,         \
                                        alignment)                             \
  HIP_KQUANT_STATIC_ASSERT(sizeof(hip_kquant_##name##_block_t) == (bytes),     \
                           #NAME " ABI block size mismatch");                  \
  HIP_KQUANT_STATIC_ASSERT(HIP_KQUANT_ALIGNOF(hip_kquant_##name##_block_t) ==  \
                               (alignment),                                    \
                           #NAME " ABI block alignment mismatch");
HIP_KQUANT_FORMATS(HIP_KQUANT_FORMAT_LAYOUT_ASSERT)
#undef HIP_KQUANT_FORMAT_LAYOUT_ASSERT
#undef HIP_KQUANT_BLOCK_VALUES_256
#undef HIP_KQUANT_BLOCK_VALUES_32

#undef HIP_KQUANT_ALIGNAS
#undef HIP_KQUANT_ALIGNOF
#undef HIP_KQUANT_STATIC_ASSERT

#ifdef __cplusplus
} // extern "C"
#endif

#endif // HIP_KQUANT_ABI_H

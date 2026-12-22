/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Pure C++ compile-time descriptor launch planners for HIP-EP custom kernels.
 *
 * Decouples static kernel specialization, launch geometry, and scalar ABI
 * selection from `hipLaunchKernelGGL` / `hip_runtime.h` so descriptor-only
 * compilers (e.g. DirectX 12 `ET_REL` and offline HIP `ET_DYN` backends) and
 * ONNX Runtime's live stream launchers share one source of truth.
 */
#ifndef HIP_EP_DESCRIPTOR_PLAN_H
#define HIP_EP_DESCRIPTOR_PLAN_H

#include "hip_custom_kernels.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hip_ep {

struct KernelScalarArg {
  enum class Kind : uint8_t { Int32 = 0, Int64 = 1, Float32 = 2 };
  Kind kind = Kind::Int64;
  union {
    int32_t i32;
    int64_t i64;
    float f32;
  };

  static constexpr KernelScalarArg makeI32(int32_t v) noexcept {
    KernelScalarArg a{};
    a.kind = Kind::Int32;
    a.i32 = v;
    return a;
  }
  static constexpr KernelScalarArg makeI64(int64_t v) noexcept {
    KernelScalarArg a{};
    a.kind = Kind::Int64;
    a.i64 = v;
    return a;
  }
  static constexpr KernelScalarArg makeF32(float v) noexcept {
    KernelScalarArg a{};
    a.kind = Kind::Float32;
    a.f32 = v;
    return a;
  }
};

struct KernelLaunchPlan {
  static constexpr uint32_t kMaxScalars = 36;

  const char *symbol = nullptr;
  uint32_t grid_x = 1;
  uint32_t grid_y = 1;
  uint32_t grid_z = 1;
  uint32_t block_x = 256;
  uint32_t block_y = 1;
  uint32_t block_z = 1;
  uint32_t smem_bytes = 0;
  uint32_t num_scalars = 0;
  KernelScalarArg scalars[kMaxScalars]{};

  void addI32(int32_t v) noexcept {
    if (num_scalars < kMaxScalars)
      scalars[num_scalars++] = KernelScalarArg::makeI32(v);
  }
  void addI64(int64_t v) noexcept {
    if (num_scalars < kMaxScalars)
      scalars[num_scalars++] = KernelScalarArg::makeI64(v);
  }
  void addF32(float v) noexcept {
    if (num_scalars < kMaxScalars)
      scalars[num_scalars++] = KernelScalarArg::makeF32(v);
  }
};

inline bool is_gfx115x_arch(const char *arch) noexcept {
  if (!arch)
    return false;
  return std::strncmp(arch, "gfx115", 6) == 0;
}

// Compile-time planner for `rms_norm_kernel.hip` (`hip.rms_norm`).
// Buffer ABI: (input, scale, output)
inline bool plan_rms_norm(int64_t outer, int64_t norm_size, int64_t scale_rows,
                          float epsilon, int hip_dtype, size_t min_align_bytes,
                          const char *target_arch,
                          KernelLaunchPlan &out) noexcept {
  if (outer <= 0 || norm_size <= 0 || scale_rows <= 0)
    return false;
  if (static_cast<uint64_t>(outer) > 0x7fffffffULL)
    return false;

  out = KernelLaunchPlan{};
  out.block_x = 256;

  if (hip_dtype == HIP_DTYPE_FLOAT16) {
    const bool vec2 = (norm_size % 2 == 0) && (min_align_bytes >= 4);
    const bool narrow = vec2 && outer >= 8 &&
                        (norm_size == 128 || norm_size == 256) &&
                        is_gfx115x_arch(target_arch);
    if (narrow) {
      out.symbol = (norm_size == 128) ? "hipep_native_rms_norm_narrow_128_f16"
                                      : "hipep_native_rms_norm_narrow_256_f16";
      out.grid_x = static_cast<uint32_t>((outer + 7) / 8);
      out.addI64(outer);
      out.addI64(scale_rows);
      out.addF32(epsilon);
      return true;
    }
    out.symbol =
        vec2 ? "hipep_native_rms_norm_vec2_f16" : "hipep_native_rms_norm_f16";
    out.grid_x = static_cast<uint32_t>(outer);
    out.addI64(outer);
    out.addI64(norm_size);
    out.addI64(scale_rows);
    out.addF32(epsilon);
    return true;
  }

  if (hip_dtype == HIP_DTYPE_FLOAT32) {
    out.symbol = "hipep_native_rms_norm_f32";
    out.grid_x = static_cast<uint32_t>(outer);
    out.addI64(outer);
    out.addI64(norm_size);
    out.addI64(scale_rows);
    out.addF32(epsilon);
    return true;
  }

  return false;
}

// Compile-time planner for `skip_rms_norm_kernel.hip` (`hip.skip_rms_norm`
// without bias). Buffer ABI:
//   - inplace_skip_sum == false: (input, skip, gamma, output)
//   - inplace_skip_sum == true:  (input, skip_inout, gamma, output)
inline bool plan_skip_rms_norm(int64_t outer, int64_t norm_size, float epsilon,
                               int hip_dtype, bool inplace_skip_sum,
                               size_t min_align_bytes,
                               KernelLaunchPlan &out) noexcept {
  if (outer <= 0 || norm_size <= 0 ||
      static_cast<uint64_t>(outer) > 0x7fffffffULL)
    return false;

  out = KernelLaunchPlan{};
  out.grid_x = static_cast<uint32_t>(outer);

  const size_t elem_bytes = (hip_dtype == HIP_DTYPE_FLOAT16)   ? 2u
                            : (hip_dtype == HIP_DTYPE_FLOAT32) ? 4u
                                                               : 0u;
  if (elem_bytes == 0)
    return false;

  constexpr int64_t kRowSmallBlock = 256;
  constexpr int64_t kRowBlock = 512;
  constexpr int64_t kRowMaxVec = 4;

  if (hip_dtype == HIP_DTYPE_FLOAT16 && norm_size % 4 == 0 &&
      min_align_bytes >= 4 * elem_bytes &&
      norm_size / 4 <= kRowMaxVec * kRowBlock) {
    const int64_t norm4 = norm_size / 4;
    if (norm4 <= kRowSmallBlock) {
      out.symbol = inplace_skip_sum
                       ? "hipep_native_skip_rms_norm_row_inplace_f16_v1_b256"
                       : "hipep_native_skip_rms_norm_row_f16_v1_b256";
      out.block_x = static_cast<uint32_t>(kRowSmallBlock);
    } else {
      out.block_x = static_cast<uint32_t>(kRowBlock);
      switch ((norm4 + kRowBlock - 1) / kRowBlock) {
      case 1:
        out.symbol = inplace_skip_sum
                         ? "hipep_native_skip_rms_norm_row_inplace_f16_v1_b512"
                         : "hipep_native_skip_rms_norm_row_f16_v1_b512";
        break;
      case 2:
        out.symbol = inplace_skip_sum
                         ? "hipep_native_skip_rms_norm_row_inplace_f16_v2_b512"
                         : "hipep_native_skip_rms_norm_row_f16_v2_b512";
        break;
      case 3:
        out.symbol = inplace_skip_sum
                         ? "hipep_native_skip_rms_norm_row_inplace_f16_v3_b512"
                         : "hipep_native_skip_rms_norm_row_f16_v3_b512";
        break;
      case 4:
        out.symbol = inplace_skip_sum
                         ? "hipep_native_skip_rms_norm_row_inplace_f16_v4_b512"
                         : "hipep_native_skip_rms_norm_row_f16_v4_b512";
        break;
      default:
        return false;
      }
    }
    out.addI64(norm_size);
    out.addF32(epsilon);
    return true;
  }

  if (inplace_skip_sum)
    return false;

  uint32_t blk = 256;
  while (blk < 1024 && static_cast<int64_t>(blk) * 8 < norm_size)
    blk *= 2;
  out.block_x = blk;

  if (hip_dtype == HIP_DTYPE_FLOAT16) {
    const bool vec2 = (norm_size % 2 == 0) && (min_align_bytes >= 4);
    out.symbol = vec2 ? "hipep_native_skip_rms_norm_vec2_f16"
                      : "hipep_native_skip_rms_norm_f16";
  } else {
    out.symbol = "hipep_native_skip_rms_norm_f32";
  }
  out.addI64(outer);
  out.addI64(norm_size);
  out.addF32(epsilon);
  return true;
}

// Compile-time planner for `swiglu_kernel.hip` (`hip.swiglu` plain form).
// Buffer ABI: (gate, up, output)
inline bool plan_swiglu(int64_t num_elements, int hip_dtype, bool promote_f32,
                        size_t min_align_bytes,
                        KernelLaunchPlan &out) noexcept {
  if (num_elements <= 0)
    return false;

  constexpr int64_t kBlock = 256;
  out = KernelLaunchPlan{};
  out.block_x = static_cast<uint32_t>(kBlock);

  if (hip_dtype == HIP_DTYPE_FLOAT16) {
    if (num_elements % 8 == 0 && min_align_bytes >= 16) {
      const int64_t num_vecs = num_elements / 8;
      const int64_t blocks = (num_vecs + kBlock - 1) / kBlock;
      if (blocks > 0x7fffffffLL)
        return false;
      out.symbol = promote_f32 ? "hipep_native_swiglu_prom_vec8_f16"
                               : "hipep_native_swiglu_vec8_f16";
      out.grid_x = static_cast<uint32_t>(blocks);
      out.addI64(num_vecs);
      return true;
    }
    const int64_t blocks = (num_elements + kBlock - 1) / kBlock;
    if (blocks > 0x7fffffffLL)
      return false;
    out.symbol = promote_f32 ? "hipep_native_swiglu_prom_f16"
                             : "hipep_native_swiglu_f16";
    out.grid_x = static_cast<uint32_t>(blocks);
    out.addI64(num_elements);
    return true;
  }

  if (promote_f32)
    return false;

  if (hip_dtype == HIP_DTYPE_FLOAT32) {
    if (num_elements % 4 == 0 && min_align_bytes >= 16) {
      const int64_t num_vecs = num_elements / 4;
      const int64_t blocks = (num_vecs + kBlock - 1) / kBlock;
      if (blocks > 0x7fffffffLL)
        return false;
      out.symbol = "hipep_native_swiglu_vec4_f32";
      out.grid_x = static_cast<uint32_t>(blocks);
      out.addI64(num_vecs);
      return true;
    }
    const int64_t blocks = (num_elements + kBlock - 1) / kBlock;
    if (blocks > 0x7fffffffLL)
      return false;
    out.symbol = "hipep_native_swiglu_f32";
    out.grid_x = static_cast<uint32_t>(blocks);
    out.addI64(num_elements);
    return true;
  }

  if (hip_dtype == HIP_DTYPE_BFLOAT16) {
    const int64_t blocks = (num_elements + kBlock - 1) / kBlock;
    if (blocks > 0x7fffffffLL)
      return false;
    out.symbol = "hipep_native_swiglu_bf16";
    out.grid_x = static_cast<uint32_t>(blocks);
    out.addI64(num_elements);
    return true;
  }

  return false;
}

inline const char *dtype_short_tag(int hip_dtype) noexcept {
  switch (hip_dtype) {
  case HIP_DTYPE_FLOAT16:
    return "f16";
  case HIP_DTYPE_BFLOAT16:
    return "bf16";
  case HIP_DTYPE_FLOAT32:
    return "f32";
  case HIP_DTYPE_INT8:
    return "i8";
  case HIP_DTYPE_UINT8:
    return "u8";
  case HIP_DTYPE_INT16:
    return "i16";
  case HIP_DTYPE_UINT16:
    return "u16";
  case HIP_DTYPE_INT32:
    return "i32";
  case HIP_DTYPE_INT64:
    return "i64";
  default:
    return nullptr;
  }
}

// Compile-time planner for `cast_kernel.hip` (`hip.cast`).
// Buffer ABI: (input, output)
inline bool plan_cast(int64_t num_elements, int src_dtype, int dst_dtype,
                      KernelLaunchPlan &out,
                      char (&symbol_storage)[48]) noexcept {
  if (num_elements <= 0 || src_dtype == dst_dtype)
    return false;
  const char *s = dtype_short_tag(src_dtype);
  const char *d = dtype_short_tag(dst_dtype);
  if (!s || !d)
    return false;

  const bool s_flt =
      (src_dtype == HIP_DTYPE_FLOAT16 || src_dtype == HIP_DTYPE_BFLOAT16 ||
       src_dtype == HIP_DTYPE_FLOAT32);
  const bool d_flt =
      (dst_dtype == HIP_DTYPE_FLOAT16 || dst_dtype == HIP_DTYPE_BFLOAT16 ||
       dst_dtype == HIP_DTYPE_FLOAT32);
  const bool s_wint =
      (src_dtype == HIP_DTYPE_INT32 || src_dtype == HIP_DTYPE_INT64);
  const bool d_wint =
      (dst_dtype == HIP_DTYPE_INT32 || dst_dtype == HIP_DTYPE_INT64);
  if (!(s_flt && d_flt) && !(!s_flt && d_flt) && !(s_flt && d_wint) &&
      !(s_wint && d_wint))
    return false;

  constexpr int64_t kBlock = 256;
  const int64_t blocks = (num_elements + kBlock - 1) / kBlock;
  if (blocks > 0x7fffffffLL)
    return false;

  const char *prefix = "hipep_native_cast_";
  std::size_t pos = std::strlen(prefix);
  std::memcpy(symbol_storage, prefix, pos);
  const std::size_t slen = std::strlen(s);
  std::memcpy(symbol_storage + pos, s, slen);
  pos += slen;
  symbol_storage[pos++] = '_';
  const std::size_t dlen = std::strlen(d);
  std::memcpy(symbol_storage + pos, d, dlen);
  pos += dlen;
  symbol_storage[pos] = '\0';

  out = KernelLaunchPlan{};
  out.symbol = symbol_storage;
  out.block_x = static_cast<uint32_t>(kBlock);
  out.grid_x = static_cast<uint32_t>(blocks);
  out.addI64(num_elements);
  return true;
}

// Compile-time planner for `slice_kernel.hip` (`tensor.extract_slice` /
// `hip.slice`). Buffer ABI: (input, output)
// Scalars: (int64 rank, in_strides[8], out_strides[8], starts[8], steps[8],
//           int64 num_output_elements)
inline bool plan_slice(int rank, const int64_t *input_shape,
                       const int64_t *output_shape, const int64_t *starts,
                       const int64_t *steps, size_t elem_bytes,
                       KernelLaunchPlan &out) noexcept {
  constexpr int kMaxRank = 8;
  if (rank <= 0 || rank > kMaxRank || !input_shape || !output_shape ||
      !starts || !steps)
    return false;

  const char *sym = nullptr;
  switch (elem_bytes) {
  case 1:
    sym = "hipep_native_slice_b1";
    break;
  case 2:
    sym = "hipep_native_slice_b2";
    break;
  case 4:
    sym = "hipep_native_slice_b4";
    break;
  case 8:
    sym = "hipep_native_slice_b8";
    break;
  default:
    return false;
  }

  int64_t in_strides[kMaxRank]{1, 1, 1, 1, 1, 1, 1, 1};
  int64_t out_strides[kMaxRank]{1, 1, 1, 1, 1, 1, 1, 1};
  int64_t st_pad[kMaxRank]{0, 0, 0, 0, 0, 0, 0, 0};
  int64_t sp_pad[kMaxRank]{1, 1, 1, 1, 1, 1, 1, 1};

  int64_t in_suf = 1;
  int64_t out_suf = 1;
  int64_t total = 1;
  for (int d = rank - 1; d >= 0; --d) {
    if (input_shape[d] <= 0 || output_shape[d] <= 0)
      return false;
    in_strides[d] = in_suf;
    out_strides[d] = out_suf;
    in_suf *= input_shape[d];
    out_suf *= output_shape[d];
    total *= output_shape[d];
    st_pad[d] = starts[d];
    sp_pad[d] = steps[d];
  }
  if (total <= 0)
    return false;

  constexpr int64_t kBlock = 256;
  const int64_t blocks = (total + kBlock - 1) / kBlock;
  if (blocks > 0x7fffffffLL)
    return false;

  out = KernelLaunchPlan{};
  out.symbol = sym;
  out.block_x = static_cast<uint32_t>(kBlock);
  out.grid_x = static_cast<uint32_t>(blocks);
  out.addI64(rank);
  for (int i = 0; i < kMaxRank; ++i)
    out.addI64(in_strides[i]);
  for (int i = 0; i < kMaxRank; ++i)
    out.addI64(out_strides[i]);
  for (int i = 0; i < kMaxRank; ++i)
    out.addI64(st_pad[i]);
  for (int i = 0; i < kMaxRank; ++i)
    out.addI64(sp_pad[i]);
  out.addI64(total);
  return true;
}

// Compile-time planner for `gather_kernel.hip` (`hip.gather`).
// Buffer ABI: (data, indices, output)
inline bool plan_gather(int64_t outer_size, int64_t axis_size,
                        int64_t inner_size, int64_t indices_num,
                        size_t elem_bytes, size_t idx_bytes,
                        KernelLaunchPlan &out) noexcept {
  if (outer_size <= 0 || axis_size <= 0 || inner_size <= 0 || indices_num <= 0)
    return false;
  const int64_t total = outer_size * indices_num * inner_size;
  if (total <= 0)
    return false;

  const char *sym = nullptr;
  if (idx_bytes == 4) {
    switch (elem_bytes) {
    case 1:
      sym = "hipep_native_gather_b1_i32";
      break;
    case 2:
      sym = "hipep_native_gather_b2_i32";
      break;
    case 4:
      sym = "hipep_native_gather_b4_i32";
      break;
    case 8:
      sym = "hipep_native_gather_b8_i32";
      break;
    default:
      return false;
    }
  } else if (idx_bytes == 8) {
    switch (elem_bytes) {
    case 1:
      sym = "hipep_native_gather_b1_i64";
      break;
    case 2:
      sym = "hipep_native_gather_b2_i64";
      break;
    case 4:
      sym = "hipep_native_gather_b4_i64";
      break;
    case 8:
      sym = "hipep_native_gather_b8_i64";
      break;
    default:
      return false;
    }
  } else {
    return false;
  }

  constexpr int64_t kBlock = 256;
  const int64_t blocks = (total + kBlock - 1) / kBlock;
  if (blocks > 0x7fffffffLL)
    return false;

  out = KernelLaunchPlan{};
  out.symbol = sym;
  out.block_x = static_cast<uint32_t>(kBlock);
  out.grid_x = static_cast<uint32_t>(blocks);
  out.addI64(outer_size);
  out.addI64(axis_size);
  out.addI64(inner_size);
  out.addI64(indices_num);
  out.addI64(total);
  return true;
}

// Compile-time planner for `rope_kernel.hip` (`hip.rope`).
// Buffer ABI:
//   - has_position_ids == true:  (input, position_ids, cos_cache, sin_cache,
//   output)
//   - has_position_ids == false: (input, cos_cache, sin_cache, output)
inline bool plan_rope(int64_t batch_size, int64_t seq_len, int64_t num_heads,
                      int64_t head_dim, int64_t rotary_dim, int64_t max_seq_len,
                      bool interleaved, bool has_position_ids, bool is_bnsh,
                      int hip_dtype, KernelLaunchPlan &out) noexcept {
  if (batch_size <= 0 || seq_len <= 0 || num_heads <= 0 || head_dim <= 0 ||
      rotary_dim < 2 || (rotary_dim % 2) != 0 || rotary_dim > head_dim ||
      max_seq_len <= 0)
    return false;
  const int64_t total = batch_size * seq_len * num_heads * head_dim;
  if (total <= 0 || total > 0x7fffffffLL || max_seq_len > 0x7fffffffLL)
    return false;

  const char *sym = nullptr;
  if (hip_dtype == HIP_DTYPE_FLOAT16) {
    sym = interleaved
              ? (has_position_ids ? "hipep_native_rope_interleaved_f16"
                                  : "hipep_native_rope_interleaved_nopos_f16")
              : (has_position_ids ? "hipep_native_rope_half_f16"
                                  : "hipep_native_rope_half_nopos_f16");
  } else if (hip_dtype == HIP_DTYPE_BFLOAT16) {
    sym = interleaved
              ? (has_position_ids ? "hipep_native_rope_interleaved_bf16"
                                  : "hipep_native_rope_interleaved_nopos_bf16")
              : (has_position_ids ? "hipep_native_rope_half_bf16"
                                  : "hipep_native_rope_half_nopos_bf16");
  } else if (hip_dtype == HIP_DTYPE_FLOAT32) {
    sym = interleaved
              ? (has_position_ids ? "hipep_native_rope_interleaved_f32"
                                  : "hipep_native_rope_interleaved_nopos_f32")
              : (has_position_ids ? "hipep_native_rope_half_f32"
                                  : "hipep_native_rope_half_nopos_f32");
  } else {
    return false;
  }

  constexpr int64_t kBlock = 256;
  const int64_t blocks = (total + kBlock - 1) / kBlock;

  out = KernelLaunchPlan{};
  out.symbol = sym;
  out.block_x = static_cast<uint32_t>(kBlock);
  out.grid_x = static_cast<uint32_t>(blocks);
  out.addI32(static_cast<int32_t>(batch_size));
  out.addI32(static_cast<int32_t>(seq_len));
  out.addI32(static_cast<int32_t>(num_heads));
  out.addI32(static_cast<int32_t>(head_dim));
  out.addI32(static_cast<int32_t>(rotary_dim));
  out.addI32(static_cast<int32_t>(rotary_dim / 2));
  out.addI32(static_cast<int32_t>(max_seq_len));
  out.addI32(is_bnsh ? 1 : 0);
  return true;
}

// Compile-time planner for `matmul_nbits_kernel.hip` (`hip.matmul_nbits` u4 f16
// GEMV / small-M). Buffer ABI:
//   - has_bias == false: (A, B, scales, packed_zp, output)
//   - has_bias == true:  (A, B, scales, packed_zp, bias, output)
inline bool plan_matmul_nbits_gemv_u4(int64_t M, int64_t N, int64_t K,
                                      int64_t block_size, bool has_bias,
                                      KernelLaunchPlan &out) noexcept {
  if (M <= 0 || M > 4 || N <= 0 || K <= 0 || block_size < 16 ||
      (block_size & (block_size - 1)) != 0 || (K % block_size) != 0 ||
      (K % 8) != 0)
    return false;

  uint32_t bs = 128;
  uint32_t tn = 4;
  const char *sym = nullptr;
  if (N >= 16384) {
    bs = 128;
    tn = 8;
    sym = has_bias ? "hipep_native_matmul_nbits_gemv_u4_f16_bs128_tn8_bias"
                   : "hipep_native_matmul_nbits_gemv_u4_f16_bs128_tn8";
  } else if (K <= 1024) {
    bs = 64;
    tn = 4;
    sym = has_bias ? "hipep_native_matmul_nbits_gemv_u4_f16_bs64_tn4_bias"
                   : "hipep_native_matmul_nbits_gemv_u4_f16_bs64_tn4";
  } else if (K <= 2048) {
    bs = 128;
    tn = 4;
    sym = has_bias ? "hipep_native_matmul_nbits_gemv_u4_f16_bs128_tn4_bias"
                   : "hipep_native_matmul_nbits_gemv_u4_f16_bs128_tn4";
  } else {
    bs = 256;
    tn = 4;
    sym = has_bias ? "hipep_native_matmul_nbits_gemv_u4_f16_bs256_tn4_bias"
                   : "hipep_native_matmul_nbits_gemv_u4_f16_bs256_tn4";
  }

  const int64_t gx = (N + tn - 1) / tn;
  if (gx > 0x7fffffffLL || M > 0xffffLL)
    return false;

  out = KernelLaunchPlan{};
  out.symbol = sym;
  out.block_x = bs;
  out.grid_x = static_cast<uint32_t>(gx);
  out.grid_y = static_cast<uint32_t>(M);
  out.grid_z = 1;
  out.addI64(M);
  out.addI64(N);
  out.addI64(K);
  out.addI64(block_size);
  return true;
}

// Compile-time planner for `gqa_kernel.hip` (`hip.gqa` decode `sq == 1` FP16).
// Emits 3 coordinated launch plans:
//   1. `kv_update_plan`: (past, fresh, seqlens_k, present)
//   2. `flash_decode_plan`: (Q, present_k, present_v, seqlens_k, partials_out)
//   3. `flash_reduce_plan`: ([head_sink,] partials_in, output)
inline bool plan_gqa_decode(int64_t batch, int64_t num_heads, int64_t kv_heads,
                            int64_t head_dim, int64_t past_seq, int64_t max_seq,
                            int64_t local_window_size, float scale,
                            bool has_head_sink, bool smooth_softmax,
                            int hip_dtype, KernelLaunchPlan &kv_update_plan,
                            KernelLaunchPlan &flash_decode_plan,
                            KernelLaunchPlan &flash_reduce_plan,
                            uint64_t &partials_bytes_out) noexcept {
  if (hip_dtype != HIP_DTYPE_FLOAT16 || batch <= 0 || batch > 65535 ||
      num_heads <= 0 || kv_heads <= 0 || (num_heads % kv_heads) != 0 ||
      past_seq <= 0 || max_seq <= 0)
    return false;
  if (head_dim != 64 && head_dim != 96 && head_dim != 128 && head_dim != 256)
    return false;

  const int64_t hpg = num_heads / kv_heads;
  const char *decode_sym = nullptr;
  const char *reduce_sym = nullptr;

#define HIPEP_PLAN_GQA_HPG_SWITCH(D_LIT)                                       \
  switch (hpg) {                                                               \
  case 1:                                                                      \
    decode_sym = "hipep_native_gqa_flash_decode_d" #D_LIT "_hpg1_f16";         \
    break;                                                                     \
  case 2:                                                                      \
    decode_sym = "hipep_native_gqa_flash_decode_d" #D_LIT "_hpg2_f16";         \
    break;                                                                     \
  case 3:                                                                      \
    decode_sym = "hipep_native_gqa_flash_decode_d" #D_LIT "_hpg3_f16";         \
    break;                                                                     \
  case 4:                                                                      \
    decode_sym = "hipep_native_gqa_flash_decode_d" #D_LIT "_hpg4_f16";         \
    break;                                                                     \
  case 5:                                                                      \
    decode_sym = "hipep_native_gqa_flash_decode_d" #D_LIT "_hpg5_f16";         \
    break;                                                                     \
  case 6:                                                                      \
    decode_sym = "hipep_native_gqa_flash_decode_d" #D_LIT "_hpg6_f16";         \
    break;                                                                     \
  case 7:                                                                      \
    decode_sym = "hipep_native_gqa_flash_decode_d" #D_LIT "_hpg7_f16";         \
    break;                                                                     \
  case 8:                                                                      \
    decode_sym = "hipep_native_gqa_flash_decode_d" #D_LIT "_hpg8_f16";         \
    break;                                                                     \
  case 16:                                                                     \
    decode_sym = "hipep_native_gqa_flash_decode_d" #D_LIT "_hpg16_f16";        \
    break;                                                                     \
  default:                                                                     \
    return false;                                                              \
  }                                                                            \
  reduce_sym = has_head_sink                                                   \
                   ? "hipep_native_gqa_flash_decode_reduce_sink_d" #D_LIT      \
                     "_f16"                                                    \
                   : "hipep_native_gqa_flash_decode_reduce_d" #D_LIT "_f16"

  switch (head_dim) {
  case 64:
    HIPEP_PLAN_GQA_HPG_SWITCH(64);
    break;
  case 96:
    HIPEP_PLAN_GQA_HPG_SWITCH(96);
    break;
  case 128:
    HIPEP_PLAN_GQA_HPG_SWITCH(128);
    break;
  case 256:
    HIPEP_PLAN_GQA_HPG_SWITCH(256);
    break;
  default:
    return false;
  }
#undef HIPEP_PLAN_GQA_HPG_SWITCH

  int32_t k_splits = (batch * kv_heads < 8) ? 16 : 8;
  if (max_seq < k_splits)
    k_splits = static_cast<int32_t>(max_seq);
  if (k_splits < 1)
    k_splits = 1;

  kv_update_plan = KernelLaunchPlan{};
  kv_update_plan.symbol = "hipep_native_kv_update_f16";
  kv_update_plan.block_x = 256;
  const int64_t kv_elems_per_tok = kv_heads * head_dim;
  int64_t kv_blocks = (kv_elems_per_tok + 255) / 256;
  if (kv_blocks < 64)
    kv_blocks = 64;
  kv_update_plan.grid_x = static_cast<uint32_t>(kv_blocks);
  kv_update_plan.grid_y = static_cast<uint32_t>(batch);
  kv_update_plan.addI32(1);
  kv_update_plan.addI32(static_cast<int32_t>(kv_heads));
  kv_update_plan.addI32(static_cast<int32_t>(head_dim));
  kv_update_plan.addI32(static_cast<int32_t>(past_seq));
  kv_update_plan.addI32(static_cast<int32_t>(max_seq));

  flash_decode_plan = KernelLaunchPlan{};
  flash_decode_plan.symbol = decode_sym;
  flash_decode_plan.block_x = static_cast<uint32_t>(hpg * 32);
  flash_decode_plan.grid_x = static_cast<uint32_t>(batch * kv_heads);
  flash_decode_plan.grid_y = static_cast<uint32_t>(k_splits);
  flash_decode_plan.addI32(static_cast<int32_t>(num_heads));
  flash_decode_plan.addI32(static_cast<int32_t>(kv_heads));
  flash_decode_plan.addI32(static_cast<int32_t>(max_seq));
  flash_decode_plan.addF32(scale);
  flash_decode_plan.addI32(static_cast<int32_t>(local_window_size));
  flash_decode_plan.addI32(k_splits);

  flash_reduce_plan = KernelLaunchPlan{};
  flash_reduce_plan.symbol = reduce_sym;
  flash_reduce_plan.block_x = static_cast<uint32_t>(head_dim);
  flash_reduce_plan.grid_x = static_cast<uint32_t>(batch * num_heads);
  flash_reduce_plan.addI32(static_cast<int32_t>(num_heads));
  flash_reduce_plan.addI32(static_cast<int32_t>(num_heads));
  flash_reduce_plan.addI32(smooth_softmax ? 1 : 0);
  flash_reduce_plan.addI32(k_splits);

  partials_bytes_out = static_cast<uint64_t>(batch) *
                       static_cast<uint64_t>(num_heads) *
                       static_cast<uint64_t>(k_splits) *
                       static_cast<uint64_t>(head_dim + 2) * sizeof(float);
  return true;
}

} // namespace hip_ep

#endif // HIP_EP_DESCRIPTOR_PLAN_H

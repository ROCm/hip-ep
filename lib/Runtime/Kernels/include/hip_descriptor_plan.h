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
  int32_t i32 = 0;
  int64_t i64 = 0;
  float f32 = 0.0f;

  static constexpr KernelScalarArg makeI32(int32_t v) noexcept {
    return KernelScalarArg{Kind::Int32, v, 0, 0.0f};
  }
  static constexpr KernelScalarArg makeI64(int64_t v) noexcept {
    return KernelScalarArg{Kind::Int64, 0, v, 0.0f};
  }
  static constexpr KernelScalarArg makeF32(float v) noexcept {
    return KernelScalarArg{Kind::Float32, 0, 0, v};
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
  KernelScalarArg scalars[kMaxScalars];

  void reset() noexcept {
    symbol = nullptr;
    grid_x = 1;
    grid_y = 1;
    grid_z = 1;
    block_x = 256;
    block_y = 1;
    block_z = 1;
    smem_bytes = 0;
    num_scalars = 0;
  }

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

  out.reset();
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

  out.reset();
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
  out.reset();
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

  out.reset();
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

  out.reset();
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

  out.reset();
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

  out.reset();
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

  out.reset();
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

  kv_update_plan.reset();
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

  flash_decode_plan.reset();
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

  flash_reduce_plan.reset();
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

// ============================================================================
// K-Quant & Token-Major GQA Descriptor Planners (GGUF / GGML-to-HIP path)
// ============================================================================

struct KQuantFormatDesc {
  const char *name;
  int id;
  int64_t block_elements;
  int64_t block_bytes;
};

inline constexpr KQuantFormatDesc kKQuantFormats[20] = {
    {"q4_k", 0, 256, 144},   {"q5_k", 1, 256, 176},   {"q6_k", 2, 256, 210},
    {"q8_0", 3, 32, 34},     {"q4_0", 4, 32, 18},     {"q4_1", 5, 32, 20},
    {"q5_0", 6, 32, 22},     {"q5_1", 7, 32, 24},     {"iq4_nl", 8, 32, 18},
    {"mxfp4", 9, 32, 17},    {"q2_k", 10, 256, 84},   {"q3_k", 11, 256, 110},
    {"iq4_xs", 12, 256, 136},{"iq2_xxs", 13, 256, 66},{"iq2_xs", 14, 256, 74},
    {"iq2_s", 15, 256, 82},  {"iq3_xxs", 16, 256, 98},{"iq3_s", 17, 256, 110},
    {"iq1_s", 18, 256, 50},  {"iq1_m", 19, 256, 56},
};

inline const KQuantFormatDesc *kquant_format_by_name(const char *fmt) noexcept {
  if (!fmt)
    return nullptr;
  for (const auto &entry : kKQuantFormats) {
    const char *a = entry.name;
    const char *b = fmt;
    while (*a && *b) {
      const char ca = (*a >= 'A' && *a <= 'Z') ? static_cast<char>(*a - 'A' + 'a') : *a;
      const char cb = (*b >= 'A' && *b <= 'Z') ? static_cast<char>(*b - 'A' + 'a') : *b;
      if (ca != cb)
        break;
      ++a;
      ++b;
    }
    if (*a == '\0' && *b == '\0')
      return &entry;
  }
  return nullptr;
}

inline const KQuantFormatDesc *kquant_format_by_id(int id) noexcept {
  for (const auto &entry : kKQuantFormats)
    if (entry.id == id)
      return &entry;
  return nullptr;
}

inline void format_kquant_symbol(char (&buf)[64], const char *prefix,
                                 const char *tag, bool r1_suffix) noexcept {
  std::size_t pos = std::strlen(prefix);
  std::memcpy(buf, prefix, pos);
  const std::size_t tlen = std::strlen(tag);
  std::memcpy(buf + pos, tag, tlen);
  pos += tlen;
  if (r1_suffix) {
    std::memcpy(buf + pos, "_r1", 3);
    pos += 3;
  }
  buf[pos] = '\0';
}

// Planner for `hip.quantize_q8_1`: (activation, quantized)
inline bool plan_quantize_q8_1(int64_t total_rows, int64_t K,
                               KernelLaunchPlan &out,
                               uint64_t *q8_bytes_out = nullptr) noexcept {
  if (total_rows <= 0 || K <= 0 || K % 32 != 0)
    return false;
  constexpr int64_t kThreads = 256;
  constexpr int64_t kWavesPerBlock = kThreads / 32;
  const int64_t block_count = total_rows * (K / 32);
  const int64_t grid = (block_count + kWavesPerBlock - 1) / kWavesPerBlock;
  if (grid <= 0 || grid > 0x7fffffffLL)
    return false;

  out.reset();
  out.symbol = "hipep_native_quantize_q8_1";
  out.block_x = static_cast<uint32_t>(kThreads);
  out.grid_x = static_cast<uint32_t>(grid);
  out.addI64(block_count);
  out.addI32(total_rows == 1 ? 1 : 0); // kSumIntegerForOneRow = 1
  if (q8_bytes_out)
    *q8_bytes_out = static_cast<uint64_t>(block_count) * 36ULL;
  return true;
}

// Planner for `hip.rms_norm_q8_1`: (input, gamma, quantized)
inline bool plan_rms_norm_q8_1(int64_t total_rows, int64_t group_width,
                               int64_t gamma_period, float epsilon,
                               KernelLaunchPlan &out) noexcept {
  if (total_rows <= 0 || group_width <= 0 || group_width % 32 != 0 ||
      gamma_period <= 0 || gamma_period % group_width != 0 ||
      total_rows > 0x7fffffffLL)
    return false;

  int64_t threads = 32;
  for (int64_t cand = 1024; cand > 32; cand -= 32) {
    if (group_width % cand == 0) {
      threads = cand;
      break;
    }
  }
  out.reset();
  out.symbol = "hipep_native_rms_norm_q8_1";
  out.block_x = static_cast<uint32_t>(threads);
  out.grid_x = static_cast<uint32_t>(total_rows);
  out.addI64(gamma_period);
  out.addI64(group_width);
  out.addF32(epsilon);
  out.addI32(total_rows == 1 ? 1 : 0);
  return true;
}

// Planner for `hip.kquant_get_rows`: (table, indices, output)
inline bool plan_kquant_get_rows(const char *format_name, int64_t index_count,
                                 int64_t row_count, int64_t width,
                                 KernelLaunchPlan &out,
                                 char (&symbol_storage)[64]) noexcept {
  const auto *fmt = kquant_format_by_name(format_name);
  if (!fmt || index_count <= 0 || row_count <= 0 || width <= 0 ||
      width % fmt->block_elements != 0)
    return false;
  const int64_t groups = width / 32;
  const int64_t gx = (groups + 63) / 64;
  if (gx > 0x7fffffffLL || index_count > 0x7fffffffLL)
    return false;

  format_kquant_symbol(symbol_storage, "hipep_native_kquant_get_rows_",
                       fmt->name, false);
  out.reset();
  out.symbol = symbol_storage;
  out.block_x = 64;
  out.grid_x = static_cast<uint32_t>(gx);
  out.grid_y = static_cast<uint32_t>(index_count);
  out.addI64(row_count);
  out.addI64(width);
  return true;
}

// Planner for `hip.kquant_matmul_q8_1`: (q8_activation, packed_weights, output)
inline bool plan_kquant_matmul_q8_1(const char *format_name, int64_t total_rows,
                                    int64_t N, int64_t K, KernelLaunchPlan &out,
                                    char (&symbol_storage)[64]) noexcept {
  const auto *fmt = kquant_format_by_name(format_name);
  if (!fmt || total_rows <= 0 || N <= 0 || K <= 0 ||
      K % fmt->block_elements != 0)
    return false;

  constexpr int64_t kThreads = 256;
  constexpr int64_t kTasksPerBlock = kThreads / 32;
  const int64_t task_count = total_rows * N;
  const int64_t gx = (task_count + kTasksPerBlock - 1) / kTasksPerBlock;
  if (gx <= 0 || gx > 0x7fffffffLL)
    return false;

  const bool use_r1 = (total_rows == 1) && (fmt->id == 0 || fmt->id == 1);
  format_kquant_symbol(symbol_storage, "hipep_native_kquant_mmvq_", fmt->name,
                       use_r1);
  out.reset();
  out.symbol = symbol_storage;
  out.block_x = static_cast<uint32_t>(kThreads);
  out.grid_x = static_cast<uint32_t>(gx);
  out.addI64(N);
  out.addI64(K);
  out.addI64(task_count);
  return true;
}

// Planner for `hip.kquant_swiglu_q8_1`: (q8_activation, gate_weights, up_weights, output)
inline bool plan_kquant_swiglu_q8_1(const char *gate_format_name,
                                    const char *up_format_name,
                                    int64_t total_rows, int64_t N, int64_t K,
                                    int32_t glu_activation,
                                    KernelLaunchPlan &out,
                                    char (&symbol_storage)[64]) noexcept {
  const auto *gfmt = kquant_format_by_name(gate_format_name);
  const auto *ufmt = kquant_format_by_name(up_format_name);
  if (!gfmt || !ufmt || total_rows <= 0 || N <= 0 || K <= 0 ||
      K % gfmt->block_elements != 0 || K % ufmt->block_elements != 0)
    return false;

  constexpr int64_t kThreads = 256;
  constexpr int64_t kTasksPerBlock = kThreads / 32;
  const int64_t task_count = total_rows * N;
  const int64_t gx = (task_count + kTasksPerBlock - 1) / kTasksPerBlock;
  if (gx <= 0 || gx > 0x7fffffffLL)
    return false;

  if (gfmt->id == ufmt->id) {
    const bool use_r1 = (total_rows == 1) && (gfmt->id == 0 || gfmt->id == 1);
    format_kquant_symbol(symbol_storage, "hipep_native_kquant_swiglu_",
                         gfmt->name, use_r1);
  } else if (gfmt->id == 0 && ufmt->id == 2) {
    format_kquant_symbol(symbol_storage, "hipep_native_kquant_swiglu_",
                         "q4_k_q6_k", total_rows == 1);
  } else if (gfmt->id == 2 && ufmt->id == 0) {
    format_kquant_symbol(symbol_storage, "hipep_native_kquant_swiglu_",
                         "q6_k_q4_k", total_rows == 1);
  } else {
    return false;
  }

  out.reset();
  out.symbol = symbol_storage;
  out.block_x = static_cast<uint32_t>(kThreads);
  out.grid_x = static_cast<uint32_t>(gx);
  out.addI64(N);
  out.addI64(K);
  out.addI64(task_count);
  out.addI32(glu_activation);
  return true;
}

inline bool plan_kquant_geglu_f32(int64_t num_elements,
                                  KernelLaunchPlan &out) noexcept {
  if (num_elements <= 0)
    return false;
  const int64_t gx = (num_elements + 255) / 256;
  if (gx > 0x7fffffffLL)
    return false;
  out.reset();
  out.symbol = "hipep_native_kquant_geglu_f32";
  out.block_x = 256;
  out.grid_x = static_cast<uint32_t>(gx);
  out.addI64(num_elements);
  return true;
}

// Planners for routed MoE (`hip.kquant_mul_mat_id*`)
inline bool plan_kquant_mul_mat_id_q8_1(
    const char *format_name, int64_t token_count, int64_t activation_routes,
    int64_t selected_experts, int64_t expert_count, int64_t N, int64_t K,
    KernelLaunchPlan &out, char (&symbol_storage)[64]) noexcept {
  const auto *fmt = kquant_format_by_name(format_name);
  if (!fmt || token_count <= 0 || activation_routes <= 0 ||
      selected_experts <= 0 || expert_count <= 0 || N <= 0 || K <= 0 ||
      K % fmt->block_elements != 0)
    return false;
  const int64_t total_act_rows = token_count * activation_routes;
  const int64_t task_count = token_count * selected_experts * N;
  const int64_t gx = (task_count + 7) / 8;
  if (gx <= 0 || gx > 0x7fffffffLL)
    return false;
  const bool use_r1 =
      (total_act_rows == 1) && (fmt->id == 0 || fmt->id == 1);
  format_kquant_symbol(symbol_storage, "hipep_native_kquant_mul_mat_id_q8_1_",
                       fmt->name, use_r1);
  out.reset();
  out.symbol = symbol_storage;
  out.block_x = 256;
  out.grid_x = static_cast<uint32_t>(gx);
  out.addI64(activation_routes);
  out.addI64(selected_experts);
  out.addI64(expert_count);
  out.addI64(N);
  out.addI64(K);
  out.addI64(task_count);
  return true;
}

inline bool plan_kquant_mul_mat_id_swiglu_q8_1(
    const char *format_name, int64_t token_count, int64_t activation_routes,
    int64_t selected_experts, int64_t expert_count, int64_t N, int64_t K,
    float alpha, float beta, float limit, int32_t gelu, KernelLaunchPlan &out,
    char (&symbol_storage)[64]) noexcept {
  const auto *fmt = kquant_format_by_name(format_name);
  if (!fmt || token_count <= 0 || activation_routes <= 0 ||
      selected_experts <= 0 || expert_count <= 0 || N <= 0 || K <= 0 ||
      K % fmt->block_elements != 0)
    return false;
  const int64_t total_act_rows = token_count * activation_routes;
  const int64_t task_count = token_count * selected_experts * N;
  const int64_t gx = (task_count + 7) / 8;
  if (gx <= 0 || gx > 0x7fffffffLL)
    return false;
  const bool use_r1 =
      (total_act_rows == 1) && (fmt->id == 0 || fmt->id == 1);
  format_kquant_symbol(symbol_storage,
                       "hipep_native_kquant_mul_mat_id_swiglu_q8_1_", fmt->name,
                       use_r1);
  out.reset();
  out.symbol = symbol_storage;
  out.block_x = 256;
  out.grid_x = static_cast<uint32_t>(gx);
  out.addI64(activation_routes);
  out.addI64(selected_experts);
  out.addI64(expert_count);
  out.addI64(N);
  out.addI64(K);
  out.addI64(task_count);
  out.addF32(alpha);
  out.addF32(beta);
  out.addF32(limit);
  out.addI32(gelu);
  return true;
}

inline bool plan_kquant_mul_mat_id_wsum_q8_1(
    const char *format_name, int64_t token_count, int64_t selected_experts,
    int64_t expert_count, int64_t N, int64_t K, KernelLaunchPlan &out,
    char (&symbol_storage)[64]) noexcept {
  const auto *fmt = kquant_format_by_name(format_name);
  if (!fmt || token_count <= 0 || selected_experts <= 0 || expert_count <= 0 ||
      N <= 0 || K <= 0 || K % fmt->block_elements != 0)
    return false;
  const int64_t total_act_rows = token_count * selected_experts;
  const int64_t task_count = token_count * N;
  const int64_t gx = (task_count + 7) / 8;
  if (gx <= 0 || gx > 0x7fffffffLL)
    return false;
  const bool use_r1 =
      (total_act_rows == 1) && (fmt->id == 0 || fmt->id == 1);
  format_kquant_symbol(symbol_storage,
                       "hipep_native_kquant_mul_mat_id_wsum_q8_1_", fmt->name,
                       use_r1);
  out.reset();
  out.symbol = symbol_storage;
  out.block_x = 256;
  out.grid_x = static_cast<uint32_t>(gx);
  out.addI64(selected_experts);
  out.addI64(expert_count);
  out.addI64(N);
  out.addI64(K);
  out.addI64(task_count);
  return true;
}

// Planner for `hip.token_major_gqa`
// Buffer ABI:
//   without written_rows: (query, key_cache, value_cache, mask, output)
//   with written_rows   : (query, key_cache, value_cache, mask, written_rows, output)
inline bool plan_token_major_gqa(int64_t batch_count, int64_t query_tokens,
                                 int64_t query_heads, int64_t kv_heads,
                                 int64_t cache_capacity, int64_t head_dim,
                                 int64_t mask_batch_count, bool has_written_rows,
                                 int64_t written_row_count, float scale,
                                 KernelLaunchPlan &out) noexcept {
  if (batch_count <= 0 || query_tokens <= 0 || query_heads <= 0 ||
      kv_heads <= 0 || query_heads % kv_heads != 0 || cache_capacity <= 0 ||
      (mask_batch_count != 1 && mask_batch_count != batch_count) ||
      batch_count > 65535 || query_tokens > 65535 || query_heads > 65535)
    return false;

  const char *sym = nullptr;
  switch (head_dim) {
  case 64:
    sym = has_written_rows ? "hipep_native_token_major_gqa_rows_d64"
                           : "hipep_native_token_major_gqa_d64";
    break;
  case 80:
    sym = has_written_rows ? "hipep_native_token_major_gqa_rows_d80"
                           : "hipep_native_token_major_gqa_d80";
    break;
  case 96:
    sym = has_written_rows ? "hipep_native_token_major_gqa_rows_d96"
                           : "hipep_native_token_major_gqa_d96";
    break;
  case 112:
    sym = has_written_rows ? "hipep_native_token_major_gqa_rows_d112"
                           : "hipep_native_token_major_gqa_d112";
    break;
  case 128:
    sym = has_written_rows ? "hipep_native_token_major_gqa_rows_d128"
                           : "hipep_native_token_major_gqa_d128";
    break;
  case 256:
    sym = has_written_rows ? "hipep_native_token_major_gqa_rows_d256"
                           : "hipep_native_token_major_gqa_d256";
    break;
  default:
    return false;
  }

  out.reset();
  out.symbol = sym;
  out.block_x = 128;
  out.grid_x = static_cast<uint32_t>(query_heads);
  out.grid_y = static_cast<uint32_t>(query_tokens);
  out.grid_z = static_cast<uint32_t>(batch_count);
  out.addI64(query_tokens);
  out.addI64(query_heads);
  out.addI64(kv_heads);
  out.addI64(cache_capacity);
  if (has_written_rows)
    out.addI64(written_row_count);
  out.addI64(mask_batch_count);
  out.addF32(scale);
  return true;
}

// Planner for `hip.moe_route` (two 32-lane wave dispatches: `idsPlan` writes
// int32 expert_ids, `weightsPlan` writes float weights).
inline bool plan_moe_route(int64_t row_count, int64_t expert_count,
                           int64_t selected_count, int32_t gate_mode,
                           bool has_bias, float denominator_floor,
                           bool delayed_softmax, float scale,
                           bool additive_floor, KernelLaunchPlan &idsPlan,
                           KernelLaunchPlan &weightsPlan) noexcept {
  // gate_mode: 0 = softmax, 1 = sigmoid (requires bias), 2 = none
  if (row_count <= 0 || row_count > 0x7fffffffLL || expert_count <= 0 ||
      expert_count > 512 || selected_count <= 0 || selected_count > 32 ||
      selected_count > expert_count || gate_mode < 0 || gate_mode > 2 ||
      (gate_mode == 1) != has_bias)
    return false;
  const int32_t flags =
      (additive_floor ? 1 : 0) | (delayed_softmax ? 2 : 0);

  idsPlan.reset();
  idsPlan.block_x = 32;
  idsPlan.grid_x = static_cast<uint32_t>(row_count);
  weightsPlan.reset();
  weightsPlan.block_x = 32;
  weightsPlan.grid_x = static_cast<uint32_t>(row_count);

  if (gate_mode == 1) {
    idsPlan.symbol = "hipep_native_moe_route_sigmoid_ids";
    idsPlan.addI32(static_cast<int32_t>(expert_count));
    idsPlan.addI32(static_cast<int32_t>(selected_count));

    weightsPlan.symbol = "hipep_native_moe_route_sigmoid_weights";
    weightsPlan.addI32(static_cast<int32_t>(expert_count));
    weightsPlan.addI32(static_cast<int32_t>(selected_count));
    weightsPlan.addF32(denominator_floor);
    weightsPlan.addF32(scale);
    weightsPlan.addI32(flags);
  } else {
    const int32_t use_softmax = (gate_mode == 0) ? 1 : 0;
    idsPlan.symbol = "hipep_native_moe_route_ids";
    idsPlan.addI32(static_cast<int32_t>(expert_count));
    idsPlan.addI32(static_cast<int32_t>(selected_count));
    idsPlan.addI32(use_softmax);

    weightsPlan.symbol = "hipep_native_moe_route_weights";
    weightsPlan.addI32(static_cast<int32_t>(expert_count));
    weightsPlan.addI32(static_cast<int32_t>(selected_count));
    weightsPlan.addI32(use_softmax);
    weightsPlan.addF32(denominator_floor);
    weightsPlan.addF32(scale);
    weightsPlan.addI32(flags);
  }
  return true;
}

// Planner for `hip.scatter_nd` with `reduction == "none"` (`K <= 4`).
// Buffer ABI: (data, indices, updates, output).
// When `output == data` on device (donated in-place KV cache state), only
// `num_slices * slice_size` threads touch memory; when `output != data`,
// `total_data_elems` threads produce `output` race-free.
inline bool plan_scatter_nd_none(int64_t total_data_elems, int64_t num_slices,
                                 int64_t slice_size, int32_t K,
                                 const int64_t *strides_k,
                                 const int64_t *dims_k, size_t elem_bytes,
                                 KernelLaunchPlan &out) noexcept {
  if (total_data_elems <= 0 || num_slices < 0 || slice_size <= 0 || K < 1 ||
      K > 4 || !strides_k || !dims_k)
    return false;
  const char *sym = nullptr;
  switch (elem_bytes) {
  case 1:
    sym = "hipep_native_scatter_nd_none_b8";
    break;
  case 2:
    sym = "hipep_native_scatter_nd_none_b16";
    break;
  case 4:
    sym = "hipep_native_scatter_nd_none_b32";
    break;
  case 8:
    sym = "hipep_native_scatter_nd_none_b64";
    break;
  default:
    return false;
  }
  const int64_t upd_total = num_slices * slice_size;
  const int64_t launch_elems =
      total_data_elems > upd_total ? total_data_elems : upd_total;
  const int64_t gx = (launch_elems + 255) / 256;
  if (gx <= 0 || gx > 0x7fffffffLL)
    return false;

  int64_t s[4] = {0, 0, 0, 0};
  int64_t d[4] = {1, 1, 1, 1};
  for (int i = 0; i < K; ++i) {
    s[i] = strides_k[i];
    d[i] = dims_k[i];
  }
  out.reset();
  out.symbol = sym;
  out.block_x = 256;
  out.grid_x = static_cast<uint32_t>(gx);
  out.addI64(total_data_elems);
  out.addI64(num_slices);
  out.addI64(slice_size);
  out.addI32(K);
  for (int i = 0; i < 4; ++i)
    out.addI64(s[i]);
  for (int i = 0; i < 4; ++i)
    out.addI64(d[i]);
  return true;
}

} // namespace hip_ep

#endif // HIP_EP_DESCRIPTOR_PLAN_H

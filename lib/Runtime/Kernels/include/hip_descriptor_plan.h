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

#include <cmath>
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
                       KernelLaunchPlan &out,
                       size_t min_align_bytes = 0) noexcept {
  constexpr int kMaxRank = 8;
  if (rank <= 0 || rank > kMaxRank || !input_shape || !output_shape ||
      !starts || !steps)
    return false;
  if (elem_bytes != 1 && elem_bytes != 2 && elem_bytes != 4 && elem_bytes != 8)
    return false;

  int64_t in_dim[kMaxRank];
  int64_t out_dim[kMaxRank];
  int64_t st_dim[kMaxRank];
  int64_t sp_dim[kMaxRank];
  for (int d = 0; d < rank; ++d) {
    if (input_shape[d] <= 0 || output_shape[d] <= 0)
      return false;
    in_dim[d] = input_shape[d];
    out_dim[d] = output_shape[d];
    st_dim[d] = starts[d];
    sp_dim[d] = steps[d];
  }

  // Collapse trailing un-sliced unit-stride axes into their predecessor when
  // the predecessor also has unit step: e.g. [N, C, H, W] sliced on C becomes
  // [N, C*H*W] -> 1D/2D contiguous runs that vectorize to 16 B (`uint4`).
  int eff_rank = rank;
  while (eff_rank > 1 && st_dim[eff_rank - 1] == 0 &&
         sp_dim[eff_rank - 1] == 1 &&
         out_dim[eff_rank - 1] == in_dim[eff_rank - 1] &&
         sp_dim[eff_rank - 2] == 1) {
    const int64_t span = in_dim[eff_rank - 1];
    in_dim[eff_rank - 2] *= span;
    out_dim[eff_rank - 2] *= span;
    st_dim[eff_rank - 2] *= span;
    --eff_rank;
  }

  size_t vec_bytes = elem_bytes;
  if (sp_dim[eff_rank - 1] == 1 && st_dim[eff_rank - 1] >= 0) {
    static constexpr size_t kSliceVecs[4] = {16, 8, 4, 2};
    for (size_t cand : kSliceVecs) {
      if (cand <= elem_bytes)
        break;
      if (min_align_bytes < cand)
        continue;
      const int64_t vec = static_cast<int64_t>(cand / elem_bytes);
      if (in_dim[eff_rank - 1] % vec == 0 && out_dim[eff_rank - 1] % vec == 0 &&
          st_dim[eff_rank - 1] % vec == 0) {
        in_dim[eff_rank - 1] /= vec;
        out_dim[eff_rank - 1] /= vec;
        st_dim[eff_rank - 1] /= vec;
        vec_bytes = cand;
        break;
      }
    }
  }

  const char *sym = nullptr;
  switch (vec_bytes) {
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
  case 16:
    sym = "hipep_native_slice_b16";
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
  for (int d = eff_rank - 1; d >= 0; --d) {
    in_strides[d] = in_suf;
    out_strides[d] = out_suf;
    in_suf *= in_dim[d];
    out_suf *= out_dim[d];
    total *= out_dim[d];
    st_pad[d] = st_dim[d];
    sp_pad[d] = sp_dim[d];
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
  out.addI64(eff_rank);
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
    {"q4_k", 0, 256, 144},    {"q5_k", 1, 256, 176},    {"q6_k", 2, 256, 210},
    {"q8_0", 3, 32, 34},      {"q4_0", 4, 32, 18},      {"q4_1", 5, 32, 20},
    {"q5_0", 6, 32, 22},      {"q5_1", 7, 32, 24},      {"iq4_nl", 8, 32, 18},
    {"mxfp4", 9, 32, 17},     {"q2_k", 10, 256, 84},    {"q3_k", 11, 256, 110},
    {"iq4_xs", 12, 256, 136}, {"iq2_xxs", 13, 256, 66}, {"iq2_xs", 14, 256, 74},
    {"iq2_s", 15, 256, 82},   {"iq3_xxs", 16, 256, 98}, {"iq3_s", 17, 256, 110},
    {"iq1_s", 18, 256, 50},   {"iq1_m", 19, 256, 56},
};

inline const KQuantFormatDesc *kquant_format_by_name(const char *fmt) noexcept {
  if (!fmt)
    return nullptr;
  for (const auto &entry : kKQuantFormats) {
    const char *a = entry.name;
    const char *b = fmt;
    while (*a && *b) {
      const char ca =
          (*a >= 'A' && *a <= 'Z') ? static_cast<char>(*a - 'A' + 'a') : *a;
      const char cb =
          (*b >= 'A' && *b <= 'Z') ? static_cast<char>(*b - 'A' + 'a') : *b;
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
                                 const char *tag, bool r1_suffix,
                                 const char *lane_suffix = "") noexcept {
  std::size_t pos = std::strlen(prefix);
  std::memcpy(buf, prefix, pos);
  const std::size_t tlen = std::strlen(tag);
  std::memcpy(buf + pos, tag, tlen);
  pos += tlen;
  if (r1_suffix) {
    std::memcpy(buf + pos, "_r1", 3);
    pos += 3;
  }
  const std::size_t llen = std::strlen(lane_suffix);
  if (llen != 0) {
    std::memcpy(buf + pos, lane_suffix, llen);
    pos += llen;
  }
  buf[pos] = '\0';
}

inline int select_routed_mmvq_lanes(int64_t K) noexcept {
  const int64_t groups = K / 32;
  if (groups >= 64)
    return 0;
  auto slots = [groups](int64_t l) { return (groups + l - 1) / l * l; };
  int64_t best = slots(32);
  int best_lanes = 0;
  const int kLaneCands[2] = {16, 8};
  for (int cand : kLaneCands) {
    if (slots(cand) < best) {
      best = slots(cand);
      best_lanes = cand;
    }
  }
  return best_lanes;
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

// Planner for `hip.kquant_matmul_q8_1`:
//   q8_out == false: (q8_activation, packed_weights, output)
//   q8_out == true : (q8_activation, packed_weights, stage_out, q8_counters,
//                     q8_output)
inline bool plan_kquant_matmul_q8_1(const char *format_name, int64_t total_rows,
                                    int64_t N, int64_t K, KernelLaunchPlan &out,
                                    char (&symbol_storage)[64],
                                    bool q8_out = false) noexcept {
  const auto *fmt = kquant_format_by_name(format_name);
  if (!fmt || total_rows <= 0 || N <= 0 || K <= 0 ||
      K % fmt->block_elements != 0 || (q8_out && (N % 32 != 0)))
    return false;

  const int64_t threads = (total_rows == 1 && N <= 65536) ? 32 : 256;
  const int64_t tasks_per_block = threads / 32;
  const int64_t task_count = total_rows * N;
  const int64_t gx = (task_count + tasks_per_block - 1) / tasks_per_block;
  if (gx <= 0 || gx > 0x7fffffffLL)
    return false;

  const bool use_r1 = (total_rows == 1) && (fmt->id == 0 || fmt->id == 1);
  format_kquant_symbol(symbol_storage,
                       q8_out ? "hipep_native_kquant_mmvq_q8out_"
                              : "hipep_native_kquant_mmvq_",
                       fmt->name, use_r1);
  out.reset();
  out.symbol = symbol_storage;
  out.block_x = static_cast<uint32_t>(threads);
  out.grid_x = static_cast<uint32_t>(gx);
  out.addI64(N);
  out.addI64(K);
  out.addI64(task_count);
  if (q8_out)
    out.addI32(total_rows == 1 ? 1 : 0);
  return true;
}

inline bool plan_kquant_matmul_q8_1_parts3_mixed(
    const char *f0_name, const char *f1_name, const char *f2_name,
    int64_t total_rows, const int64_t (&ns)[3], int64_t K,
    KernelLaunchPlan &out) noexcept {
  const auto *f0 = kquant_format_by_name(f0_name);
  const auto *f1 = kquant_format_by_name(f1_name);
  const auto *f2 = kquant_format_by_name(f2_name);
  if (!f0 || !f1 || !f2 || total_rows != 1 || K <= 0 ||
      K % f0->block_elements != 0 || K % f1->block_elements != 0 ||
      K % f2->block_elements != 0 || ns[0] <= 0 || ns[1] <= 0 || ns[2] <= 0)
    return false;
  const char *sym = nullptr;
  if (f0->id == 10 && f1->id == 10 && f2->id == 0)
    sym = "hipep_native_kquant_mmvq_parts3_q2_k_q2_k_q4_k";
  else if (f0->id == 11 && f1->id == 11 && f2->id == 0)
    sym = "hipep_native_kquant_mmvq_parts3_q3_k_q3_k_q4_k";
  else if (f0->id == 0 && f1->id == 0 && f2->id == 2)
    sym = "hipep_native_kquant_mmvq_parts3_q4_k_q4_k_q6_k";
  else
    return false;

  const int64_t total_n = ns[0] + ns[1] + ns[2];
  const int64_t threads = (total_n <= 65536) ? 32 : 256;
  const int64_t tasks_per_block = threads / 32;
  const int64_t gx = (total_n + tasks_per_block - 1) / tasks_per_block;
  if (gx <= 0 || gx > 0x7fffffffLL)
    return false;

  out.reset();
  out.symbol = sym;
  out.block_x = static_cast<uint32_t>(threads);
  out.grid_x = static_cast<uint32_t>(gx);
  out.addI64(ns[0]);
  out.addI64(ns[1]);
  out.addI64(ns[2]);
  out.addI64(K);
  return true;
}

// Planner for `hip.kquant_matmul_q8_1_parts` (`total_rows == 1`, `parts` in {2,
// 3}):
//   parts == 2: (q8_activation, w0, w1, out1, out0, n0, n1, K)
//   parts == 3: (q8_activation, w0, w1, w2, out1, out2, out0, n0, n1, n2, K)
inline bool plan_kquant_matmul_q8_1_parts(const char *format_name,
                                          int64_t total_rows, const int64_t *ns,
                                          int32_t parts, int64_t K,
                                          KernelLaunchPlan &out,
                                          char (&symbol_storage)[64]) noexcept {
  const auto *fmt = kquant_format_by_name(format_name);
  if (!fmt || total_rows != 1 || !ns || (parts != 2 && parts != 3) || K <= 0 ||
      K % fmt->block_elements != 0)
    return false;
  int64_t total_n = 0;
  for (int32_t p = 0; p < parts; ++p) {
    if (ns[p] <= 0)
      return false;
    total_n += ns[p];
  }
  const int64_t threads = (total_n <= 65536) ? 32 : 256;
  const int64_t tasks_per_block = threads / 32;
  const int64_t gx = (total_n + tasks_per_block - 1) / tasks_per_block;
  if (gx <= 0 || gx > 0x7fffffffLL)
    return false;

  const bool use_r1 = (fmt->id == 0 || fmt->id == 1);
  format_kquant_symbol(symbol_storage,
                       parts == 2 ? "hipep_native_kquant_mmvq_parts2_"
                                  : "hipep_native_kquant_mmvq_parts3_",
                       fmt->name, use_r1);
  out.reset();
  out.symbol = symbol_storage;
  out.block_x = static_cast<uint32_t>(threads);
  out.grid_x = static_cast<uint32_t>(gx);
  for (int32_t p = 0; p < parts; ++p)
    out.addI64(ns[p]);
  out.addI64(K);
  return true;
}

// Planner for `hip.kquant_swiglu_q8_1`: (q8_activation, gate_weights,
// up_weights, output)
inline bool plan_kquant_swiglu_q8_1(const char *gate_format_name,
                                    const char *up_format_name,
                                    int64_t total_rows, int64_t N, int64_t K,
                                    int32_t glu_activation,
                                    KernelLaunchPlan &out,
                                    char (&symbol_storage)[64],
                                    bool q8_out = false) noexcept {
  const auto *gfmt = kquant_format_by_name(gate_format_name);
  const auto *ufmt = kquant_format_by_name(up_format_name);
  if (!gfmt || !ufmt || total_rows <= 0 || N <= 0 || K <= 0 ||
      K % gfmt->block_elements != 0 || K % ufmt->block_elements != 0 ||
      (q8_out && (N % 32 != 0 || gfmt->id != ufmt->id)))
    return false;

  const int64_t threads = (total_rows == 1 && N <= 65536) ? 32 : 256;
  const int64_t tasks_per_block = threads / 32;
  const int64_t task_count = total_rows * N;
  const int64_t gx = (task_count + tasks_per_block - 1) / tasks_per_block;
  if (gx <= 0 || gx > 0x7fffffffLL)
    return false;

  if (gfmt->id == ufmt->id) {
    const bool use_r1 = (total_rows == 1) && (gfmt->id == 0 || gfmt->id == 1);
    format_kquant_symbol(symbol_storage,
                         q8_out ? "hipep_native_kquant_swiglu_q8out_"
                                : "hipep_native_kquant_swiglu_",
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
  out.block_x = static_cast<uint32_t>(threads);
  out.grid_x = static_cast<uint32_t>(gx);
  out.addI64(N);
  out.addI64(K);
  out.addI64(task_count);
  out.addI32(glu_activation);
  if (q8_out)
    out.addI32(total_rows == 1 ? 1 : 0);
  return true;
}

inline bool kquant_mmq_reads_sums(int fmt_id) noexcept {
  return fmt_id == 0 || fmt_id == 1 || fmt_id == 4 || fmt_id == 5 ||
         fmt_id == 7 || fmt_id == 18;
}

inline bool kquant_mmq_has_j64(int fmt_id) noexcept {
  return fmt_id >= 0 && fmt_id <= 4;
}

// Planner for RDNA 3.5 (`gfx11*`) tiled `MMQ` (`M >= 9`, `<= 32 KiB` static
// LDS):
//   1. `packPlan`: `(q8_activation, mmq_scratch_out)`
//   2. `mmqPlan` : `(packed_weights, mmq_scratch_in, output)`
inline bool plan_kquant_mmq(const char *format_name, int64_t batch_count,
                            int64_t M, int64_t N, int64_t K,
                            KernelLaunchPlan &packPlan,
                            KernelLaunchPlan &mmqPlan,
                            uint64_t &mmqScratchBytes,
                            char (&symbol_storage)[64]) noexcept {
  const auto *fmt = kquant_format_by_name(format_name);
  if (!fmt || fmt->id == 19 || batch_count <= 0 || batch_count > 65535 ||
      M < 9 || M > 65535 || N <= 0 || K < 256 || K % fmt->block_elements != 0)
    return false;
  if (fmt->block_elements != 32 && K % 256 != 0)
    return false;
  if (N > 0x7fffffffLL || K > 0x7fffffffLL ||
      batch_count * M * N > 0x7fffffffLL)
    return false;

  const int64_t packed_vals = (K + 127) / 128 * 128;
  const int64_t half_count = packed_vals / 128;
  const int64_t pack_gy = (packed_vals + 511) / 512;
  if (pack_gy <= 0 || pack_gy > 65535 || M + 64 > 65535 ||
      batch_count * M * half_count * 36 > 0x7fffffffLL)
    return false;

  mmqScratchBytes =
      static_cast<uint64_t>(batch_count * M * half_count + 64) * 144ULL;

  packPlan.reset();
  packPlan.symbol = kquant_mmq_reads_sums(fmt->id)
                        ? "hipep_native_kquant_pack_mmq_q8_1_ds4"
                        : "hipep_native_kquant_pack_mmq_q8_1_d4";
  packPlan.block_x = 128;
  packPlan.grid_x = static_cast<uint32_t>(M + 64);
  packPlan.grid_y = static_cast<uint32_t>(pack_gy);
  packPlan.grid_z = static_cast<uint32_t>(batch_count);
  packPlan.addI64(M);
  packPlan.addI64(K);
  packPlan.addI64(K);
  packPlan.addI64(batch_count);

  const bool checked = (N % 64 != 0);
  int J = 32;
  const char *jsuf = "_j32";
  if (checked) {
    J = 32;
    jsuf = "_j32_chk";
  } else if (M <= 16) {
    J = 16;
    jsuf = "_j16";
  } else if (M > 32 && kquant_mmq_has_j64(fmt->id)) {
    J = 64;
    jsuf = "_j64";
  }

  constexpr int64_t kTileRows = 64; // tileThreads(fmt, J) == 128 -> 64 rows
  const int64_t gx = (N + kTileRows - 1) / kTileRows;
  const int64_t gy = (M + J - 1) / J;
  if (gx <= 0 || gx > 65535 || gy <= 0 || gy > 65535)
    return false;

  const int32_t qk = static_cast<int32_t>(fmt->block_elements);
  const int32_t row_blocks = static_cast<int32_t>(K / qk);
  const int32_t act_stride = static_cast<int32_t>(M * half_count * 36);
  const int32_t out_stride = static_cast<int32_t>(M * N);

  format_kquant_symbol(symbol_storage, "hipep_native_kquant_mmq_", fmt->name,
                       false, jsuf);
  mmqPlan.reset();
  mmqPlan.symbol = symbol_storage;
  mmqPlan.block_x = 32;
  mmqPlan.block_y = 4;
  mmqPlan.grid_x = static_cast<uint32_t>(gx);
  mmqPlan.grid_y = static_cast<uint32_t>(gy);
  mmqPlan.grid_z = static_cast<uint32_t>(batch_count);
  mmqPlan.addI32(static_cast<int32_t>(N));
  mmqPlan.addI32(static_cast<int32_t>(M));
  mmqPlan.addI32(row_blocks);
  mmqPlan.addI32(row_blocks);
  mmqPlan.addI32(act_stride);
  mmqPlan.addI32(out_stride);
  return true;
}

// Planner for RDNA 3.5 (`gfx11*`) fused SwiGLU tiled `MMQ` (`M >= 9`, same
// gate/up format, `N % 32 == 0`):
//   1. `packPlan`: `(q8_activation, mmq_scratch_out)`
//   2. `mmqPlan` : `(gate_weights, up_weights, mmq_scratch_in, output)`
inline bool
plan_kquant_swiglu_mmq(const char *gate_format_name, const char *up_format_name,
                       int64_t batch_count, int64_t M, int64_t N, int64_t K,
                       int32_t glu_activation, KernelLaunchPlan &packPlan,
                       KernelLaunchPlan &mmqPlan, uint64_t &mmqScratchBytes,
                       char (&symbol_storage)[64]) noexcept {
  const auto *gfmt = kquant_format_by_name(gate_format_name);
  const auto *ufmt = kquant_format_by_name(up_format_name);
  if (!gfmt || !ufmt || gfmt->id != ufmt->id || gfmt->id == 19 ||
      batch_count <= 0 || batch_count > 65535 || M < 9 || M > 65535 || N <= 0 ||
      N % 32 != 0 || K < 256 || K % gfmt->block_elements != 0)
    return false;
  if (gfmt->block_elements != 32 && K % 256 != 0)
    return false;
  if (N > 0x7fffffffLL || K > 0x7fffffffLL ||
      batch_count * M * N > 0x7fffffffLL)
    return false;

  uint64_t scratch = 0;
  char dummy[64]{};
  KernelLaunchPlan dummyMmq{};
  if (!plan_kquant_mmq(gate_format_name, batch_count, M, N, K, packPlan,
                       dummyMmq, scratch, dummy))
    return false;
  mmqScratchBytes = scratch;

  int J = 32;
  const char *jsuf = "_j32";
  if (M <= 16) {
    J = 16;
    jsuf = "_j16";
  } else if (M > 32 && kquant_mmq_has_j64(gfmt->id)) {
    J = 64;
    jsuf = "_j64";
  }

  constexpr int64_t kGluTileWeightRows = 32; // I / 2 == 64 / 2 == 32
  const int64_t gx = (N + kGluTileWeightRows - 1) / kGluTileWeightRows;
  const int64_t gy = (M + J - 1) / J;
  if (gx <= 0 || gx > 65535 || gy <= 0 || gy > 65535)
    return false;

  const int64_t packed_vals = (K + 127) / 128 * 128;
  const int64_t half_count = packed_vals / 128;
  const int32_t qk = static_cast<int32_t>(gfmt->block_elements);
  const int32_t row_blocks = static_cast<int32_t>(K / qk);
  const int32_t act_stride = static_cast<int32_t>(M * half_count * 36);
  const int32_t out_stride = static_cast<int32_t>(M * N);

  format_kquant_symbol(symbol_storage, "hipep_native_kquant_mmq_glu_",
                       gfmt->name, false, jsuf);
  mmqPlan.reset();
  mmqPlan.symbol = symbol_storage;
  mmqPlan.block_x = 32;
  mmqPlan.block_y = 4;
  mmqPlan.grid_x = static_cast<uint32_t>(gx);
  mmqPlan.grid_y = static_cast<uint32_t>(gy);
  mmqPlan.grid_z = static_cast<uint32_t>(batch_count);
  mmqPlan.addI32(static_cast<int32_t>(N));
  mmqPlan.addI32(static_cast<int32_t>(M));
  mmqPlan.addI32(row_blocks);
  mmqPlan.addI32(row_blocks);
  mmqPlan.addI32(act_stride);
  mmqPlan.addI32(out_stride);
  mmqPlan.addI32(glu_activation);
  return true;
}

struct KQuantMmqMoeScratchSizes {
  uint64_t routes_meta_bytes = 0;
  uint64_t tile_table_bytes = 0;
  uint64_t packed_act_bytes = 0;
};

// Planner for RDNA 3.5 (`gfx11*`) expert-sorted routed-MoE `MMQ` (`token_count
// >= 9`, `<= 32 KiB` static LDS):
//   1. `routesPlan` : `(expert_ids, routes_meta_out)`
//   2. `tilesPlan`  : `(routes_meta_in, tile_table_out)`
//   3. `packPlan`   : `(q8_activation, routes_meta_in, packed_act_out)`
//   4. `mmqPlan`    :
//      - dense: `(weights, packed_act_in, routes_meta_in, tile_table_in, out)`
//      - glu  : `(gate_w, up_w, packed_act_in, routes_meta_in, tile_table_in,
//                 out)`
inline bool plan_kquant_mmq_moe(
    const char *format_name, int64_t token_count, int64_t activation_routes,
    int64_t selected_experts, int64_t expert_count, int64_t N, int64_t K,
    bool is_glu, int32_t glu_activation, KernelLaunchPlan &routesPlan,
    KernelLaunchPlan &tilesPlan, KernelLaunchPlan &packPlan,
    KernelLaunchPlan &mmqPlan, KQuantMmqMoeScratchSizes &scratch,
    char (&symbol_storage)[64]) noexcept {
  const auto *fmt = kquant_format_by_name(format_name);
  if (!fmt || fmt->id == 19 || token_count < 9 || activation_routes <= 0 ||
      selected_experts <= 0 || selected_experts % activation_routes != 0 ||
      expert_count <= 0 || expert_count > 32767 || N <= 0 || K < 256 ||
      K % fmt->block_elements != 0)
    return false;
  if (fmt->block_elements != 32 && K % 256 != 0)
    return false;
  if (is_glu && (N % 32 != 0 || K % 256 != 0))
    return false;

  const int64_t rows = token_count * selected_experts;
  const int64_t packed_vals = (K + 127) / 128 * 128;
  const int64_t half_count = packed_vals / 128;
  const int64_t pack_gy = (packed_vals + 511) / 512;
  const int64_t qk = fmt->block_elements;
  if (rows <= 0 || rows + 64 > 65535 || pack_gy <= 0 || pack_gy > 65535 ||
      rows * N > 0x7fffffffLL || rows * half_count * 36 > 0x7fffffffLL ||
      expert_count * N * (K / qk) > 0x7fffffffLL)
    return false;

  const int64_t avg_rows =
      (rows + expert_count - 1) / expert_count < 9
          ? 9
          : (rows + expert_count - 1) / expert_count;
  const bool checked = (!is_glu && (N % 64 != 0));
  int J = 32;
  const char *jsuf = "_j32";
  if (checked) {
    J = 32;
    jsuf = "_j32_chk";
  } else if (avg_rows <= 16) {
    J = 16;
    jsuf = "_j16";
  } else if (avg_rows > 32 && kquant_mmq_has_j64(fmt->id)) {
    J = 64;
    jsuf = "_j64";
  }

  const int64_t tile_weight_rows = is_glu ? 32 : 64;
  const int64_t gx = (N + tile_weight_rows - 1) / tile_weight_rows;
  const int64_t column_tiles = (rows + J - 1) / J + expert_count;
  if (gx <= 0 || gx > 65535 || column_tiles <= 0 || column_tiles > 65535)
    return false;

  auto align64 = [](int64_t w) { return (w + 63) / 64 * 64; };
  const int64_t bounds_words = align64(expert_count + 1);
  const int64_t ids_dst_offset = bounds_words;
  const int64_t ids_dst_words = align64(rows + 64);
  const int64_t ids_src_offset = ids_dst_offset + ids_dst_words;
  const int64_t ids_src_words = align64(rows);
  const int64_t total_meta_words = ids_src_offset + ids_src_words;

  scratch.routes_meta_bytes =
      static_cast<uint64_t>(total_meta_words) * sizeof(int32_t);
  scratch.tile_table_bytes =
      static_cast<uint64_t>(align64(column_tiles)) * sizeof(int32_t);
  scratch.packed_act_bytes =
      static_cast<uint64_t>(rows * half_count + 64) * 144ULL;

  routesPlan.reset();
  routesPlan.symbol = "hipep_native_kquant_mmq_moe_routes";
  routesPlan.block_x = 32;
  routesPlan.grid_x = static_cast<uint32_t>(expert_count);
  routesPlan.addI32(static_cast<int32_t>(rows));
  routesPlan.addI32(static_cast<int32_t>(selected_experts));
  routesPlan.addI32(static_cast<int32_t>(activation_routes));
  routesPlan.addI32(static_cast<int32_t>(expert_count));
  routesPlan.addI32(static_cast<int32_t>(ids_dst_offset));
  routesPlan.addI32(static_cast<int32_t>(ids_src_offset));

  tilesPlan.reset();
  tilesPlan.symbol = "hipep_native_kquant_mmq_moe_tiles";
  tilesPlan.block_x = 1024;
  tilesPlan.grid_x = 1;
  tilesPlan.addI32(static_cast<int32_t>(expert_count));
  tilesPlan.addI32(static_cast<int32_t>(J));
  tilesPlan.addI32(static_cast<int32_t>(column_tiles));

  packPlan.reset();
  packPlan.symbol = kquant_mmq_reads_sums(fmt->id)
                        ? "hipep_native_kquant_pack_mmq_q8_1_routed_ds4"
                        : "hipep_native_kquant_pack_mmq_q8_1_routed_d4";
  packPlan.block_x = 128;
  packPlan.grid_x = static_cast<uint32_t>(rows + 64);
  packPlan.grid_y = static_cast<uint32_t>(pack_gy);
  packPlan.addI64(rows);
  packPlan.addI64(K);
  packPlan.addI64(K);
  packPlan.addI32(static_cast<int32_t>(ids_src_offset));

  const int32_t row_blocks = static_cast<int32_t>(K / qk);
  const int32_t weight_chan_stride = static_cast<int32_t>(N * (K / qk));
  format_kquant_symbol(symbol_storage,
                       is_glu ? "hipep_native_kquant_mmq_moe_glu_"
                              : "hipep_native_kquant_mmq_moe_",
                       fmt->name, false, jsuf);
  mmqPlan.reset();
  mmqPlan.symbol = symbol_storage;
  mmqPlan.block_x = 32;
  mmqPlan.block_y = 4;
  mmqPlan.grid_x = static_cast<uint32_t>(gx);
  mmqPlan.grid_y = static_cast<uint32_t>(column_tiles);
  mmqPlan.addI32(static_cast<int32_t>(N));
  mmqPlan.addI32(static_cast<int32_t>(rows));
  mmqPlan.addI32(row_blocks);
  mmqPlan.addI32(row_blocks);
  mmqPlan.addI32(static_cast<int32_t>(expert_count));
  mmqPlan.addI32(weight_chan_stride);
  mmqPlan.addI32(static_cast<int32_t>(ids_dst_offset));
  if (is_glu)
    mmqPlan.addI32(glu_activation);
  return true;
}

inline bool plan_kquant_moe_wsum_f32(int64_t token_count,
                                     int64_t selected_experts, int64_t N,
                                     KernelLaunchPlan &out,
                                     bool q8_out = false) noexcept {
  if (token_count <= 0 || token_count > 0x7fffffffLL || selected_experts <= 0 ||
      selected_experts > 0x7fffffffLL || N <= 0 || N > 0x7fffffffLL ||
      (q8_out && (token_count < 2 || N % 32 != 0)))
    return false;
  if (q8_out) {
    const int64_t total_blocks = token_count * (N / 32);
    const int64_t gx = (total_blocks + 3) / 4;
    if (gx <= 0 || gx > 65535)
      return false;
    out.reset();
    out.symbol = "hipep_native_kquant_moe_wsum_q8_1";
    out.block_x = 128;
    out.grid_x = static_cast<uint32_t>(gx);
    out.addI32(static_cast<int32_t>(token_count));
    out.addI32(static_cast<int32_t>(selected_experts));
    out.addI32(static_cast<int32_t>(N));
    return true;
  }
  const int64_t work = (N % 4 == 0) ? (token_count * (N / 4)) : (token_count * N);
  const int64_t gx = (work + 255) / 256;
  if (gx <= 0 || gx > 65535)
    return false;
  out.reset();
  out.symbol = "hipep_native_kquant_moe_wsum_f32";
  out.block_x = 256;
  out.grid_x = static_cast<uint32_t>(gx);
  out.addI32(static_cast<int32_t>(token_count));
  out.addI32(static_cast<int32_t>(selected_experts));
  out.addI32(static_cast<int32_t>(N));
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
    KernelLaunchPlan &out, char (&symbol_storage)[64],
    bool q8_out = false) noexcept {
  const auto *fmt = kquant_format_by_name(format_name);
  if (!fmt || token_count <= 0 || activation_routes <= 0 ||
      selected_experts <= 0 || expert_count <= 0 || N <= 0 || K <= 0 ||
      K % fmt->block_elements != 0 || (q8_out && (N % 32 != 0)))
    return false;
  const int64_t total_act_rows = token_count * activation_routes;
  const int64_t total_out_rows = token_count * selected_experts;
  const int64_t task_count = total_out_rows * N;
  const int lanes = select_routed_mmvq_lanes(K);
  const int eff_lanes = lanes ? lanes : 32;
  const int64_t threads = lanes == 16 ? 64 : (lanes == 8 ? 128 : 32);
  const int64_t tasks_per_block = threads / eff_lanes;
  const int64_t gx = (task_count + tasks_per_block - 1) / tasks_per_block;
  if (gx <= 0 || gx > 0x7fffffffLL)
    return false;
  const bool use_r1 = (total_act_rows == 1) && (fmt->id == 0 || fmt->id == 1);
  const char *lsuf = lanes == 16 ? "_l16" : (lanes == 8 ? "_l8" : "");
  format_kquant_symbol(symbol_storage,
                       q8_out ? "hipep_native_kquant_mmid_q8out_"
                              : "hipep_native_kquant_mul_mat_id_q8_1_",
                       fmt->name, use_r1, lsuf);
  out.reset();
  out.symbol = symbol_storage;
  out.block_x = static_cast<uint32_t>(threads);
  out.grid_x = static_cast<uint32_t>(gx);
  out.addI64(activation_routes);
  out.addI64(selected_experts);
  out.addI64(expert_count);
  out.addI64(N);
  out.addI64(K);
  out.addI64(task_count);
  if (q8_out)
    out.addI32(total_out_rows == 1 ? 1 : 0);
  return true;
}

inline bool plan_kquant_mul_mat_id_swiglu_q8_1(
    const char *format_name, int64_t token_count, int64_t activation_routes,
    int64_t selected_experts, int64_t expert_count, int64_t N, int64_t K,
    float alpha, float beta, float limit, int32_t gelu, KernelLaunchPlan &out,
    char (&symbol_storage)[64], bool q8_out = false) noexcept {
  const auto *fmt = kquant_format_by_name(format_name);
  if (!fmt || token_count <= 0 || activation_routes <= 0 ||
      selected_experts <= 0 || expert_count <= 0 || N <= 0 || K <= 0 ||
      K % fmt->block_elements != 0 || (q8_out && (N % 32 != 0)))
    return false;
  const int64_t total_act_rows = token_count * activation_routes;
  const int64_t total_out_rows = token_count * selected_experts;
  const int64_t task_count = total_out_rows * N;
  const int lanes = select_routed_mmvq_lanes(K);
  const int eff_lanes = lanes ? lanes : 32;
  const int64_t threads = lanes == 16 ? 64 : (lanes == 8 ? 128 : 32);
  const int64_t tasks_per_block = threads / eff_lanes;
  const int64_t gx = (task_count + tasks_per_block - 1) / tasks_per_block;
  if (gx <= 0 || gx > 0x7fffffffLL)
    return false;
  const bool use_r1 = (total_act_rows == 1) && (fmt->id == 0 || fmt->id == 1);
  const char *lsuf = lanes == 16 ? "_l16" : (lanes == 8 ? "_l8" : "");
  format_kquant_symbol(symbol_storage,
                       q8_out ? "hipep_native_kquant_mmid_swiglu_q8out_"
                              : "hipep_native_kquant_mul_mat_id_swiglu_q8_1_",
                       fmt->name, use_r1, lsuf);
  out.reset();
  out.symbol = symbol_storage;
  out.block_x = static_cast<uint32_t>(threads);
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
  if (q8_out)
    out.addI32(total_out_rows == 1 ? 1 : 0);
  return true;
}

inline bool
plan_kquant_mul_mat_id_wsum_q8_1(const char *format_name, int64_t token_count,
                                 int64_t selected_experts, int64_t expert_count,
                                 int64_t N, int64_t K, KernelLaunchPlan &out,
                                 char (&symbol_storage)[64],
                                 bool q8_out = false) noexcept {
  const auto *fmt = kquant_format_by_name(format_name);
  if (!fmt || token_count <= 0 || selected_experts <= 0 || expert_count <= 0 ||
      N <= 0 || K <= 0 || K % fmt->block_elements != 0 ||
      (q8_out && (N % 32 != 0)))
    return false;
  const int64_t total_act_rows = token_count * selected_experts;
  const int64_t task_count = token_count * N;
  const int64_t groups = K / 32;
  const int lanes =
      (selected_experts > 1 && groups <= 96) ? 8 : select_routed_mmvq_lanes(K);
  const int eff_lanes = lanes ? lanes : 32;
  const int64_t threads = lanes == 8 ? 128 : (lanes == 16 ? 64 : 32);
  const int64_t tasks_per_block = threads / eff_lanes;
  const int64_t gx = (task_count + tasks_per_block - 1) / tasks_per_block;
  if (gx <= 0 || gx > 0x7fffffffLL)
    return false;
  const bool use_r1 = (total_act_rows == 1) && (fmt->id == 0 || fmt->id == 1);
  const char *lsuf = lanes == 16 ? "_l16" : (lanes == 8 ? "_l8" : "");
  format_kquant_symbol(symbol_storage,
                       q8_out ? "hipep_native_kquant_mmid_wsum_q8out_"
                              : "hipep_native_kquant_mul_mat_id_wsum_q8_1_",
                       fmt->name, use_r1, lsuf);
  out.reset();
  out.symbol = symbol_storage;
  out.block_x = static_cast<uint32_t>(threads);
  out.grid_x = static_cast<uint32_t>(gx);
  out.addI64(selected_experts);
  out.addI64(expert_count);
  out.addI64(N);
  out.addI64(K);
  out.addI64(task_count);
  if (q8_out)
    out.addI32(token_count == 1 ? 1 : 0);
  return true;
}

// Planner for `hip.row_program`
// Buffer ABI (17 pointers):
//   (r0, r1, r2, r3, v0..v7, code_buf, sec0, sec1, sec2, primary_out)
inline bool plan_row_program(int64_t rows_count, int64_t K,
                             int32_t instructions, int32_t row_count,
                             int32_t vector_count, int32_t registers,
                             int32_t output_count, int32_t scalar_vectors,
                             int32_t primary_slot,
                             KernelLaunchPlan &out) noexcept {
  if (rows_count <= 0 || rows_count > 0x7fffffffLL || K <= 0 || K % 32 != 0 ||
      instructions <= 0 || instructions > 64 || row_count < 0 ||
      row_count > 4 || vector_count < 0 || vector_count > 8 || registers <= 0 ||
      registers > 8 || output_count <= 0 || output_count > 4 ||
      primary_slot < 0 || primary_slot >= output_count)
    return false;
  int per_thread = 0;
  const int kPerThreadCands[6] = {1, 2, 3, 4, 6, 8};
  for (int cand : kPerThreadCands) {
    if (per_thread == 0 && (K + cand - 1) / cand <= 1024)
      per_thread = cand;
  }
  if (per_thread == 0)
    per_thread = 8;
  const int64_t columns = (K + per_thread - 1) / per_thread;
  if (columns > 1024)
    return false;
  const int32_t threads = static_cast<int32_t>((columns + 31) / 32 * 32);
  const bool r4 = registers <= 4;
  const char *sym = nullptr;
  switch (per_thread) {
  case 1:
    sym = r4 ? "hipep_native_row_program_p1_r4"
             : "hipep_native_row_program_p1_r8";
    break;
  case 2:
    sym = r4 ? "hipep_native_row_program_p2_r4"
             : "hipep_native_row_program_p2_r8";
    break;
  case 3:
    sym = r4 ? "hipep_native_row_program_p3_r4"
             : "hipep_native_row_program_p3_r8";
    break;
  case 4:
    sym = r4 ? "hipep_native_row_program_p4_r4"
             : "hipep_native_row_program_p4_r8";
    break;
  case 6:
    sym = r4 ? "hipep_native_row_program_p6_r4"
             : "hipep_native_row_program_p6_r8";
    break;
  default:
    sym = r4 ? "hipep_native_row_program_p8_r4"
             : "hipep_native_row_program_p8_r8";
    break;
  }
  out.reset();
  out.symbol = sym;
  out.block_x = static_cast<uint32_t>(threads);
  out.grid_x = static_cast<uint32_t>(rows_count);
  out.addI64(K);
  out.addI32(instructions);
  out.addI32(row_count);
  out.addI32(vector_count);
  out.addI32(scalar_vectors);
  out.addI32(rows_count == 1 ? 1 : 0);
  out.addI32(primary_slot);
  return true;
}

// Planner for `hip.token_major_gqa`
// Buffer ABI:
//   without written_rows: (query, key_cache, value_cache, mask, output)
//   with written_rows   : (query, key_cache, value_cache, mask, written_rows,
//   output)
inline bool plan_token_major_gqa(int64_t batch_count, int64_t query_tokens,
                                 int64_t query_heads, int64_t kv_heads,
                                 int64_t cache_capacity, int64_t head_dim,
                                 int64_t mask_batch_count,
                                 bool has_written_rows,
                                 int64_t written_row_count, float scale,
                                 KernelLaunchPlan &out,
                                 bool q8_out = false) noexcept {
  if (batch_count <= 0 || query_tokens <= 0 || query_heads <= 0 ||
      kv_heads <= 0 || query_heads % kv_heads != 0 || cache_capacity <= 0 ||
      (mask_batch_count != 1 && mask_batch_count != batch_count) ||
      batch_count > 65535 || query_tokens > 65535 || query_heads > 65535 ||
      (q8_out && head_dim % 32 != 0))
    return false;

  const char *sym = nullptr;
  switch (head_dim) {
  case 64:
    sym = q8_out ? (has_written_rows ? "hipep_native_token_major_gqa_rows_q8_d64"
                                     : "hipep_native_token_major_gqa_q8_d64")
                 : (has_written_rows ? "hipep_native_token_major_gqa_rows_d64"
                                     : "hipep_native_token_major_gqa_d64");
    break;
  case 80:
    if (q8_out)
      return false;
    sym = has_written_rows ? "hipep_native_token_major_gqa_rows_d80"
                           : "hipep_native_token_major_gqa_d80";
    break;
  case 96:
    sym = q8_out ? (has_written_rows ? "hipep_native_token_major_gqa_rows_q8_d96"
                                     : "hipep_native_token_major_gqa_q8_d96")
                 : (has_written_rows ? "hipep_native_token_major_gqa_rows_d96"
                                     : "hipep_native_token_major_gqa_d96");
    break;
  case 112:
    if (q8_out)
      return false;
    sym = has_written_rows ? "hipep_native_token_major_gqa_rows_d112"
                           : "hipep_native_token_major_gqa_d112";
    break;
  case 128:
    sym = q8_out
              ? (has_written_rows ? "hipep_native_token_major_gqa_rows_q8_d128"
                                  : "hipep_native_token_major_gqa_q8_d128")
              : (has_written_rows ? "hipep_native_token_major_gqa_rows_d128"
                                  : "hipep_native_token_major_gqa_d128");
    break;
  case 256:
    sym = q8_out
              ? (has_written_rows ? "hipep_native_token_major_gqa_rows_q8_d256"
                                  : "hipep_native_token_major_gqa_q8_d256")
              : (has_written_rows ? "hipep_native_token_major_gqa_rows_d256"
                                  : "hipep_native_token_major_gqa_d256");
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
  if (q8_out)
    out.addI32((batch_count * query_tokens == 1) ? 1 : 0);
  return true;
}

// Single-dispatch fused attention-prep planner:
//   has_rope == true :
//     (q, k, v, q_gamma, k_gamma, cos_cache, sin_cache, k_idxs, v_idxs,
//      key_cache[in-place], value_cache[in-place], q_out)
//   has_rope == false :
//     (q, k, v, q_gamma, k_gamma, k_idxs, v_idxs, key_cache[in-place],
//      value_cache[in-place], q_out)
inline bool plan_qk_norm_rope_kv_scatter(
    int64_t batch_tokens, int64_t q_heads, int64_t kv_heads,
    int64_t cache_capacity, int64_t head_dim, bool has_rope,
    int64_t rotary_dim, float q_eps, float k_eps,
    KernelLaunchPlan &out) noexcept {
  if (batch_tokens <= 0 || batch_tokens > 65535 || q_heads <= 0 ||
      kv_heads <= 0 || cache_capacity <= 0 || cache_capacity > 0x7fffffffLL)
    return false;
  const int64_t total_tasks = q_heads + 2 * kv_heads;
  if (total_tasks <= 0 || total_tasks > 65535)
    return false;
  if (has_rope && (rotary_dim < 2 || rotary_dim % 2 != 0 ||
                   rotary_dim > head_dim))
    return false;

  const char *sym = nullptr;
  switch (head_dim) {
  case 64:
    sym = has_rope ? "hipep_native_qk_norm_rope_kv_scatter_d64"
                   : "hipep_native_qk_norm_norope_kv_scatter_d64";
    break;
  case 96:
    sym = has_rope ? "hipep_native_qk_norm_rope_kv_scatter_d96"
                   : "hipep_native_qk_norm_norope_kv_scatter_d96";
    break;
  case 128:
    sym = has_rope ? "hipep_native_qk_norm_rope_kv_scatter_d128"
                   : "hipep_native_qk_norm_norope_kv_scatter_d128";
    break;
  case 256:
    sym = has_rope ? "hipep_native_qk_norm_rope_kv_scatter_d256"
                   : "hipep_native_qk_norm_norope_kv_scatter_d256";
    break;
  default:
    return false;
  }

  out.reset();
  out.symbol = sym;
  out.block_x = 32;
  out.grid_x = static_cast<uint32_t>(total_tasks);
  out.grid_y = static_cast<uint32_t>(batch_tokens);
  out.addI32(static_cast<int32_t>(batch_tokens));
  out.addI32(static_cast<int32_t>(q_heads));
  out.addI32(static_cast<int32_t>(kv_heads));
  out.addI32(static_cast<int32_t>(cache_capacity));
  if (has_rope)
    out.addI32(static_cast<int32_t>(rotary_dim));
  out.addF32(q_eps);
  out.addF32(k_eps);
  return true;
}

// Single-dispatch fused planner for `hip.moe_route`:
//   without bias: (logits, sec_weights, out_ids)
//   with bias   : (logits, bias, sec_weights, out_ids)
inline bool plan_moe_route_fused(int64_t row_count, int64_t expert_count,
                                 int64_t selected_count, int32_t gate_mode,
                                 bool has_bias, float denominator_floor,
                                 bool delayed_softmax, float scale,
                                 bool additive_floor,
                                 KernelLaunchPlan &out) noexcept {
  if (row_count <= 0 || row_count > 0x7fffffffLL || expert_count <= 0 ||
      expert_count > 512 || selected_count <= 0 || selected_count > 32 ||
      selected_count > expert_count || gate_mode < 0 || gate_mode > 2 ||
      (gate_mode == 1) != has_bias)
    return false;
  const int32_t flags = (additive_floor ? 1 : 0) | (delayed_softmax ? 2 : 0);
  out.reset();
  out.block_x = 32;
  out.grid_x = static_cast<uint32_t>(row_count);
  if (gate_mode == 1) {
    out.symbol = "hipep_native_moe_route_sigmoid_fused";
    out.addI32(static_cast<int32_t>(expert_count));
    out.addI32(static_cast<int32_t>(selected_count));
    out.addF32(denominator_floor);
    out.addF32(scale);
    out.addI32(flags);
  } else {
    out.symbol = "hipep_native_moe_route_fused";
    out.addI32(static_cast<int32_t>(expert_count));
    out.addI32(static_cast<int32_t>(selected_count));
    out.addI32((gate_mode == 0) ? 1 : 0);
    out.addF32(denominator_floor);
    out.addF32(scale);
    out.addI32(flags);
  }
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
  const int32_t flags = (additive_floor ? 1 : 0) | (delayed_softmax ? 2 : 0);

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
                                 KernelLaunchPlan &out, bool is_inplace = false,
                                 bool f32_to_f16 = false) noexcept {
  if (total_data_elems <= 0 || num_slices < 0 || slice_size <= 0 || K < 1 ||
      K > 4 || !strides_k || !dims_k)
    return false;
  if (f32_to_f16 && elem_bytes != 2)
    return false;
  const char *sym = nullptr;
  if (f32_to_f16) {
    sym = "hipep_native_scatter_nd_none_f32_to_f16";
  } else {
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
  }
  const int64_t upd_total = num_slices * slice_size;
  const int64_t launch_elems =
      is_inplace
          ? (upd_total > 0 ? upd_total : 1)
          : (total_data_elems > upd_total ? total_data_elems : upd_total);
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

// Helper: host-side fast unsigned 31-bit reciprocal (mul-high + shift).
inline void make_fast_div_u32(int64_t denom, uint32_t &mul,
                              uint32_t &shr) noexcept {
  const uint32_t d = static_cast<uint32_t>(denom < 1 ? 1 : denom);
  mul = 0u;
  shr = 0u;
  uint32_t l = 0;
  while (l < 31 && (1u << l) < d)
    ++l;
  if ((1u << l) == d) {
    shr = l;
    return;
  }
  const uint32_t p = 31u + l;
  mul = static_cast<uint32_t>(((1ull << p) + d - 1ull) / d);
  shr = p - 32u;
}

// Planner for `grid_sample_kernel.hip` (`hip.grid_sample`, 2D spatial).
// Buffer ABI: (input [N,C,inH,inW], grid [N,outH,outW,2], output [N,C,outH,outW]).
inline bool plan_grid_sample(int64_t n, int64_t c, int64_t in_h, int64_t in_w,
                             int64_t out_h, int64_t out_w, int mode,
                             int padding_mode, int align_corners, int hip_dtype,
                             KernelLaunchPlan &out) noexcept {
  if (n <= 0 || c <= 0 || in_h <= 0 || in_w <= 0 || out_h <= 0 || out_w <= 0)
    return false;
  if ((mode != 0 && mode != 1) || padding_mode < 0 || padding_mode > 2)
    return false;
  const int dtype_idx = (hip_dtype == HIP_DTYPE_FLOAT16)    ? 0
                        : (hip_dtype == HIP_DTYPE_BFLOAT16) ? 1
                        : (hip_dtype == HIP_DTYPE_FLOAT32)  ? 2
                                                            : -1;
  if (dtype_idx < 0)
    return false;

  static constexpr const char *kSyms[3][2][3] = {
      {{"hipep_native_grid_sample_nearest_zeros_f16",
        "hipep_native_grid_sample_nearest_border_f16",
        "hipep_native_grid_sample_nearest_reflection_f16"},
       {"hipep_native_grid_sample_bilinear_zeros_f16",
        "hipep_native_grid_sample_bilinear_border_f16",
        "hipep_native_grid_sample_bilinear_reflection_f16"}},
      {{"hipep_native_grid_sample_nearest_zeros_bf16",
        "hipep_native_grid_sample_nearest_border_bf16",
        "hipep_native_grid_sample_nearest_reflection_bf16"},
       {"hipep_native_grid_sample_bilinear_zeros_bf16",
        "hipep_native_grid_sample_bilinear_border_bf16",
        "hipep_native_grid_sample_bilinear_reflection_bf16"}},
      {{"hipep_native_grid_sample_nearest_zeros_f32",
        "hipep_native_grid_sample_nearest_border_f32",
        "hipep_native_grid_sample_nearest_reflection_f32"},
       {"hipep_native_grid_sample_bilinear_zeros_f32",
        "hipep_native_grid_sample_bilinear_border_f32",
        "hipep_native_grid_sample_bilinear_reflection_f32"}},
  };

  constexpr int64_t kMinThreads = 32768;
  const int64_t pixels = n * out_h * out_w;
  int64_t groups = (kMinThreads + pixels - 1) / pixels;
  if (groups > c)
    groups = c;
  const int64_t c_per_group = (c + groups - 1) / groups;
  groups = (c + c_per_group - 1) / c_per_group;
  const int64_t threads = pixels * groups;
  const int64_t gx = (threads + 255) / 256;
  if (gx <= 0 || gx > 0x7fffffffLL)
    return false;

  out.reset();
  out.symbol = kSyms[dtype_idx][mode][padding_mode];
  out.block_x = 256;
  out.grid_x = static_cast<uint32_t>(gx);
  out.addI64(c);
  out.addI64(in_h);
  out.addI64(in_w);
  out.addI64(out_h);
  out.addI64(out_w);
  out.addI32(align_corners ? 1 : 0);
  out.addI64(pixels);
  out.addI64(c_per_group);
  out.addI64(threads);
  return true;
}

// Planner for `group_norm_kernel.hip` (`hip.group_norm`).
// Buffer ABI:
//   has_residual == false: (x, scale, bias, y)
//   has_residual == true:  (x, scale, bias, residual, y)
inline bool plan_group_norm(int64_t n, int64_t c, int64_t spatial,
                            int64_t groups, int channels_last, int activation,
                            float alpha, float epsilon, int hip_dtype,
                            bool has_residual, size_t min_align_bytes,
                            KernelLaunchPlan &out) noexcept {
  if (n <= 0 || c <= 0 || spatial <= 0 || groups <= 0 || c % groups != 0 ||
      (channels_last != 0 && channels_last != 1) ||
      activation < HIP_GROUP_NORM_ACT_NONE ||
      activation > HIP_GROUP_NORM_ACT_LEAKY_RELU)
    return false;
  if (n * groups > 0x7fffffffLL)
    return false;

  const int dtype_idx = (hip_dtype == HIP_DTYPE_FLOAT16)    ? 0
                        : (hip_dtype == HIP_DTYPE_BFLOAT16) ? 1
                        : (hip_dtype == HIP_DTYPE_FLOAT32)  ? 2
                                                            : -1;
  if (dtype_idx < 0)
    return false;
  const int elem_bytes = (dtype_idx == 2) ? 4 : 2;
  const int vec = 16 / elem_bytes;
  const int64_t cpg = c / groups;
  const int64_t group_size = cpg * spatial;

  static constexpr const char *kRowSyms[2][3][7] = {
      {{"hipep_native_group_norm_row_f16_b64_c1",
        "hipep_native_group_norm_row_f16_b128_c1",
        "hipep_native_group_norm_row_f16_b256_c1",
        "hipep_native_group_norm_row_f16_b512_c1",
        "hipep_native_group_norm_row_f16_b512_c2",
        "hipep_native_group_norm_row_f16_b512_c4",
        "hipep_native_group_norm_row_f16_b512_c8"},
       {"hipep_native_group_norm_row_bf16_b64_c1",
        "hipep_native_group_norm_row_bf16_b128_c1",
        "hipep_native_group_norm_row_bf16_b256_c1",
        "hipep_native_group_norm_row_bf16_b512_c1",
        "hipep_native_group_norm_row_bf16_b512_c2",
        "hipep_native_group_norm_row_bf16_b512_c4",
        "hipep_native_group_norm_row_bf16_b512_c8"},
       {"hipep_native_group_norm_row_f32_b64_c1",
        "hipep_native_group_norm_row_f32_b128_c1",
        "hipep_native_group_norm_row_f32_b256_c1",
        "hipep_native_group_norm_row_f32_b512_c1",
        "hipep_native_group_norm_row_f32_b512_c2",
        "hipep_native_group_norm_row_f32_b512_c4",
        "hipep_native_group_norm_row_f32_b512_c8"}},
      {{"hipep_native_group_norm_row_res_f16_b64_c1",
        "hipep_native_group_norm_row_res_f16_b128_c1",
        "hipep_native_group_norm_row_res_f16_b256_c1",
        "hipep_native_group_norm_row_res_f16_b512_c1",
        "hipep_native_group_norm_row_res_f16_b512_c2",
        "hipep_native_group_norm_row_res_f16_b512_c4",
        "hipep_native_group_norm_row_res_f16_b512_c8"},
       {"hipep_native_group_norm_row_res_bf16_b64_c1",
        "hipep_native_group_norm_row_res_bf16_b128_c1",
        "hipep_native_group_norm_row_res_bf16_b256_c1",
        "hipep_native_group_norm_row_res_bf16_b512_c1",
        "hipep_native_group_norm_row_res_bf16_b512_c2",
        "hipep_native_group_norm_row_res_bf16_b512_c4",
        "hipep_native_group_norm_row_res_bf16_b512_c8"},
       {"hipep_native_group_norm_row_res_f32_b64_c1",
        "hipep_native_group_norm_row_res_f32_b128_c1",
        "hipep_native_group_norm_row_res_f32_b256_c1",
        "hipep_native_group_norm_row_res_f32_b512_c1",
        "hipep_native_group_norm_row_res_f32_b512_c2",
        "hipep_native_group_norm_row_res_f32_b512_c4",
        "hipep_native_group_norm_row_res_f32_b512_c8"}},
  };
  static constexpr const char *kFusedSyms[2][3] = {
      {"hipep_native_group_norm_fused_f16",
       "hipep_native_group_norm_fused_bf16",
       "hipep_native_group_norm_fused_f32"},
      {"hipep_native_group_norm_fused_res_f16",
       "hipep_native_group_norm_fused_res_bf16",
       "hipep_native_group_norm_fused_res_f32"},
  };

  out.reset();
  out.grid_x = static_cast<uint32_t>(n * groups);
  const int res_idx = has_residual ? 1 : 0;

  if (channels_last == 0 && min_align_bytes >= 16 && spatial % vec == 0 &&
      group_size <= INT32_MAX && spatial <= INT32_MAX && cpg <= INT32_MAX) {
    const int64_t vectors = group_size / vec;
    if (vectors <= 512 * 8) {
      int tpb = 64;
      while (tpb < 512 && tpb < vectors)
        tpb *= 2;
      int chunks = 1;
      while (int64_t(tpb) * chunks < vectors)
        chunks *= 2;
      int rung = -1;
      if (tpb == 64 && chunks == 1)
        rung = 0;
      else if (tpb == 128 && chunks == 1)
        rung = 1;
      else if (tpb == 256 && chunks == 1)
        rung = 2;
      else if (tpb == 512 && chunks == 1)
        rung = 3;
      else if (tpb == 512 && chunks == 2)
        rung = 4;
      else if (tpb == 512 && chunks == 4)
        rung = 5;
      else if (tpb == 512 && chunks == 8)
        rung = 6;
      if (rung >= 0) {
        out.symbol = kRowSyms[res_idx][dtype_idx][rung];
        out.block_x = static_cast<uint32_t>(tpb);
        out.addI32(static_cast<int32_t>(group_size));
        out.addI32(static_cast<int32_t>(spatial));
        out.addI64(groups);
        out.addI32(static_cast<int32_t>(cpg));
        out.addF32(epsilon);
        out.addI32(activation);
        out.addF32(alpha);
        return true;
      }
    }
  }

  out.symbol = kFusedSyms[res_idx][dtype_idx];
  out.block_x = 256;
  out.addI64(c);
  out.addI64(spatial);
  out.addI64(groups);
  out.addI32(channels_last);
  out.addF32(epsilon);
  out.addI32(activation);
  out.addF32(alpha);
  return true;
}

// Planner for `multi_head_attention_kernel.hip` (`hip.multi_head_attention`,
// fp16 non-causal BSND / BNSD-KV flash prefill).
// Buffer ABI: (Q [B,sq,N,d], K, V, O [B,sq,N,d]).
// `kv_bnsd == 0` -> K/V [B,skv,N,d]; `kv_bnsd == 1` -> K/V [B,N,skv,d].
inline bool plan_multi_head_attention_bsnd(int B, int N, int sq, int skv, int d,
                                           float scale, int kv_bnsd,
                                           size_t min_align_bytes,
                                           KernelLaunchPlan &out) noexcept {
  if (B <= 0 || N <= 0 || sq <= 0 || skv <= 0 || d <= 0 || d > 160 ||
      d % 8 != 0 || !(scale > 0.0f) || min_align_bytes < 16 ||
      (kv_bnsd != 0 && kv_bnsd != 1))
    return false;

  const int d_pad = ((d + 15) / 16) * 16;
  const bool short_keys = skv <= 128;
  uint32_t nw = 4;
  const char *sym = nullptr;
  if (d_pad <= 16)
    sym = short_keys ? "hipep_native_mha_bsnd_d16_bkv32_f16"
                     : "hipep_native_mha_bsnd_d16_bkv64_f16";
  else if (d_pad <= 32)
    sym = short_keys ? "hipep_native_mha_bsnd_d32_bkv32_f16"
                     : "hipep_native_mha_bsnd_d32_bkv64_f16";
  else if (d_pad <= 48)
    sym = short_keys ? "hipep_native_mha_bsnd_d48_bkv32_f16"
                     : "hipep_native_mha_bsnd_d48_bkv64_f16";
  else if (d_pad <= 64)
    sym = short_keys ? "hipep_native_mha_bsnd_d64_bkv32_f16"
                     : "hipep_native_mha_bsnd_d64_bkv64_f16";
  else if (d_pad <= 80)
    sym = "hipep_native_mha_bsnd_d80_bkv32_f16";
  else if (d_pad <= 96)
    sym = "hipep_native_mha_bsnd_d96_bkv32_f16";
  else if (d_pad <= 128)
    sym = "hipep_native_mha_bsnd_d128_bkv32_f16";
  else {
    sym = "hipep_native_mha_bsnd_d160_bkv32_f16";
    nw = 8;
  }

  constexpr float kLog2eF = 1.4426950408889634f;
  out.reset();
  out.symbol = sym;
  out.block_x = nw * 32u;
  out.grid_x = static_cast<uint32_t>((sq + static_cast<int>(nw) * 16 - 1) /
                                     (static_cast<int>(nw) * 16));
  out.grid_y = static_cast<uint32_t>(N);
  out.grid_z = static_cast<uint32_t>(B);
  out.addI32(N);
  out.addI32(sq);
  out.addI32(skv);
  out.addI32(d);
  out.addF32(scale * kLog2eF);
  out.addI32(kv_bnsd);
  return true;
}

inline bool plan_mha_add_bias(int64_t rows, int hidden,
                              KernelLaunchPlan &out) noexcept {
  if (rows <= 0 || hidden <= 0)
    return false;
  const int64_t total = rows * hidden;
  int64_t blocks = (total + 255) / 256;
  if (blocks > 65535)
    blocks = 65535;
  out.reset();
  out.symbol = "hipep_native_mha_add_bias_f16";
  out.block_x = 256;
  out.grid_x = static_cast<uint32_t>(blocks);
  out.addI64(total);
  out.addI32(hidden);
  return true;
}

// Planner for `conv_kernel.hip` (`hip.conv` fallback for non-outlined convs:
// 1D/2D/3D grouped/depthwise/direct f16/bf16/f32 + rank-2 i32).
// Buffer ABI: has_bias ? (x, w, bias, y) : (x, w, y).
inline bool plan_conv(int hip_dtype, int spatial_rank, int64_t N, int64_t Cin,
                      int64_t Cout, int64_t in_d0, int64_t in_d1, int64_t in_d2,
                      int64_t out_d0, int64_t out_d1, int64_t out_d2,
                      int64_t k0, int64_t k1, int64_t k2, int64_t s0,
                      int64_t s1, int64_t s2, int64_t p0, int64_t p1,
                      int64_t p2, int64_t dil0, int64_t dil1, int64_t dil2,
                      int64_t group, bool has_bias,
                      KernelLaunchPlan &out) noexcept {
  if (spatial_rank < 1 || spatial_rank > 3 || N <= 0 || Cin <= 0 || Cout <= 0 ||
      group < 1 || Cin % group != 0 || Cout % group != 0)
    return false;
  if (in_d0 <= 0 || in_d1 <= 0 || in_d2 <= 0 || out_d0 <= 0 || out_d1 <= 0 ||
      out_d2 <= 0 || k0 < 1 || k1 < 1 || k2 < 1 || s0 < 1 || s1 < 1 ||
      s2 < 1 || dil0 < 1 || dil1 < 1 || dil2 < 1)
    return false;

  if (hip_dtype == HIP_DTYPE_INT32) {
    if (spatial_rank != 2 || in_d2 != 1 || out_d2 != 1 || k2 != 1 || s2 != 1 ||
        dil2 != 1 || p2 != 0)
      return false;
    const int64_t total = N * Cout * out_d0 * out_d1;
    int64_t gx = (total + 255) / 256;
    if (gx > 65535)
      gx = 65535;
    out.reset();
    out.symbol =
        has_bias ? "hipep_native_conv_i32_nchw_bias" : "hipep_native_conv_i32_nchw";
    out.block_x = 256;
    out.grid_x = static_cast<uint32_t>(gx);
    out.addI64(N);
    out.addI64(Cin);
    out.addI64(Cout);
    out.addI64(in_d0);
    out.addI64(in_d1);
    out.addI64(out_d0);
    out.addI64(out_d1);
    out.addI64(k0);
    out.addI64(k1);
    out.addI64(s0);
    out.addI64(s1);
    out.addI64(p0);
    out.addI64(p1);
    out.addI64(dil0);
    out.addI64(dil1);
    out.addI64(group);
    return true;
  }

  const int dtype_idx = (hip_dtype == HIP_DTYPE_FLOAT16)    ? 0
                        : (hip_dtype == HIP_DTYPE_BFLOAT16) ? 1
                        : (hip_dtype == HIP_DTYPE_FLOAT32)  ? 2
                                                            : -1;
  if (dtype_idx < 0)
    return false;

  const int64_t cin_per_g = Cin / group;
  const int64_t m_per_g = Cout / group;
  const int64_t kvol = k0 * k1 * k2;
  const int64_t nout = out_d0 * out_d1 * out_d2;
  const int64_t total_out = N * Cout * nout;
  if (total_out <= 0 || nout >= (1ll << 31) || cin_per_g * kvol >= (1ll << 31))
    return false;

  static constexpr const char *kDirectSyms[2][3] = {
      {"hipep_native_conv_direct_f16", "hipep_native_conv_direct_bf16",
       "hipep_native_conv_direct_f32"},
      {"hipep_native_conv_direct_bias_f16",
       "hipep_native_conv_direct_bias_bf16",
       "hipep_native_conv_direct_bias_f32"},
  };
  static constexpr const char *kDwSyms[2][3][3] = {
      {{"hipep_native_conv_depthwise_b64_t1_f16",
        "hipep_native_conv_depthwise_b256_t1_f16",
        "hipep_native_conv_depthwise_b256_t4_f16"},
       {"hipep_native_conv_depthwise_b64_t1_bf16",
        "hipep_native_conv_depthwise_b256_t1_bf16",
        "hipep_native_conv_depthwise_b256_t4_bf16"},
       {"hipep_native_conv_depthwise_b64_t1_f32",
        "hipep_native_conv_depthwise_b256_t1_f32",
        "hipep_native_conv_depthwise_b256_t4_f32"}},
      {{"hipep_native_conv_depthwise_bias_b64_t1_f16",
        "hipep_native_conv_depthwise_bias_b256_t1_f16",
        "hipep_native_conv_depthwise_bias_b256_t4_f16"},
       {"hipep_native_conv_depthwise_bias_b64_t1_bf16",
        "hipep_native_conv_depthwise_bias_b256_t1_bf16",
        "hipep_native_conv_depthwise_bias_b256_t4_bf16"},
       {"hipep_native_conv_depthwise_bias_b64_t1_f32",
        "hipep_native_conv_depthwise_bias_b256_t1_f32",
        "hipep_native_conv_depthwise_bias_b256_t4_f32"}},
  };

  uint32_t rkvol_m, rkvol_s, rk1k2_m, rk1k2_s, rk2_m, rk2_s, ro12_m, ro12_s,
      ro2_m, ro2_s;
  make_fast_div_u32(kvol, rkvol_m, rkvol_s);
  make_fast_div_u32(k1 * k2, rk1k2_m, rk1k2_s);
  make_fast_div_u32(k2, rk2_m, rk2_s);
  make_fast_div_u32(out_d1 * out_d2, ro12_m, ro12_s);
  make_fast_div_u32(out_d2, ro2_m, ro2_s);

  out.reset();
  const int b_idx = has_bias ? 1 : 0;
  if (cin_per_g == 1 && m_per_g == 1 && kvol <= 128 && group > 1 &&
      N * group <= 65535) {
    int dw_idx = 2;
    uint32_t tpb = 256;
    int64_t per_block = 1024;
    if (nout <= 64) {
      dw_idx = 0;
      tpb = 64;
      per_block = 64;
    } else if (nout <= 512) {
      dw_idx = 1;
      tpb = 256;
      per_block = 256;
    }
    const int64_t gx = (nout + per_block - 1) / per_block;
    if (gx <= 0 || gx > 0x7fffffffLL)
      return false;
    out.symbol = kDwSyms[b_idx][dtype_idx][dw_idx];
    out.block_x = tpb;
    out.grid_x = static_cast<uint32_t>(gx);
    out.grid_z = static_cast<uint32_t>(N * group);
  } else {
    const int64_t gx = (total_out + 255) / 256;
    if (gx <= 0 || gx > 0x7fffffffLL)
      return false;
    out.symbol = kDirectSyms[b_idx][dtype_idx];
    out.block_x = 256;
    out.grid_x = static_cast<uint32_t>(gx);
  }

  out.addI64(N);
  out.addI64(Cin);
  out.addI64(Cout);
  out.addI64(group);
  out.addI64(in_d0);
  out.addI64(in_d1);
  out.addI64(in_d2);
  out.addI64(out_d0);
  out.addI64(out_d1);
  out.addI64(out_d2);
  out.addI64(k0);
  out.addI64(k1);
  out.addI64(k2);
  out.addI64(s0);
  out.addI64(s1);
  out.addI64(s2);
  out.addI64(p0);
  out.addI64(p1);
  out.addI64(p2);
  out.addI64(dil0);
  out.addI64(dil1);
  out.addI64(dil2);
  out.addI32(static_cast<int32_t>(rkvol_m));
  out.addI32(static_cast<int32_t>(rkvol_s));
  out.addI32(static_cast<int32_t>(rk1k2_m));
  out.addI32(static_cast<int32_t>(rk1k2_s));
  out.addI32(static_cast<int32_t>(rk2_m));
  out.addI32(static_cast<int32_t>(rk2_s));
  out.addI32(static_cast<int32_t>(ro12_m));
  out.addI32(static_cast<int32_t>(ro12_s));
  out.addI32(static_cast<int32_t>(ro2_m));
  out.addI32(static_cast<int32_t>(ro2_s));
  return true;
}

// Planner for `concat_kernel.hip` (`hip.concat` / fused `tensor.insert_slice`
// chains of 1..8 contiguous inputs).
// Buffer ABI: (s0, s1, s2, s3, s4, s5, s6, s7, dst) -- unused input slots
// (`num_inputs..7`) may repeat `s0` and are never dereferenced.
inline bool plan_concat8(int num_inputs, const int64_t *src_widths,
                         int64_t outer, size_t elem_bytes,
                         size_t min_align_bytes,
                         KernelLaunchPlan &out) noexcept {
  if (num_inputs < 1 || num_inputs > 8 || !src_widths || outer <= 0)
    return false;
  if (elem_bytes != 1 && elem_bytes != 2 && elem_bytes != 4 && elem_bytes != 8)
    return false;

  int64_t dst_width = 0;
  for (int i = 0; i < num_inputs; ++i) {
    if (src_widths[i] <= 0)
      return false;
    dst_width += src_widths[i];
  }
  if (dst_width <= 0)
    return false;

  size_t vec_bytes = elem_bytes;
  static constexpr size_t kConcatVecs[4] = {16, 8, 4, 2};
  for (size_t cand : kConcatVecs) {
    if (cand <= elem_bytes)
      break;
    if (min_align_bytes < cand)
      continue;
    bool ok = true;
    for (int i = 0; i < num_inputs; ++i) {
      if ((static_cast<size_t>(src_widths[i]) * elem_bytes) % cand != 0) {
        ok = false;
        break;
      }
    }
    if (ok) {
      vec_bytes = cand;
      break;
    }
  }

  const int64_t ratio = static_cast<int64_t>(vec_bytes / elem_bytes);
  const int64_t vec_dst_width = dst_width / ratio;
  const int64_t total = outer * vec_dst_width;
  constexpr int64_t kTile = 256 * 4;
  int64_t gx = (total + kTile - 1) / kTile;
  if (gx > (1ll << 20))
    gx = (1ll << 20);
  if (gx <= 0)
    return false;
  const int64_t last_base = ((total - 1) / kTile) * kTile;
  const bool narrow = (last_base + gx * kTile) <= INT32_MAX;

  static constexpr const char *kSymsI32[5] = {
      "hipep_native_concat8_b1_i32", "hipep_native_concat8_b2_i32",
      "hipep_native_concat8_b4_i32", "hipep_native_concat8_b8_i32",
      "hipep_native_concat8_b16_i32"};
  static constexpr const char *kSymsI64[5] = {
      "hipep_native_concat8_b1_i64", "hipep_native_concat8_b2_i64",
      "hipep_native_concat8_b4_i64", "hipep_native_concat8_b8_i64",
      "hipep_native_concat8_b16_i64"};
  const int v_idx = (vec_bytes == 1)    ? 0
                    : (vec_bytes == 2)  ? 1
                    : (vec_bytes == 4)  ? 2
                    : (vec_bytes == 8)  ? 3
                                        : 4;

  int64_t begins[9]{};
  int64_t acc = 0;
  for (int i = 0; i < 8; ++i) {
    begins[i] = acc;
    if (i < num_inputs)
      acc += src_widths[i] / ratio;
  }
  begins[8] = acc;

  out.reset();
  out.symbol = narrow ? kSymsI32[v_idx] : kSymsI64[v_idx];
  out.block_x = 256;
  out.grid_x = static_cast<uint32_t>(gx);
  out.addI32(num_inputs);
  if (narrow) {
    out.addI32(static_cast<int32_t>(outer));
    out.addI32(static_cast<int32_t>(vec_dst_width));
    out.addI32(0);
    for (int i = 0; i < 9; ++i)
      out.addI32(static_cast<int32_t>(begins[i]));
  } else {
    out.addI64(outer);
    out.addI64(vec_dst_width);
    out.addI64(0);
    for (int i = 0; i < 9; ++i)
      out.addI64(begins[i]);
  }
  return true;
}

// Planner for `resize_kernel.hip` (`hip.resize`, 1D/2D/3D spatial).
// Buffer ABI: (input, output).
inline bool plan_resize(int hip_dtype, size_t elem_bytes, int spatial_rank,
                        int64_t N, int64_t C, int64_t in0, int64_t in1,
                        int64_t in2, int64_t out0, int64_t out1, int64_t out2,
                        int mode, int coord_transform, int nearest_mode,
                        float s0, float s1, float s2, size_t min_align_bytes,
                        KernelLaunchPlan &out) noexcept {
  if (spatial_rank < 1 || spatial_rank > 3 || (mode != 0 && mode != 1) ||
      coord_transform < 0 || coord_transform > 3 || N <= 0 || C <= 0 ||
      in0 <= 0 || in1 <= 0 || in2 <= 0 || out0 <= 0 || out1 <= 0 || out2 <= 0)
    return false;
  if (elem_bytes != 1 && elem_bytes != 2 && elem_bytes != 4 && elem_bytes != 8)
    return false;

  const int64_t in_arr[3] = {in0, in1, in2};
  const int64_t out_arr[3] = {out0, out1, out2};
  const float sc_arr[3] = {s0, s1, s2};
  const int shift = 3 - spatial_rank;
  int64_t din[3], dout[3];
  float sc[3];
  constexpr int64_t kMaxExtent = int64_t{1} << 24;
  for (int i = 0; i < 3; ++i) {
    din[i] = i < shift ? 1 : in_arr[i - shift];
    dout[i] = i < shift ? 1 : out_arr[i - shift];
    sc[i] = i < shift ? 0.0f : sc_arr[i - shift];
    if (din[i] > kMaxExtent || dout[i] > kMaxExtent)
      return false;
  }
  const int64_t rows64 = N * C * dout[0] * dout[1];
  if (rows64 <= 0 || rows64 > INT32_MAX)
    return false;

  const int last = spatial_rank - 1;
  const bool passthrough = spatial_rank >= 2 && in_arr[last] == out_arr[last] &&
                           (sc_arr[last] == 0.0f || sc_arr[last] == 1.0f);
  int vec = 1;
  for (size_t bytes = 16; bytes >= 2; bytes /= 2) {
    if (bytes < elem_bytes)
      break;
    const int cand = static_cast<int>(bytes / elem_bytes);
    if (cand > 1 && dout[2] % cand == 0 && min_align_bytes >= bytes) {
      vec = cand;
      break;
    }
  }
  const int rows = static_cast<int>(rows64);
  const int lanes = static_cast<int>(dout[2] / vec);
  if (lanes <= 0)
    return false;

  auto set_row_grid = [&](bool share_taps) {
    uint32_t bx = 1;
    while (bx < static_cast<uint32_t>(lanes) && bx < 256u)
      bx *= 2u;
    uint32_t by = 256u / bx;
    uint32_t row_blocks = (static_cast<uint32_t>(rows) + by - 1u) / by;
    if (share_taps) {
      const uint32_t shared = (row_blocks + 3u) / 4u;
      row_blocks = shared > 512u ? shared : (row_blocks > 512u ? 512u : row_blocks);
    }
    const uint32_t lane_blocks = (static_cast<uint32_t>(lanes) + bx - 1u) / bx;
    out.block_x = bx;
    out.block_y = by;
    out.grid_x = row_blocks < 65535u ? row_blocks : 65535u;
    out.grid_y = lane_blocks < 65535u ? lane_blocks : 65535u;
  };

  if (mode == 0) {
    static constexpr const char *kNearRowsB1[5] = {
        "hipep_native_resize_nearest_rows_b1_v1",
        "hipep_native_resize_nearest_rows_b1_v2",
        "hipep_native_resize_nearest_rows_b1_v4",
        "hipep_native_resize_nearest_rows_b1_v8",
        "hipep_native_resize_nearest_rows_b1_v16"};
    static constexpr const char *kNearPassB1[5] = {
        "hipep_native_resize_nearest_pass_b1_v1",
        "hipep_native_resize_nearest_pass_b1_v2",
        "hipep_native_resize_nearest_pass_b1_v4",
        "hipep_native_resize_nearest_pass_b1_v8",
        "hipep_native_resize_nearest_pass_b1_v16"};
    static constexpr const char *kNearRowsB2[4] = {
        "hipep_native_resize_nearest_rows_b2_v1",
        "hipep_native_resize_nearest_rows_b2_v2",
        "hipep_native_resize_nearest_rows_b2_v4",
        "hipep_native_resize_nearest_rows_b2_v8"};
    static constexpr const char *kNearPassB2[4] = {
        "hipep_native_resize_nearest_pass_b2_v1",
        "hipep_native_resize_nearest_pass_b2_v2",
        "hipep_native_resize_nearest_pass_b2_v4",
        "hipep_native_resize_nearest_pass_b2_v8"};
    static constexpr const char *kNearRowsB4[3] = {
        "hipep_native_resize_nearest_rows_b4_v1",
        "hipep_native_resize_nearest_rows_b4_v2",
        "hipep_native_resize_nearest_rows_b4_v4"};
    static constexpr const char *kNearPassB4[3] = {
        "hipep_native_resize_nearest_pass_b4_v1",
        "hipep_native_resize_nearest_pass_b4_v2",
        "hipep_native_resize_nearest_pass_b4_v4"};
    static constexpr const char *kNearRowsB8[2] = {
        "hipep_native_resize_nearest_rows_b8_v1",
        "hipep_native_resize_nearest_rows_b8_v2"};
    static constexpr const char *kNearPassB8[2] = {
        "hipep_native_resize_nearest_pass_b8_v1",
        "hipep_native_resize_nearest_pass_b8_v2"};

    int v_idx = 0;
    for (int t = vec; t > 1; t /= 2)
      ++v_idx;
    out.reset();
    if (elem_bytes == 1)
      out.symbol = passthrough ? kNearPassB1[v_idx] : kNearRowsB1[v_idx];
    else if (elem_bytes == 2)
      out.symbol = passthrough ? kNearPassB2[v_idx] : kNearRowsB2[v_idx];
    else if (elem_bytes == 4)
      out.symbol = passthrough ? kNearPassB4[v_idx] : kNearRowsB4[v_idx];
    else
      out.symbol = passthrough ? kNearPassB8[v_idx] : kNearRowsB8[v_idx];

    set_row_grid(!passthrough);
    out.addI32(static_cast<int32_t>(din[0]));
    out.addI32(static_cast<int32_t>(din[1]));
    out.addI32(static_cast<int32_t>(din[2]));
    out.addI32(static_cast<int32_t>(dout[0]));
    out.addI32(static_cast<int32_t>(dout[1]));
    out.addI32(static_cast<int32_t>(dout[2]));
    out.addI32(rows);
    out.addI32(lanes);
    out.addF32(sc[0]);
    out.addF32(sc[1]);
    out.addF32(sc[2]);
    out.addI32(coord_transform);
    out.addI32(nearest_mode);
    return true;
  }

  const int dtype_idx = (hip_dtype == HIP_DTYPE_FLOAT16)    ? 0
                        : (hip_dtype == HIP_DTYPE_BFLOAT16) ? 1
                        : (hip_dtype == HIP_DTYPE_FLOAT32)  ? 2
                                                            : -1;
  if (dtype_idx < 0 || elem_bytes != (dtype_idx == 2 ? size_t(4) : size_t(2)))
    return false;
  int v_idx = 0;
  for (int t = vec; t > 1; t /= 2)
    ++v_idx;

  if (passthrough) {
    static constexpr const char *kLinPassF16[4] = {
        "hipep_native_resize_linear_pass_f16_v1",
        "hipep_native_resize_linear_pass_f16_v2",
        "hipep_native_resize_linear_pass_f16_v4",
        "hipep_native_resize_linear_pass_f16_v8"};
    static constexpr const char *kLinPassBf16[4] = {
        "hipep_native_resize_linear_pass_bf16_v1",
        "hipep_native_resize_linear_pass_bf16_v2",
        "hipep_native_resize_linear_pass_bf16_v4",
        "hipep_native_resize_linear_pass_bf16_v8"};
    static constexpr const char *kLinPassF32[3] = {
        "hipep_native_resize_linear_pass_f32_v1",
        "hipep_native_resize_linear_pass_f32_v2",
        "hipep_native_resize_linear_pass_f32_v4"};
    out.reset();
    out.symbol = (dtype_idx == 0)   ? kLinPassF16[v_idx]
                 : (dtype_idx == 1) ? kLinPassBf16[v_idx]
                                    : kLinPassF32[v_idx];
    set_row_grid(false);
    out.addI32(static_cast<int32_t>(din[0]));
    out.addI32(static_cast<int32_t>(din[1]));
    out.addI32(static_cast<int32_t>(din[2]));
    out.addI32(static_cast<int32_t>(dout[0]));
    out.addI32(static_cast<int32_t>(dout[1]));
    out.addI32(static_cast<int32_t>(dout[2]));
    out.addI32(rows);
    out.addI32(lanes);
    out.addF32(sc[0]);
    out.addF32(sc[1]);
    out.addF32(sc[2]);
    out.addI32(spatial_rank);
    out.addI32(coord_transform);
    return true;
  }

  static constexpr const char *kLinFlatF16[4][4] = {
      {"hipep_native_resize_linear_flat_f16_v1_ct0",
       "hipep_native_resize_linear_flat_f16_v1_ct1",
       "hipep_native_resize_linear_flat_f16_v1_ct2",
       "hipep_native_resize_linear_flat_f16_v1_ct3"},
      {"hipep_native_resize_linear_flat_f16_v2_ct0",
       "hipep_native_resize_linear_flat_f16_v2_ct1",
       "hipep_native_resize_linear_flat_f16_v2_ct2",
       "hipep_native_resize_linear_flat_f16_v2_ct3"},
      {"hipep_native_resize_linear_flat_f16_v4_ct0",
       "hipep_native_resize_linear_flat_f16_v4_ct1",
       "hipep_native_resize_linear_flat_f16_v4_ct2",
       "hipep_native_resize_linear_flat_f16_v4_ct3"},
      {"hipep_native_resize_linear_flat_f16_v8_ct0",
       "hipep_native_resize_linear_flat_f16_v8_ct1",
       "hipep_native_resize_linear_flat_f16_v8_ct2",
       "hipep_native_resize_linear_flat_f16_v8_ct3"},
  };
  static constexpr const char *kLinFlatBf16[4][4] = {
      {"hipep_native_resize_linear_flat_bf16_v1_ct0",
       "hipep_native_resize_linear_flat_bf16_v1_ct1",
       "hipep_native_resize_linear_flat_bf16_v1_ct2",
       "hipep_native_resize_linear_flat_bf16_v1_ct3"},
      {"hipep_native_resize_linear_flat_bf16_v2_ct0",
       "hipep_native_resize_linear_flat_bf16_v2_ct1",
       "hipep_native_resize_linear_flat_bf16_v2_ct2",
       "hipep_native_resize_linear_flat_bf16_v2_ct3"},
      {"hipep_native_resize_linear_flat_bf16_v4_ct0",
       "hipep_native_resize_linear_flat_bf16_v4_ct1",
       "hipep_native_resize_linear_flat_bf16_v4_ct2",
       "hipep_native_resize_linear_flat_bf16_v4_ct3"},
      {"hipep_native_resize_linear_flat_bf16_v8_ct0",
       "hipep_native_resize_linear_flat_bf16_v8_ct1",
       "hipep_native_resize_linear_flat_bf16_v8_ct2",
       "hipep_native_resize_linear_flat_bf16_v8_ct3"},
  };
  static constexpr const char *kLinFlatF32[3][4] = {
      {"hipep_native_resize_linear_flat_f32_v1_ct0",
       "hipep_native_resize_linear_flat_f32_v1_ct1",
       "hipep_native_resize_linear_flat_f32_v1_ct2",
       "hipep_native_resize_linear_flat_f32_v1_ct3"},
      {"hipep_native_resize_linear_flat_f32_v2_ct0",
       "hipep_native_resize_linear_flat_f32_v2_ct1",
       "hipep_native_resize_linear_flat_f32_v2_ct2",
       "hipep_native_resize_linear_flat_f32_v2_ct3"},
      {"hipep_native_resize_linear_flat_f32_v4_ct0",
       "hipep_native_resize_linear_flat_f32_v4_ct1",
       "hipep_native_resize_linear_flat_f32_v4_ct2",
       "hipep_native_resize_linear_flat_f32_v4_ct3"},
  };

  float ax_sc[3], ax_inv[3];
  for (int i = 0; i < 3; ++i) {
    ax_sc[i] = sc[i] > 0.0f
                   ? sc[i]
                   : static_cast<float>(dout[i]) / static_cast<float>(din[i]);
    int exp = 0;
    ax_inv[i] = (std::isfinite(ax_sc[i]) && ax_sc[i] > 0.0f &&
                 std::frexp(ax_sc[i], &exp) == 0.5f)
                    ? 1.0f / ax_sc[i]
                    : 0.0f;
  }
  const bool shrinks =
      dout[0] < din[0] || dout[1] < din[1] || dout[2] < din[2];
  int64_t slots = lanes;
  if (shrinks) {
    int64_t p = 1;
    while (p < lanes && p < 256)
      p *= 2;
    p = (lanes + p - 1) / p * p;
    if (p <= INT32_MAX)
      slots = p;
  }
  constexpr int64_t kMinItems = 512ll * 256ll;
  int64_t groups = (rows64 + 3) / 4;
  if (slots * groups < kMinItems) {
    const int64_t want = (kMinItems + slots - 1) / slots;
    groups = want < rows64 ? want : rows64;
  }
  while (slots * groups > INT32_MAX)
    groups = (groups + 1) / 2;
  const int64_t rpt = (rows64 + groups - 1) / groups;
  const int64_t items = slots * groups;
  int64_t blocks = (items + 255) / 256;
  if (blocks > 65535ll * 64ll)
    blocks = 65535ll * 64ll;

  out.reset();
  out.symbol = (dtype_idx == 0)   ? kLinFlatF16[v_idx][coord_transform]
               : (dtype_idx == 1) ? kLinFlatBf16[v_idx][coord_transform]
                                  : kLinFlatF32[v_idx][coord_transform];
  out.block_x = 256;
  out.grid_x = static_cast<uint32_t>(blocks);
  out.addI32(static_cast<int32_t>(din[0]));
  out.addI32(static_cast<int32_t>(din[1]));
  out.addI32(static_cast<int32_t>(din[2]));
  out.addI32(static_cast<int32_t>(dout[0]));
  out.addI32(static_cast<int32_t>(dout[1]));
  out.addI32(static_cast<int32_t>(dout[2]));
  out.addI32(rows);
  out.addI32(lanes);
  out.addF32(sc[0]);
  out.addF32(sc[1]);
  out.addF32(sc[2]);
  out.addI32(spatial_rank);
  out.addF32(ax_sc[0]);
  out.addF32(ax_sc[1]);
  out.addF32(ax_sc[2]);
  out.addF32(ax_inv[0]);
  out.addF32(ax_inv[1]);
  out.addF32(ax_inv[2]);
  out.addI32(static_cast<int32_t>(static_cast<uint32_t>(slots)));
  out.addI32(static_cast<int32_t>(rpt));
  out.addI32(shrinks && groups > 1 ? static_cast<int32_t>(groups) : 1);
  out.addI32(static_cast<int32_t>(static_cast<uint32_t>(items)));
  return true;
}

// Planner for `pad_kernel.hip` (`hip.pad`, modes 0=constant, 1=reflect, 2=edge,
// 3=wrap).
// Buffer ABI: has_fill_buffer ? (input, fill, output) : (input, output).
inline bool plan_pad(int rank, const int64_t *input_shape,
                     const int64_t *output_shape, const int64_t *lower_pads,
                     size_t elem_bytes, int pad_mode, bool has_fill_buffer,
                     uint64_t pad_bits, KernelLaunchPlan &out) noexcept {
  constexpr int kMaxRank = 8;
  if (rank <= 0 || rank > kMaxRank || !input_shape || !output_shape ||
      !lower_pads || pad_mode < 0 || pad_mode > 3)
    return false;
  const int w_idx = (elem_bytes == 1)   ? 0
                    : (elem_bytes == 2) ? 1
                    : (elem_bytes == 4) ? 2
                    : (elem_bytes == 8) ? 3
                                        : -1;
  if (w_idx < 0)
    return false;

  int64_t num_out = 1;
  for (int d = 0; d < rank; ++d) {
    if (input_shape[d] <= 0 || output_shape[d] <= 0)
      return false;
    num_out *= output_shape[d];
  }
  if (num_out <= 0)
    return false;

  // Try merged rank<=3 fast path (4 outputs/thread, reciprocal fastDiv).
  struct MDim {
    int64_t in, out, low;
  };
  MDim dims[kMaxRank]{};
  int m_rank = 0;
  bool prev_unpadded = false;
  for (int d = 0; d < rank; ++d) {
    const MDim cur{input_shape[d], output_shape[d], lower_pads[d]};
    const bool unpadded = (cur.low == 0 && cur.in == cur.out);
    if (unpadded && cur.in == 1)
      continue;
    if (unpadded && prev_unpadded) {
      dims[m_rank - 1].in *= cur.in;
      dims[m_rank - 1].out *= cur.out;
    } else {
      dims[m_rank++] = cur;
    }
    prev_unpadded = unpadded;
  }
  if (m_rank == 0)
    dims[m_rank++] = MDim{1, 1, 0};

  static constexpr const char *kFastSyms[2][4][4] = {
      {{"hipep_native_pad_fast_m0_b1", "hipep_native_pad_fast_m0_b2",
        "hipep_native_pad_fast_m0_b4", "hipep_native_pad_fast_m0_b8"},
       {"hipep_native_pad_fast_m1_b1", "hipep_native_pad_fast_m1_b2",
        "hipep_native_pad_fast_m1_b4", "hipep_native_pad_fast_m1_b8"},
       {"hipep_native_pad_fast_m2_b1", "hipep_native_pad_fast_m2_b2",
        "hipep_native_pad_fast_m2_b4", "hipep_native_pad_fast_m2_b8"},
       {"hipep_native_pad_fast_m3_b1", "hipep_native_pad_fast_m3_b2",
        "hipep_native_pad_fast_m3_b4", "hipep_native_pad_fast_m3_b8"}},
      {{"hipep_native_pad_fast_fill_m0_b1", "hipep_native_pad_fast_fill_m0_b2",
        "hipep_native_pad_fast_fill_m0_b4", "hipep_native_pad_fast_fill_m0_b8"},
       {"hipep_native_pad_fast_fill_m1_b1", "hipep_native_pad_fast_fill_m1_b2",
        "hipep_native_pad_fast_fill_m1_b4", "hipep_native_pad_fast_fill_m1_b8"},
       {"hipep_native_pad_fast_fill_m2_b1", "hipep_native_pad_fast_fill_m2_b2",
        "hipep_native_pad_fast_fill_m2_b4", "hipep_native_pad_fast_fill_m2_b8"},
       {"hipep_native_pad_fast_fill_m3_b1", "hipep_native_pad_fast_fill_m3_b2",
        "hipep_native_pad_fast_fill_m3_b4", "hipep_native_pad_fast_fill_m3_b8"}},
  };
  static constexpr const char *kNdSyms[2][4] = {
      {"hipep_native_pad_nd_b1", "hipep_native_pad_nd_b2",
       "hipep_native_pad_nd_b4", "hipep_native_pad_nd_b8"},
      {"hipep_native_pad_nd_fill_b1", "hipep_native_pad_nd_fill_b2",
       "hipep_native_pad_nd_fill_b4", "hipep_native_pad_nd_fill_b8"},
  };

  constexpr int64_t kLimit = int64_t(1) << 31;
  bool fast_ok = (m_rank <= 3);
  int64_t in_elems = 1;
  for (int d = 0; fast_ok && d < m_rank; ++d) {
    if (dims[d].in >= kLimit || dims[d].out >= kLimit ||
        dims[d].low <= -kLimit || dims[d].low >= kLimit)
      fast_ok = false;
    in_elems *= dims[d].in;
    if (in_elems >= kLimit)
      fast_ok = false;
  }
  if (fast_ok && num_out < kLimit) {
    // Pad leading unused axes (when m_rank < 3) with {1, 1, 0} so RANK=3 works
    // uniformly for merged rank 1, 2, or 3.
    MDim p3[3]{{1, 1, 0}, {1, 1, 0}, {1, 1, 0}};
    const int off = 3 - m_rank;
    for (int i = 0; i < m_rank; ++i)
      p3[off + i] = dims[i];
    const int64_t inner = p3[2].out;
    const int64_t groups = (inner + 3) / 4;
    const int64_t threads = (num_out / inner) * groups;
    if (threads > 0 && threads < kLimit) {
      int32_t istr[3]{1, 1, 1};
      uint32_t ro_m[3]{}, ro_s[3]{};
      int64_t s = 1;
      for (int d = 2; d >= 0; --d) {
        istr[d] = static_cast<int32_t>(s);
        make_fast_div_u32(p3[d].out, ro_m[d], ro_s[d]);
        s *= p3[d].in;
      }
      uint32_t rg_m = 0, rg_s = 0;
      make_fast_div_u32(groups, rg_m, rg_s);
      const uint32_t nt = static_cast<uint32_t>(threads);
      out.reset();
      out.symbol = kFastSyms[has_fill_buffer ? 1 : 0][pad_mode][w_idx];
      out.block_x = 256;
      out.grid_x = (nt + 255u) / 256u;
      for (int d = 0; d < 3; ++d)
        out.addI32(static_cast<int32_t>(p3[d].in));
      for (int d = 0; d < 3; ++d)
        out.addI32(static_cast<int32_t>(p3[d].out));
      for (int d = 0; d < 3; ++d)
        out.addI32(static_cast<int32_t>(p3[d].low));
      for (int d = 0; d < 3; ++d)
        out.addI32(istr[d]);
      for (int d = 0; d < 3; ++d) {
        out.addI32(static_cast<int32_t>(ro_m[d]));
        out.addI32(static_cast<int32_t>(ro_s[d]));
      }
      out.addI32(static_cast<int32_t>(groups));
      out.addI32(static_cast<int32_t>(rg_m));
      out.addI32(static_cast<int32_t>(rg_s));
      if (!has_fill_buffer) {
        if (elem_bytes == 8)
          out.addI64(static_cast<int64_t>(pad_bits));
        else
          out.addI32(static_cast<int32_t>(static_cast<uint32_t>(pad_bits)));
      }
      out.addI32(static_cast<int32_t>(nt));
      return true;
    }
  }

  const int64_t gx = (num_out + 255) / 256;
  if (gx <= 0 || gx > 0x7fffffffLL)
    return false;
  out.reset();
  out.symbol = kNdSyms[has_fill_buffer ? 1 : 0][w_idx];
  out.block_x = 256;
  out.grid_x = static_cast<uint32_t>(gx);
  out.addI32(rank);
  out.addI32(pad_mode);
  if (!has_fill_buffer) {
    if (elem_bytes == 8)
      out.addI64(static_cast<int64_t>(pad_bits));
    else
      out.addI32(static_cast<int32_t>(static_cast<uint32_t>(pad_bits)));
  }
  out.addI64(num_out);
  for (int d = 0; d < kMaxRank; ++d)
    out.addI64(d < rank ? input_shape[d] : 1);
  for (int d = 0; d < kMaxRank; ++d)
    out.addI64(d < rank ? output_shape[d] : 1);
  for (int d = 0; d < kMaxRank; ++d)
    out.addI64(d < rank ? lower_pads[d] : 0);
  return true;
}

} // namespace hip_ep

#endif // HIP_EP_DESCRIPTOR_PLAN_H

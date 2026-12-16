/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Runtime wrapper for `com.microsoft.GatherBlockQuantized`.
//
// Glue between the lowering ABI (`wrap_gather_block_quantized`, all i64
// scalars + raw shape pointers) and the GPU kernel
// (`hip_gather_block_quantized` in lib/Runtime/Kernels) which only
// wants normalised axes, a packed enum dtype, and a few derived flags.
//
// Responsibilities of this wrapper:
//   * stream extraction from the opaque RuntimeState
//   * axis normalisation (the lowering forwards the raw ONNX attribute,
//     which may be negative)
//   * dtype mapping HIPDNN_EP_DATATYPE_* -> HIP_DTYPE_* and signedness
//     derivation from the data tensor element type
//   * default zp computation per the ONNX spec:
//       - bits == 4 (int4 / uint4) ........ default 0
//       - bits == 8, uint8 storage ........ default 128 (= 2^(bits-1))
//       - bits == 8, int8  storage ........ default 0
//   * spec compliance: for uint8 data, gather_axis must be 0
//   * size-zero output fast-path (no kernel launch)

#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "../runtime_state_internal.h"
#include "hip_custom_kernels.h"
#include "runtime_types.h"

#include <algorithm>
#include <cstdio>
#include <limits>

namespace {

// Map the runtime's HIPDNN_EP_DATATYPE_* enum to the kernel-side
// hip_dtype_t. Returns -1 for unsupported types so callers can produce
// a clear error before launch.
int map_to_hip_dtype(int64_t hipdnn_dtype) {
  switch (hipdnn_dtype) {
  case HIPDNN_EP_DATATYPE_FLOAT:
    return HIP_DTYPE_FLOAT32;
  case HIPDNN_EP_DATATYPE_HALF:
    return HIP_DTYPE_FLOAT16;
  case HIPDNN_EP_DATATYPE_BFLOAT16:
    return HIP_DTYPE_BFLOAT16;
  case HIPDNN_EP_DATATYPE_INT32:
    return HIP_DTYPE_INT32;
  case HIPDNN_EP_DATATYPE_INT64:
    return HIP_DTYPE_INT64;
  default:
    return -1;
  }
}

int gather_block_quantized(RuntimeState *state, const void *data,
                           const void *indices, const void *scales,
                           const void *zero_points, void *output,
                           const int64_t *data_shape, int64_t data_rank,
                           const int64_t *indices_shape, int64_t indices_rank,
                           const int64_t *scales_shape, int64_t scales_rank,
                           const int64_t *output_shape, int64_t output_rank,
                           int64_t bits, int64_t block_size,
                           int64_t gather_axis, int64_t quantize_axis,
                           int64_t data_dtype, int64_t indices_dtype,
                           int64_t scales_dtype, int compact_rows) {
  if (!state || !data || !indices || !scales || !output || !data_shape ||
      !indices_shape || !scales_shape || !output_shape) {
    fprintf(stderr,
            "[REAL] wrap_gather_block_quantized: null required argument\n");
    return -1;
  }

  // Normalise potentially-negative axes against `data_rank`. The conversion
  // (lib/Conversion/OnnxToHip/GatherBlockQuantizedConversion.cpp) forwards
  // the raw ONNX attribute, which the spec lets be negative.
  int gather_axis_n = static_cast<int>(gather_axis);
  if (gather_axis_n < 0)
    gather_axis_n += static_cast<int>(data_rank);
  int quantize_axis_n = static_cast<int>(quantize_axis);
  if (quantize_axis_n < 0)
    quantize_axis_n += static_cast<int>(data_rank);
  if (gather_axis_n < 0 || gather_axis_n >= data_rank || quantize_axis_n < 0 ||
      quantize_axis_n >= data_rank) {
    fprintf(stderr,
            "[REAL] wrap_gather_block_quantized: axis out of range "
            "(data_rank=%lld gather_axis=%lld quantize_axis=%lld)\n",
            (long long)data_rank, (long long)gather_axis,
            (long long)quantize_axis);
    return -1;
  }

  // Spec: for uint8 data the gather_axis must be 0. Catch this here
  // (cheap) instead of producing silently-wrong output.
  bool is_signed_data =
      (data_dtype == HIPDNN_EP_DATATYPE_INT8); // i8 storage -> int4 / int8
  const bool is_float8_data = (data_dtype == HIPDNN_EP_DATATYPE_FLOAT8E4M3FN);
  if (bits == 8 && !is_signed_data && !is_float8_data && gather_axis_n != 0) {
    fprintf(stderr,
            "[REAL] wrap_gather_block_quantized: ONNX spec requires "
            "gather_axis == 0 for uint8 data, got %d\n",
            gather_axis_n);
    return -1;
  }

  // Default zero point when zero_points is omitted (ONNX spec):
  // "If zero_points is not provided, the default value is 0 for signed
  //  types and 2^(bits-1) for unsigned types." That gives the four-way
  // table:
  //   bits == 4 + int8  storage (int4)  .. 0
  //   bits == 4 + uint8 storage (uint4)  .. 8   (= 2^(bits-1))
  //   bits == 8 + int8  storage (int8)   .. 0
  //   bits == 8 + uint8 storage (uint8)  .. 128 (= 2^(bits-1))
  // The previous version hard-coded 0 for bits == 4, which silently
  // produces values shifted by +(8 * scale) on every uint4-packed weight
  // (canonical site: Qwen3.5 vision encoder's pos_embed.weight_Q4 — the
  // model dequantises to roughly +0.65/+0.73 in place of the correct
  // values, which cluster around 0).
  int default_zp;
  if (is_signed_data || is_float8_data) {
    default_zp = 0;
  } else {
    default_zp = 1 << (static_cast<int>(bits) - 1);
  }

  // Sub-byte storage: when bits == 4 and the data tensor element type is
  // uint8 / int8 (no native int4/uint4 in the EP type system), ONNX stores
  // two logical 4-bit values per byte, packed along quantize_axis with the
  // low nibble being the lower logical index. The memref-derived shape we
  // get from the lowering is therefore the BYTE shape (e.g. [2304, 576] for
  // a 2304x1152 logical tensor with quantize_axis=1). The kernel's coord
  // arithmetic assumes `data_shape` is the LOGICAL shape — read_quant does
  // the sub-byte unpack from a logical element index — so we materialise a
  // local shape array with quantize_axis doubled and pass that to the kernel.
  // The scales / zero_points tensors are not packed and keep their original
  // shape (the per-block scale axis already divides the logical element count).
  int64_t logical_data_shape_buf[8];
  if (data_rank >
      static_cast<int64_t>(sizeof(logical_data_shape_buf) / sizeof(int64_t))) {
    fprintf(stderr,
            "[REAL] wrap_gather_block_quantized: data_rank=%lld exceeds "
            "max supported rank %zu\n",
            (long long)data_rank,
            sizeof(logical_data_shape_buf) / sizeof(int64_t));
    return -1;
  }
  for (int64_t i = 0; i < data_rank; ++i)
    logical_data_shape_buf[i] = data_shape[i];
  if (bits == 4 && scales_shape[quantize_axis_n] * block_size ==
                       data_shape[quantize_axis_n] * 2)
    logical_data_shape_buf[quantize_axis_n] *= 2;
  const int64_t *logical_data_shape = logical_data_shape_buf;

  int hip_out_dtype = map_to_hip_dtype(scales_dtype);
  if (hip_out_dtype != HIP_DTYPE_FLOAT32 &&
      hip_out_dtype != HIP_DTYPE_FLOAT16 &&
      hip_out_dtype != HIP_DTYPE_BFLOAT16) {
    fprintf(stderr,
            "[REAL] wrap_gather_block_quantized: unsupported scales/output "
            "dtype %s (%lld); kernel supports fp32/fp16/bf16\n",
            hipdnn_ep_datatype_name(scales_dtype), (long long)scales_dtype);
    return -1;
  }

  if (indices_dtype != HIPDNN_EP_DATATYPE_INT32 &&
      indices_dtype != HIPDNN_EP_DATATYPE_INT64) {
    fprintf(stderr,
            "[REAL] wrap_gather_block_quantized: indices dtype must be "
            "i32 or i64, got %s (%lld)\n",
            hipdnn_ep_datatype_name(indices_dtype), (long long)indices_dtype);
    return -1;
  }
  int indices_is_int64 = (indices_dtype == HIPDNN_EP_DATATYPE_INT64) ? 1 : 0;

  // Empty-output fast-path. Skip the launch entirely; matches ORT semantics
  // (no work, no error).
  int64_t total = 1;
  for (int64_t i = 0; i < output_rank; ++i)
    total *= output_shape[i];
  if (total <= 0)
    return 0;

  void *stream = hipdnn_ep_state_get_stream(state);

  RUNTIME_DEBUG_LOG(
      "[REAL] wrap_gather_block_quantized: data_dtype=%s indices_dtype=%s "
      "scales_dtype=%s bits=%lld block_size=%lld gather_axis=%d "
      "quantize_axis=%d signed=%d default_zp=%d has_zp=%d "
      "data_rank=%lld indices_rank=%lld out_rank=%lld total=%lld\n",
      hipdnn_ep_datatype_name(data_dtype),
      hipdnn_ep_datatype_name(indices_dtype),
      hipdnn_ep_datatype_name(scales_dtype), (long long)bits,
      (long long)block_size, gather_axis_n, quantize_axis_n,
      (int)is_signed_data, default_zp, zero_points ? 1 : 0,
      (long long)data_rank, (long long)indices_rank, (long long)output_rank,
      (long long)total);

  return hip_gather_block_quantized(
      stream, data, indices, scales, zero_points, output, logical_data_shape,
      static_cast<int>(data_rank), indices_shape,
      static_cast<int>(indices_rank), scales_shape,
      static_cast<int>(scales_rank), output_shape,
      static_cast<int>(output_rank), static_cast<int>(bits),
      static_cast<int>(block_size), gather_axis_n, quantize_axis_n, default_zp,
      is_signed_data ? 1 : 0, is_float8_data ? 1 : 0, indices_is_int64,
      compact_rows, hip_out_dtype);
}

} // namespace

extern "C" int wrap_gather_block_quantized(
    RuntimeState *state, const void *data, const void *indices,
    const void *scales, const void *zero_points, void *output,
    const int64_t *data_shape, int64_t data_rank, const int64_t *indices_shape,
    int64_t indices_rank, const int64_t *scales_shape, int64_t scales_rank,
    const int64_t *output_shape, int64_t output_rank, int64_t bits,
    int64_t block_size, int64_t gather_axis, int64_t quantize_axis,
    int64_t data_dtype, int64_t indices_dtype, int64_t scales_dtype) {
  OP_PROFILE(
      "gather_block_quantized",
      [&] {
        char b[128];
        snprintf(b, sizeof(b), "bits=%lld bs=%lld dr=%lld qr=%lld",
                 (long long)bits, (long long)block_size, (long long)data_rank,
                 (long long)indices_rank);
        return std::string(b);
      },
      state);
  return gather_block_quantized(
      state, data, indices, scales, zero_points, output, data_shape, data_rank,
      indices_shape, indices_rank, scales_shape, scales_rank, output_shape,
      output_rank, bits, block_size, gather_axis, quantize_axis, data_dtype,
      indices_dtype, scales_dtype, /*compact_rows=*/0);
}

extern "C" int wrap_gather_block_quantized_from_file(
    RuntimeState *state, int64_t data_constant_index,
    int64_t scales_constant_index, int64_t zero_points_constant_index,
    const void *indices, const void *scales, const void *zero_points,
    void *output, const int64_t *data_shape, int64_t data_rank,
    const int64_t *indices_shape, int64_t indices_rank,
    const int64_t *scales_shape, int64_t scales_rank,
    const int64_t *output_shape, int64_t output_rank, int64_t bits,
    int64_t block_size, int64_t gather_axis, int64_t quantize_axis,
    int64_t data_dtype, int64_t indices_dtype, int64_t scales_dtype) {
  OP_PROFILE(
      "gather_block_quantized_from_file",
      [&] {
        char b[128];
        snprintf(b, sizeof(b), "bits=%lld bs=%lld dr=%lld qr=%lld",
                 (long long)bits, (long long)block_size, (long long)data_rank,
                 (long long)indices_rank);
        return std::string(b);
      },
      state);

  auto isAxis0 = [data_rank](int64_t axis) {
    return axis == 0 || axis == -data_rank;
  };
  const bool scalesOnDisk = scales_constant_index >= 0;
  const bool zeroPointsOnDisk = zero_points_constant_index >= 0;
  if (!state || data_constant_index < 0 || !indices || !output || !data_shape ||
      !indices_shape || !scales_shape || !output_shape || data_rank < 1 ||
      data_rank > 8 || indices_rank < 0 || indices_rank > 8 ||
      scales_rank < 0 || scales_rank > 8 || output_rank < 0 ||
      output_rank > 8 || !isAxis0(gather_axis) ||
      (bits == 4 && isAxis0(quantize_axis)) ||
      (indices_dtype != HIPDNN_EP_DATATYPE_INT32 &&
       indices_dtype != HIPDNN_EP_DATATYPE_INT64) ||
      scales_constant_index < -1 || zero_points_constant_index < -1 ||
      (scalesOnDisk && scales) || (!scalesOnDisk && !scales) ||
      (zeroPointsOnDisk && zero_points) ||
      (zeroPointsOnDisk && !scalesOnDisk) ||
      (scalesOnDisk && zero_points && !zeroPointsOnDisk)) {
    fprintf(stderr,
            "error: [REAL] wrap_gather_block_quantized_from_file: invalid "
            "disk-resident GBQ arguments (data=%lld scales=%lld "
            "zero_points=%lld)\n",
            (long long)data_constant_index, (long long)scales_constant_index,
            (long long)zero_points_constant_index);
    return -1;
  }

  if (scalesOnDisk && (!scales_shape || scales_rank != data_rank ||
                       scales_shape[0] != data_shape[0])) {
    fprintf(stderr, "error: [REAL] wrap_gather_block_quantized_from_file: disk "
                    "scales must have the same rank and row count as data\n");
    return -1;
  }

  // Quantized storage has one byte per stored element. Disk-resident scales
  // and zero points are kept in row-aligned compact buffers as well.
  auto rowBytes = [&](const int64_t *shape, int64_t rank, int64_t element_bytes,
                      int64_t *result) {
    int64_t elements = 1;
    for (int64_t dim = 1; dim < rank; ++dim) {
      if (shape[dim] < 0 ||
          (shape[dim] != 0 &&
           elements > std::numeric_limits<int64_t>::max() / shape[dim]))
        return false;
      elements *= shape[dim];
    }
    if (element_bytes <= 0 ||
        (elements != 0 &&
         elements > std::numeric_limits<int64_t>::max() / element_bytes))
      return false;
    *result = elements * element_bytes;
    return true;
  };
  int64_t data_row_bytes = 0;
  if (!rowBytes(data_shape, data_rank, 1, &data_row_bytes) ||
      data_shape[0] <= 0 || data_row_bytes <= 0) {
    fprintf(stderr,
            "error: [REAL] wrap_gather_block_quantized_from_file: invalid "
            "data row shape\n");
    return -1;
  }

  int64_t num_indices = 1;
  for (int64_t i = 0; i < indices_rank; ++i) {
    if (indices_shape[i] < 0 ||
        (indices_shape[i] != 0 &&
         num_indices > std::numeric_limits<int64_t>::max() / indices_shape[i]))
      return -1;
    num_indices *= indices_shape[i];
  }
  if (num_indices == 0) {
    return 0;
  }

  int64_t scale_row_bytes = 0;
  int64_t zero_point_row_bytes = 0;
  int64_t scale_row_elements = 0;
  if (scalesOnDisk) {
    int64_t scale_element_bytes = hipdnn_ep_datatype_size(scales_dtype);
    if (!rowBytes(scales_shape, scales_rank, scale_element_bytes,
                  &scale_row_bytes) ||
        scale_row_bytes <= 0) {
      fprintf(stderr,
              "error: [REAL] wrap_gather_block_quantized_from_file: invalid "
              "disk scales row shape\n");
      return -1;
    }
    scale_row_elements = scale_row_bytes / scale_element_bytes;
    if (zeroPointsOnDisk) {
      if ((bits != 4 && bits != 8) ||
          scale_row_elements > (std::numeric_limits<int64_t>::max() - 7) / bits)
        return -1;
      zero_point_row_bytes = (scale_row_elements * bits + 7) / 8;
      if (zero_point_row_bytes <= 0)
        return -1;
    }
  }

  auto checkedRowsSize = [&](int64_t bytes, size_t *result) {
    if (bytes <= 0 ||
        static_cast<uint64_t>(num_indices) >
            std::numeric_limits<size_t>::max() / static_cast<uint64_t>(bytes))
      return false;
    *result = static_cast<size_t>(num_indices) * static_cast<size_t>(bytes);
    return true;
  };
  size_t data_rows_size = 0;
  size_t scale_rows_size = 0;
  size_t zero_points_rows_size = 0;
  if (!checkedRowsSize(data_row_bytes, &data_rows_size) ||
      (scalesOnDisk && !checkedRowsSize(scale_row_bytes, &scale_rows_size)) ||
      (zeroPointsOnDisk &&
       !checkedRowsSize(zero_point_row_bytes, &zero_points_rows_size)))
    return -1;

  constexpr size_t kWorkspaceAlignment = 256;
  auto alignWorkspace = [=](size_t size, size_t *aligned) {
    if (size > std::numeric_limits<size_t>::max() - (kWorkspaceAlignment - 1))
      return false;
    *aligned = (size + kWorkspaceAlignment - 1) & ~(kWorkspaceAlignment - 1);
    return true;
  };
  size_t scale_offset = 0;
  size_t zero_points_offset = 0;
  size_t workspace_size = data_rows_size;
  if (scalesOnDisk) {
    if (!alignWorkspace(workspace_size, &scale_offset) ||
        scale_rows_size > std::numeric_limits<size_t>::max() - scale_offset)
      return -1;
    workspace_size = scale_offset + scale_rows_size;
  }
  if (zeroPointsOnDisk) {
    if (!alignWorkspace(workspace_size, &zero_points_offset) ||
        zero_points_rows_size >
            std::numeric_limits<size_t>::max() - zero_points_offset)
      return -1;
    workspace_size = zero_points_offset + zero_points_rows_size;
  }
  if (hipdnn_ep_state_ensure_workspace(state, workspace_size) != 0)
    return -1;

  auto *workspace =
      static_cast<uint8_t *>(hipdnn_ep_state_get_workspace(state));
  void *data_rows = workspace;
  void *scale_rows =
      scalesOnDisk ? static_cast<void *>(workspace + scale_offset) : nullptr;
  void *zero_points_rows =
      zeroPointsOnDisk ? static_cast<void *>(workspace + zero_points_offset)
                       : nullptr;

  int64_t index_bytes = indices_dtype == HIPDNN_EP_DATATYPE_INT64 ? 8 : 4;
  int64_t disk_indices[3] = {data_constant_index, scales_constant_index,
                             zero_points_constant_index};
  int64_t disk_row_bytes[3] = {data_row_bytes, scale_row_bytes,
                               zero_point_row_bytes};
  void *disk_destinations[3] = {data_rows, scale_rows, zero_points_rows};
  int64_t disk_table_count =
      1 + (scalesOnDisk ? 1 : 0) + (zeroPointsOnDisk ? 1 : 0);
  if (hipdnn_ep_disk_constants_gather_rows(state, disk_indices, disk_row_bytes,
                                           disk_destinations, disk_table_count,
                                           indices, num_indices, index_bytes,
                                           data_shape[0]) != 0) {
    return -1;
  }

  int64_t compact_scales_shape[8];
  const int64_t *kernel_scales_shape = scales_shape;
  int compact_flags = HIP_GBQ_COMPACT_DATA_ROWS;
  if (scalesOnDisk) {
    if (scales_rank > static_cast<int64_t>(sizeof(compact_scales_shape) /
                                           sizeof(compact_scales_shape[0])))
      return -1;
    std::copy(scales_shape, scales_shape + scales_rank, compact_scales_shape);
    compact_scales_shape[0] = num_indices;
    kernel_scales_shape = compact_scales_shape;
    compact_flags |= HIP_GBQ_COMPACT_AUX_ROWS;
  }
  return gather_block_quantized(
      state, data_rows, indices, scalesOnDisk ? scale_rows : scales,
      zeroPointsOnDisk ? zero_points_rows : zero_points, output, data_shape,
      data_rank, indices_shape, indices_rank, kernel_scales_shape, scales_rank,
      output_shape, output_rank, bits, block_size, gather_axis, quantize_axis,
      data_dtype, indices_dtype, scales_dtype, compact_flags);
}

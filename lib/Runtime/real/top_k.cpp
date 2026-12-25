/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "hip_custom_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <numeric>
#include <string>
#include <vector>

namespace {

constexpr int kTopKDeviceMax = 256;
constexpr int kTopKMaxRank = 8;

int top_k_hipdnn_to_hip_dtype(int64_t hipdnn_type) {
  switch (hipdnn_type) {
  case HIPDNN_EP_DATATYPE_FLOAT:
    return HIP_DTYPE_FLOAT32;
  case HIPDNN_EP_DATATYPE_HALF:
    return HIP_DTYPE_FLOAT16;
  case HIPDNN_EP_DATATYPE_BFLOAT16:
    return HIP_DTYPE_BFLOAT16;
  case HIPDNN_EP_DATATYPE_DOUBLE:
    return HIP_DTYPE_FLOAT64;
  case HIPDNN_EP_DATATYPE_INT8:
    return HIP_DTYPE_INT8;
  case HIPDNN_EP_DATATYPE_UINT8:
    return HIP_DTYPE_UINT8;
  case HIPDNN_EP_DATATYPE_INT16:
    return HIP_DTYPE_INT16;
  case HIPDNN_EP_DATATYPE_UINT16:
    return HIP_DTYPE_UINT16;
  case HIPDNN_EP_DATATYPE_INT32:
    return HIP_DTYPE_INT32;
  case HIPDNN_EP_DATATYPE_INT64:
    return HIP_DTYPE_INT64;
  default:
    return -1;
  }
}

// The element types host_top_k compares: floats through double, integers
// exactly as int64_t.
bool topk_host_supported(int64_t data_type) {
  switch (data_type) {
  case HIPDNN_EP_DATATYPE_HALF:
  case HIPDNN_EP_DATATYPE_FLOAT:
  case HIPDNN_EP_DATATYPE_DOUBLE:
    return true;
  default:
    return hipdnn_ep_datatype_is_integer(data_type);
  }
}

template <typename T> T topk_load(const char *element) {
  T value;
  memcpy(&value, element, sizeof(value));
  return value;
}

// Integers compare as int64_t: a double key would round values above 2**53.
int64_t topk_int_key(const char *element, int64_t data_type) {
  switch (data_type) {
  case HIPDNN_EP_DATATYPE_INT8:
    return topk_load<int8_t>(element);
  case HIPDNN_EP_DATATYPE_UINT8:
    return topk_load<uint8_t>(element);
  case HIPDNN_EP_DATATYPE_INT16:
    return topk_load<int16_t>(element);
  case HIPDNN_EP_DATATYPE_UINT16:
    return topk_load<uint16_t>(element);
  case HIPDNN_EP_DATATYPE_INT32:
    return topk_load<int32_t>(element);
  case HIPDNN_EP_DATATYPE_INT64:
    return topk_load<int64_t>(element);
  default:
    // topk_host_supported admits no other integer type.
    std::abort();
  }
}

double topk_float_key(const char *element, int64_t data_type) {
  switch (data_type) {
  case HIPDNN_EP_DATATYPE_HALF:
    return __half2float(topk_load<__half>(element));
  case HIPDNN_EP_DATATYPE_FLOAT:
    return topk_load<float>(element);
  case HIPDNN_EP_DATATYPE_DOUBLE:
    return topk_load<double>(element);
  default:
    // topk_host_supported admits no other floating type.
    std::abort();
  }
}

// The order of hip.top_k (HipOps.td) as a strict weak order, NaN included:
// NaN compares greater than every number, so largest = true puts NaNs first and
// largest = false puts them after every number; equal elements (NaNs equal to
// each other, -0.0 equal to +0.0) come by lower index.
bool topk_host_before(double left, int64_t lhs, double right, int64_t rhs,
                      bool largest) {
  const bool left_nan = std::isnan(left);
  const bool right_nan = std::isnan(right);
  if (left_nan || right_nan) {
    if (left_nan && right_nan)
      return lhs < rhs;
    return largest ? left_nan : right_nan;
  }
  if (left == right)
    return lhs < rhs;
  return largest ? left > right : left < right;
}

// Integers have no NaN: the same order, compared exactly as int64_t.
bool topk_host_before(int64_t left, int64_t lhs, int64_t right, int64_t rhs,
                      bool largest) {
  if (left == right)
    return lhs < rhs;
  return largest ? left > right : left < right;
}

// The device kernel covers K up to 256 and, above that, full sorts of a
// contiguous last axis. Other large K (partial TopK, a non-last axis), f64,
// which the device kernel would compare in f32, and the integer types, which it
// has no kernel for, are selected here.
int host_top_k(hipStream_t stream, const void *x, void *values, void *indices,
               int64_t axis, int64_t largest, int64_t rank,
               const int64_t *x_shape, int64_t num_elements, int64_t k,
               int64_t data_type) {
  if (!topk_host_supported(data_type)) {
    fprintf(stderr, "[REAL] wrap_top_k: unsupported host data_type=%s\n",
            hipdnn_ep_datatype_name(data_type));
    return -1;
  }
  const int64_t element_size = hipdnn_ep_datatype_size(data_type);
  if (axis < 0)
    axis += rank;
  if (rank <= 0 || rank > kTopKMaxRank || axis < 0 || axis >= rank || k < 0)
    return -1;
  int64_t axis_size = x_shape[axis];
  if (axis_size < 0 || k > axis_size)
    return -1;
  int64_t num_rows = 1;
  for (int64_t dim = 0; dim < rank; ++dim)
    if (dim != axis)
      num_rows *= x_shape[dim];
  if (num_rows < 0 || axis_size < 0 || num_elements < num_rows * axis_size)
    return -1;

  int64_t in_stride[kTopKMaxRank];
  int64_t out_stride[kTopKMaxRank];
  int64_t out_shape[kTopKMaxRank];
  in_stride[rank - 1] = 1;
  out_stride[rank - 1] = 1;
  for (int64_t dim = 0; dim < rank; ++dim)
    out_shape[dim] = dim == axis ? k : x_shape[dim];
  for (int64_t dim = rank - 2; dim >= 0; --dim) {
    in_stride[dim] = in_stride[dim + 1] * x_shape[dim + 1];
    out_stride[dim] = out_stride[dim + 1] * out_shape[dim + 1];
  }

  std::vector<char> host_x(static_cast<size_t>(num_elements) * element_size);
  std::vector<char> host_values(static_cast<size_t>(num_rows * k) *
                                element_size);
  std::vector<int64_t> host_indices(static_cast<size_t>(num_rows * k));
  if (!host_x.empty() &&
      hipMemcpyAsync(host_x.data(), x, host_x.size(), hipMemcpyDeviceToHost,
                     stream) != hipSuccess)
    return -1;
  if (hipStreamSynchronize(stream) != hipSuccess)
    return -1;

  std::vector<int64_t> order(static_cast<size_t>(axis_size));
  const char *input = host_x.data();
  const bool integer = hipdnn_ep_datatype_is_integer(data_type);
  for (int64_t row = 0; row < num_rows; ++row) {
    int64_t coords[kTopKMaxRank] = {};
    int64_t rest = row;
    for (int64_t dim = rank - 1; dim >= 0; --dim) {
      if (dim == axis)
        continue;
      coords[dim] = x_shape[dim] > 0 ? rest % x_shape[dim] : 0;
      if (x_shape[dim] > 0)
        rest /= x_shape[dim];
    }
    int64_t base = 0;
    for (int64_t dim = 0; dim < rank; ++dim)
      if (dim != axis)
        base += coords[dim] * in_stride[dim];
    std::iota(order.begin(), order.end(), 0);
    auto element_at = [&](int64_t index) {
      return input + (base + index * in_stride[axis]) * element_size;
    };
    // The order of hip.top_k for integer and float keys (topk_host_before).
    auto select = [&](auto key_of) {
      std::partial_sort(order.begin(), order.begin() + k, order.end(),
                        [&](int64_t lhs, int64_t rhs) {
                          return topk_host_before(key_of(lhs), lhs, key_of(rhs),
                                                  rhs, largest != 0);
                        });
    };
    if (integer)
      select([&](int64_t index) {
        return topk_int_key(element_at(index), data_type);
      });
    else
      select([&](int64_t index) {
        return topk_float_key(element_at(index), data_type);
      });
    int64_t out_base = 0;
    for (int64_t dim = 0; dim < rank; ++dim)
      if (dim != axis)
        out_base += coords[dim] * out_stride[dim];
    for (int64_t slot = 0; slot < k; ++slot) {
      int64_t index = order[static_cast<size_t>(slot)];
      memcpy(host_values.data() +
                 (out_base + slot * out_stride[axis]) * element_size,
             input + (base + index * in_stride[axis]) * element_size,
             static_cast<size_t>(element_size));
      host_indices[static_cast<size_t>(out_base + slot * out_stride[axis])] =
          index;
    }
  }

  if ((!host_values.empty() &&
       hipMemcpyAsync(values, host_values.data(), host_values.size(),
                      hipMemcpyHostToDevice, stream) != hipSuccess) ||
      (!host_indices.empty() &&
       hipMemcpyAsync(indices, host_indices.data(),
                      host_indices.size() * sizeof(int64_t),
                      hipMemcpyHostToDevice, stream) != hipSuccess) ||
      hipStreamSynchronize(stream) != hipSuccess)
    return -1;
  return 0;
}

} // namespace

int wrap_top_k_kvalue(RuntimeState *state, void *x, void *k, int64_t k_value,
                      void *values, void *indices, int64_t axis,
                      int64_t largest, int64_t sorted, int64_t rank,
                      const int64_t *x_shape, int64_t num_elements,
                      int64_t data_type) {
  OP_PROFILE(
      "top_k",
      [&] {
        char b[64];
        snprintf(b, sizeof(b), "r%lld:axis=%lld:%s", (long long)rank,
                 (long long)axis, hipdnn_ep_datatype_name(data_type));
        return std::string(b);
      },
      state);

  // main_graph drops this return value, so a nonzero status must also land in
  // the device error flag that inference_compute reads after the stream sync.
  auto finish = [&](int status) {
    if (status != 0)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };

  const bool k_known = k_value >= 0;
  if (!state || !x || (!k_known && !k) || !values || !indices || !x_shape) {
    RUNTIME_DEBUG_LOG("[REAL] wrap_top_k: null argument\n");
    return finish(-1);
  }

  int hip_dtype = top_k_hipdnn_to_hip_dtype(data_type);
  if (hip_dtype < 0) {
    fprintf(stderr, "[REAL] wrap_top_k: unsupported data_type=%lld\n",
            (long long)data_type);
    return finish(-1);
  }

  void *stream = hipdnn_ep_state_get_stream(state);
  int64_t k_val = k_value;
  if (!k_known) {
    // K is computed on the device, so the host must read it. The readback
    // waits for the stream, which a compile-time K avoids.
    hipError_t err =
        hipMemcpy(&k_val, k, sizeof(int64_t), hipMemcpyDeviceToHost);
    if (err != hipSuccess) {
      fprintf(stderr, "[REAL] wrap_top_k: failed to read K: %s\n",
              hipGetErrorString(err));
      return finish(-1);
    }
    err = hipStreamSynchronize(static_cast<hipStream_t>(stream));
    if (err != hipSuccess) {
      fprintf(stderr, "[REAL] wrap_top_k: stream sync failed: %s\n",
              hipGetErrorString(err));
      return finish(-1);
    }
  }

  auto run_on_host = [&] {
    RUNTIME_DEBUG_LOG(
        "[REAL] wrap_top_k: axis=%lld, k=%lld, dtype=%s -> host\n",
        (long long)axis, (long long)k_val, hipdnn_ep_datatype_name(data_type));
    return finish(host_top_k(static_cast<hipStream_t>(stream), x, values,
                             indices, axis, largest, rank, x_shape,
                             num_elements, k_val, data_type));
  };

  const bool device_dtype =
      hip_dtype == HIP_DTYPE_FLOAT16 || hip_dtype == HIP_DTYPE_FLOAT32;
  if (!device_dtype || !hip_top_k_device_supported(axis, rank, x_shape, k_val))
    return run_on_host();

  void *workspace = nullptr;
  size_t workspace_bytes = 0;
  const size_t needed = hip_top_k_workspace_bytes(axis, rank, x_shape, k_val);
  if (needed > 0 && hipdnn_ep_state_ensure_workspace(state, needed) == 0) {
    workspace = hipdnn_ep_state_get_workspace(state);
    workspace_bytes = hipdnn_ep_state_get_workspace_size(state);
  }
  // The device full sort needs its key workspace; the K <= 256 paths do not.
  if (k_val > kTopKDeviceMax && workspace_bytes < needed)
    return run_on_host();

  RUNTIME_DEBUG_LOG(
      "[REAL] wrap_top_k: axis=%lld, k=%lld, rank=%lld, largest=%lld, "
      "sorted=%lld, dtype=%s, workspace=%zu/%zu -> hip_top_k\n",
      (long long)axis, (long long)k_val, (long long)rank, (long long)largest,
      (long long)sorted, hipdnn_ep_datatype_name(data_type), workspace_bytes,
      needed);

  return finish(hip_top_k(stream, x, values, indices, axis, largest, sorted,
                          rank, x_shape, k_val, hip_dtype, workspace,
                          workspace_bytes));
}

int wrap_top_k(RuntimeState *state, void *x, void *k, void *values,
               void *indices, int64_t axis, int64_t largest, int64_t sorted,
               int64_t rank, const int64_t *x_shape, int64_t num_elements,
               int64_t data_type) {
  // Bitcode compiled before k_value existed. It has no compile-time K, so the
  // runtime reads k. The argument order matches that bitcode.
  return wrap_top_k_kvalue(state, x, k, /*k_value=*/-1, values, indices, axis,
                           largest, sorted, rank, x_shape, num_elements,
                           data_type);
}

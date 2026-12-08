/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip_custom_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <climits>
#include <cmath>
#include <cstdlib>
#include <type_traits>

namespace hipdnn {

hipError_t TryLaunchPagedChunkedGdn(
    hipStream_t stream, const void *query, const void *key, const void *value,
    const float *decay, const float *beta, const float *past, const float *aLog,
    const float *dtBias, void *output, float *present, int tokens, int keyHeads,
    int valueHeads, bool packed, float scale, const int *error,
    const int32_t *captureActive, float *updates, int capacity, bool &launched);

} // namespace hipdnn

namespace {

constexpr int kThreads = 256;

__global__ void ValidateLengths(const int32_t *cu, int tokens, int batch,
                                int *error) {
  int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b < batch &&
      (cu[0] != 0 || cu[batch] != tokens || cu[b] < 0 ||
       cu[b + 1] < cu[b] || cu[b + 1] > tokens))
    atomicExch(error, -1);
}

__device__ int CaptureCount(const int32_t *counts, int batch, int capacity,
                           int length) {
  int count = counts[batch];
  count = count < 0 ? 0 : count > capacity ? capacity : count;
  return count > length ? length : count;
}

template <typename T, bool Capture = false>
__global__ void CausalConv(
    const T *input, const T *weight, const int32_t *cu,
    const T *bias, const T *past, T *output, T *present,
    int channels, const int *error, const int32_t *capture_count,
    T *updates, int capacity) {
  if (*error)
    return;
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels)
    return;
  int b = blockIdx.y;
  int captured = 0;
  if constexpr (Capture) {
    captured = CaptureCount(capture_count, b, capacity, cu[b + 1] - cu[b]);
    for (int t = 0; t < capacity; ++t)
      updates[(static_cast<int64_t>(b) * capacity + t) * channels + c] = T(0);
  }
  int64_t offset = (static_cast<int64_t>(b) * channels + c) * 3;
  T history[3] = {past[offset], past[offset + 1], past[offset + 2]};
  for (int t = cu[b]; t < cu[b + 1]; ++t) {
    int64_t index = static_cast<int64_t>(t) * channels + c;
    T current = input[index];
    if constexpr (Capture)
      if (t - cu[b] < captured)
        updates[(static_cast<int64_t>(b) * capacity + t - cu[b]) * channels + c] = current;
    float sum = static_cast<float>(bias[c]);
    for (int j = 0; j < 3; ++j)
      sum += static_cast<float>(history[j]) * static_cast<float>(weight[c * 4 + j]);
    sum += static_cast<float>(current) * static_cast<float>(weight[c * 4 + 3]);
    output[index] = static_cast<T>(sum / (1.0f + expf(-sum)));
    history[0] = history[1];
    history[1] = history[2];
    history[2] = current;
  }
  for (int j = 0; j < 3; ++j)
    present[offset + j] = history[j];
}

__device__ float WaveSum(float value) {
  for (int delta = warpSize / 2; delta > 0; delta /= 2)
    value += __shfl_down(value, delta);
  return __shfl(value, 0);
}

template <typename T, bool Capture = false>
__global__ void GatedDelta(
    const T *query, const T *key, const T *value,
    const int32_t *cu, const float *decay, const float *beta,
    const float *past, const float *a_log, const float *dt_bias,
    T *output, float *present, int key_heads, int value_heads, bool packed_qkv,
    float scale, const int *error, const int32_t *capture_count,
    const int32_t *active, float *updates, int capacity, bool only_capture) {
  if (*error)
    return;
  if constexpr (Capture)
    if (only_capture && !*active)
      return;
  const int lane = threadIdx.x % warpSize;
  const int row = blockIdx.x * (kThreads / warpSize) + threadIdx.x / warpSize;
  if (row >= 128)
    return;
  const int h = blockIdx.y, b = blockIdx.z;
  const int kh = h / (value_heads / key_heads);
  int captured = 0;
  float *update_decay = nullptr, *update_key = nullptr, *update_delta = nullptr;
  if constexpr (Capture) {
    const int64_t row_width =
        static_cast<int64_t>(capacity) * (value_heads + key_heads * 128 + value_heads * 128);
    update_decay = updates + b * row_width;
    update_key = update_decay + capacity * value_heads;
    update_delta = update_key + capacity * key_heads * 128;
    if (*active) {
      captured = CaptureCount(capture_count, b, capacity, cu[b + 1] - cu[b]);
    } else {
      for (int t = 0; t < capacity; ++t) {
        if (row == 0 && lane == 0)
          update_decay[t * value_heads + h] = 0;
        if (row == 0 && h % (value_heads / key_heads) == 0)
          for (int d = lane; d < 128; d += warpSize)
            update_key[(t * key_heads + kh) * 128 + d] = 0;
        if (lane == 0)
          update_delta[(t * value_heads + h) * 128 + row] = 0;
      }
    }
  }
  const int64_t state_base =
      ((static_cast<int64_t>(b) * value_heads + h) * 128 + row) * 128;
  // Each wave owns one V-major state row, including across aliased updates.
  float state[4];
  for (int d = lane, i = 0; d < 128; d += warpSize, ++i)
    state[i] = past[state_base + d];
  for (int t = cu[b]; t < cu[b + 1]; ++t) {
    const int64_t qbase = (static_cast<int64_t>(t) *
                           (packed_qkv ? 2 * key_heads + value_heads : key_heads) +
                           kh) * 128;
    const int64_t kbase = qbase + (packed_qkv ? key_heads * 128 : 0);
    const int64_t output_base =
        (static_cast<int64_t>(t) * value_heads + h) * 128;
    const int64_t vbase = packed_qkv
                              ? static_cast<int64_t>(t) *
                                        (2 * key_heads + value_heads) * 128 +
                                    (2 * key_heads + h) * 128
                              : output_base;
    float q[4], k[4], qnorm = 0, knorm = 0;
    for (int d = lane, i = 0; d < 128; d += warpSize, ++i) {
      q[i] = static_cast<float>(query[qbase + d]);
      k[i] = static_cast<float>(key[kbase + d]);
      qnorm += q[i] * q[i];
      knorm += k[i] * k[i];
    }
    qnorm = rsqrtf(WaveSum(qnorm) + 1e-12f);
    knorm = rsqrtf(WaveSum(knorm) + 1e-12f);
    const int64_t gate_index = static_cast<int64_t>(t) * value_heads + h;
    const float z = decay[gate_index] + dt_bias[h];
    const float softplus = fmaxf(z, 0.0f) + log1pf(expf(-fabsf(z)));
    const float factor = expf(-expf(a_log[h]) * softplus);
    float retrieved = 0;
    for (int d = lane, i = 0; d < 128; d += warpSize, ++i) {
      q[i] *= qnorm;
      k[i] *= knorm;
      state[i] *= factor;
      retrieved += state[i] * k[i];
    }
    retrieved = WaveSum(retrieved);
    const float delta = (static_cast<float>(value[vbase + row]) - retrieved) /
                        (1.0f + expf(-beta[gate_index]));
    if constexpr (Capture) {
      const int step = t - cu[b];
      if (step < captured) {
        if (row == 0 && lane == 0)
          update_decay[step * value_heads + h] = factor;
        if (row == 0 && h % (value_heads / key_heads) == 0)
          for (int d = lane, i = 0; d < 128; d += warpSize, ++i)
            update_key[(step * key_heads + kh) * 128 + d] = k[i];
        if (lane == 0)
          update_delta[(step * value_heads + h) * 128 + row] = delta;
      }
    }
    float result = 0;
    for (int d = lane, i = 0; d < 128; d += warpSize, ++i) {
      state[i] += k[i] * delta;
      result += state[i] * q[i];
    }
    result = WaveSum(result);
    if (lane == 0)
      output[output_base + row] = static_cast<T>(result * scale);
  }
  for (int d = lane, i = 0; d < 128; d += warpSize, ++i)
    present[state_base + d] = state[i];
}

// Wave32 variant: each wave owns 8 state rows, 4 lanes per row with a
// 32-wide key slice per lane, so per-token reductions need 2 shuffles.
constexpr int kRowsThreads = 128;
constexpr int kRowsPerWave = 8;
constexpr int kSlice = 32;

__device__ __forceinline__ float QuadSum(float value) {
  value += __shfl_xor(value, 1);
  value += __shfl_xor(value, 2);
  return value;
}

template <typename T, bool Capture = false>
__global__ void __launch_bounds__(kRowsThreads) GatedDeltaRows(
    const T *query, const T *key, const T *value,
    const int32_t *cu, const float *decay, const float *beta,
    const float *past, const float *a_log, const float *dt_bias,
    T *output, float *present, int key_heads, int value_heads, bool packed_qkv,
    float scale, const int *error, const int32_t *capture_count,
    const int32_t *active, float *updates, int capacity, bool only_capture) {
  if (*error)
    return;
  if constexpr (Capture)
    if (only_capture && !*active)
      return;
  const int lane = threadIdx.x % 32;
  const int wave = threadIdx.x / 32;
  const int slice = lane % 4;
  const int row =
      (blockIdx.x * (kRowsThreads / 32) + wave) * kRowsPerWave + lane / 4;
  const int h = blockIdx.y, b = blockIdx.z;
  const int kh = h / (value_heads / key_heads);
  const bool key_owner = row == 0 && h % (value_heads / key_heads) == 0;
  const int d0 = slice * kSlice;
  int captured = 0;
  float *update_decay = nullptr, *update_key = nullptr, *update_delta = nullptr;
  if constexpr (Capture) {
    const int64_t row_width =
        static_cast<int64_t>(capacity) * (value_heads + key_heads * 128 + value_heads * 128);
    update_decay = updates + b * row_width;
    update_key = update_decay + capacity * value_heads;
    update_delta = update_key + capacity * key_heads * 128;
    if (*active) {
      captured = CaptureCount(capture_count, b, capacity, cu[b + 1] - cu[b]);
    } else {
      for (int t = 0; t < capacity; ++t) {
        if (row == 0 && slice == 0)
          update_decay[t * value_heads + h] = 0;
        if (key_owner)
          for (int j = 0; j < kSlice; ++j)
            update_key[(t * key_heads + kh) * 128 + d0 + j] = 0;
        if (slice == 0)
          update_delta[(t * value_heads + h) * 128 + row] = 0;
      }
    }
  }
  const int64_t state_base =
      ((static_cast<int64_t>(b) * value_heads + h) * 128 + row) * 128 + d0;
  float state[kSlice];
#pragma unroll
  for (int j = 0; j < kSlice; ++j)
    state[j] = past[state_base + j];
  const float decay_scale = expf(a_log[h]);
  const float bias = dt_bias[h];
  for (int t = cu[b]; t < cu[b + 1]; ++t) {
    const int64_t qbase = (static_cast<int64_t>(t) *
                           (packed_qkv ? 2 * key_heads + value_heads : key_heads) +
                           kh) * 128 + d0;
    const int64_t kbase = qbase + (packed_qkv ? key_heads * 128 : 0);
    const int64_t output_base =
        (static_cast<int64_t>(t) * value_heads + h) * 128;
    const int64_t vbase = packed_qkv
                              ? static_cast<int64_t>(t) *
                                        (2 * key_heads + value_heads) * 128 +
                                    (2 * key_heads + h) * 128
                              : output_base;
    const int64_t gate_index = static_cast<int64_t>(t) * value_heads + h;
    const float v = static_cast<float>(value[vbase + row]);
    const float z = decay[gate_index] + bias;
    const float g = beta[gate_index];
    float q[kSlice], k[kSlice], qnorm = 0, knorm = 0;
#pragma unroll
    for (int j = 0; j < kSlice; ++j) {
      q[j] = static_cast<float>(query[qbase + j]);
      k[j] = static_cast<float>(key[kbase + j]);
      qnorm += q[j] * q[j];
      knorm += k[j] * k[j];
    }
    qnorm = rsqrtf(QuadSum(qnorm) + 1e-12f);
    knorm = rsqrtf(QuadSum(knorm) + 1e-12f);
    const float softplus = fmaxf(z, 0.0f) + log1pf(expf(-fabsf(z)));
    const float factor = expf(-decay_scale * softplus);
    float retrieved = 0;
#pragma unroll
    for (int j = 0; j < kSlice; ++j) {
      q[j] *= qnorm;
      k[j] *= knorm;
      state[j] *= factor;
      retrieved += state[j] * k[j];
    }
    retrieved = QuadSum(retrieved);
    const float delta = (v - retrieved) / (1.0f + expf(-g));
    if constexpr (Capture) {
      const int step = t - cu[b];
      if (step < captured) {
        if (row == 0 && slice == 0)
          update_decay[step * value_heads + h] = factor;
        if (key_owner)
          for (int j = 0; j < kSlice; ++j)
            update_key[(step * key_heads + kh) * 128 + d0 + j] = k[j];
        if (slice == 0)
          update_delta[(step * value_heads + h) * 128 + row] = delta;
      }
    }
    float result = 0;
#pragma unroll
    for (int j = 0; j < kSlice; ++j) {
      state[j] += k[j] * delta;
      result += state[j] * q[j];
    }
    result = QuadSum(result);
    if (slice == 0)
      output[output_base + row] = static_cast<T>(result * scale);
  }
#pragma unroll
  for (int j = 0; j < kSlice; ++j)
    present[state_base + j] = state[j];
}

bool GatedDeltaRowsEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("HIPDNN_EP_EXPERIMENTAL_GDN_ROWS");
    return value && value[0] == '1' && value[1] == '\0';
  }();
  return enabled;
}

bool GatedDeltaChunkedEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("HIPDNN_EP_EXPERIMENTAL_GDN_CHUNKED");
    return value && value[0] == '1' && value[1] == '\0';
  }();
  return enabled;
}

template <typename T>
__global__ void GatedNorm(const T *input, const T *weight,
                          const T *gate, T *output, float epsilon,
                          const int *error) {
  if (*error)
    return;
  __shared__ float sums[128];
  const int d = threadIdx.x;
  const int64_t index = static_cast<int64_t>(blockIdx.x) * 128 + d;
  const float x = static_cast<float>(input[index]);
  sums[d] = x * x;
  __syncthreads();
  for (int stride = 64; stride; stride /= 2) {
    if (d < stride)
      sums[d] += sums[d + stride];
    __syncthreads();
  }
  const float z = static_cast<float>(gate[index]);
  output[index] = static_cast<T>(x * rsqrtf(sums[0] / 128 + epsilon) *
                              static_cast<float>(weight[d]) *
                              (z / (1.0f + expf(-z))));
}

__global__ void ValidatePositions(const int64_t *positions, int64_t count,
                                  int64_t length, int *error) {
  int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count && (positions[index] < 0 || positions[index] >= length))
    atomicExch(error, -1);
}

__global__ void MRotary(const float *input, const int64_t *positions,
                        const float *cos_cache, const float *sin_cache,
                        float *output, int tokens, int heads,
                        const int *error) {
  if (*error)
    return;
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= static_cast<int64_t>(tokens) * heads * 256)
    return;
  const int d = index % 256;
  if (d >= 64) {
    output[index] = input[index];
    return;
  }
  const int token = index / (heads * 256);
  const int col = d % 32;
  const int axis = col % 3 == 1 && col < 33 ? 1
                   : col % 3 == 2 && col < 30 ? 2
                                             : 0;
  const int64_t position = positions[static_cast<int64_t>(axis) * tokens + token];
  const int64_t cache_index = position * 32 + col;
  const float partner = input[index + (d < 32 ? 32 : -32)];
  output[index] = input[index] * cos_cache[cache_index] +
                  (d < 32 ? -partner : partner) * sin_cache[cache_index];
}

int ValidatePacked(void *stream, const int32_t *cu, int64_t tokens,
                   int64_t batch, void *error) {
  if (!stream || !cu || !error || tokens <= 0 || tokens > INT_MAX ||
      batch <= 0 || batch > 65535)
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  hipLaunchKernelGGL(ValidateLengths, dim3((batch + kThreads - 1) / kThreads),
                     dim3(kThreads), 0, static_cast<hipStream_t>(stream), cu,
                     static_cast<int>(tokens), static_cast<int>(batch),
                     static_cast<int *>(error));
  return hipdnn_device_execution_status(hipGetLastError());
}

__global__ void ValidateReplay(const int64_t *m, int64_t source_count,
                                int64_t capsule_count, int64_t output_count,
                                const float *source, const float *capsule,
                                const float *output,
                                int *error) {
  if (*error)
    return;
  const int64_t heads = m[5], width = m[6], key_width = m[7], key_heads = m[8];
  const int64_t capacity = m[9], kept = m[10];
  if (heads <= 0 || heads > 65535 || key_heads <= 0 || key_heads > heads ||
      heads % key_heads || width != 128 || key_width != 128 ||
      capacity <= 0 || capacity > 7 || kept <= 0 || kept > capacity) {
    *error = 1;
    return;
  }
  const int64_t state = heads * width * key_width;
  const int64_t offsets[] = {m[0], m[1], m[2], m[3], m[4]};
  const int64_t extents[] = {state, state, capacity * heads,
                             capacity * key_heads * key_width,
                             capacity * heads * width};
  const int64_t sizes[] = {source_count, output_count, capsule_count,
                           capsule_count, capsule_count};
  for (int i = 0; i < 5; ++i) {
    if (offsets[i] < 0 || offsets[i] > sizes[i] ||
        extents[i] > sizes[i] - offsets[i]) {
      *error = 1;
      return;
    }
  }
  if ((source == output && m[0] != m[1]) || capsule == output)
    *error = 1;
}

__global__ void ReplayGatedDelta(const float *source, const float *capsule,
                                 const float *destination, float *output,
                                 int64_t output_count, const int64_t *m,
                                 const int *error) {
  if (*error)
    return;
  const int64_t out = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (out >= output_count)
    return;
  const int64_t heads = m[5], width = m[6], key_width = m[7], key_heads = m[8];
  const int64_t index = out - m[1];
  if (index < 0 || index >= heads * width * key_width) {
    if (destination != output)
      output[out] = destination[out];
    return;
  }
  const int64_t head = index / (width * key_width);
  const int64_t row = index / key_width % width, column = index % key_width;
  const int64_t key_head = head * key_heads / heads;
  float state = source[m[0] + index];
  for (int64_t t = 0; t < m[10]; ++t) {
    state *= capsule[m[2] + t * heads + head];
    state = fmaf(capsule[m[3] + (t * key_heads + key_head) * key_width + column],
                 capsule[m[4] + (t * heads + head) * width + row], state);
  }
  output[out] = state;
}

} // namespace

extern "C" HIP_KERNEL_API int hip_gated_delta_net_state_replay(
    void *stream, const float *source, const float *capsule,
    const float *destination, float *output,
    const int64_t *metadata, int64_t source_count, int64_t capsule_count,
    int64_t output_count, void *error_flag) {
  if (!stream || !source || !capsule || !destination || !output || !metadata || !error_flag ||
      source_count <= 0 || capsule_count <= 0 || output_count <= 0 ||
      output_count > INT32_MAX)
    return hipErrorInvalidValue;
  auto hip_stream = static_cast<hipStream_t>(stream);
  auto *error = static_cast<int *>(error_flag);
  (void)hipGetLastError();
  hipLaunchKernelGGL(ValidateReplay, dim3(1), dim3(1), 0, hip_stream,
                     metadata, source_count, capsule_count, output_count,
                     source, capsule, output, error);
  auto status = hipGetLastError();
  if (status != hipSuccess)
    return hipdnn_device_execution_status(status);
  hipLaunchKernelGGL(ReplayGatedDelta, dim3((output_count + 255) / 256),
                     dim3(256), 0, hip_stream, source, capsule, destination,
                     output, output_count, metadata, error);
  return hipdnn_device_execution_status(hipGetLastError());
}

template <bool Capture>
int RunCausalConv(
    void *stream, const void *input, const void *weight,
    const int32_t *cumulative, const void *bias, const void *past,
    void *output, void *present, int64_t tokens, int64_t batch,
    int64_t channels, void *error_flag, int64_t input_dtype,
    const int32_t *capture_count, void *updates, int64_t capacity) {
  if constexpr (Capture)
    if (!capture_count || !updates || capacity <= 0 || capacity > 7)
      return hipErrorInvalidValue;
  if (!input || !weight || !bias || !past || !output || !present ||
      channels <= 0 || channels > INT_MAX / 4 ||
      (input_dtype != HIP_DTYPE_FLOAT16 && input_dtype != HIP_DTYPE_FLOAT32))
    return hipErrorInvalidValue;
  auto status = ValidatePacked(stream, cumulative, tokens, batch, error_flag);
  if (status != hipSuccess)
    return status;
  const auto launch = [&](auto *type) {
    using T = std::remove_pointer_t<decltype(type)>;
    hipLaunchKernelGGL((CausalConv<T, Capture>),
                     dim3((channels + kThreads - 1) / kThreads, batch),
                     dim3(kThreads), 0, static_cast<hipStream_t>(stream),
                     static_cast<const T *>(input),
                     static_cast<const T *>(weight), cumulative,
                     static_cast<const T *>(bias),
                     static_cast<const T *>(past),
                     static_cast<T *>(output),
                     static_cast<T *>(present), static_cast<int>(channels),
                     static_cast<const int *>(error_flag), capture_count,
                     static_cast<T *>(updates), static_cast<int>(capacity));
  };
  if (input_dtype == HIP_DTYPE_FLOAT32)
    launch(static_cast<float *>(nullptr));
  else
    launch(static_cast<__half *>(nullptr));
  return hipdnn_device_execution_status(hipGetLastError());
}

template <bool Capture>
int RunGatedDelta(
    void *stream, const void *query, const void *key, const void *value,
    const int32_t *cumulative, const float *decay, const float *beta,
    const float *past, const float *a_log, const float *dt_bias,
    void *output, float *present, int64_t tokens, int64_t batch,
    int64_t key_heads, int64_t value_heads, int64_t packed_qkv,
    float scale, void *error_flag,
    int64_t input_dtype, const int32_t *capture_count,
    const int32_t *active, float *updates, int64_t capacity) {
  if constexpr (Capture)
    if (!capture_count || !active || !updates || capacity <= 0 || capacity > 7)
      return hipErrorInvalidValue;
  if (!query || !key || !value || !decay || !beta || !past || !a_log ||
      !dt_bias || !output || !present || key_heads <= 0 ||
      value_heads < key_heads || value_heads > 65535 ||
      value_heads % key_heads != 0 || (packed_qkv != 0 && packed_qkv != 1) ||
      (packed_qkv && (query != key || query != value)) ||
      !std::isfinite(scale) || scale <= 0 ||
      (input_dtype != HIP_DTYPE_FLOAT16 && input_dtype != HIP_DTYPE_FLOAT32))
    return hipErrorInvalidValue;
  auto status = ValidatePacked(stream, cumulative, tokens, batch, error_flag);
  if (status != hipSuccess)
    return status;
  int device = 0;
  status = hipGetDevice(&device);
  if (status != hipSuccess)
    return status;
  int wave_size = 0;
  status = hipDeviceGetAttribute(&wave_size, hipDeviceAttributeWarpSize, device);
  if (status != hipSuccess)
    return status;
  if (wave_size != 32 && wave_size != 64)
    return hipErrorInvalidValue;
  bool chunked = false;
  if (wave_size == 32 && batch == 1 && input_dtype == HIP_DTYPE_FLOAT16 &&
      GatedDeltaChunkedEnabled()) {
    // After ValidatePacked, a single sequence spans [0, tokens). Capture
    // activation is device-side: the chunked and recurrent launches use
    // complementary predicates so replay retains the same exact transitions.
    status = hipdnn::TryLaunchPagedChunkedGdn(
        static_cast<hipStream_t>(stream), query, key, value, decay, beta, past,
        a_log, dt_bias, output, present, static_cast<int>(tokens),
        static_cast<int>(key_heads), static_cast<int>(value_heads),
        packed_qkv != 0, scale, static_cast<const int *>(error_flag), active,
        updates, static_cast<int>(capacity), chunked);
    if (status != hipSuccess || (chunked && !Capture))
      return hipdnn_device_execution_status(status);
  }
  const auto launch = [&](auto *type) {
    using T = std::remove_pointer_t<decltype(type)>;
    if (wave_size == 32 && GatedDeltaRowsEnabled()) {
      hipLaunchKernelGGL((GatedDeltaRows<T, Capture>),
                       dim3(128 / (kRowsThreads / 32 * kRowsPerWave), value_heads, batch),
                       dim3(kRowsThreads), 0, static_cast<hipStream_t>(stream),
                       static_cast<const T *>(query),
                       static_cast<const T *>(key),
                       static_cast<const T *>(value), cumulative, decay,
                       beta, past, a_log, dt_bias,
                       static_cast<T *>(output), present,
                       static_cast<int>(key_heads), static_cast<int>(value_heads),
                       packed_qkv != 0,
                       scale, static_cast<const int *>(error_flag),
                       capture_count, active, updates, static_cast<int>(capacity),
                       chunked);
      return;
    }
    hipLaunchKernelGGL((GatedDelta<T, Capture>),
                     dim3(128 / (kThreads / wave_size), value_heads, batch),
                     dim3(kThreads), 0, static_cast<hipStream_t>(stream),
                     static_cast<const T *>(query),
                     static_cast<const T *>(key),
                     static_cast<const T *>(value), cumulative, decay,
                     beta, past, a_log, dt_bias,
                     static_cast<T *>(output), present,
                     static_cast<int>(key_heads), static_cast<int>(value_heads),
                     packed_qkv != 0,
                     scale, static_cast<const int *>(error_flag),
                     capture_count, active, updates, static_cast<int>(capacity),
                     chunked);
  };
  if (input_dtype == HIP_DTYPE_FLOAT32)
    launch(static_cast<float *>(nullptr));
  else
    launch(static_cast<__half *>(nullptr));
  return hipdnn_device_execution_status(hipGetLastError());
}

extern "C" HIP_KERNEL_API int hip_varlen_causal_conv(
    void *stream, const void *input, const void *weight,
    const int32_t *cumulative, const void *bias, const void *past,
    void *output, void *present, int64_t tokens, int64_t batch,
    int64_t channels, void *error_flag, int64_t input_dtype) {
  return RunCausalConv<false>(stream, input, weight, cumulative, bias, past,
                              output, present, tokens, batch, channels,
                              error_flag, input_dtype, nullptr, nullptr, 0);
}

extern "C" HIP_KERNEL_API int hip_varlen_causal_conv_updates(
    void *stream, const void *input, const void *weight,
    const int32_t *cumulative, const void *bias, const void *past,
    const int32_t *capture_count, void *output, void *present, void *updates,
    int64_t tokens, int64_t batch, int64_t channels, int64_t capacity,
    void *error_flag, int64_t input_dtype) {
  return RunCausalConv<true>(stream, input, weight, cumulative, bias, past,
                             output, present, tokens, batch, channels,
                             error_flag, input_dtype, capture_count, updates, capacity);
}

extern "C" HIP_KERNEL_API int hip_varlen_gated_delta_net(
    void *stream, const void *query, const void *key, const void *value,
    const int32_t *cumulative, const float *decay, const float *beta,
    const float *past, const float *a_log, const float *dt_bias,
    void *output, float *present, int64_t tokens, int64_t batch,
    int64_t key_heads, int64_t value_heads, int64_t packed_qkv,
    float scale, void *error_flag, int64_t input_dtype) {
  return RunGatedDelta<false>(stream, query, key, value, cumulative, decay, beta,
                              past, a_log, dt_bias, output, present, tokens, batch,
                              key_heads, value_heads, packed_qkv, scale, error_flag, input_dtype,
                              nullptr, nullptr, nullptr, 0);
}

extern "C" HIP_KERNEL_API int hip_varlen_gated_delta_net_updates(
    void *stream, const void *query, const void *key, const void *value,
    const int32_t *cumulative, const float *decay, const float *beta,
    const float *past, const float *a_log, const float *dt_bias,
    const int32_t *capture_count, const int32_t *active,
    void *output, float *present, float *updates, int64_t tokens, int64_t batch,
    int64_t key_heads, int64_t value_heads, int64_t packed_qkv,
    int64_t capacity, float scale,
    void *error_flag, int64_t input_dtype) {
  return RunGatedDelta<true>(stream, query, key, value, cumulative, decay, beta,
                             past, a_log, dt_bias, output, present, tokens, batch,
                             key_heads, value_heads, packed_qkv, scale, error_flag, input_dtype,
                             capture_count, active, updates, capacity);
}

extern "C" HIP_KERNEL_API int hip_hybrid_gated_rms_norm(
    void *stream, const void *input, const void *weight, const void *gate,
    void *output, int64_t rows, int64_t width, float epsilon, void *error_flag,
    int64_t input_dtype) {
  if (!stream || !input || !weight || !gate || !output || !error_flag ||
      rows <= 0 || width <= 0 || width % 128 || width > INT_MAX ||
      rows > INT_MAX / (width / 128) || !std::isfinite(epsilon) || epsilon <= 0 ||
      (input_dtype != HIP_DTYPE_FLOAT16 && input_dtype != HIP_DTYPE_FLOAT32))
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  const auto launch = [&](auto *type) {
    using T = std::remove_pointer_t<decltype(type)>;
    hipLaunchKernelGGL(GatedNorm<T>, dim3(rows * (width / 128)), dim3(128), 0,
                     static_cast<hipStream_t>(stream),
                     static_cast<const T *>(input),
                     static_cast<const T *>(weight),
                     static_cast<const T *>(gate),
                     static_cast<T *>(output), epsilon,
                     static_cast<const int *>(error_flag));
  };
  if (input_dtype == HIP_DTYPE_FLOAT32)
    launch(static_cast<float *>(nullptr));
  else
    launch(static_cast<__half *>(nullptr));
  return hipdnn_device_execution_status(hipGetLastError());
}

extern "C" HIP_KERNEL_API int hip_packed_mrotary_embedding_fp32(
    void *stream, const float *input, const int64_t *positions,
    const float *cos_cache, const float *sin_cache, float *output,
    int64_t tokens, int64_t cache_length, int64_t heads, void *error_flag) {
  if (!stream || !input || !positions || !cos_cache || !sin_cache || !output ||
      !error_flag || input == output || tokens <= 0 || tokens > INT_MAX / 3 ||
      heads <= 0 || heads > 65535 || cache_length <= 0 ||
      cache_length > INT64_MAX / 32 ||
      tokens > static_cast<int64_t>(INT_MAX) * kThreads / (heads * 256))
    return hipErrorInvalidValue;
  auto hip_stream = static_cast<hipStream_t>(stream);
  hipLaunchKernelGGL(ValidatePositions,
                     dim3((tokens * 3 + kThreads - 1) / kThreads),
                     dim3(kThreads), 0, hip_stream, positions, tokens * 3,
                     cache_length, static_cast<int *>(error_flag));
  auto status = hipGetLastError();
  if (status != hipSuccess)
    return status;
  hipLaunchKernelGGL(
      MRotary, dim3((tokens * heads * 256 + kThreads - 1) / kThreads),
      dim3(kThreads), 0, hip_stream, input, positions, cos_cache, sin_cache,
      output, static_cast<int>(tokens), static_cast<int>(heads),
      static_cast<const int *>(error_flag));
  return hipdnn_device_execution_status(hipGetLastError());
}

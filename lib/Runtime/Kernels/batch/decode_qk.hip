/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstring>

namespace {

constexpr unsigned kHead = 128;
constexpr unsigned kHeads = 16;
constexpr unsigned kBranch = kHeads * kHead;
constexpr unsigned kChannels = 3 * kBranch;

__global__ void gdn_qk_norm(const __half *__restrict__ conv,
                               const __half *__restrict__ epsilon,
                               float *__restrict__ q,
                               float *__restrict__ k) {
  const unsigned head = blockIdx.x % kHeads;
  const unsigned branch = blockIdx.x / kHeads % 2;
  const unsigned row = blockIdx.x / (2 * kHeads);
  const unsigned lane = threadIdx.x;
  const float input = __half2float(conv[row * kChannels + branch * kBranch +
                                        head * kHead + lane]);
  __shared__ float tree[kHead];
  __shared__ __half inverse;

  // Keep the materialized square's half rounding before the original
  // reduce_sum_f16_kernel tree. Each lane originally adds to +0 once.
  tree[lane] = 0.0f + __half2float(__float2half(input * input));
  __syncthreads();
  for (unsigned stride = kHead / 2; stride > 0; stride >>= 1) {
    if (lane < stride)
      tree[lane] += tree[lane + stride];
    __syncthreads();
  }
  if (lane == 0) {
    const __half sum = __float2half(tree[0]);
    const __half shifted = __float2half(__half2float(sum) + __half2float(*epsilon));
    const __half root = __float2half(sqrtf(__half2float(shifted)));
    inverse = __float2half(1.0f / __half2float(root));
  }
  __syncthreads();
  const __half normalized = __float2half(input * __half2float(inverse));
  float *output = branch == 0 ? q : k;
  output[row * kBranch + head * kHead + lane] = __half2float(normalized);
}

hipError_t launch_qk_norm(unsigned batch, const __half *conv,
                          const __half *epsilon, float *q, float *k,
                          hipStream_t stream) {
  hipLaunchKernelGGL(gdn_qk_norm, dim3(batch * 2 * kHeads), dim3(kHead),
                     0, stream, conv, epsilon, q, k);
  return hipGetLastError();
}

static bool supportsQkNorm() {
  int device = -1;
  if (hipGetDevice(&device) != hipSuccess)
    return 0;
  // Cache per calling thread and active device, not process-wide device zero.
  static thread_local int previous = -1;
  static thread_local bool supported = false;
  if (previous != device) {
    hipDeviceProp_t props{};
    if (hipGetDeviceProperties(&props, device) != hipSuccess)
      return 0;
    supported = std::strncmp(props.gcnArchName, "gfx1151", 7) == 0 &&
                (props.gcnArchName[7] == '\0' || props.gcnArchName[7] == ':');
    previous = device;
  }
  return supported;
}

int try_qk_norm(void *stream, const __half *conv, const __half *epsilon,
                float *q, float *k, int64_t batch, int64_t length) {
  if (batch < 1 || batch > INT32_MAX / kChannels || length != 1 ||
      !conv || !epsilon || !q || !k || !supportsQkNorm())
    return 0;
  const auto overlaps = [](const void *lhs, size_t lhsSize, const void *rhs,
                           size_t rhsSize) {
    const auto a = reinterpret_cast<uintptr_t>(lhs);
    const auto b = reinterpret_cast<uintptr_t>(rhs);
    return a <= b ? b - a < lhsSize : a - b < rhsSize;
  };
  const auto rows = static_cast<unsigned>(batch);
  const size_t sourceSize = rows * kChannels * sizeof(__half);
  const size_t outputSize = rows * kBranch * sizeof(float);
  if (overlaps(conv, sourceSize, q, outputSize) ||
      overlaps(conv, sourceSize, k, outputSize) ||
      overlaps(q, outputSize, k, outputSize) ||
      overlaps(epsilon, sizeof(__half), q, outputSize) ||
      overlaps(epsilon, sizeof(__half), k, outputSize))
    return 0;
  const auto result = launch_qk_norm(
      rows, conv, epsilon, q, k, static_cast<hipStream_t>(stream));
  return result == hipSuccess ? 1 : -static_cast<int>(result);
}

} // namespace

extern "C" int hipdnn_ep_try_gdn_qk(void *stream, const __half *conv,
                                    const __half *epsilon, float *q, float *k,
                                    int64_t batch, int64_t length) {
  return try_qk_norm(stream, conv, epsilon, q, k, batch, length);
}

/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip.tensor_scatter row writes along one axis at per-batch offsets:
//   output[b, o, w(b, t), :] = updates[b, o, t, :]
// with w(b, t) = offsets[b] + t (linear) or that modulo axis_size
// (circular). The offsets are read on the device, so a KV-cache decode step
// needs no host sync. Copying data into output is the caller's job and is
// skipped when the two share a buffer.
//
// Linear-mode positions must lie inside [0, axis_size), as ONNX TensorScatter
// requires. The kernel skips rows outside it instead of writing past the
// buffer and raises the device error flag, which the runtime reports after
// the graph's stream sync; checking on the host would cost the sync the
// device-side read avoids.

#include <hip/hip_runtime.h>
#include <cstdint>

#include "hip_custom_kernels.h"

namespace {

template <typename T>
__global__ void tensor_scatter_kernel(T *__restrict__ output,
                                      const T *__restrict__ updates,
                                      const int64_t *__restrict__ offsets,
                                      int64_t batch, int64_t outer,
                                      int64_t axis_size, int64_t update_len,
                                      int64_t row_units, int circular,
                                      int *device_error_flag) {
  const int64_t per_batch = outer * update_len * row_units;
  for (int64_t b = blockIdx.y; b < batch; b += gridDim.y) {
    int64_t start = offsets ? offsets[b] : 0;
    // Reduced before adding t, so a start near INT64_MAX cannot overflow.
    if (circular)
      start = ((start % axis_size) + axis_size) % axis_size;
    for (int64_t u =
             static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         u < per_batch; u += static_cast<int64_t>(gridDim.x) * blockDim.x) {
      const int64_t col = u % row_units;
      const int64_t r = u / row_units;
      const int64_t t = r % update_len;
      const int64_t o = r / update_len;
      int64_t row;
      if (circular) {
        // start < axis_size and t < update_len <= axis_size.
        row = start + t;
        if (row >= axis_size)
          row -= axis_size;
      } else if (start < 0 || start >= axis_size || t >= axis_size - start) {
        if (device_error_flag)
          *device_error_flag = -1;
        continue;
      } else {
        row = start + t;
      }
      output[((b * outer + o) * axis_size + row) * row_units + col] =
          updates[((b * outer + o) * update_len + t) * row_units + col];
    }
  }
}

template <typename T>
int launch(hipStream_t s, void *output, const void *updates,
           const int64_t *offsets, int64_t batch, int64_t outer,
           int64_t axis_size, int64_t update_len, int64_t row_bytes,
           int circular, int *device_error_flag) {
  const int64_t row_units = row_bytes / static_cast<int64_t>(sizeof(T));
  const int64_t per_batch = outer * update_len * row_units;
  const int block = 256;
  int64_t grid_x = (per_batch + block - 1) / block;
  if (grid_x > 4096)
    grid_x = 4096;
  // Grid y is limited to 65535; the kernel strides over larger batches.
  const int64_t grid_y = batch < 65535 ? batch : 65535;
  hipLaunchKernelGGL(tensor_scatter_kernel<T>,
                     dim3(static_cast<unsigned>(grid_x),
                          static_cast<unsigned>(grid_y)),
                     dim3(block), 0, s, static_cast<T *>(output),
                     static_cast<const T *>(updates), offsets, batch, outer,
                     axis_size, update_len, row_units, circular,
                     device_error_flag);
  return hipGetLastError() == hipSuccess ? 0 : -1;
}

} // namespace

extern "C" int hip_tensor_scatter(void *stream, void *output,
                                  const void *updates, const int64_t *offsets,
                                  int64_t batch, int64_t outer,
                                  int64_t axis_size, int64_t update_len,
                                  int64_t row_bytes, int circular,
                                  int *device_error_flag) {
  if (batch <= 0 || outer <= 0 || update_len <= 0 || row_bytes <= 0)
    return 0;
  if (!output || !updates || axis_size <= 0 || update_len > axis_size)
    return -1;
  hipStream_t s = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  const uintptr_t align = reinterpret_cast<uintptr_t>(output) |
                          reinterpret_cast<uintptr_t>(updates) |
                          static_cast<uintptr_t>(row_bytes);
  if (align % 16 == 0)
    return launch<uint4>(s, output, updates, offsets, batch, outer, axis_size,
                         update_len, row_bytes, circular, device_error_flag);
  if (align % 8 == 0)
    return launch<uint2>(s, output, updates, offsets, batch, outer, axis_size,
                         update_len, row_bytes, circular, device_error_flag);
  if (align % 4 == 0)
    return launch<uint32_t>(s, output, updates, offsets, batch, outer,
                            axis_size, update_len, row_bytes, circular,
                            device_error_flag);
  if (align % 2 == 0)
    return launch<uint16_t>(s, output, updates, offsets, batch, outer,
                            axis_size, update_len, row_bytes, circular,
                            device_error_flag);
  return launch<uint8_t>(s, output, updates, offsets, batch, outer, axis_size,
                         update_len, row_bytes, circular, device_error_flag);
}

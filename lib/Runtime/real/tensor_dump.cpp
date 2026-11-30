/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "../hipdnn_ep_runtime.h"
#include "runtime_types.h"
#include "../tensor_dump_io.h"

#include <cstdio>
#include <vector>

#include <hip/hip_runtime.h>

// hip.dump_tensor on the GPU. The copy runs on the stream of the inference
// state, so the snapshot sees the kernel that produced the tensor and nothing
// queued after it. Errors go to the device error flag that inference_compute
// reads, so a failed snapshot is not silently ignored.
extern "C" int hipdnn_ep_dump_tensor(
    RuntimeState *state, const void *data, int64_t rank, const int64_t *shape,
    const int64_t *strides, int64_t elem_bytes, const char *dtype,
    const char *onnx_name, const char *provenance, const char *kernel_kind,
    const char *kernel_id, const char *stage, int64_t tensor_index) {
  auto finish = [&](int status) {
    if (status != 0)
      hipdnn_ep_state_set_error_flag(state, status);
    return status;
  };
  using hipdnn_ep::tensor_dump::directory;
  if (directory().empty()) {
    // An instrumented artifact run without HIP_EP_TENSOR_DUMP_DIR: skip the
    // dumps and say so once instead of failing inference.
    static bool warned = false;
    if (!warned) {
      warned = true;
      std::fprintf(stderr, "[HIP-EP] tensor dump skipped: "
                           "HIP_EP_TENSOR_DUMP_DIR is not set\n");
    }
    return 0;
  }
  if (!state || rank < 0 || elem_bytes <= 0 || (rank > 0 && (!shape || !strides)))
    return finish(-1);

  hipdnn_ep::tensor_dump::Snapshot snap;
  snap.dtype = dtype ? dtype : "";
  snap.onnxName = onnx_name ? onnx_name : "";
  snap.provenance = provenance ? provenance : "";
  snap.kernelKind = kernel_kind ? kernel_kind : "";
  snap.kernelId = kernel_id ? kernel_id : "";
  snap.stage = stage ? stage : "";
  snap.tensorIndex = tensor_index;
  snap.elemBytes = elem_bytes;
  snap.dims.assign(shape, shape + rank);

  size_t span = 0;
  if (!hipdnn_ep::tensor_dump::spanBytes(rank, shape, strides, elem_bytes,
                                         span))
    return finish(-1);
  if (span == 0 || !data) {
    // An empty tensor has nothing to copy; record it with zero bytes.
    int rc = hipdnn_ep::tensor_dump::write(snap, nullptr, 0);
    return finish(rc);
  }

  hipStream_t stream =
      static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state));
  std::vector<unsigned char> host(span);
  (void)hipGetLastError();
  hipError_t err = hipMemcpyAsync(host.data(), data, span,
                                  hipMemcpyDefault, stream);
  if (err != hipSuccess) {
    std::fprintf(stderr, "hip.dump_tensor: copy failed: %s\n",
                 hipGetErrorString(err));
    return finish(-1);
  }
  err = hipStreamSynchronize(stream);
  if (err != hipSuccess) {
    std::fprintf(stderr, "hip.dump_tensor: stream sync failed: %s\n",
                 hipGetErrorString(err));
    return finish(-1);
  }

  std::vector<unsigned char> logical(
      static_cast<size_t>(hipdnn_ep::tensor_dump::elementCount(rank, shape)) *
      static_cast<size_t>(elem_bytes));
  hipdnn_ep::tensor_dump::gather(host.data(), rank, shape, strides, elem_bytes,
                                 logical.data());
  int rc = hipdnn_ep::tensor_dump::write(snap, logical.data(), logical.size());
  if (rc != 0)
    std::fprintf(stderr, "hip.dump_tensor: write failed (%d) for %s\n", rc,
                 snap.onnxName.c_str());
  return finish(rc);
}

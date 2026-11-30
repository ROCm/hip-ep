/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hipdnn_ep_runtime.h"
#include "runtime_types.h"
#include "../tensor_dump_io.h"

#include <cstdio>
#include <cstring>
#include <vector>

// Mock hip.dump_tensor. Mock "device" memory is host memory, so the copy is a
// memcpy. The file format matches the real runtime (lib/Runtime/real/tensor_dump.cpp).
extern "C" int hipdnn_ep_dump_tensor(
    RuntimeState *state, const void *data, int64_t rank, const int64_t *shape,
    const int64_t *strides, int64_t elem_bytes, const char *dtype,
    const char *onnx_name, const char *provenance, const char *kernel_kind,
    const char *kernel_id, const char *stage, int64_t tensor_index) {
  (void)state;
  using hipdnn_ep::tensor_dump::directory;
  if (directory().empty())
    return 0;
  if (rank < 0 || elem_bytes <= 0 || (rank > 0 && (!shape || !strides)))
    return -1;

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
    return -1;
  if (span == 0 || !data)
    return hipdnn_ep::tensor_dump::write(snap, nullptr, 0);

  std::vector<unsigned char> logical(
      static_cast<size_t>(hipdnn_ep::tensor_dump::elementCount(rank, shape)) *
      static_cast<size_t>(elem_bytes));
  hipdnn_ep::tensor_dump::gather(static_cast<const unsigned char *>(data),
                                 rank, shape, strides, elem_bytes,
                                 logical.data());
  return hipdnn_ep::tensor_dump::write(snap, logical.data(), logical.size());
}

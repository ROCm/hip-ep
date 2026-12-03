/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Host-side half of hip.dump_tensor: strided gather and file output. The real
// and mock runtimes supply the device copy. Kept free of HIP headers so one
// implementation serves both.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hipdnn_ep::tensor_dump {

// HIP_EP_TENSOR_DUMP_DIR read at run time. Empty means dumping is off for this
// process, even when the artifact was compiled with dumps.
std::string directory();

struct Snapshot {
  std::string dtype;
  std::string onnxName;
  std::string provenance;
  std::string kernelKind;
  std::string kernelId;
  std::string stage;
  int64_t tensorIndex = 0;
  int64_t elemBytes = 0;
  std::vector<int64_t> dims;
};

// Bytes covered by a strided view, from its first element to its last one.
// False when the view cannot be dumped (a negative stride).
bool spanBytes(int64_t rank, const int64_t *shape, const int64_t *strides,
               int64_t elemBytes, size_t &out);

// Number of logical elements (1 for rank 0).
int64_t elementCount(int64_t rank, const int64_t *shape);

// Copies the logical row-major elements of a strided view out of its span.
void gather(const unsigned char *span, int64_t rank, const int64_t *shape,
            const int64_t *strides, int64_t elemBytes, unsigned char *out);

// Writes `nbytes` of row-major data and appends one manifest row to
// tensors.tsv. Returns 0 on success, or a negative code.
int write(const Snapshot &snap, const unsigned char *bytes, size_t nbytes);

} // namespace hipdnn_ep::tensor_dump

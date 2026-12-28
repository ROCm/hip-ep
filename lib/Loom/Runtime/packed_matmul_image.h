/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Structural checks of an ahead-of-time compiled packed-matmul image
// (packed_matmul_image.fbs). No HIP dependency, so tests can include it.

#ifndef HIPDNN_EP_RUNTIME_PACKED_MATMUL_IMAGE_H
#define HIPDNN_EP_RUNTIME_PACKED_MATMUL_IMAGE_H

#include "packed_matmul_image_generated.h"

#include <cstdint>
#include <cstring>

namespace hip::packed {

// Kernel arguments per dispatch: the four buffers plus host-computed scalars.
constexpr unsigned kMaxDispatchArguments = 16;
// Launch limits in work-items (the AMDGPU target's grid limits, also in
// lib/Loom/Targets/Recipes/targets/amdgpu_grid_limits.loom): X up to
// INT32_MAX, Y and Z up to 65535, and at most 2^32 - 1 in total.
constexpr uint64_t kMaxGridX = INT32_MAX;
constexpr uint64_t kMaxGridYZ = 65535;
constexpr uint64_t kMaxGridWorkItems = UINT32_MAX;

/// Whether |groups| workgroups of |workgroup| work-items each fit the launch
/// limits, per dimension and in total. Workgroups have at most 1024 work-items
/// (verifyImage), so no product below overflows.
inline bool launchFits(const uint64_t *groups, const uint32_t *workgroup) {
  const uint64_t limits[3] = {kMaxGridX, kMaxGridYZ, kMaxGridYZ};
  uint64_t total = 1;
  for (int i = 0; i < 3; ++i) {
    if (groups[i] > limits[i] / workgroup[i])
      return false;
    total *= groups[i] * workgroup[i];
    if (total > kMaxGridWorkItems)
      return false;
  }
  return true;
}

/// The image at `bytes`, or null when it is malformed: bad flatbuffer, wrong
/// version, empty or inconsistent sizes, a code object that is not ELF, a
/// workgroup over 1024 threads, too many arguments, or an index outside the
/// grid function's results. `bytes` must be 8-byte aligned.
inline const Image *verifyImage(const void *bytes, int64_t size) {
  if (!bytes || size <= 0 ||
      static_cast<uint64_t>(size) >= FLATBUFFERS_MAX_BUFFER_SIZE ||
      reinterpret_cast<uintptr_t>(bytes) % alignof(uint64_t))
    return nullptr;
  flatbuffers::Verifier verifier(static_cast<const uint8_t *>(bytes),
                                 static_cast<size_t>(size));
  if (!VerifyImageBuffer(verifier))
    return nullptr;
  const Image *image = GetImage(bytes);
  if (image->version() != 1 || image->processor()->size() == 0 ||
      !image->compute_units() || !image->n() || !image->k() ||
      !image->packed_bytes() ||
      (image->storage_bytes() != 2 && image->storage_bytes() != 4) ||
      !image->dispatches()->size() || !image->result_count() ||
      image->result_count() > 65535)
    return nullptr;
  for (const Dispatch *d : *image->dispatches()) {
    if (!d || d->code_object()->size() < 4 ||
        std::memcmp(d->code_object()->data(), "\177ELF", 4) != 0 ||
        d->entry()->size() == 0 || d->workgroup()->size() != 3 ||
        d->arguments()->size() > kMaxDispatchArguments ||
        d->grid_result() > image->result_count() ||
        image->result_count() - d->grid_result() < 3)
      return nullptr;
    uint64_t threads = 1;
    for (uint32_t axis : *d->workgroup()) {
      if (!axis || axis > 1024 || threads > 1024 / axis)
        return nullptr;
      threads *= axis;
    }
    for (const Argument *a : *d->arguments()) {
      if (!a || a->source() > ArgumentSource::HostIndex)
        return nullptr;
      if (a->source() == ArgumentSource::Tables && !image->tables()->size())
        return nullptr;
      if (a->source() == ArgumentSource::HostIndex &&
          a->index() >= image->result_count())
        return nullptr;
    }
  }
  return image;
}

} // namespace hip::packed

#endif // HIPDNN_EP_RUNTIME_PACKED_MATMUL_IMAGE_H

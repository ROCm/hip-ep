/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#pragma once

#include <cstddef>
#include <cstdint>

namespace hipdnn_ep {

struct ConstantChunk {
  size_t offset;
  size_t size;
  void *base;
};

// ExternalizeConstants emits non-overlapping ranges in offset order, except
// for disk entries. Keep the original padding within each chunk so the same
// ranges work for both per-entry uploads and bulk constants files.
// The caller provides one slot per constant. Zero means no usable plan.
template <class Constants>
size_t planConstantChunks(const Constants &constants, size_t target,
                          ConstantChunk *chunks) {
  size_t count = 0;
  size_t end = 0;
  for (size_t i = 0; i < constants.size(); ++i) {
    const auto *c = constants.Get(i);
    if (c->disk_resident() || c->size() == 0)
      continue;
    if (c->offset() < 0 || c->size() < 0)
      return 0;
    const size_t offset = static_cast<size_t>(c->offset());
    const size_t size = static_cast<size_t>(c->size());
    if (offset < end || size > SIZE_MAX - offset)
      return 0;
    end = offset + size;
    // A tensor larger than the target must still be contiguous.
    if (!count || end - chunks[count - 1].offset > target)
      chunks[count++] = {offset, size, nullptr};
    else
      chunks[count - 1].size = end - chunks[count - 1].offset;
  }
  return count;
}

// Chunks start at tensor boundaries. Each nonempty device tensor advances
// the cursor by at most one chunk; disk entries have no device address.
template <class Constants>
void fixupConstantPointers(const Constants &constants,
                           const ConstantChunk *chunks, size_t count,
                           void **pointers) {
  size_t chunk = 0;
  for (size_t i = 0; i < constants.size(); ++i) {
    const auto *c = constants.Get(i);
    if (c->disk_resident() || !c->size())
      continue;
    const size_t offset = static_cast<size_t>(c->offset());
    if (chunk + 1 < count && offset >= chunks[chunk + 1].offset)
      ++chunk;
    pointers[i] = static_cast<char *>(chunks[chunk].base) +
                  (offset - chunks[chunk].offset);
  }
}

} // namespace hipdnn_ep

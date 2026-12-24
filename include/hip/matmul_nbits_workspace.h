/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace hipdnn_ep::nbits {
// These layouts also run before RuntimeState exists. UINT64_MAX is the
// unsupported/overflow sentinel of the compiled model query.
enum class Buffer : uint64_t { QuantizedRows, Group, Gate };

constexpr uint64_t product(uint64_t a, uint64_t b) {
  return b && a > UINT64_MAX / b ? UINT64_MAX : a * b;
}

struct Layout {
  uint64_t bytes;
  uint64_t scales = 0;
};

constexpr Layout quantizedRows(uint64_t rows, uint64_t k, uint64_t block) {
  const auto values = product(rows, k);
  if (!k || !block || values > UINT64_MAX - 63)
    return {UINT64_MAX};
  const auto offset = (values + 63) & ~uint64_t{63};
  const auto groups = 1 + (k - 1) / block;
  const auto scales = product(product(rows, groups), sizeof(float));
  return {scales > UINT64_MAX - offset ? UINT64_MAX : offset + scales, offset};
}

constexpr Layout projection(uint64_t rows, uint64_t width, uint64_t element) {
  if (!element || !width)
    return {UINT64_MAX};
  return {product(product(rows, width), element)};
}

constexpr Layout gate(uint64_t rows, uint64_t n, uint64_t element) {
  return projection(rows, n, element);
}
constexpr Layout gateWeights(uint64_t n, uint64_t k) {
  return projection(n, k, sizeof(uint16_t));
}

constexpr uint64_t required(Buffer kind, uint64_t rows, uint64_t width,
                            uint64_t block, uint64_t element,
                            uint64_t maxQuantizedRows) {
  switch (kind) {
  case Buffer::QuantizedRows:
    if (element != 2 || width % 32 || !maxQuantizedRows)
      return 0;
    return quantizedRows(std::min(rows, maxQuantizedRows), width, block).bytes;
  case Buffer::Group:
    return projection(rows, width, element).bytes;
  case Buffer::Gate:
    return gate(rows, width, element).bytes;
  }
  return UINT64_MAX;
}
// One synchronous host dispatch may queue several launches on the same
// stream. Give its native temporaries disjoint spans of caller-owned storage.
// Addresses identify scratch sites, never global backing pointers.
struct LaunchWorkspace {
  void *base;
  size_t capacity;
  size_t used = 0;
  struct Slice {
    const void *site;
    size_t offset;
    size_t bytes;
  };
  Slice slices[8]{};

  void *take(const void *site, size_t bytes) {
    if (!base || !site || !bytes || used > SIZE_MAX - 63)
      return nullptr;
    for (auto &slice : slices) {
      if (slice.site == site && bytes <= slice.bytes)
        return static_cast<char *>(base) + slice.offset;
      if (!slice.site || slice.site == site) {
        const size_t offset = (used + 63) & ~size_t{63};
        if (offset > capacity || bytes > capacity - offset)
          return nullptr;
        slice = {site, offset, bytes};
        used = offset + bytes;
        return static_cast<char *>(base) + offset;
      }
    }
    return nullptr;
  }
};

} // namespace hipdnn_ep::nbits

/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// Host copies of tiny host-to-device transfers.
//
// A scalar graph input that the host fills (a sequence length) reaches the EP
// as an H2D copy right before Compute. A runtime op that needs the value on
// the host would otherwise read it back with a D2H copy and a stream sync.
// The data transfer records the host bytes it copied, keyed by the device
// destination; Compute takes the records for its inputs and hands them to the
// runtime. Records are dropped when a device-to-device copy writes over them
// and at the end of every Compute, so a record is only ever used by the
// Compute that immediately follows its copy; anything else falls back to the
// read-back.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <vector>

namespace morphizen::host_scalar_shadow {

inline constexpr size_t kMaxBytes = 8;

namespace detail {
struct Entry {
  const char *ptr;
  size_t bytes;
  unsigned char value[kMaxBytes];
};
struct Table {
  std::mutex mutex;
  std::vector<Entry> entries;
};
inline Table &table() {
  static Table t;
  return t;
}
inline bool overlaps(const Entry &e, const char *p, size_t n) {
  return p < e.ptr + e.bytes && e.ptr < p + n;
}
// Caller holds t.mutex.
inline void erase_overlapping(Table &t, const char *p, size_t n) {
  t.entries.erase(
      std::remove_if(t.entries.begin(), t.entries.end(),
                     [&](const Entry &e) { return overlaps(e, p, n); }),
      t.entries.end());
}
} // namespace detail

// Records `bytes` (<= kMaxBytes) host bytes copied to `device_ptr`.
inline void record(const void *device_ptr, const void *host_src, size_t bytes) {
  if (!device_ptr || !host_src || bytes == 0 || bytes > kMaxBytes)
    return;
  auto &t = detail::table();
  const char *p = static_cast<const char *>(device_ptr);
  std::lock_guard<std::mutex> lock(t.mutex);
  detail::erase_overlapping(t, p, bytes);
  detail::Entry e{p, bytes, {}};
  std::memcpy(e.value, host_src, bytes);
  t.entries.push_back(e);
}

// Drops records that [device_ptr, device_ptr + bytes) overwrites.
inline void forget(const void *device_ptr, size_t bytes) {
  auto &t = detail::table();
  const char *p = static_cast<const char *>(device_ptr);
  std::lock_guard<std::mutex> lock(t.mutex);
  if (!t.entries.empty())
    detail::erase_overlapping(t, p, bytes);
}

// Copies the recorded value of exactly [device_ptr, device_ptr + bytes) to
// `out` and removes the record.
inline bool take(const void *device_ptr, size_t bytes, void *out) {
  auto &t = detail::table();
  const char *p = static_cast<const char *>(device_ptr);
  std::lock_guard<std::mutex> lock(t.mutex);
  for (auto it = t.entries.begin(); it != t.entries.end(); ++it) {
    if (it->ptr == p && it->bytes == bytes) {
      std::memcpy(out, it->value, bytes);
      t.entries.erase(it);
      return true;
    }
  }
  return false;
}

inline void clear() {
  auto &t = detail::table();
  std::lock_guard<std::mutex> lock(t.mutex);
  t.entries.clear();
}

} // namespace morphizen::host_scalar_shadow

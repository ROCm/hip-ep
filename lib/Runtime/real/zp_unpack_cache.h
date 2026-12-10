/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIPDNN_EP_REAL_ZP_UNPACK_CACHE_H
#define HIPDNN_EP_REAL_ZP_UNPACK_CACHE_H

// Cache of unpacked MatMulNBits zero_points buffers, keyed by the constant they
// were unpacked from. Used by both wrap_matmul_nbits and wrap_qmoe to avoid
// re-launching the unpack/convert kernels on every call.
//
// Ownership (see docs/design/op-state-slots-design.md): matmul_nbits owns a
// per-op-instance cache in its MatmulNbitsState op-state slot; qmoe uses the
// per-session RuntimeState::zp_unpack_cache (one per session, shared across all
// qmoe instances and reached via get_or_create_zp_cache). Each zero_points
// constant is distinct, so entries never collide across ops.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <unordered_map>
#include <utility>

struct RuntimeState;

namespace hipdnn_ep_real {

// Identifies the constant bytes a derived buffer is computed from: the constant
// index and the byte offset into that constant, so a key stays valid when the
// constant's device address changes. A negative index (not an externalized
// constant) keys by the address itself.
struct ConstKey {
  int64_t index;
  uintptr_t pos;
  bool operator==(const ConstKey &o) const {
    return index == o.index && pos == o.pos;
  }
};

struct ConstKeyHash {
  size_t operator()(const ConstKey &k) const {
    return std::hash<int64_t>()(k.index) * 31 + std::hash<uintptr_t>()(k.pos);
  }
};

// Derived device buffer and its byte size, per source constant.
using DerivedBufferMap =
    std::unordered_map<ConstKey, std::pair<void *, size_t>, ConstKeyHash>;

// Key for `ptr`, which was read from constant `index` (-1 when it is not an
// externalized constant).
ConstKey const_key(RuntimeState *state, int64_t index, const void *ptr);

// The fields hold only void*/size_t, so the struct is HIP-free and embeddable
// by value in any op-state struct; the destructor (which hipFree's the cached
// buffers) is defined out-of-line in matmul_nbits.cpp so this header pulls in
// no HIP dependency.
struct ZpUnpackCache {
  DerivedBufferMap u8;
  DerivedBufferMap fp16;
  // Kept for correctness if concurrent Compute() on one slot ever happens
  // (today a single session drives its slots sequentially on one stream).
  std::mutex mu;

  ZpUnpackCache() = default;
  ~ZpUnpackCache();
  ZpUnpackCache(const ZpUnpackCache &) = delete;
  ZpUnpackCache &operator=(const ZpUnpackCache &) = delete;
};

// Returns the cached uint8 zero_points buffer for `key`, unpacking `zp_packed`
// into a new buffer on miss. Returns nullptr when `state`'s device budget
// refuses the buffer or hipMalloc fails.
const void *lookup_or_unpack_zp_u8(ZpUnpackCache &cache, RuntimeState *state,
                                   void *stream, ConstKey key,
                                   const void *zp_packed, int N, int groups_k);

// Same as lookup_or_unpack_zp_u8 but for the bits=2 packing (4 group
// zero_points per byte). Unpacks the packed 2-bit stream to one uint8 per
// group.
const void *lookup_or_unpack_zp_u8_2bit(ZpUnpackCache &cache,
                                        RuntimeState *state, void *stream,
                                        ConstKey key, const void *zp_packed,
                                        int N, int groups_k);

// Same as lookup_or_unpack_zp_u8 but for the bits=3 packing (continuous
// per-row 3-bit stream). Unpacks to one uint8 per group.
const void *lookup_or_unpack_zp_u8_3bit(ZpUnpackCache &cache,
                                        RuntimeState *state, void *stream,
                                        ConstKey key, const void *zp_packed,
                                        int N, int groups_k);

// Returns the cached fp16 zero_points buffer for `key`, converting `zp_packed`
// on miss. Same failure contract as lookup_or_unpack_zp_u8.
const void *lookup_or_convert_zp_fp16(ZpUnpackCache &cache, RuntimeState *state,
                                      void *stream, ConstKey key,
                                      const void *zp_packed, int N,
                                      int groups_k);

// Lazily creates (on first use) and returns the per-session ZpUnpackCache owned
// by RuntimeState::zp_unpack_cache. Used by wrap_qmoe (matmul_nbits owns a
// per-instance cache in its op-state slot instead). Defined in matmul_nbits.cpp
// where the full RuntimeState definition + ZpUnpackCache HIP teardown live.
ZpUnpackCache *get_or_create_zp_cache(RuntimeState *state);

} // namespace hipdnn_ep_real

#endif // HIPDNN_EP_REAL_ZP_UNPACK_CACHE_H

/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// KV mirror: during a prefill Run, copy each attention layer's new cache rows,
// and in the last chunk the recurrent and conv state, from VRAM into a
// host-accessible buffer right after the op that wrote them, on a separate copy
// stream, so the copies overlap the remaining layers.
//
// The session must be created with the provider option kv_mirror=1, which
// creates the copy stream next to the compute stream. The caller (OGA) owns the
// layout. It publishes a KvMirrorTable through the run option
// "hipdnn_ep.kv_mirror" (the table address, in hex) and refills the table
// before each Run. The EP hands the table to the runtime before
// inference_compute and drains the copy stream after it, so when Run returns
// every copy issued so far is in host memory. A Run flagged
// kKvMirrorMoreChunks skips that drain; its copies finish during the next Run.

#ifndef HIPDNN_EP_KV_MIRROR_H
#define HIPDNN_EP_KV_MIRROR_H

#include <cstddef>
#include <cstdint>

struct RuntimeState;

// Layout shared with onnxruntime-genai (src/models/kv_mirror.h). Plain C
// layout, little endian, 8-byte aligned; bump the version on any change.
constexpr uint32_t kKvMirrorMagic = 0x544D564Bu; // "KVMT"
constexpr uint32_t kKvMirrorVersion = 3;
// Another chunk of the same prompt follows: do not wait for the copies at the
// end of this Run. Later chunks write other KV rows, and the state is copied
// only in the last chunk, so nothing the copies read is overwritten.
constexpr uint32_t kKvMirrorMoreChunks = 1u;

struct KvMirrorRange {
  uint64_t src_offset; // bytes from device_base
  uint64_t dst_offset; // bytes from host_base
  uint64_t width;      // bytes per row
  uint64_t height;     // rows (e.g. one per KV head)
  uint64_t src_pitch;  // bytes between source rows
  uint64_t dst_pitch;  // bytes between destination rows
};

struct KvMirrorEntry {
  const void *device_base; // data pointer of the cache tensor the op writes
  void *host_base;         // destination region in the host buffer
  KvMirrorRange range;     // nothing to copy when width or height is 0
  uint32_t copied; // set to 1 by the EP when it copies this entry; the caller
                   // resets it
  uint32_t reserved;
};

struct KvMirrorTable {
  uint32_t magic;
  uint32_t version;
  uint32_t entry_count;
  uint32_t active; // 0: ignore the table for this Run
  uint32_t flags;  // kKvMirrorMoreChunks
  uint32_t reserved;
  KvMirrorEntry entries[1]; // entry_count entries
};

// Version 3 wire layout, also checked by OGA.
static_assert(offsetof(KvMirrorTable, flags) == 16 &&
              offsetof(KvMirrorTable, entries) == 24 &&
              offsetof(KvMirrorEntry, range) == 16 &&
              offsetof(KvMirrorEntry, copied) == 64 &&
              sizeof(KvMirrorEntry) == 72);

// Called after the kernels that write `ptr` are enqueued. No-op unless a table
// is active and has an entry for `ptr`. Only collects the copies; they are
// enqueued at the next hipdnn_ep_kv_mirror_flush.
void hipdnn_ep_kv_mirror_after_op(RuntimeState *state, const void *ptr);

// One event on the compute stream covers every tensor collected since the last
// flush (the layer's K and V, or its recurrent and conv state). The end of each
// Run flushes whatever is left.
void hipdnn_ep_kv_mirror_flush(RuntimeState *state);

// Declared at the top of an op wrapper that writes cache or state tensors: when
// the wrapper returns, its kernels are enqueued, so this collects the tensors'
// copies and, at the end of a layer, flushes them.
struct KvMirrorOnReturn {
  RuntimeState *state;
  const void *first;
  const void *second; // may be null
  bool end_of_layer;
  ~KvMirrorOnReturn() {
    hipdnn_ep_kv_mirror_after_op(state, first);
    hipdnn_ep_kv_mirror_after_op(state, second);
    if (end_of_layer)
      hipdnn_ep_kv_mirror_flush(state);
  }
};

#endif

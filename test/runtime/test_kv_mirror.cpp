/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Runs the real KV mirror (lib/Runtime/real/kv_mirror.cpp) against CPU
// stand-ins for the HIP calls it makes: "device" tensors are host arrays and
// hipMemcpyAsync copies at once. Checks the table contract: entries matched by
// device pointer, per-row copies with source and destination pitches, one event
// per flush, the drain deferred by kKvMirrorMoreChunks and forced by clearing
// the table, the version check, the latched copy failure, and that the mirror
// stays off when the session has no copy stream (no provider option
// kv_mirror=1).
#include "real/kv_mirror.h"
#include "runtime_state_internal.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

extern "C" int hipdnn_ep_runtime_kv_mirror_begin(RuntimeState *state,
                                                 const void *table);
extern "C" int hipdnn_ep_runtime_kv_mirror_finish(RuntimeState *state);

namespace {
int failures = 0;
#define CHECK(c)                                                               \
  do {                                                                         \
    if (!(c)) {                                                                \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);        \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

// The copies run on the mirror's worker thread.
std::mutex mu;
struct Fake {
  int events_created = 0;
  int records = 0;
  int copies = 0;
  bool fail_device = false;
  bool fail_sync = false;
  bool fail_record = false;
  bool fail_copy = false;
  hipStream_t copy_stream = nullptr;
  hipStream_t record_stream = nullptr;
  std::map<hipStream_t, int> syncs;
};
Fake fake;
int event_tokens[1024];

void reset() {
  std::lock_guard<std::mutex> lock(mu);
  fake = Fake{};
}

Fake snapshot() {
  std::lock_guard<std::mutex> lock(mu);
  return fake;
}

// A table with room for `n` entries.
struct Table {
  std::vector<uint64_t> words;
  explicit Table(uint32_t n)
      : words((sizeof(KvMirrorTable) + (n - 1) * sizeof(KvMirrorEntry)) / 8 +
              1) {
    KvMirrorTable *t = get();
    t->magic = kKvMirrorMagic;
    t->version = kKvMirrorVersion;
    t->entry_count = n;
    t->active = 1;
  }
  KvMirrorTable *get() {
    return reinterpret_cast<KvMirrorTable *>(words.data());
  }
  KvMirrorEntry &entry(uint32_t i) { return get()->entries[i]; }
};

// A [heads, capacity, row] cache: the source tensor holds a byte pattern, the
// destination starts zeroed and has its own capacity.
struct Cache {
  size_t heads, capacity, dst_capacity, row;
  std::vector<uint8_t> src, dst;
  Cache(size_t h, size_t c, size_t dc, size_t r, uint8_t seed)
      : heads(h), capacity(c), dst_capacity(dc), row(r), src(h * c * r),
        dst(h * dc * r) {
    for (size_t i = 0; i < src.size(); ++i)
      src[i] = static_cast<uint8_t>(seed + i * 7);
  }
  // Rows [begin, end) of every head.
  void bind(KvMirrorEntry &e, size_t begin, size_t end) {
    e.device_base = src.data();
    e.host_base = dst.data();
    e.range = {begin * row, begin * row,    (end - begin) * row,
               heads,       capacity * row, dst_capacity * row};
    e.copied = 0;
  }
  // Rows [begin, end) landed and every other destination byte is still zero.
  bool holds_only(size_t begin, size_t end) const {
    for (size_t h = 0; h < heads; ++h) {
      for (size_t r = 0; r < dst_capacity; ++r) {
        const bool want = r >= begin && r < end;
        const uint8_t *d = dst.data() + (h * dst_capacity + r) * row;
        const uint8_t *s = src.data() + (h * capacity + r) * row;
        for (size_t b = 0; b < row; ++b)
          if (d[b] != (want ? s[b] : 0))
            return false;
      }
    }
    return true;
  }
};

// A session; with_copy_stream stands for the provider option kv_mirror=1.
struct Session {
  RuntimeState *state = new RuntimeState();
  int compute_stream = 0;
  int copy_stream = 0;
  explicit Session(bool with_copy_stream = true) {
    state->stream = &compute_stream;
    state->kv_mirror_stream = with_copy_stream ? &copy_stream : nullptr;
  }
  ~Session() {
    if (state->kv_mirror_destroy)
      state->kv_mirror_destroy(state);
    delete state;
  }
  int run(Table &t, const void *first, const void *second = nullptr) {
    const int active = hipdnn_ep_runtime_kv_mirror_begin(state, t.get());
    if (active < 0)
      return active;
    hipdnn_ep_kv_mirror_after_layer(state, 0, first, second);
    return active ? hipdnn_ep_runtime_kv_mirror_finish(state) : 0;
  }
};

void testNoTableDoesNothing() {
  reset();
  Session s;
  Cache k(2, 8, 8, 4, 1);
  CHECK(hipdnn_ep_runtime_kv_mirror_begin(s.state, nullptr) == 0);
  CHECK(hipdnn_ep_kv_mirror_after_layer(s.state, 0, k.src.data()) == 0);
  CHECK(hipdnn_ep_runtime_kv_mirror_finish(s.state) == 0);
  CHECK(s.state->kv_mirror == nullptr);

  Table t(1);
  k.bind(t.entry(0), 0, 4);
  t.get()->active = 0;
  CHECK(s.run(t, k.src.data()) == 0);
  const Fake f = snapshot();
  CHECK(f.copies == 0 && f.events_created == 0);
  CHECK(t.entry(0).copied == 0);
  CHECK(k.holds_only(0, 0));
}

void testCopiesRowsWithPitches() {
  reset();
  Session s;
  Cache k(2, 16, 32, 6, 3), v(2, 16, 32, 6, 9);
  Table t(2);
  k.bind(t.entry(0), 3, 7);
  v.bind(t.entry(1), 3, 7);
  CHECK(s.run(t, k.src.data(), v.src.data()) == 0);
  CHECK(k.holds_only(3, 7));
  CHECK(v.holds_only(3, 7));
  CHECK(t.entry(0).copied == 1 && t.entry(1).copied == 1);
  const Fake f = snapshot();
  CHECK(f.copies == 4);  // one per head and tensor
  CHECK(f.records == 1); // one event for the layer
  CHECK(f.record_stream == &s.compute_stream);
  CHECK(f.copy_stream == &s.copy_stream); // the session's copy stream
  CHECK(f.syncs.count(f.copy_stream) && f.syncs.at(f.copy_stream) == 1);
}

void testMatchesByDevicePointer() {
  reset();
  Session s;
  Cache k(1, 8, 8, 4, 5), other(1, 8, 8, 4, 6);
  Table t(1);
  k.bind(t.entry(0), 0, 8);
  CHECK(s.run(t, other.src.data()) == 0);
  CHECK(t.entry(0).copied == 0);
  CHECK(k.holds_only(0, 0));
  CHECK(snapshot().copies == 0);
}

void testMoreChunksDefersTheDrain() {
  reset();
  Session s;
  Cache k(2, 16, 16, 4, 13);
  Table first(1), last(1);
  k.bind(first.entry(0), 0, 4);
  first.get()->flags = kKvMirrorMoreChunks;
  CHECK(s.run(first, k.src.data()) == 0);
  Fake f = snapshot();
  CHECK(f.copies == 2); // The worker has submitted both heads.
  CHECK(f.syncs.count(&s.copy_stream) == 0);

  k.bind(last.entry(0), 4, 9);
  CHECK(s.run(last, k.src.data()) == 0);
  f = snapshot();
  CHECK(f.syncs.count(&s.copy_stream) && f.syncs.at(&s.copy_stream) == 1);
  CHECK(k.holds_only(0, 9));
}

// Before the next compute can overwrite the source, disabling the mirror must
// drain even when the previous Run successfully deferred its stream sync.
void testDisabledMirrorDrainsBeforeCompute() {
  reset();
  Session s;
  Cache k(1, 8, 8, 4, 11);
  Table t(1);
  t.get()->flags = kKvMirrorMoreChunks;
  k.bind(t.entry(0), 0, 4);
  CHECK(s.run(t, k.src.data()) == 0);
  CHECK(hipdnn_ep_runtime_kv_mirror_begin(s.state, nullptr) == 0);
  CHECK(s.state->kv_mirror_table == nullptr);
  CHECK(snapshot().syncs[&s.copy_stream] == 1);

  CHECK(s.run(t, k.src.data()) == 0);
  t.get()->active = 0;
  CHECK(hipdnn_ep_runtime_kv_mirror_begin(s.state, t.get()) == 0);
  CHECK(s.state->kv_mirror_table == nullptr);
  CHECK(snapshot().syncs[&s.copy_stream] == 2);

  t.get()->active = 1;
  CHECK(s.run(t, k.src.data()) == 0);
  ++t.get()->version;
  CHECK(hipdnn_ep_runtime_kv_mirror_begin(s.state, t.get()) == 0);
  CHECK(s.state->kv_mirror_table == nullptr);
  CHECK(snapshot().syncs[&s.copy_stream] == 3);
}

// Clearing the table after an exception must also wait for pending jobs.
void testClearedTableDrainsADeferredRun() {
  reset();
  Session s;
  Cache k(2, 8, 8, 4, 17);
  Table t(1);
  k.bind(t.entry(0), 0, 4);
  t.get()->flags = kKvMirrorMoreChunks;
  CHECK(hipdnn_ep_runtime_kv_mirror_begin(s.state, t.get()) == 1);
  CHECK(hipdnn_ep_kv_mirror_after_layer(s.state, 0, k.src.data()) == 0);
  CHECK(hipdnn_ep_runtime_kv_mirror_begin(s.state, nullptr) == 0);
  const Fake f = snapshot();
  CHECK(f.syncs.count(&s.copy_stream) && f.syncs.at(&s.copy_stream) == 1);
  CHECK(k.holds_only(0, 4));
}

void testFailedIntermediateChunkDrainsEarlierCopies() {
  reset();
  Session s;
  Cache k(1, 8, 8, 4, 29);
  Table t(1);
  t.get()->flags = kKvMirrorMoreChunks;
  k.bind(t.entry(0), 0, 4);
  CHECK(s.run(t, k.src.data()) == 0);
  {
    std::lock_guard<std::mutex> lock(mu);
    fake.fail_record = true;
  }
  k.bind(t.entry(0), 4, 8);
  CHECK(s.run(t, k.src.data()) == -1);
  const Fake f = snapshot();
  CHECK(f.syncs.count(&s.copy_stream) && f.syncs.at(&s.copy_stream) == 1);
  CHECK(k.holds_only(0, 4));
}

void testVersionMismatchDisablesTheMirror() {
  reset();
  Session s;
  Cache k(1, 4, 4, 4, 19);
  Table t(1);
  k.bind(t.entry(0), 0, 4);
  t.get()->version = kKvMirrorVersion + 1;
  CHECK(s.run(t, k.src.data()) == 0);
  CHECK(t.entry(0).copied == 0);
  CHECK(k.holds_only(0, 0));
  CHECK(snapshot().copies == 0);
}

void testCopyFailureIsLatched(uint32_t flags) {
  reset();
  Session s;
  Cache k(1, 4, 4, 4, 23);
  Table t(1);
  t.get()->flags = flags;
  k.bind(t.entry(0), 0, 4);
  {
    std::lock_guard<std::mutex> lock(mu);
    fake.fail_copy = true;
  }
  CHECK(s.run(t, k.src.data()) == -1);
  CHECK(snapshot().syncs[&s.copy_stream] == 1);
  int copies = 0;
  {
    std::lock_guard<std::mutex> lock(mu);
    fake.fail_copy = false;
    copies = fake.copies;
  }
  CHECK(s.run(t, k.src.data()) == -1);
  CHECK(snapshot().copies == copies);
  CHECK(hipdnn_ep_runtime_kv_mirror_begin(s.state, nullptr) == 0);
}

void testWorkerDeviceFailure() {
  reset();
  Session s;
  Cache k(1, 4, 4, 4, 33);
  Table t(1);
  k.bind(t.entry(0), 0, 4);
  t.get()->flags = kKvMirrorMoreChunks;
  fake.fail_device = true;
  CHECK(s.run(t, k.src.data()) == -1);
  CHECK(snapshot().copies == 0);
  CHECK(k.holds_only(0, 0));
}

void testConvAndRecurrentShareLayerEvent() {
  reset();
  Session s;
  Cache conv(1, 4, 4, 4, 35), recurrent(1, 4, 4, 4, 36);
  Table t(2);
  conv.bind(t.entry(0), 0, 4);
  recurrent.bind(t.entry(1), 0, 4);
  CHECK(hipdnn_ep_runtime_kv_mirror_begin(s.state, t.get()) == 1);
  hipdnn_ep_kv_mirror_after_op(s.state, conv.src.data());
  CHECK(snapshot().records == 0);
  CHECK(hipdnn_ep_kv_mirror_after_layer(s.state, 0, recurrent.src.data()) == 0);
  CHECK(snapshot().records == 1);
  CHECK(hipdnn_ep_runtime_kv_mirror_finish(s.state) == 0);
  CHECK(snapshot().records == 1);
  CHECK(conv.holds_only(0, 4) && recurrent.holds_only(0, 4));
}

void testFailedOpDoesNotPublishRows() {
  reset();
  Session s;
  Cache conv(1, 4, 4, 4, 35), recurrent(1, 4, 4, 4, 36);
  Table t(2);
  conv.bind(t.entry(0), 0, 4);
  recurrent.bind(t.entry(1), 0, 4);
  CHECK(hipdnn_ep_runtime_kv_mirror_begin(s.state, t.get()) == 1);
  hipdnn_ep_kv_mirror_after_op(s.state, conv.src.data());
  CHECK(hipdnn_ep_kv_mirror_after_layer(s.state, -1, recurrent.src.data()) ==
        -1);
  CHECK(hipdnn_ep_runtime_kv_mirror_begin(s.state, nullptr) == 0);
  CHECK(t.entry(1).copied == 0);
  CHECK(snapshot().records == 0);
  // The next successful Run must not submit the prior unflushed conv state.
  CHECK(s.run(t, recurrent.src.data()) == 0);
  CHECK(snapshot().copies == 1);
  CHECK(conv.holds_only(0, 0));
  CHECK(recurrent.holds_only(0, 4));
}

void testFailedDrainIsRetried(bool deferred) {
  reset();
  Session s;
  Cache k(1, 4, 4, 4, 37);
  Table t(1);
  k.bind(t.entry(0), 0, 4);
  t.get()->flags = deferred ? kKvMirrorMoreChunks : 0;
  fake.fail_sync = true;
  CHECK(s.run(t, k.src.data()) == (deferred ? 0 : -1));
  if (deferred)
    CHECK(hipdnn_ep_runtime_kv_mirror_begin(s.state, nullptr) == -1);
  CHECK(snapshot().syncs[&s.copy_stream] == 1);
  fake.fail_sync = false;
  CHECK(hipdnn_ep_runtime_kv_mirror_begin(s.state, nullptr) == 0);
  CHECK(snapshot().syncs[&s.copy_stream] == 2);
  CHECK(s.run(t, k.src.data()) == -1);
}

void testOffWithoutTheSessionCopyStream() {
  reset();
  Session s(/*with_copy_stream=*/false);
  Cache k(1, 4, 4, 4, 29);
  Table t(1);
  k.bind(t.entry(0), 0, 4);
  CHECK(s.run(t, k.src.data()) == 0);
  CHECK(t.entry(0).copied == 0);
  CHECK(k.holds_only(0, 0));
  const Fake f = snapshot();
  CHECK(f.copies == 0 && f.events_created == 0);
}

} // namespace

extern "C" hipError_t hipStreamDestroy(hipStream_t) { return hipSuccess; }
extern "C" hipError_t hipStreamSynchronize(hipStream_t stream) {
  std::lock_guard<std::mutex> lock(mu);
  ++fake.syncs[stream];
  return fake.fail_sync ? 1 : hipSuccess;
}
extern "C" hipError_t hipEventCreateWithFlags(hipEvent_t *event, unsigned) {
  std::lock_guard<std::mutex> lock(mu);
  *event = &event_tokens[fake.events_created++ % 1024];
  return hipSuccess;
}
extern "C" hipError_t hipEventDestroy(hipEvent_t) { return hipSuccess; }
extern "C" hipError_t hipEventRecord(hipEvent_t, hipStream_t stream) {
  std::lock_guard<std::mutex> lock(mu);
  ++fake.records;
  fake.record_stream = stream;
  return fake.fail_record ? 1 : hipSuccess;
}
extern "C" hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }
extern "C" hipError_t hipSetDevice(int) {
  std::lock_guard<std::mutex> lock(mu);
  return fake.fail_device ? 1 : hipSuccess;
}
extern "C" hipError_t hipGetDevice(int *device) {
  *device = 0;
  return hipSuccess;
}
extern "C" hipError_t hipMemcpyAsync(void *dst, const void *src, size_t size,
                                     int kind, hipStream_t stream) {
  std::lock_guard<std::mutex> lock(mu);
  ++fake.copies;
  fake.copy_stream = stream;
  if (fake.fail_copy || kind != hipMemcpyDeviceToHost)
    return 1;
  std::memcpy(dst, src, size);
  return hipSuccess;
}

int main() {
  testNoTableDoesNothing();
  testCopiesRowsWithPitches();
  testMatchesByDevicePointer();
  testMoreChunksDefersTheDrain();
  testDisabledMirrorDrainsBeforeCompute();
  testClearedTableDrainsADeferredRun();
  testFailedIntermediateChunkDrainsEarlierCopies();
  testVersionMismatchDisablesTheMirror();
  testCopyFailureIsLatched(0);
  testCopyFailureIsLatched(kKvMirrorMoreChunks);
  testWorkerDeviceFailure();
  testConvAndRecurrentShareLayerEvent();
  testFailedOpDoesNotPublishRows();
  testFailedDrainIsRetried(/*deferred=*/false);
  testFailedDrainIsRetried(/*deferred=*/true);
  testOffWithoutTheSessionCopyStream();
  if (failures) {
    std::fprintf(stderr, "%d check(s) failed\n", failures);
    return 1;
  }
  std::printf("kv_mirror runtime tests passed\n");
  return 0;
}

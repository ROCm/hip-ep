/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "kv_mirror.h"

#include "../runtime_state_internal.h"

#include <hip/hip_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

namespace {

constexpr int kEventRing = 256;

struct Copy {
  uint8_t *dst;
  const uint8_t *src;
  uint64_t width, height, dst_pitch, src_pitch;
};

// One mirrored layer: the copies run once `event` (recorded on the compute
// stream after the layer's ops) has completed.
struct Job {
  hipEvent_t event;
  std::vector<Copy> copies;
};

// A host thread waits for each event and then enqueues the copies. Making the
// copy stream wait on the event instead (hipStreamWaitEvent) delays the
// compute stream's kernels behind each wait.
struct KvMirror {
  hipEvent_t events[kEventRing] = {};
  int next_event = 0;
  bool failed = false;
  int device = 0;
  std::thread worker;
  std::mutex mu;
  std::condition_variable cv;
  std::deque<Job> jobs;
  int pending = 0; // queued or running jobs; guarded by mu
  bool stop = false;
  bool worker_failed = false;
  // Copies of the tensors mirrored since the last event (one layer).
  std::vector<Copy> collected;
  // Copies issued since the last drain: a Run flagged kKvMirrorMoreChunks
  // leaves them in flight.
  bool in_flight = false;
};

// One hipMemcpyAsync per row: a strided hipMemcpy2DAsync to host memory delays
// every kernel of the compute stream by microseconds while it runs.
hipError_t issue(const Copy &c, hipStream_t stream) {
  hipError_t err = hipSuccess;
  for (uint64_t row = 0; row < c.height && err == hipSuccess; ++row)
    err = hipMemcpyAsync(c.dst + row * c.dst_pitch, c.src + row * c.src_pitch,
                         c.width, hipMemcpyDeviceToHost, stream);
  return err;
}

void worker_loop(KvMirror *m, hipStream_t copy_stream) {
  // After any failure retire queued jobs without issuing further HIP work.
  // Exiting early would strand callers waiting for pending to reach zero.
  bool ok = hipSetDevice(m->device) == hipSuccess;
  if (!ok)
    fprintf(stderr, "error: hipdnn_ep kv_mirror: worker hipSetDevice failed\n");
  std::unique_lock<std::mutex> lock(m->mu);
  for (;;) {
    m->cv.wait(lock, [m] { return m->stop || !m->jobs.empty(); });
    if (m->jobs.empty())
      return;
    Job job = std::move(m->jobs.front());
    m->jobs.pop_front();
    lock.unlock();
    ok = ok && hipEventSynchronize(job.event) == hipSuccess;
    for (const Copy &c : job.copies)
      ok = ok && issue(c, copy_stream) == hipSuccess;
    lock.lock();
    if (!ok)
      m->worker_failed = true;
    --m->pending;
    m->cv.notify_all();
  }
}

// Only device completion can be deferred. Check the last enqueue result too.
void finish_copies(RuntimeState *state, KvMirror *m, bool more_chunks) {
  if (!m || !m->in_flight)
    return;
  {
    std::unique_lock<std::mutex> lock(m->mu);
    m->cv.wait(lock, [m] { return m->pending == 0; });
    if (m->worker_failed) {
      fprintf(stderr, "error: hipdnn_ep kv_mirror: copy failed\n");
      m->failed = true;
    }
  }
  if (more_chunks && !m->failed)
    return;
  if (hipStreamSynchronize(state->kv_mirror_stream) != hipSuccess) {
    fprintf(stderr, "error: hipdnn_ep kv_mirror: copy stream sync failed\n");
    m->failed = true;
    return; // Keep in_flight set until a drain actually succeeds.
  }
  m->in_flight = false;
}

void destroy_mirror(RuntimeState *state) {
  auto *m = static_cast<KvMirror *>(state->kv_mirror);
  if (!m)
    return;
  if (m->worker.joinable()) {
    {
      std::lock_guard<std::mutex> lock(m->mu);
      m->stop = true;
      m->cv.notify_all();
    }
    m->worker.join();
  }
  (void)hipStreamSynchronize(state->kv_mirror_stream);
  for (hipEvent_t &e : m->events)
    if (e)
      (void)hipEventDestroy(e);
  delete m;
  state->kv_mirror_table = nullptr;
  state->kv_mirror = nullptr;
  state->kv_mirror_destroy = nullptr;
}

// Creates the events and the worker thread that issues the copies on the
// session's copy stream.
KvMirror *create_mirror(RuntimeState *state) {
  auto *m = new KvMirror();
  state->kv_mirror = m;
  state->kv_mirror_destroy = destroy_mirror;
  for (hipEvent_t &e : m->events) {
    if (hipEventCreateWithFlags(&e, hipEventDisableTiming |
                                        hipEventBlockingSync) != hipSuccess) {
      e = nullptr;
      m->failed = true;
    }
  }
  if (m->failed || hipGetDevice(&m->device) != hipSuccess) {
    fprintf(stderr, "error: hipdnn_ep kv_mirror: event creation failed\n");
    m->failed = true;
    return m;
  }
  // If thread construction throws, cleanup still owns the events and no
  // subsequent Run may queue jobs to a nonexistent worker.
  m->failed = true;
  m->worker = std::thread(worker_loop, m, state->kv_mirror_stream);
  m->failed = false;
  return m;
}

// Records one event on the compute stream for every copy collected so far and
// hands them to the worker, which enqueues them once the event has completed.
void flush(RuntimeState *state, KvMirror *m) {
  if (m->collected.empty() || m->failed)
    return;
  hipEvent_t ev = m->events[m->next_event];
  m->next_event = (m->next_event + 1) % kEventRing;
  Job job{ev, std::move(m->collected)};
  m->collected.clear();
  std::unique_lock<std::mutex> lock(m->mu);
  // The event ring is reused only after the job that last used it is done.
  m->cv.wait(lock, [m] { return m->pending < kEventRing; });
  if (m->worker_failed || hipEventRecord(ev, state->stream) != hipSuccess) {
    fprintf(stderr,
            "error: hipdnn_ep kv_mirror: event record or copy failed\n");
    m->failed = true;
    return;
  }
  m->jobs.push_back(std::move(job));
  ++m->pending;
  m->in_flight = true;
  m->cv.notify_all();
}

} // namespace

void hipdnn_ep_kv_mirror_after_op(RuntimeState *state, const void *ptr) {
  const auto *t =
      state ? static_cast<const KvMirrorTable *>(state->kv_mirror_table)
            : nullptr;
  if (!t || !ptr)
    return;
  const KvMirrorEntry *entry = nullptr;
  for (uint32_t i = 0; i < t->entry_count && !entry; ++i)
    if (t->entries[i].device_base == ptr)
      entry = &t->entries[i];
  if (!entry || entry->range.width == 0 || entry->range.height == 0)
    return;
  // The caller checks the mark after the Run, to find tensors no hooked op
  // wrote.
  const_cast<KvMirrorEntry *>(entry)->copied = 1;
  const KvMirrorRange &g = entry->range;
  static_cast<KvMirror *>(state->kv_mirror)
      ->collected.push_back(
          {static_cast<uint8_t *>(entry->host_base) + g.dst_offset,
           static_cast<const uint8_t *>(entry->device_base) + g.src_offset,
           g.width, g.height, g.dst_pitch, g.src_pitch});
}

int hipdnn_ep_kv_mirror_after_layer(RuntimeState *state, int status,
                                    const void *first, const void *second) {
  if (status || !state || !state->kv_mirror_table)
    return status;
  hipdnn_ep_kv_mirror_after_op(state, first);
  hipdnn_ep_kv_mirror_after_op(state, second);
  flush(state, static_cast<KvMirror *>(state->kv_mirror));
  return status;
}

static bool usable_table(const RuntimeState *state, const KvMirrorTable *t) {
  if (!t)
    return false;
  // Not std::call_once: it needs thread-local symbols the runtime's JIT does
  // not resolve.
  if (!state->kv_mirror_stream) {
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true))
      fprintf(stderr, "error: hipdnn_ep kv_mirror: the session was created "
                      "without the provider option kv_mirror=1; mirror "
                      "disabled\n");
    return false;
  }
  if (t->magic != kKvMirrorMagic || t->version != kKvMirrorVersion) {
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true))
      fprintf(stderr,
              "error: hipdnn_ep kv_mirror: table magic 0x%08x version %u, "
              "expected 0x%08x version %u; mirror disabled\n",
              t->magic, t->version, kKvMirrorMagic, kKvMirrorVersion);
    return false;
  }
  return t->active != 0;
}

// 1: installed, 0: disabled, -1: cannot start the Run. Use a distinct symbol
// from the old void setter so a cached artifact cannot supply a bogus status.
extern "C"
#ifdef _WIN32
    __declspec(dllexport)
#endif
        int hipdnn_ep_runtime_kv_mirror_begin(RuntimeState *state,
                                              const void *table) {
  if (!state)
    return 0;
  state->kv_mirror_table = nullptr;
  auto *m = static_cast<KvMirror *>(state->kv_mirror);
  if (m)
    m->collected.clear();
  const auto *t = static_cast<const KvMirrorTable *>(table);
  const bool enabled = usable_table(state, t);
  if (!enabled || (m && m->failed)) {
    // A non-mirrored Run may reuse the buffers, but only after a successful
    // drain. An old latched mirror failure alone must not block ordinary Runs.
    finish_copies(state, m, /*more_chunks=*/false);
    return (enabled || (m && m->in_flight)) ? -1 : 0;
  }
  if (!m)
    m = create_mirror(state);
  if (m->failed)
    return -1;
  state->kv_mirror_table = t;
  return 1;
}

// Ends the mirror for the last inference_compute. Unless its table was flagged
// kKvMirrorMoreChunks, waits until every copy issued so far, including those
// of earlier deferred Runs, has landed in host memory. Returns 0 on success,
// -1 if a copy failed.
extern "C"
#ifdef _WIN32
    __declspec(dllexport)
#endif
        int hipdnn_ep_runtime_kv_mirror_finish(RuntimeState *state) {
  auto *m = state ? static_cast<KvMirror *>(state->kv_mirror) : nullptr;
  if (!m)
    return 0;
  const auto *t = static_cast<const KvMirrorTable *>(state->kv_mirror_table);
  if (t)
    flush(state, m); // tensors mirrored after the last flush of the Run
  state->kv_mirror_table = nullptr;
  finish_copies(state, m, t && (t->flags & kKvMirrorMoreChunks));
  m->collected.clear();
  return m->failed ? -1 : 0;
}

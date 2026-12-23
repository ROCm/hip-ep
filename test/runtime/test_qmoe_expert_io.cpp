/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// Compile the real slot hook with mock HIP types. Copy-stream transfers hold
// pointers, not snapshots, so premature reuse corrupts the destination.
#include "runtime_state_internal.h"

#include <cstring>
#include <deque>
#include <map>
#include <string>

constexpr int hipMemcpyDeviceToDevice = 2;
constexpr unsigned hipHostRegisterDefault = 0;
static hipError_t hipGetDevice(int *) { return 1; }
static hipError_t hipMemGetInfo(size_t *, size_t *) { return 1; }
static hipError_t hipHostRegister(void *, size_t, unsigned) { return 1; }
static hipError_t hipHostUnregister(void *) { return 1; }
static hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned);
#include "qmoe_expert_cache.cpp"

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
      std::abort();                                                            \
    }                                                                          \
  } while (0)

struct Copy {
  void *dst;
  const void *src;
  size_t bytes;
};
static std::deque<Copy> pending;
static size_t completed, sessionWait;
static int uploads, rejectUpload, waits, records;
static bool rejectWait, rejectRecord;
static std::map<std::string, std::string> options;

static int drain(size_t until) {
  while (completed < until) {
    CHECK(!pending.empty());
    auto op = pending.front();
    pending.pop_front();
    std::memcpy(op.dst, op.src, op.bytes);
    ++completed;
  }
  return hipSuccess;
}

extern "C" int hipStreamCreateWithFlags(hipStream_t *stream, unsigned flags) {
  CHECK(flags == hipStreamNonBlocking);
  *stream = &pending;
  return 0;
}
static int hipStreamWaitEvent(hipStream_t, hipEvent_t event, unsigned) {
  sessionWait = *static_cast<size_t *>(event);
  return 0;
}
extern "C" {
const char *hipdnn_ep_runtime_get_provider_option(RuntimeState *,
                                                  const char *name) {
  auto it = options.find(name);
  return it == options.end() ? nullptr : it->second.c_str();
}
int hipSetDevice(int) { return 1; }
int hipMalloc(void **p, size_t n) { return (*p = std::malloc(n)) ? 0 : 1; }
int hipHostMalloc(void **p, size_t n, unsigned) {
  return posix_memalign(p, 4096, n);
}
int hipFree(void *p) {
  std::free(p);
  return 0;
}
int hipHostFree(void *p) { return hipFree(p); }
int hipMemcpy(void *dst, const void *src, size_t n, int) {
  std::memcpy(dst, src, n);
  return 0;
}
int hipMemcpyAsync(void *dst, const void *src, size_t n, int kind,
                   hipStream_t stream) {
  if (!stream)
    return hipMemcpy(dst, src, n, kind);
  CHECK(stream == &pending && kind == hipMemcpyHostToDevice);
  if (++uploads == rejectUpload)
    return 1;
  pending.push_back({dst, src, n});
  return 0;
}
int hipStreamDestroy(hipStream_t) { return 0; }
int hipStreamSynchronize(hipStream_t stream) {
  return drain(stream ? completed + pending.size() : sessionWait);
}
int hipEventCreateWithFlags(hipEvent_t *event, unsigned) {
  return hipMalloc(event, sizeof(size_t));
}
int hipEventDestroy(hipEvent_t event) { return hipFree(event); }
int hipEventRecord(hipEvent_t event, hipStream_t stream) {
  CHECK(stream == &pending);
  ++records;
  *static_cast<size_t *>(event) = completed + pending.size();
  return rejectRecord;
}
int hipEventSynchronize(hipEvent_t event) {
  ++waits;
  return rejectWait ? 1 : drain(*static_cast<size_t *>(event));
}
}

static void enableReader() {
  options["qmoe_expert_read_threads"] = "8";
  options["qmoe_expert_read_random"] = "1";
  options["qmoe_expert_read_direct"] = "1";
  options["qmoe_expert_decode_stripe_kb"] = "512";
  options["qmoe_expert_io_debug"] = "1";
}

static void ranges() {
  auto *file = std::tmpfile();
  CHECK(file);
  const int fd = fileno(file);
  char path[64];
  std::snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
  std::vector<uint8_t> src(kRingChunkBytes);
  for (size_t i = 0; i < src.size(); ++i)
    src[i] = uint8_t(i / 4096 + i * 13);
  CHECK(pwrite(fd, src.data(), src.size(), 0) == ssize_t(src.size()));
  void *mem = nullptr;
  CHECK(!posix_memalign(&mem, 4096, src.size() + 4096));
  auto *dst = static_cast<uint8_t *>(mem);
  Cache c;
  enableReader();
  configureIO(nullptr, &c);
  CHECK(c.reads && !c.reads->singleToken);
  auto &g = *c.reads;
  CHECK(g.readers() == 8 && g.beginPiece(path, 8, kRingChunkBytes, 0));
  g.queue(0, dst, src.size());
  CHECK(g.run() && g.stats.jobs == 8 && g.stats.randomFiles == 1);
  CHECK(!std::memcmp(dst, src.data(), src.size()));
  // Same descriptor pair, alternating ordinary and page-cache pieces.
  // A fractional layer must not change the following node's I/O policy.
  const auto direct = g.stats.directBytes;
  auto readNode = [&](size_t node, bool pages) {
    const auto before = g.stats;
    std::memset(dst, 0, src.size());
    CHECK(g.beginPiece(path, 8, kRingChunkBytes, node));
    g.queue(0, dst, src.size());
    CHECK(g.run() && !std::memcmp(dst, src.data(), src.size()));
    CHECK(g.stats.directBytes - before.directBytes == (pages ? 0 : direct));
    if (direct)
      CHECK(g.stats.redirectedBytes - before.redirectedBytes ==
            (pages ? src.size() : 0));
  };
  g.preferPages(1, 4, src.size(), 2 * src.size() - 1);
  readNode(0, false); // planned pinned table
  readNode(1, true);
  readNode(2, false);
  g.preferPages(0, 2, src.size(), SIZE_MAX);
  readNode(1, true);
  readNode(2, false);
  g.preferPages(0, 4, src.size(), 0);
  readNode(1, false);
  constexpr size_t row = (512u << 10) + 4096;
  auto pair = [&](size_t n) {
    const auto before = g.stats.jobs;
    std::memset(dst, 0xa5, 2 * row + 1);
    CHECK(g.beginPiece(path, n, kRingChunkBytes, 0));
    g.queue(0, dst, row);
    g.queue(2 * row, dst + row, row);
    CHECK(g.run() && dst[2 * row] == 0xa5);
    CHECK(!std::memcmp(dst, src.data(), row));
    CHECK(!std::memcmp(dst + row, src.data() + 2 * row, row));
    return g.stats.jobs - before;
  };
  CHECK(pair(2) == 2); // Prefill.
  g.singleToken = true;
  CHECK(pair(3) == 2 && !g.stats.stripedPieces);
  CHECK(pair(2) == 4 && g.stats.stripedPieces == 1 && g.stats.extraJobs == 2);
  // Force a misaligned direct request. Unsupported mappings must retry the
  // exact buffered range. Hosts without O_DIRECT still exercise buffered I/O.
  int alt = -1;
#ifdef O_DIRECT
  alt = open(path, O_RDONLY | O_DIRECT);
#endif
  std::memset(dst, 0xa5, 4097);
  hipdnn_ep::ExpertReads::Range job{fd, alt, 1, dst + 1, 4095};
  CHECK(job.read() && dst[0] == 0xa5 && dst[4096] == 0xa5);
  CHECK(!std::memcmp(dst + 1, src.data() + 1, 4095));
  if (alt >= 0)
    close(alt);
  // A short direct read must fail, even if the buffered fd could satisfy it.
  auto *empty = std::tmpfile();
  CHECK(empty);
  job = {fd, fileno(empty), 0, dst, 4096};
  CHECK(!job.read() && std::ftell(file) == 0);
  std::fclose(empty);
  std::free(mem);
  std::fclose(file);
}

static void pipeline(bool parallel, bool batch = false, bool pages = false,
                     bool coalesce = false) {
  constexpr size_t row[] = {(512u << 10) + 4096, 4096, 32,
                            384u << 10,          4096, 32};
  constexpr int experts = 18;
  options = {{"qmoe_expert_gpu_budget_mb", "16"},
             {"qmoe_expert_ddr_budget_mb", "0"}};
  if (parallel)
    enableReader();
  if (batch)
    options["qmoe_expert_batch_decode"] = "1";
  if (pages)
    options["qmoe_expert_page_cache_mb"] = "16";
  if (coalesce)
    options["qmoe_expert_coalesce_prefill"] = "1";
  auto *file = std::tmpfile();
  CHECK(file);
  const int fd = fileno(file);
  char path[64];
  std::snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
  DiskConstant dc[kSegments]{};
  size_t size = 4096;
  for (auto sb : row)
    size += experts * sb;
  std::vector<uint8_t> src(size);
  size_t offset = 4096;
  for (int j = 0; j < kSegments; ++j) {
    auto *base = src.data() + offset;
    dc[j] = {base, nullptr,        0, int64_t(row[j] * experts),
             path, int64_t(offset)};
    for (size_t i = 0; i < row[j] * experts; ++i)
      base[i] = uint8_t(1 + j * experts + i / row[j] + i * 13);
    offset += row[j] * experts;
  }
  CHECK(pwrite(fd, src.data(), size, 0) == ssize_t(size));
  RuntimeState state{};
  state.disk_constants = dc;
  state.num_constants = kSegments;
  hipdnn_qmoe_offload_t offload{{0, 1, 2, 3, 4, 5}, 0, 2};
  const void *tables[kSegments]{};
  const QMoEExpertHook *hook = nullptr;
  CHECK(!qmoe_expert_cache_bind(&state, &offload, experts, tables, &hook));
  auto *c = static_cast<Cache *>(state.qmoe_expert_cache);
  CHECK(hook && bool(c->reads) == parallel && !c->host_nodes);
  auto visit = [&](int count, bool decode, bool success) {
    uploads = waits = records = 0;
    int32_t ids[experts], order[experts];
    for (int i = 0; i < count; ++i)
      ids[i] = count - 1 - i;
    int rc = hook->prepare(hook->ctx, ids, order, decode ? 1 : count,
                           decode ? count : 1, tables);
    CHECK((rc == 0) == success && !c->staging && !c->upload_failed);
    if (!success) {
      CHECK(pending.empty() && c->misses.empty());
      CHECK(c->pools[0].free_slots.size() == size_t(hook->num_slots));
      for (int i = 0; i < experts; ++i) {
        CHECK(c->key_slot[i] == -1 && c->pools[0].owner[i] == -1);
      }
      return;
    }
    if (uploads)
      CHECK(!pending.empty() && sessionWait == completed + pending.size());
    CHECK(!hipStreamSynchronize(nullptr) && pending.empty());
    for (int i = 0; i < count; ++i) {
      CHECK(order[i] == count - 1 - i && ids[i] == c->key_slot[order[i]]);
      CHECK(ids[i] >= 0 && c->pools[0].owner[ids[i]] == order[i]);
      for (int j = 0; j < kSegments; ++j) {
        const auto *pool = static_cast<const uint8_t *>(tables[j]);
        CHECK(!std::memcmp(pool + ids[i] * row[j],
                           dc[j].data + order[i] * row[j], row[j]));
      }
    }
  };
  if (parallel) {
    // A short tail inside a striped piece, then a short later segment with
    // uploads already outstanding. Both must leave the next call usable.
    CHECK(!ftruncate(fd, 4096 + 2 * row[0] - 1));
    visit(2, true, false);
    CHECK(!uploads && c->reads->stats.errors && !c->reads->stats.stripedPieces);
    CHECK(pwrite(fd, src.data(), size - 1, 0) == ssize_t(size - 1));
    visit(experts, false, false);
    CHECK(uploads && waits && !c->reads->stats.stripedPieces);
    CHECK(pwrite(fd, &src.back(), 1, size - 1) == 1);
    rejectWait = true;
    visit(experts, false, false);
    CHECK(waits == 1);
    rejectWait = false;
    rejectRecord = true;
    visit(2, true, false);
    CHECK(c->reads->stats.stripedPieces == 1);
    rejectRecord = false;
    rejectUpload = 2;
    visit(experts, false, false);
    CHECK(uploads == rejectUpload);
    rejectUpload = 0;
  }
  if (batch) {
    CHECK(!decodeBatchRows(&state, c, 0)); // multi-token
    c->reads->singleToken = true;
    CHECK(decodeBatchRows(&state, c, 0) == 8);
    char other[] = "/another/table";
    dc[3].path = other;
    CHECK(!decodeBatchRows(&state, c, 0));
    dc[3].path = path;
    const auto bytes = c->ring_bytes;
    c->ring_bytes = row[0];
    CHECK(!decodeBatchRows(&state, c, 0));
    c->ring_bytes = bytes;
    // A truncated bias in the last group must not publish the earlier two.
    CHECK(!ftruncate(fd, size - 1));
    visit(experts, true, false);
    CHECK(records == 2);
    CHECK(pwrite(fd, &src.back(), 1, size - 1) == 1);
    rejectUpload = 2;
    visit(experts, true, false);
    CHECK(uploads == rejectUpload);
    rejectUpload = 0;
  }
  visit(experts, batch, true);
  if (batch)
    CHECK(records == 3 && c->reads->stats.batchedPieces >= 3);
  else
    CHECK(records == 7 && waits >= records - kRingChunks);
  if (coalesce && !batch)
    CHECK(uploads == 7); // one per chunk, even after rollback
  visit(2, true, true);
  CHECK(!uploads); // Retry filled every slot; these are now hits.
  // A caller may choose a subrange smaller than the ring's capacity. The
  // slice starts at byte zero of the chunk, and only its two slots change.
  auto &pool = c->pools[0];
  std::memset(pool.seg[0], 0, 4 * row[0]);
  c->misses = {{0, 0}, {2, 3}, {1, 7}, {3, 8}};
  CHECK(!uploadPiece(&state, c, 0, pool, 0, 1, 1, 2));
  CHECK(uploads == 2 && !hipStreamSynchronize(c->copy_stream));
  CHECK(!pool.seg[0][0] && !pool.seg[0][3 * row[0]]);
  CHECK(!std::memcmp(pool.seg[0] + row[0], dc[0].data + 7 * row[0], row[0]));
  CHECK(
      !std::memcmp(pool.seg[0] + 2 * row[0], dc[0].data + 3 * row[0], row[0]));
  if (parallel)
    CHECK(c->reads->stats.stripedPieces == (batch ? 3 : 2));
  state.qmoe_expert_cache_destroy(&state);
  std::fclose(file);
}

static void slotOrder(bool coalesce) {
  // Two nodes, two distinct segments per expert, one eight-slot pool.
  constexpr int experts = 8;
  constexpr size_t row = 64u << 10;
  options = {{"qmoe_expert_gpu_budget_mb", "1"},
             {"qmoe_expert_ddr_budget_mb", "0"}};
  if (coalesce)
    options["qmoe_expert_coalesce_prefill"] = "1";
  enableReader();
  auto *file = std::tmpfile();
  CHECK(file);
  const int fd = fileno(file);
  char path[64];
  std::snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
  std::vector<uint8_t> src(4 * experts * row);
  DiskConstant dc[4]{};
  for (int j = 0; j < 4; ++j) {
    const size_t off = j * experts * row;
    dc[j] = {src.data() + off, nullptr, 0, experts * row, path, int64_t(off)};
    for (int e = 0; e < experts; ++e)
      std::memset(src.data() + off + e * row, 1 + j * experts + e, row);
  }
  CHECK(pwrite(fd, src.data(), src.size(), 0) == ssize_t(src.size()));
  RuntimeState state{};
  state.disk_constants = dc;
  state.num_constants = 4;
  const void *tables[kSegments]{};
  const QMoEExpertHook *hooks[2]{};
  for (int n = 0; n < 2; ++n) {
    hipdnn_qmoe_offload_t off{{2 * n, -1, -1, 2 * n + 1, -1, -1}, n, 2};
    CHECK(!qmoe_expert_cache_bind(&state, &off, experts, tables, &hooks[n]));
    CHECK(hooks[n] && hooks[n]->num_slots == experts);
  }
  auto *c = static_cast<Cache *>(state.qmoe_expert_cache);
  auto &pool = c->pools[0];
  CHECK(c->coalesce_prefill == coalesce);
  auto visit = [&](int node, std::vector<int32_t> original, bool decode,
                   bool success, bool preserveOrder = true) {
    uploads = 0;
    const auto before = c->reads->stats;
    auto ids = original;
    std::vector<int32_t> order(ids.size(), -1);
    const auto *hook = hooks[node];
    int rc = hook->prepare(
        hook->ctx, ids.data(), preserveOrder ? order.data() : nullptr,
        decode ? 1 : ids.size(), decode ? ids.size() : 1, tables);
    CHECK((rc == 0) == success && !c->upload_failed);
    if (!success) {
      CHECK(pending.empty() && c->misses.empty());
    } else {
      CHECK(!hipStreamSynchronize(nullptr) && pending.empty());
      CHECK(!preserveOrder || original == order);
      const auto &after = c->reads->stats;
      CHECK((decode ? after.decodeCopies - before.decodeCopies
                    : after.prefillCopies - before.prefillCopies) ==
            size_t(uploads));
      CHECK((decode ? after.decodeBytes - before.decodeBytes
                    : after.prefillBytes - before.prefillBytes) ==
            c->misses.size() * 2 * row);
      for (size_t i = 0; i < ids.size(); ++i) {
        const int e = original[i];
        CHECK(ids[i] == c->key_slot[node * experts + e] && ids[i] >= 0);
        for (int j = 0; j < 2; ++j)
          CHECK(!std::memcmp(pool.seg[3 * j] + ids[i] * row,
                             dc[2 * node + j].data + e * row, row));
      }
    }
    for (int key = 0; key < 2 * experts; ++key) {
      const int s = c->key_slot[key];
      CHECK(s == -1 || (s >= 0 && s < experts && pool.owner[s] == key));
    }
    for (int s = 0; s < experts; ++s) {
      CHECK(pool.owner[s] == -1 || c->key_slot[pool.owner[s]] == s);
      CHECK(std::count(pool.free_slots.begin(), pool.free_slots.end(), s) ==
            int(pool.owner[s] == -1));
    }
  };
  visit(0, {7, 6, 5, 4, 3, 2, 1, 0}, false, true);
  CHECK(uploads == (coalesce ? 2 : 16));
  visit(1, {2, 1, 3, 0}, false, true);
  // LCNU breaks ties by key, not physical slot, in either mode.
  for (int e = 0; e < experts; ++e)
    CHECK((c->key_slot[e] >= 0) == (e >= 4));
  const auto warm = c->key_slot;
  // Reject a copy after at least one was queued. Rollback must preserve
  // hits while invalidating both evicted owners and partially loaded rows.
  rejectUpload = 2;
  const std::vector<int32_t> demand{3, 7, 5, 1, 6, 2, 0, 4, 3};
  visit(0, demand, false, false);
  CHECK(uploads == rejectUpload && pool.free_slots.size() == 4);
  for (int key = 0; key < 2 * experts; ++key)
    CHECK(c->key_slot[key] == (key >= 4 && key < 8 ? warm[key] : -1));
  rejectUpload = 0;
  visit(0, demand, false, true);
  if (coalesce)
    CHECK(uploads == 2);
  visit(1, {7, 6, 5, 4}, true, true);
  CHECK(c->demand == std::vector<int32_t>({7, 6, 5, 4}));
  visit(1, {3, 2, 1, 0}, false, true, false);
  CHECK(c->demand == std::vector<int32_t>({3, 2, 1, 0}));
  state.qmoe_expert_cache_destroy(&state);
  std::fclose(file);
}

int main() {
  ranges();
  pipeline(false);
  pipeline(false, false, false, true);
  pipeline(true);
  pipeline(true, true);
  pipeline(true, true, true);
  pipeline(true, false, true, true);
  pipeline(true, true, true, true);
  slotOrder(false);
  slotOrder(true);
  std::puts("PASS: QMoE ring reads, stripes, fences, rollback and retry");
}

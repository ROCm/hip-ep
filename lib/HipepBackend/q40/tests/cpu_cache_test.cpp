/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// HIP and compute are mocked; this checks cache state, not GPU numerics.
#include "Q40Cache.h"
#include "hip/kquant_abi.h"
#include "hip_custom_kernels.h"
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include <map>
#include <string>
#include <thread>
#include <vector>

static std::map<void *, size_t> live;
static int allocations = 0, frees = 0, conversions = 0, computes = 0, waits = 0;
static bool fail_alloc = false, fail_decode = false;
static size_t fail_alloc_size = 0; // fail the next hipMalloc of this size
static std::map<const void *, const void *> prepared;
hipError_t hipSetDevice(int) { return hipSuccess; }
hipError_t hipMalloc(void **p, size_t n) {
  if (fail_alloc) {
    fail_alloc = false;
    return hipErrorUnknown;
  }
  if (fail_alloc_size && n == fail_alloc_size) {
    fail_alloc_size = 0;
    return hipErrorUnknown;
  }
  *p = std::malloc(n);
  assert(*p);
  live[*p] = n;
  ++allocations;
  return hipSuccess;
}
hipError_t hipFree(void *p) {
  if (p) {
    assert(live.erase(p) == 1);
    std::free(p);
    ++frees;
  }
  return hipSuccess;
}
hipError_t hipEventCreateWithFlags(hipEvent_t *p, unsigned) {
  *p = std::malloc(1);
  return hipSuccess;
}
hipError_t hipEventDestroy(hipEvent_t p) {
  std::free(p);
  return hipSuccess;
}
hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }
hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned) {
  ++waits;
  return hipSuccess;
}
hipError_t hipEventRecord(hipEvent_t, hipStream_t) { return hipSuccess; }
// Geometry the real hip_matmul_nbits_prepack_query reports.
extern "C" int
hip_matmul_nbits_prepack_query(int format, int64_t n, int64_t k,
                               hip_matmul_nbits_prepack_layout_t *o) {
  if (n <= 0 || k <= 0)
    return -1;
  if (format == HIP_MATMUL_NBITS_SRC_GGML_Q4_0 && k % 32 == 0)
    *o = {4,
          32,
          0,
          size_t(n * k / 32 * 18),
          size_t(n * k / 2),
          size_t(n * k / 32 * 2),
          0};
  else if (format == HIP_MATMUL_NBITS_SRC_GGML_Q8_0 && k % 32 == 0)
    *o = {8,
          32,
          0,
          size_t(n * k / 32 * 34),
          size_t(n * k),
          size_t(n * k / 32 * 2),
          0};
  else if (format == HIP_MATMUL_NBITS_SRC_GGML_Q4_K && k % 256 == 0)
    *o = {4,
          32,
          0,
          size_t(n * k / 256 * 144),
          size_t(n * k / 2),
          size_t(n * k / 32 * 2),
          0};
  else
    return format > 3 ? -2 : -1;
  return 0;
}
extern "C" int hip_matmul_nbits_prepack_affine_bytes(int format, int64_t n,
                                                     int64_t k, size_t *o) {
  hip_matmul_nbits_prepack_layout_t l;
  if (int st = hip_matmul_nbits_prepack_query(format, n, k, &l))
    return st;
  *o = format == HIP_MATMUL_NBITS_SRC_GGML_Q4_K ? size_t(n * k / 256 * 16) : 0;
  return 0;
}
struct PreparedWeight {
  int format;
  int64_t n, k;
  const void *scales, *affine;
};
static std::map<const void *, PreparedWeight> formatted;
static int format_conversions = 0, prepack_status = 0;
static std::vector<std::string> calls; // compute sequence of the new formats
extern "C" int hip_matmul_nbits_prepack(void *, int, int64_t n, int64_t k,
                                        const void *raw, size_t raw_bytes,
                                        void *b, size_t b_bytes, void *s,
                                        size_t s_bytes, void *, size_t) {
  assert(raw_bytes == size_t(n * k / 32 * 18) && b_bytes == size_t(n * k / 2) &&
         s_bytes == size_t(n * k / 32 * 2));
  assert(b != raw && s == static_cast<unsigned char *>(b) + b_bytes);
  ++conversions;
  std::memset(b, 0x31, b_bytes);
  std::memset(s, 0x42, s_bytes);
  prepared[b] = raw;
  return fail_decode ? -4 : 0;
}
extern "C" int
hip_matmul_nbits_prepack_ex(void *, int format, int64_t n, int64_t k,
                            const void *raw, size_t raw_bytes, void *b,
                            size_t b_bytes, void *s, size_t s_bytes, void *z,
                            size_t z_bytes, void *a, size_t a_bytes) {
  hip_matmul_nbits_prepack_layout_t l;
  size_t need_a = 0;
  assert(hip_matmul_nbits_prepack_query(format, n, k, &l) == 0 &&
         hip_matmul_nbits_prepack_affine_bytes(format, n, k, &need_a) == 0);
  assert(raw_bytes == l.src_bytes && b_bytes == l.b_bytes &&
         s_bytes == l.scales_bytes && a_bytes == need_a && !z && !z_bytes);
  assert((a != nullptr) == (format == HIP_MATMUL_NBITS_SRC_GGML_Q4_K));
  // One allocation [B | S | affine], 16-byte aligned parts, disjoint.
  const auto *bb = static_cast<unsigned char *>(b);
  assert(static_cast<unsigned char *>(s) == bb + ((b_bytes + 15) & ~15ul));
  if (a)
    assert(static_cast<unsigned char *>(a) ==
           static_cast<unsigned char *>(s) + ((s_bytes + 15) & ~15ul));
  assert(b != raw);
  if (prepack_status)
    return prepack_status;
  ++format_conversions;
  std::memset(b, 0x31, b_bytes);
  std::memset(s, 0x42, s_bytes);
  if (a)
    std::memset(a, 0x53, a_bytes);
  formatted[b] = {format, n, k, s, a};
  return 0;
}
extern "C" int hip_cast(void *, const void *, void *, int64_t, int in,
                        int out) {
  calls.push_back(in == HIP_DTYPE_FLOAT32 ? "cast_f32_f16" : "cast_f16_f32");
  (void)out;
  return 0;
}
extern "C" int hip_matmul_nbits(void *, const void *, const void *b,
                                const void *s, const void *z, const void *bias,
                                void *, int64_t, int64_t n, int64_t k,
                                int64_t batch, int64_t bits, int64_t gs,
                                int64_t element, int64_t zp, const void *u8,
                                const void *f16) {
  assert(!z && !bias && !u8 && !f16 && batch == 1 && gs == 32 && element == 2 &&
         zp == 0);
  if (formatted.count(b)) {
    const PreparedWeight &w = formatted[b];
    assert(w.n == n && w.k == k && s == w.scales &&
           bits == (w.format == HIP_MATMUL_NBITS_SRC_GGML_Q8_0 ? 8 : 4));
    calls.push_back(bits == 8 ? "matmul_u8" : "matmul_u4");
  } else {
    assert(prepared.count(b) &&
           static_cast<const unsigned char *>(s) ==
               static_cast<const unsigned char *>(b) + n * k / 2 &&
           bits == 4);
  }
  ++computes;
  return 0;
}
extern "C" int hip_matmul_nbits_affine_prologue(void *, const float *a,
                                                void *a16, float *asum,
                                                int64_t m, int64_t k) {
  assert(a && a16 && asum && m > 0 && k % 256 == 0);
  calls.push_back("affine_prologue");
  return 0;
}
extern "C" int
hip_matmul_nbits_affine_epilogue(void *, int format, const void *y16,
                                 const void *b, const void *affine,
                                 const float *a, const float *asum, float *out,
                                 int64_t m, int64_t n, int64_t k) {
  assert(format == HIP_MATMUL_NBITS_SRC_GGML_Q4_K && y16 && a && asum && out &&
         m > 0);
  assert(formatted.count(b) && formatted[b].affine == affine &&
         formatted[b].n == n && formatted[b].k == k);
  calls.push_back("affine_epilogue");
  return 0;
}
// Q8_0 / Q4_K through run_format (format = HIP_KQUANT_FORMAT_* id).
static void prepared_format_tests() {
  constexpr int64_t kQ8 = HIP_KQUANT_FORMAT_Q8_0, kQ4K = HIP_KQUANT_FORMAT_Q4_K;
  constexpr int kDecl = HIP_GGML_PREPARED_DECLINED;
  const int64_t n = 32, k = 512;
  alignas(16) static unsigned char q8[32 * 512 / 32 * 34],
      q4k[32 * 512 / 256 * 144 + 4], q4k2[sizeof(q4k)];
  std::memset(q8, 0x77, sizeof(q8));
  std::memset(q4k, 0x66, sizeof(q4k));
  std::memset(q4k2, 0x65, sizeof(q4k2));
  const std::vector<unsigned char> q8_orig(q8, q8 + sizeof(q8)),
      q4k_orig(q4k, q4k + sizeof(q4k));
  std::vector<float> a(64 * k, 1), y(64 * n);
  auto s0 = reinterpret_cast<void *>(uintptr_t(1));
  auto s1 = reinterpret_cast<void *>(uintptr_t(2));
  const int start_allocs = allocations;
  {
    hipep_backend::Q40Cache cache(0);
    auto r = cache.runner();
    assert(r.run && r.run_format);
    // Q8_0: first use prepares, later M reuse it on any stream.
    calls.clear();
    assert(r.run_format(r.owner, s0, kQ8, a.data(), q8, y.data(), 16, n, k) ==
           0);
    assert((calls == std::vector<std::string>{"cast_f32_f16", "matmul_u8",
                                              "cast_f16_f32"}));
    assert(format_conversions == 1 && cache.stats().preparations == 1);
    // Prepared Q8_0 = source bytes exactly (B 32 + S 2 per 32 weights).
    assert(cache.stats().replacement_bytes == sizeof(q8));
    for (int64_t m : {1, 3, 7, 16})
      assert(r.run_format(r.owner, s1, kQ8, a.data(), q8, y.data(), m, n, k) ==
             0);
    assert(format_conversions == 1 && cache.stats().reuses == 4 && waits >= 1);
    // Q4_K: prologue, ordinary bits=4 product, affine epilogue.
    calls.clear();
    assert(r.run_format(r.owner, s0, kQ4K, a.data(), q4k, y.data(), 1, n, k) ==
           0);
    assert((calls == std::vector<std::string>{"affine_prologue", "matmul_u4",
                                              "affine_epilogue"}));
    // B 128 + S 16 + records 16 per 144-byte superblock.
    assert(cache.stats().replacement_bytes ==
           sizeof(q8) + (sizeof(q4k) - 4) / 144 * 160);
    // Capacity for M <= 4 established; steady state allocates nothing.
    assert(r.run_format(r.owner, s0, kQ4K, a.data(), q4k, y.data(), 4, n, k) ==
           0);
    const int steady = allocations;
    for (int i = 0; i < 10; ++i)
      assert(r.run_format(r.owner, i & 1 ? s0 : s1, kQ4K, a.data(), q4k,
                          y.data(), 1 + i % 4, n, k) == 0);
    assert(allocations == steady && format_conversions == 2);
    // A different weight, shape or format is a different identity.
    assert(r.run_format(r.owner, s0, kQ4K, a.data(), q4k2, y.data(), 1, n, k) ==
           0);
    assert(r.run_format(r.owner, s0, kQ4K, a.data(), q4k, y.data(), 1, n / 2,
                        k) == 0);
    assert(format_conversions == 4 && cache.stats().weights == 4);
    // Larger M grows scratch once (host wait), then stays.
    assert(r.run_format(r.owner, s0, kQ4K, a.data(), q4k, y.data(), 64, n, k) ==
           0);
    const int grown = allocations;
    assert(r.run_format(r.owner, s1, kQ4K, a.data(), q4k, y.data(), 64, n, k) ==
           0);
    assert(allocations == grown);
    // Q5_1 and other formats are not this path's.
    assert(r.run_format(r.owner, s0, HIP_KQUANT_FORMAT_Q5_1, a.data(), q4k,
                        y.data(), 1, n, k) == kDecl);
    assert(r.run_format(r.owner, s0, HIP_KQUANT_FORMAT_Q4_0, a.data(), q4k,
                        y.data(), 1, n, k) == kDecl);
    // Source alignment the converter cannot read: declined, remembered.
    const int before = format_conversions;
    assert(r.run_format(r.owner, s0, kQ4K, a.data(), q4k + 2, y.data(), 1, n,
                        k) == kDecl);
    assert(r.run_format(r.owner, s0, kQ4K, a.data(), q4k + 2, y.data(), 8, n,
                        k) == kDecl);
    assert(format_conversions == before);
    // K the format cannot hold: declined.
    assert(r.run_format(r.owner, s0, kQ4K, a.data(), q4k2, y.data(), 1, n,
                        k - 32) == kDecl);
    // Storage allocation failure: declined and never retried.
    const size_t s8 = size_t(30) * k; // B of a 30-row Q8_0 weight, 16-aligned
    fail_alloc_size = s8 + size_t(30) * k / 32 * 2;
    assert(r.run_format(r.owner, s0, kQ8, a.data(), q8 + 68, y.data(), 1, 30,
                        k) == kDecl);
    const int conv = format_conversions, allocs = allocations;
    assert(r.run_format(r.owner, s0, kQ8, a.data(), q8 + 68, y.data(), 1, 30,
                        k) == kDecl);
    assert(format_conversions == conv && allocations == allocs);
    // A converter refusal (nothing launched) declines and frees the storage.
    prepack_status = HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
    const size_t live_before = live.size();
    assert(r.run_format(r.owner, s0, kQ8, a.data(), q8 + 102, y.data(), 1, 29,
                        k) == kDecl);
    prepack_status = 0;
    assert(live.size() == live_before);
    assert(r.run_format(r.owner, s0, kQ8, a.data(), q8 + 102, y.data(), 1, 29,
                        k) == kDecl);
    assert(cache.stats().declines >= 7);
    // Concurrent reuse from two threads.
    const int conv2 = format_conversions;
    auto work = [&](void *stream) {
      std::vector<float> out(n);
      for (int i = 0; i < 20; ++i)
        assert(r.run_format(r.owner, stream, kQ4K, a.data(), q4k, out.data(), 1,
                            n, k) == 0);
    };
    std::thread t0(work, s0), t1(work, s1);
    t0.join();
    t1.join();
    assert(format_conversions == conv2);
    // Q4_0 still uses its own entry, unchanged.
    alignas(16) static unsigned char q40[32 * 64 / 32 * 18];
    assert(r.run(r.owner, s0, a.data(), q40, y.data(), 2, 32, 64) == 0);
  }
  assert(live.empty() && allocations - start_allocs >= 0);
  assert(std::memcmp(q8, q8_orig.data(), sizeof(q8)) == 0 &&
         std::memcmp(q4k, q4k_orig.data(), sizeof(q4k)) == 0);
  {
    // A launch failure after enqueuing stops the cache (as for Q4_0).
    hipep_backend::Q40Cache cache(0);
    auto r = cache.runner();
    prepack_status = HIP_MATMUL_NBITS_PREPACK_HIP_ERROR;
    assert(r.run_format(r.owner, s0, kQ8, a.data(), q8, y.data(), 1, n, k) ==
           -4);
    prepack_status = 0;
    assert(r.run_format(r.owner, s0, kQ8, a.data(), q8, y.data(), 1, n, k) ==
           -4);
  }
  {
    // Scratch growth failure: declined for this call only.
    hipep_backend::Q40Cache cache(0);
    auto r = cache.runner();
    fail_alloc = true;
    assert(r.run_format(r.owner, s0, kQ8, a.data(), q8, y.data(), 1, n, k) ==
           kDecl);
    assert(r.run_format(r.owner, s0, kQ8, a.data(), q8, y.data(), 1, n, k) ==
           0);
  }
  assert(live.empty() && allocations == frees);
  std::puts("CPU_PREPARED_FORMAT_CACHE_PASS q8_0_u8 q4_k_u4_affine "
            "prepare_once reuse_any_M cross_stream concurrent identity "
            "decline_align/shape/alloc/refusal_remembered scratch_retry "
            "launch_failure q5_1_q4_0_not_taken cleanup source_unchanged; "
            "HIP_AND_COMPUTE_MOCKED");
}

int main() {
  std::vector<unsigned char> raw(18 * 2 * 32, 0xa5), raw2(raw.size(), 0x5a);
  const auto original = raw;
  std::vector<float> a(8 * 64, 1), y(8 * 32);
  auto s0 = reinterpret_cast<void *>(uintptr_t(1));
  auto s1 = reinterpret_cast<void *>(uintptr_t(2));
  {
    hipep_backend::Q40Cache cache(0);
    auto prefill = cache.runner();
    auto decode = cache.runner();
    assert(prefill.owner == decode.owner);
    assert(prefill.run(prefill.owner, s0, a.data(), raw.data(), y.data(), 8, 32,
                       64) == 0);
    assert(decode.run(decode.owner, s1, a.data(), raw.data(), y.data(), 1, 32,
                      64) == 0);
    assert(cache.stats().preparations == 1 && cache.stats().reuses == 1 &&
           conversions == 1);
    assert(decode.run(decode.owner, s1, a.data(), raw2.data(), y.data(), 1, 32,
                      64) == 0);
    assert(cache.stats().preparations == 2 && cache.stats().weights == 2);
    const int count = allocations;
    for (int i = 0; i < 10; ++i)
      assert(decode.run(decode.owner, s1, a.data(), raw.data(), y.data(), 1, 32,
                        64) == 0);
    assert(allocations == count && conversions == 2 && raw == original);
    assert(cache.stats().replacement_bytes == 2 * raw.size() && waits >= 1);
  }
  assert(live.empty());
  const int before = conversions;
  {
    hipep_backend::Q40Cache cache(0);
    auto r = cache.runner();
    auto work = [&](void *stream) {
      std::vector<float> out(32);
      for (int i = 0; i < 10; ++i)
        assert(r.run(r.owner, stream, a.data(), raw.data(), out.data(), 1, 32,
                     64) == 0);
    };
    std::thread t0(work, s0), t1(work, s1);
    t0.join();
    t1.join();
    assert(cache.stats().preparations == 1 && cache.stats().reuses == 19 &&
           conversions == before + 1);
  }
  assert(live.empty() && raw == original);
  {
    hipep_backend::Q40Cache cache(0);
    auto r = cache.runner();
    fail_alloc = true;
    assert(r.run(r.owner, s0, a.data(), raw.data(), y.data(), 1, 32, 64) != 0);
    const int count = allocations;
    assert(r.run(r.owner, s0, a.data(), raw.data(), y.data(), 1, 32, 64) != 0);
    assert(allocations == count);
  }
  {
    hipep_backend::Q40Cache cache(0);
    auto r = cache.runner();
    fail_decode = true;
    assert(r.run(r.owner, s0, a.data(), raw.data(), y.data(), 1, 32, 64) != 0);
    fail_decode = false;
  }
  assert(live.empty() && allocations == frees && raw == original);
  std::puts("CPU_REPLACEMENT_CACHE_PASS first_once shared_prefill_decode "
            "no_M_key two_weights steady_no_alloc cross_stream concurrent "
            "cleanup failure_raw_preserved; HIP_AND_COMPUTE_MOCKED");
  prepared_format_tests();
}

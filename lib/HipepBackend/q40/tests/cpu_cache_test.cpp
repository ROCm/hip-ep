/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// HIP and compute are mocked; this checks cache state, not GPU numerics.
#include "Q40Cache.h"
#include "hip_custom_kernels.h"
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include <map>
#include <thread>
#include <vector>

static std::map<void *, size_t> live;
static int allocations = 0, frees = 0, conversions = 0, computes = 0, waits = 0;
static bool fail_alloc = false, fail_decode = false;
static std::map<const void *, const void *> prepared;
hipError_t hipSetDevice(int) { return hipSuccess; }
hipError_t hipMalloc(void **p, size_t n) {
  if (fail_alloc) {
    fail_alloc = false;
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
extern "C" int
hip_matmul_nbits_prepack_query(int format, int64_t n, int64_t k,
                               hip_matmul_nbits_prepack_layout_t *o) {
  if (format != HIP_MATMUL_NBITS_SRC_GGML_Q4_0 || n <= 0 || k <= 0 || k % 32)
    return -1;
  *o = {4,
        32,
        0,
        size_t(n * k / 32 * 18),
        size_t(n * k / 2),
        size_t(n * k / 32 * 2),
        0};
  return 0;
}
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
extern "C" int hip_cast(void *, const void *, void *, int64_t, int, int) {
  return 0;
}
extern "C" int hip_matmul_nbits(void *, const void *, const void *b,
                                const void *s, const void *z, const void *bias,
                                void *, int64_t, int64_t n, int64_t k,
                                int64_t batch, int64_t bits, int64_t gs,
                                int64_t element, int64_t zp, const void *u8,
                                const void *f16) {
  assert(prepared.count(b) &&
         static_cast<const unsigned char *>(s) ==
             static_cast<const unsigned char *>(b) + n * k / 2);
  assert(!z && !bias && !u8 && !f16 && batch == 1 && bits == 4 && gs == 32 &&
         element == 2 && zp == 0);
  ++computes;
  return 0;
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
}

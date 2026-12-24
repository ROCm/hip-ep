/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "../op_state.h"
#include "../residency_budget.h"
#include "../runtime_state_internal.h"
#include "error_check_macros.h"
#include "hip_arch_compat.h"
#include "hip_custom_kernels.h"
#include "runtime_types.h"
#include "zp_unpack_cache.h"

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#define HIP_CHECK(cmd) HIP_CHECK_GOTO(cmd, cleanup)
#define HIPBLAS_CHECK(cmd) HIPBLAS_CHECK_GOTO(cmd, cleanup)

// ---------------------------------------------------------------------------
// Asym MatMulNBits zero_points unpack cache (ZpUnpackCache).
//
// For each unique zero_points input pointer (which is stable for the
// lifetime of the JITted per-model session — the pointer comes from the
// constants blob), cache the
// unpacked uint8 buffer used by GEMV/naive paths and the converted fp16
// buffer used by the WMMA / col-major-GEMV (M>1) paths. This avoids the
// per-call unpack/convert kernel launches that were the dominant per-call
// overhead for asym 8B decode (~225 launches per Compute()).
//
// Ownership (see docs/design/op-state-slots-design.md): matmul_nbits owns a
// per-op-instance cache in its MatmulNbitsState op-state slot, while qmoe uses
// the per-session RuntimeState::zp_unpack_cache (reached via
// get_or_create_zp_cache below). The struct + lookup helpers are defined here
// (HIP lives here); the struct definition + helper decls are in
// zp_unpack_cache.h so qmoe can reach a cache too.
// ---------------------------------------------------------------------------

namespace {

// An optional entry has a slower fallback, so a refusal neither reclaims QMoE
// expert slots nor reports.
void *alloc_cache_entry(RuntimeState *state, size_t bytes, const char *what,
                        bool optional = false) {
  if (optional ? hipdnn_ep_residency_budget_reserve(bytes) != 0
               : !hipdnn_ep_state_reserve_device_bytes(state, bytes)) {
    return nullptr;
  }
  void *dst = nullptr;
  if (hipMalloc(&dst, bytes) != hipSuccess) {
    (void)hipGetLastError();
    hipdnn_ep_state_release_device_bytes(bytes);
    if (!optional) {
      fprintf(stderr, "matmul_nbits: hipMalloc(%zu) for %s failed\n", bytes,
              what);
    }
    return nullptr;
  }
  return dst;
}

void free_cache_entry(const std::pair<void *, size_t> &entry) {
  hipFree(entry.first);
  hipdnn_ep_state_release_device_bytes(entry.second);
}

} // namespace

namespace hipdnn_ep_real {

// Out-of-line so zp_unpack_cache.h needs no HIP. Frees every cached device
// buffer when the owning cache (op-state slot or RuntimeState field) is torn
// down.
ZpUnpackCache::~ZpUnpackCache() {
  for (auto &[k, v] : u8)
    free_cache_entry(v);
  for (auto &[k, v] : fp16)
    free_cache_entry(v);
}

// Lazily create the per-session ZpUnpackCache owned by RuntimeState (used by
// wrap_qmoe). matmul_nbits itself uses a per-instance cache in its op-state
// slot; this RuntimeState-owned cache is qmoe's home for the same data.
ZpUnpackCache *get_or_create_zp_cache(RuntimeState *state) {
  if (!state->zp_unpack_cache)
    state->zp_unpack_cache = new ZpUnpackCache();
  return static_cast<ZpUnpackCache *>(state->zp_unpack_cache);
}

// Returns the cached u8 buffer for `zp_packed`, or unpacks into a freshly
// allocated buffer on miss. Returns nullptr when the device budget refuses the
// buffer or hipMalloc fails.
const void *lookup_or_unpack_zp_u8(ZpUnpackCache &cache, RuntimeState *state,
                                   void *stream, const void *zp_packed, int N,
                                   int groups_k) {
  const size_t need = static_cast<size_t>(N) * static_cast<size_t>(groups_k);

  std::lock_guard<std::mutex> lock(cache.mu);
  auto it = cache.u8.find(zp_packed);
  if (it != cache.u8.end() && it->second.second >= need)
    return it->second.first;

  // Miss (or cached buffer too small for an unexpected re-shape on the same
  // pointer — shouldn't happen for stable model constants, but guard it).
  void *dst = alloc_cache_entry(state, need, "zp_u8 cache");
  if (!dst) {
    return nullptr;
  }
  hip_matmul_nbits_unpack_zp_u8(stream, zp_packed, dst, N, groups_k);

  if (it != cache.u8.end()) {
    // Replace the undersized entry. Free the stale buffer.
    free_cache_entry(it->second);
    it->second = {dst, need};
  } else {
    cache.u8.emplace(zp_packed, std::make_pair(dst, need));
  }
  return dst;
}

// bits=2 variant: unpacks the 4-per-byte packed 2-bit zero_points stream to
// one uint8 per group. Same pointer-keyed cache as the nibble path — a given
// zero_points pointer is either 2-bit or 4-bit packed for the life of the
// session, so keying by pointer keeps the two unambiguous.
const void *lookup_or_unpack_zp_u8_2bit(ZpUnpackCache &cache,
                                        RuntimeState *state, void *stream,
                                        const void *zp_packed, int N,
                                        int groups_k) {
  const size_t need = static_cast<size_t>(N) * static_cast<size_t>(groups_k);

  std::lock_guard<std::mutex> lock(cache.mu);
  auto it = cache.u8.find(zp_packed);
  if (it != cache.u8.end() && it->second.second >= need)
    return it->second.first;

  void *dst = alloc_cache_entry(state, need, "zp_u8 (2-bit) cache");
  if (!dst) {
    return nullptr;
  }
  hip_matmul_nbits_unpack_zp_u8_2bit(stream, zp_packed, dst, N, groups_k);

  if (it != cache.u8.end()) {
    free_cache_entry(it->second);
    it->second = {dst, need};
  } else {
    cache.u8.emplace(zp_packed, std::make_pair(dst, need));
  }
  return dst;
}

// bits=3 variant: unpacks the continuous per-row 3-bit packed zero_points
// stream to one uint8 per group. Shares the pointer-keyed cache with the
// nibble/2-bit paths (a given zero_points pointer has a single packing for
// the life of the session).
const void *lookup_or_unpack_zp_u8_3bit(ZpUnpackCache &cache,
                                        RuntimeState *state, void *stream,
                                        const void *zp_packed, int N,
                                        int groups_k) {
  const size_t need = static_cast<size_t>(N) * static_cast<size_t>(groups_k);

  std::lock_guard<std::mutex> lock(cache.mu);
  auto it = cache.u8.find(zp_packed);
  if (it != cache.u8.end() && it->second.second >= need)
    return it->second.first;

  void *dst = alloc_cache_entry(state, need, "zp_u8 (3-bit) cache");
  if (!dst) {
    return nullptr;
  }
  hip_matmul_nbits_unpack_zp_u8_3bit(stream, zp_packed, dst, N, groups_k);

  if (it != cache.u8.end()) {
    free_cache_entry(it->second);
    it->second = {dst, need};
  } else {
    cache.u8.emplace(zp_packed, std::make_pair(dst, need));
  }
  return dst;
}

const void *lookup_or_convert_zp_fp16(ZpUnpackCache &cache, RuntimeState *state,
                                      void *stream, const void *zp_packed,
                                      int N, int groups_k) {
  const size_t need =
      static_cast<size_t>(N) * static_cast<size_t>(groups_k) * sizeof(__fp16);

  std::lock_guard<std::mutex> lock(cache.mu);
  auto it = cache.fp16.find(zp_packed);
  if (it != cache.fp16.end() && it->second.second >= need)
    return it->second.first;

  void *dst = alloc_cache_entry(state, need, "zp_fp16 cache");
  if (!dst) {
    return nullptr;
  }
  hip_matmul_nbits_convert_zp_fp16(stream, zp_packed, dst, N, groups_k);

  if (it != cache.fp16.end()) {
    free_cache_entry(it->second);
    it->second = {dst, need};
  } else {
    cache.fp16.emplace(zp_packed, std::make_pair(dst, need));
  }
  return dst;
}

} // namespace hipdnn_ep_real

// Teardown shim for the qmoe-owned RuntimeState::zp_unpack_cache. Called from
// hipdnn_ep_state_cleanup; delete invokes ~ZpUnpackCache which hipFree's every
// cached device buffer.
extern "C" void hipdnn_ep_zp_unpack_cache_destroy(void *cache_ptr) {
  delete static_cast<hipdnn_ep_real::ZpUnpackCache *>(cache_ptr);
}

// Per-instance MatMulNBits op-state (see docs/design/op-state-slots-design.md):
// owns this instance's zero_points unpack cache. Replaces the former shared
// RuntimeState::zp_unpack_cache, so concurrent matmul_nbits sessions no longer
// share it.
struct MatmulNbitsState : OpStateT<MatmulNbitsState> {
  hipdnn_ep_real::ZpUnpackCache zp;

  // CDNA/wave64 prefill fast path: dequantized fp16 weights, keyed by the
  // packed-B device pointer (stable for the model's lifetime, so each weight
  // is dequantized at most once and reused across every prefill call).
  std::mutex b_mu;
  std::unordered_map<const void *, std::pair<void *, size_t>> b_fp16;

  // Per-shape hipBLASLt algo cache for the prefill GEMM. hipBLASLt's default
  // internal kernel (algo=nullptr) is pathologically slow for some transposed
  // small-N shapes, so we enumerate + cache a concrete supported algo per
  // (M,N,K) -- mirrors the gemm.cpp algo selection.
  struct PrefillAlgo {
    hipblasLtMatmulAlgo_t algo;
    size_t ws;
    bool has_algo; // false => fall back to default algo (nullptr)
    // true => no candidate algo existed for this shape (heuristic and full
    // enumeration both empty). Unlike has_algo == false, this excludes the
    // case where the default kernel simply won the benchmark.
    bool no_candidates;
  };
  std::mutex algo_mu;
  std::unordered_map<uint64_t, PrefillAlgo> prefill_algos;

  // fp32 -> fp16 cast of the `scales` buffer, keyed by the packed-scales
  // device pointer (stable for the model's lifetime, like `b_fp16` above).
  // ONNX MatMulNBits allows scales to be fp16 or fp32 independent of the
  // packed-weight dtype; every dequant kernel below reads `scales` as raw
  // fp16, so a fp32 scales buffer is converted once and reused for every
  // subsequent call. See lookup_or_convert_scale_fp16.
  std::mutex scale_mu;
  std::unordered_map<const void *, std::pair<void *, size_t>> scale_fp16;

  ~MatmulNbitsState() {
    for (auto &[k, v] : b_fp16)
      free_cache_entry(v);
    for (auto &[k, v] : scale_fp16)
      free_cache_entry(v);
  }
};

extern "C" int8_t hipdnn_ep_op_state_construct_matmul_nbits(RuntimeState *state,
                                                            int32_t slot) {
  hipdnn_ep_op_state_set(state, slot, MatmulNbitsState::create().release());
  return 0;
}

// ---------------------------------------------------------------------------
// CDNA / wave64 int4 prefill fast path.
//
// The GEMM prefill fast path in the kernel library uses WMMA intrinsics, which
// exist only on RDNA3/RDNA4 (wave32). On CDNA (wave64, e.g. MI350X) M>=16
// prefill would otherwise fall to the naive O(M*N*K) per-element kernel, which
// is orders of magnitude too slow. Instead we dequantize the (constant) int4
// weight to fp16 once, cache it, and run a hipBLASLt fp16 GEMM (MFMA) for every
// subsequent prefill call.
// ---------------------------------------------------------------------------

namespace {

// True when the arrival row stride K/2 falls in a cache-aliasing regime.
//
// Rows a tile reads in one K-step sit stride_lines = (K/2)/128 cache lines
// apart, which reaches only 64 / gcd(stride_lines, 64) of the 64 sets. When
// that GCD is large -- many factors of two in K/2 -- the rows collide and evict
// each other even though the working set fits in cache. Requiring the stride to
// be a whole number of lines makes stride_lines exact, and a GCD of at least 8
// means at most 8 reachable sets, which is where the measured 30-89% slowdowns
// start.
//
// Fires for K=4096 (stride 2048, 16 lines, gcd 16) and K=8192 (gcd 32). Does
// not for K=2880 (stride 1440, not a whole number of lines) or K=3584 (14
// lines, gcd 2).
//
// Note for the caller: the two conditions together imply K % 2048 == 0, which
// is why the padrow repack may assume the arrival stride is exactly K/2 for
// any power-of-two group_size up to 2048. The gate below still checks that
// explicitly rather than leaning on the implication.
static bool shouldPadRow(int64_t K) {
  const int64_t stride = K / 2;
  if (stride % 128 != 0)
    return false;
  const int64_t stride_lines = stride / 128;
  int64_t a = stride_lines, b = 64;
  while (b) {
    int64_t t = b;
    b = a % b;
    a = t;
  }
  return a >= 8;
}

// The aliasing was measured on gfx11. On gfx12 (gfx1201) the padded path lost
// to the arrival layout at every M >= 1024 for the Qwen3.5/4 MoE shapes (5-11%
// before counting the per-call repack) and was neutral below, so gfx12 keeps
// the arrival stride. Cached per device ordinal like hipdnn_device_wave_size():
// concurrent first probes race only to store the same value. std::call_once is
// avoided: this file is also compiled to bitcode that the JIT links without
// the C++ runtime library.
static bool padRowDevice() {
  constexpr int kMaxCachedDevices = 16;
  static std::atomic<int> cached[kMaxCachedDevices] = {};
  auto probe = [](int d) {
    hipDeviceProp_t p;
    return hipGetDeviceProperties(&p, d) == hipSuccess &&
           std::strncmp(p.gcnArchName, "gfx12", 5) != 0;
  };
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0)
    return true;
  if (dev >= kMaxCachedDevices)
    return probe(dev);
  int v = cached[dev].load(std::memory_order_relaxed);
  if (v == 0) {
    v = probe(dev) ? 2 : 1;
    cached[dev].store(v, std::memory_order_relaxed);
  }
  return v == 2;
}

// Returns the cached row-major fp16 [N,K] dequant of `B`, dequantizing on the
// first use for this weight pointer. Returns nullptr when the device budget
// refuses the buffer or hipMalloc fails.
const void *get_or_dequant_b_fp16(MatmulNbitsState *mst, RuntimeState *state,
                                  void *stream, const void *B,
                                  const void *scales_fp16,
                                  const void *zeros_fp16, int N, int K,
                                  int group_size) {
  const size_t bytes =
      static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(__fp16);

  std::lock_guard<std::mutex> lock(mst->b_mu);
  auto it = mst->b_fp16.find(B);
  if (it != mst->b_fp16.end() && it->second.second >= bytes)
    return it->second.first;

  void *dst = alloc_cache_entry(state, bytes, "fp16 B cache", true);
  if (!dst) {
    return nullptr;
  }
  hip_matmul_nbits_dequant_b_fp16(stream, B, scales_fp16, zeros_fp16, dst, N, K,
                                  group_size);

  if (it != mst->b_fp16.end()) {
    free_cache_entry(it->second);
    it->second = {dst, bytes};
  } else {
    mst->b_fp16.emplace(B, std::make_pair(dst, bytes));
  }
  return dst;
}

// Returns a cached fp16 cast of `scales_fp32` ([N, num_groups_k] flat, fp32),
// converting on first use for this weight's scales pointer. scales are model
// constants, so the conversion cost is a one-time hit per session (mirrors
// get_or_dequant_b_fp16 above). Returns nullptr when the device budget refuses
// the buffer or hipMalloc fails.
const void *lookup_or_convert_scale_fp16(MatmulNbitsState *mst,
                                         RuntimeState *state, void *stream,
                                         const void *scales_fp32,
                                         int64_t n_elems) {
  const size_t bytes = static_cast<size_t>(n_elems) * sizeof(__fp16);

  std::lock_guard<std::mutex> lock(mst->scale_mu);
  auto it = mst->scale_fp16.find(scales_fp32);
  if (it != mst->scale_fp16.end() && it->second.second >= bytes)
    return it->second.first;

  void *dst = alloc_cache_entry(state, bytes, "fp32->fp16 scale cache");
  if (!dst) {
    return nullptr;
  }
  hip_matmul_nbits_convert_scale_fp32_to_fp16(stream, scales_fp32, dst,
                                              n_elems);

  if (it != mst->scale_fp16.end()) {
    free_cache_entry(it->second);
    it->second = {dst, bytes};
  } else {
    mst->scale_fp16.emplace(scales_fp32, std::make_pair(dst, bytes));
  }
  return dst;
}

uint64_t prefill_shape_key(int64_t M, int64_t N, int64_t K) {
  return ((static_cast<uint64_t>(M) & 0xFFFFF) << 44) |
         ((static_cast<uint64_t>(N) & 0x3FFFFF) << 22) |
         (static_cast<uint64_t>(K) & 0x3FFFFF);
}

// HIPDNN_RDNA_PREFILL_FIXED_ALGO=0 turns off the per-shape algo table below,
// leaving hipBLASLt's default algo everywhere.
bool rdna_prefill_fixed_algo_enabled() {
  static const bool enabled = []() {
    const char *env = std::getenv("HIPDNN_RDNA_PREFILL_FIXED_ALGO");
    return !env || env[0] != '0';
  }();
  return enabled;
}

// hipBLASLt's default algo is up to 4-7x slower than the best one for some
// small-N or small-K prefill shapes on gfx1151. Each entry names the solution
// that measured fastest with cold caches over the listed M range. The choice
// depends only on the shape, so the output stays reproducible. Solutions are
// matched by name because their indices change between library versions; the
// ISA token keeps the table off every other device.
struct FixedAlgoRule {
  int64_t n_min, n_max, k, m_min;
  const char *tokens[6];
};
constexpr FixedAlgoRule kFixedAlgoRules[] = {
    {2048,
     2048,
     512,
     256,
     {"_MT256x64x32_", "_LDSB0_", "_MIWT4_4_", "_PGR0_PLR0_", "_SIA1_",
      "_WG64_2_1_"}},
    {256,
     272,
     8192,
     256,
     {"_MT64x32x64_", "_LDSB0_", "_MIWT2_1_", "_PGR2_PLR1_", "_SIA1_",
      "_WG32_4_1_"}},
    {256,
     272,
     2048,
     1024,
     {"_MT64x32x64_", "_LDSB0_", "_MIWT2_1_", "_PGR2_PLR1_", "_SIA1_",
      "_WG32_4_1_"}},
    {512,
     656,
     2048,
     1024,
     {"_MT128x64x64_", "_LDSB1_", "_MIWT4_2_", "_PGR2_PLR1_", "_SIA3_",
      "_WG32_4_1_"}},
};

// Finds the table's algo for this shape. Returns false (use the default algo)
// when no rule applies or the library has no supported match.
bool find_fixed_prefill_algo(hipblasLtHandle_t handle,
                             hipblasLtMatmulDesc_t desc,
                             hipblasLtMatrixLayout_t matA,
                             hipblasLtMatrixLayout_t matB,
                             hipblasLtMatrixLayout_t matD, int64_t M, int64_t N,
                             int64_t K, MatmulNbitsState::PrefillAlgo &out) {
  if (!rdna_prefill_fixed_algo_enabled())
    return false;
  constexpr size_t kRules = sizeof(kFixedAlgoRules) / sizeof(FixedAlgoRule);
  size_t rule = 0;
  for (; rule < kRules; ++rule) {
    const FixedAlgoRule &r = kFixedAlgoRules[rule];
    if (N >= r.n_min && N <= r.n_max && K == r.k && M >= r.m_min)
      break;
  }
  if (rule == kRules)
    return false;

  // The enumeration does not depend on the shape: do it once per process.
  static std::mutex mu;
  static bool listed = false;
  static std::vector<hipblasLtMatmulAlgo_t> matches[kRules];
  std::lock_guard<std::mutex> lock(mu);
  if (!listed) {
    listed = true;
    std::vector<hipblasLtMatmulHeuristicResult_t> all;
    if (hipblaslt_ext::getAllAlgos(
            handle, hipblaslt_ext::GemmType::HIPBLASLT_GEMM, HIPBLAS_OP_T,
            HIPBLAS_OP_N, HIP_R_16F, HIP_R_16F, HIP_R_16F, HIP_R_16F,
            HIPBLAS_COMPUTE_32F, all) == HIPBLAS_STATUS_SUCCESS) {
      for (auto &a : all) {
        const std::string name =
            hipblaslt_ext::getSolutionNameFromAlgo(handle, a.algo);
        // strstr, not std::string::find: the JIT that loads this runtime cannot
        // resolve the MSVC STL's vectorized search helpers.
        if (!std::strstr(name.c_str(), "_ISA1151_") ||
            !std::strstr(name.c_str(), "_Bias_HA_S_SAV_"))
          continue;
        for (size_t i = 0; i < kRules; ++i) {
          bool ok = true;
          for (const char *t : kFixedAlgoRules[i].tokens)
            ok = ok && std::strstr(name.c_str(), t) != nullptr;
          if (ok)
            matches[i].push_back(a.algo);
        }
      }
    }
  }

  const float alpha = 1.0f, beta = 0.0f;
  int best = -1;
  for (auto &algo : matches[rule]) {
    size_t need = 0;
    const int index = hipblaslt_ext::getIndexFromAlgo(algo);
    if ((best >= 0 && index >= best) ||
        hipblaslt_ext::matmulIsAlgoSupported(handle, desc, &alpha, matA, matB,
                                             &beta, matD, matD, algo,
                                             need) != HIPBLAS_STATUS_SUCCESS)
      continue;
    best = index;
    out.algo = algo;
    out.ws = need;
    out.has_algo = true;
  }
  return best >= 0;
}

// Y[M,N] (row-major, fp16) = A[M,K] @ Bfp16[N,K]^T + (bias[N]).
//
// hipBLASLt is column-major, so we compute D = Y^T = [N,M] col-major:
// clang-format off
//   matA = Bfp16 : row-major [N,K] == col-major [K,N] ld=K, TRANSA=OP_T -> [N,K]
//   matB = A     : row-major [M,K] == col-major [K,M] ld=K, TRANSB=OP_N -> [K,M]
//   D           : col-major [N,M] ld=N == row-major Y[M,N]
// clang-format on
// A per-output-channel bias[N] is the per-row vector of D -> BIAS epilogue.
// deterministic_default_algo: skip timing-based algo selection and use the
// fixed per-shape table, or hipBLASLt's default algo for shapes not in it.
// Timed selection can pick a candidate whose fp16 output differs enough to flip
// greedy decode tokens run-to-run, so the RDNA path opts into the fixed choice
// for reproducible output.
int matmul_nbits_prefill_hipblaslt(MatmulNbitsState *mst, RuntimeState *state,
                                   const void *A, const void *Bfp16,
                                   const void *bias, void *Y, int64_t M,
                                   int64_t N, int64_t K,
                                   bool deterministic_default_algo = false) {
  hipblasLtHandle_t handle =
      static_cast<hipblasLtHandle_t>(hipdnn_ep_state_get_hipblas_handle(state));
  hipStream_t stream =
      static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state));
  if (!handle || !stream) {
    fprintf(stderr, "matmul_nbits prefill: null hipBLASLt handle/stream\n");
    return -1;
  }

  // All resources/locals declared up front so the HIPBLAS_CHECK gotos never
  // jump past an initialization into the shared cleanup label's scope.
  hipblasLtMatrixLayout_t matA = nullptr, matB = nullptr, matD = nullptr;
  hipblasLtMatmulDesc_t desc = nullptr;
  hipblasOperation_t opT = HIPBLAS_OP_T, opN = HIPBLAS_OP_N;
  hipblasLtEpilogue_t epi = HIPBLASLT_EPILOGUE_BIAS;
  hipDataType bias_dtype = HIP_R_16F;
  float alpha = 1.0f, beta = 0.0f;
  void *ws = nullptr;
  size_t ws_size = 0;
  uint64_t key = prefill_shape_key(M, N, K);
  MatmulNbitsState::PrefillAlgo chosen{};
  bool have_algo = false;
  hipblasStatus_t mm_status = HIPBLAS_STATUS_SUCCESS;
  int result = 0;

  HIPBLAS_CHECK(hipblasLtMatrixLayoutCreate(&matA, HIP_R_16F, K, N, K));
  HIPBLAS_CHECK(hipblasLtMatrixLayoutCreate(&matB, HIP_R_16F, K, M, K));
  HIPBLAS_CHECK(hipblasLtMatrixLayoutCreate(&matD, HIP_R_16F, N, M, N));
  HIPBLAS_CHECK(
      hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
  HIPBLAS_CHECK(hipblasLtMatmulDescSetAttribute(
      desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
  HIPBLAS_CHECK(hipblasLtMatmulDescSetAttribute(
      desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));

  if (bias) {
    HIPBLAS_CHECK(hipblasLtMatmulDescSetAttribute(
        desc, HIPBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)));
    HIPBLAS_CHECK(hipblasLtMatmulDescSetAttribute(
        desc, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    HIPBLAS_CHECK(hipblasLtMatmulDescSetAttribute(
        desc, HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_dtype,
        sizeof(bias_dtype)));
  }

  // Look up (or select + cache) a concrete algo for this shape.
  {
    std::lock_guard<std::mutex> lock(mst->algo_mu);
    auto it = mst->prefill_algos.find(key);
    if (it != mst->prefill_algos.end()) {
      chosen = it->second;
      have_algo = chosen.has_algo;
    } else if (deterministic_default_algo) {
      // Fixed choice, no timing-based selection (see signature note).
      chosen = MatmulNbitsState::PrefillAlgo{};
      have_algo = find_fixed_prefill_algo(handle, desc, matA, matB, matD, M, N,
                                          K, chosen);
      mst->prefill_algos.emplace(key, chosen);
    } else {
      // Cold miss: collect candidates (perf-ranked heuristic first, then the
      // full enumeration as a fallback) and benchmark them into a scratch
      // buffer, caching the fastest. hipBLASLt's default internal kernel
      // (algo=nullptr) is used only if no candidate can be timed -- it is a
      // good path for large N but pathologically slow for some small-N shapes.
      constexpr int kMax = 24;
      std::vector<hipblasLtMatmulHeuristicResult_t> cands;
      {
        hipblasLtMatmulPreference_t pref = nullptr;
        if (hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS) {
          uint64_t max_ws = 128ull * 1024 * 1024;
          hipblasLtMatmulPreferenceSetAttribute(
              pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws,
              sizeof(max_ws));
          hipblasLtMatmulHeuristicResult_t heur[kMax];
          int returned = 0;
          hipblasLtMatmulAlgoGetHeuristic(handle, desc, matA, matB, matD, matD,
                                          pref, kMax, heur, &returned);
          for (int i = 0; i < returned; ++i)
            cands.push_back(heur[i]);
          hipblasLtMatmulPreferenceDestroy(pref);
        }
      }
      if (cands.empty()) {
        std::vector<hipblasLtMatmulHeuristicResult_t> all;
        if (hipblaslt_ext::getAllAlgos(
                handle, hipblaslt_ext::GemmType::HIPBLASLT_GEMM, opT, opN,
                HIP_R_16F, HIP_R_16F, HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_32F,
                all) == HIPBLAS_STATUS_SUCCESS) {
          for (auto &r : all) {
            if (static_cast<int>(cands.size()) >= kMax)
              break;
            size_t need = 0;
            if (hipblaslt_ext::matmulIsAlgoSupported(
                    handle, desc, &alpha, matA, matB, &beta, matD, matD, r.algo,
                    need) == HIPBLAS_STATUS_SUCCESS) {
              r.workspaceSize = need;
              cands.push_back(r);
            }
          }
        }
      }

      chosen.no_candidates = cands.empty();

      // Time every candidate (warmup + 3 iters), plus the default kernel
      // (algo=nullptr), and keep the fastest.
      size_t maxws = 0;
      for (auto &c : cands)
        if (c.workspaceSize > maxws)
          maxws = c.workspaceSize;
      void *bench_ws = nullptr;
      size_t bench_ws_size = 0;
      if (maxws > 0 && hipdnn_ep_state_ensure_workspace(state, maxws) == 0) {
        bench_ws = hipdnn_ep_state_get_workspace(state);
        bench_ws_size = hipdnn_ep_state_get_workspace_size(state);
      }
      void *bench_out = nullptr;
      size_t bench_bytes =
          static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(__fp16);
      hipEvent_t bs = nullptr, be = nullptr;
      double best_ms = 1e30;
      if (bench_bytes > 0 && hipMalloc(&bench_out, bench_bytes) == hipSuccess &&
          hipEventCreate(&bs) == hipSuccess &&
          hipEventCreate(&be) == hipSuccess) {
        // Candidate index -1 == the default internal kernel (algo=nullptr).
        for (int i = -1; i < static_cast<int>(cands.size()); ++i) {
          size_t wss = (i < 0) ? 0 : cands[i].workspaceSize;
          if (wss > bench_ws_size)
            continue;
          void *wsp = (wss > 0) ? bench_ws : nullptr;
          hipblasLtMatmulAlgo_t *ap = (i < 0) ? nullptr : &cands[i].algo;
          auto run = [&]() {
            return hipblasLtMatmul(handle, desc, &alpha, Bfp16, matA, A, matB,
                                   &beta, bench_out, matD, bench_out, matD, ap,
                                   wsp, wss, stream);
          };
          if (run() != HIPBLAS_STATUS_SUCCESS)
            continue;
          if (hipEventRecord(bs, stream) != hipSuccess)
            continue;
          for (int r = 0; r < 3; ++r)
            run();
          if (hipEventRecord(be, stream) != hipSuccess)
            continue;
          if (hipEventSynchronize(be) != hipSuccess)
            continue;
          float ms = 0.0f;
          if (hipEventElapsedTime(&ms, bs, be) != hipSuccess)
            continue;
          if (ms < best_ms) {
            best_ms = ms;
            if (i < 0) {
              have_algo = false; // default kernel wins
            } else {
              chosen.algo = cands[i].algo;
              chosen.ws = cands[i].workspaceSize;
              have_algo = true;
            }
          }
        }
      }
      if (bs)
        hipEventDestroy(bs);
      if (be)
        hipEventDestroy(be);
      if (bench_out)
        hipFree(bench_out);

      chosen.has_algo = have_algo;
      mst->prefill_algos.emplace(key, chosen);
    }
  }

  ws_size = have_algo ? chosen.ws : 0;
  if (ws_size > 0) {
    if (hipdnn_ep_state_ensure_workspace(state, ws_size) != 0) {
      result = -1;
      goto cleanup;
    }
    ws = hipdnn_ep_state_get_workspace(state);
    ws_size = hipdnn_ep_state_get_workspace_size(state);
  }

  mm_status = hipblasLtMatmul(
      handle, desc, &alpha, Bfp16, matA, A, matB, &beta, Y, matD, Y, matD,
      have_algo ? &chosen.algo : nullptr, ws, ws_size, stream);
  if (mm_status != HIPBLAS_STATUS_SUCCESS) {
    fprintf(stderr,
            "hipBLAS error: hipblasLtMatmul failed at %s:%d (status=%d)\n",
            __FILE__, __LINE__, mm_status);
    // Explain the failure only when the default algorithm was used because no
    // candidate existed, not when it won the benchmark.
    if (!have_algo && chosen.no_candidates)
      hipep_report_default_algo_failure("matmul_nbits prefill", (long long)M,
                                        (long long)N, (long long)K, mm_status);
    result = -1;
    goto cleanup;
  }

cleanup:
  if (matA)
    hipblasLtMatrixLayoutDestroy(matA);
  if (matB)
    hipblasLtMatrixLayoutDestroy(matB);
  if (matD)
    hipblasLtMatrixLayoutDestroy(matD);
  if (desc)
    hipblasLtMatmulDescDestroy(desc);
  return result;
}

int run_matmul_nbits(RuntimeState *state, int op_state_slot, const void *A,
                     const void *B, const void *scales, const void *zero_points,
                     const void *g_idx, const void *bias, void *output,
                     int64_t M, int64_t N, int64_t K, int64_t batch_count,
                     int64_t bits, int64_t block_size, int64_t elem_size,
                     int64_t zp_elem_size, int64_t scale_elem_size);

} // namespace

int wrap_matmul_nbits_hc_pre_mix(
    RuntimeState *state, int op_state_slot, const void *A, const void *B,
    const void *scales, const void *streams, void *output, int64_t rows,
    int64_t N, int64_t K, int64_t bits, int64_t block_size, int64_t elem_size,
    int64_t scale_elem_size, int64_t branches, int64_t hidden,
    float reduction_scale, void *a_quant, void *a_scale) {
  OP_PROFILE(
      "matmul_nbits_hc_pre_mix",
      [&] {
        char b[64];
        snprintf(b, sizeof(b), "m=%lld,h=%lld,k=%lld", (long long)rows,
                 (long long)hidden, (long long)K);
        return std::string(b);
      },
      state);
  if (!state || !A || !B || !scales || !streams || !output || rows < 0 ||
      branches <= 0 || hidden <= 0 || N != branches * hidden) {
    fprintf(stderr,
            "error: wrap_matmul_nbits_hc_pre_mix: invalid arguments (rows=%lld "
            "N=%lld branches=%lld hidden=%lld)\n",
            (long long)rows, (long long)N, (long long)branches,
            (long long)hidden);
    return -1;
  }
  if (rows == 0)
    return 0;

  // The fused kernel's fixed 128x128 tile and B dequant pass only pay off once
  // the pair's pre_mix pass is large: at K=320, hidden=2560 on gfx1151 the two
  // tie at 1024 rows (0.53 ms), the pair is faster below, and the fused kernel
  // wins from there (0.69 vs 0.88 ms at 1536, 5.2 vs 9.0 ms at 18397).
  constexpr int64_t kFusedMinRows = 1024;
  if (bits == 4 && elem_size == 2 && scale_elem_size == 2 && branches == 4 &&
      rows >= kFusedMinRows && rows <= INT32_MAX && hidden <= INT32_MAX &&
      K <= INT32_MAX && block_size <= INT32_MAX) {
    const size_t dequantBytes =
        static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(uint16_t);
    if (hipdnn_ep_state_ensure_hc_gate_scratch(state, dequantBytes) != 0)
      return -1;
    int rc = hip_matmul_nbits_u4_hc_pre_mix(
        hipdnn_ep_state_get_stream(state), static_cast<int>(rows),
        static_cast<int>(hidden), static_cast<int>(K),
        static_cast<int>(block_size), A, B, scales, streams, output,
        reduction_scale, hipdnn_ep_state_get_hc_gate_scratch(state));
    if (rc > 0)
      fprintf(stderr,
              "error: wrap_matmul_nbits_hc_pre_mix: launch failed: %s\n",
              hipGetErrorString(static_cast<hipError_t>(rc)));
    if (rc != -1)
      return rc;
  }

  const size_t gate_bytes = static_cast<size_t>(rows) * static_cast<size_t>(N) *
                            static_cast<size_t>(elem_size);
  if (hipdnn_ep_state_ensure_hc_gate_scratch(state, gate_bytes) != 0)
    return -1;
  void *gate = hipdnn_ep_state_get_hc_gate_scratch(state);
  int rc = wrap_matmul_nbits(state, op_state_slot, A, B, scales, nullptr,
                             nullptr, nullptr, gate, rows, N, K,
                             /*batch_count=*/1, bits, block_size, elem_size,
                             /*zp_elem_size=*/2, scale_elem_size);
  if (rc != 0)
    return rc;
  return wrap_hyper_connection_pre_mix(state, const_cast<void *>(streams), gate,
                                       output, rows * N, branches, hidden,
                                       /*feature_gate=*/1, /*gate_sigmoid=*/1,
                                       elem_size, reduction_scale, a_quant,
                                       a_scale);
}

int wrap_matmul_nbits(RuntimeState *state, int op_state_slot, const void *A,
                      const void *B, const void *scales,
                      const void *zero_points, const void *g_idx,
                      const void *bias, void *output, int64_t M, int64_t N,
                      int64_t K, int64_t batch_count, int64_t bits,
                      int64_t block_size, int64_t elem_size,
                      int64_t zp_elem_size, int64_t scale_elem_size) {
  OP_PROFILE(
      "matmul_nbits",
      [&] {
        char b[64];
        snprintf(b, sizeof(b), "m=%lld,n=%lld,k=%lld", (long long)M,
                 (long long)N, (long long)K);
        return std::string(b);
      },
      state);
  return run_matmul_nbits(state, op_state_slot, A, B, scales, zero_points,
                          g_idx, bias, output, M, N, K, batch_count, bits,
                          block_size, elem_size, zp_elem_size, scale_elem_size);
}

namespace {

bool rdna_prefill_blaslt_enabled() {
  static const bool enabled = []() {
    const char *env = std::getenv("HIPDNN_RDNA_PREFILL_BLASLT");
    return !env || env[0] != '0';
  }();
  return enabled;
}

int run_matmul_nbits(RuntimeState *state, int op_state_slot, const void *A,
                     const void *B, const void *scales, const void *zero_points,
                     const void *g_idx, const void *bias, void *output,
                     int64_t M, int64_t N, int64_t K, int64_t batch_count,
                     int64_t bits, int64_t block_size, int64_t elem_size,
                     int64_t zp_elem_size, int64_t scale_elem_size) {
  if (!state || !A || !B || !scales || !output) {
    fprintf(stderr, "wrap_matmul_nbits: null argument\n");
    return -1;
  }

  RUNTIME_DEBUG_LOG("[REAL] wrap_matmul_nbits(M=%lld, N=%lld, K=%lld, "
                    "batch=%lld, bits=%lld, block_size=%lld, elem_size=%lld, "
                    "zp_elem_size=%lld, zero_points=%s, g_idx=%s, bias=%s)\n",
                    (long long)M, (long long)N, (long long)K,
                    (long long)batch_count, (long long)bits,
                    (long long)block_size, (long long)elem_size,
                    (long long)zp_elem_size, zero_points ? "yes" : "null",
                    g_idx ? "yes" : "null", bias ? "yes" : "null");

  void *stream = hipdnn_ep_state_get_stream(state);
  if (!stream) {
    fprintf(stderr, "wrap_matmul_nbits: null stream\n");
    return -1;
  }

  if (g_idx) {
    fprintf(stderr, "wrap_matmul_nbits: g_idx not supported\n");
    return -1;
  }

  // ONNX MatMulNBits allows `scales` to be fp16 or fp32 independent of the
  // packed-weight dtype (this lm_head-style model uses fp32 activations +
  // fp32 scales with fp16-free block quantization). Every dequant kernel
  // below (GEMV/naive/WMMA/dp4a/prefill) reads `scales` as a raw fp16 array;
  // without this conversion a fp32 scales buffer's bytes would be
  // misinterpreted as fp16, producing garbage (NaN/Inf) dequantized weights
  // and logits. Convert once and cache per weight pointer -- scales are model
  // constants, so this is a one-time cost per session.
  if (scale_elem_size == 4) {
    if (block_size <= 0) {
      fprintf(stderr,
              "wrap_matmul_nbits: fp32 scales require block_size > 0\n");
      return -1;
    }
    MatmulNbitsState *mst =
        MatmulNbitsState::get_op_state(state, op_state_slot);
    if (!mst) {
      fprintf(stderr, "wrap_matmul_nbits: no MatmulNbitsState at slot %d\n",
              op_state_slot);
      return -1;
    }
    const int64_t ngk = (K + block_size - 1) / block_size;
    const void *scales_fp16 =
        lookup_or_convert_scale_fp16(mst, state, stream, scales, N * ngk);
    if (!scales_fp16)
      return -1;
    scales = scales_fp16;
  } else if (scale_elem_size != 2) {
    fprintf(stderr,
            "wrap_matmul_nbits: unsupported scale_elem_size %lld (expected "
            "2=fp16 or 4=fp32)\n",
            (long long)scale_elem_size);
    return -1;
  }

  // Pre-unpack zero_points (asym path) using this instance's pointer-keyed
  // cache (owned by its op-state slot). The kernel itself no longer launches
  // its own unpack/convert.
  const void *pre_zp_u8 = nullptr;
  const void *pre_zp_fp16 = nullptr;
  if (zero_points && zp_elem_size == 1 &&
      (bits == 4 || bits == 3 || bits == 2) && block_size > 0) {
    MatmulNbitsState *mst =
        MatmulNbitsState::get_op_state(state, op_state_slot);
    if (!mst) {
      fprintf(stderr, "wrap_matmul_nbits: no MatmulNbitsState at slot %d\n",
              op_state_slot);
      return -1;
    }
    int ngk = static_cast<int>((K + block_size - 1) / block_size);
    // ONNX MatMulNBits packs zero_points at `bits` bits: 2-per-byte nibbles
    // for bits=4, 4-per-byte for bits=2, and a continuous per-row 3-bit
    // stream for bits=3. Unpack to one-byte-per-group so the kernel's
    // GEMV/naive/WMMA paths can index zp[n*ngk + grp] directly.
    //
    // bits=2 with FP16 zero_points (zp_elem_size==2, e.g. AMD Quark 2-bit with
    // a fractional zero-point of 1.5) is not unpacked here: the FP16 buffer is
    // already one value per group [N, ngk] and is passed straight through to
    // the u2 kernels, which read it as fp16 (rounding to uint8 would corrupt a
    // fractional zero-point).
    pre_zp_u8 =
        (bits == 2)
            ? hipdnn_ep_real::lookup_or_unpack_zp_u8_2bit(
                  mst->zp, state, stream, zero_points, static_cast<int>(N), ngk)
        : (bits == 3)
            ? hipdnn_ep_real::lookup_or_unpack_zp_u8_3bit(
                  mst->zp, state, stream, zero_points, static_cast<int>(N), ngk)
            : hipdnn_ep_real::lookup_or_unpack_zp_u8(mst->zp, state, stream,
                                                     zero_points,
                                                     static_cast<int>(N), ngk);
    if (!pre_zp_u8)
      return -1;
    // Every M>1 bits=4 path consumes the FP16 zero_points, not the uint8 one:
    //   - WMMA fast path   (batch==1, K%32==0, M>=8)
    //   - WMMA K-pad path  (batch==1, K%32!=0, M>=8)  <-- also needs it
    //   - col-major GEMV   (batch==1, K%32==0, 1<M<8)
    // The gate must therefore NOT depend on K%32==0. The old K%32==0 gate
    // starved the K-pad path (K not a multiple of block_size, e.g. the vision
    // encoder's down_proj K=4304) of its FP16 zp; the kernel then reinterpreted
    // the packed-uint8 zp bytes as FP16 and produced catastrophically wrong
    // prefill output. Build it for every M>1: the pointer-keyed cache makes it
    // a one-time cost per weight, and the 1<M<8 K%32!=0 case that ends up on
    // the row-major GEMV (uint8 zp) simply never reads this buffer. bits=2 WMMA
    // consumes uint8 zp directly and the converter is nibble-specific, so this
    // stays scoped to bits=4.
    if (bits == 4 && batch_count == 1 && M > 1) {
      pre_zp_fp16 = hipdnn_ep_real::lookup_or_convert_zp_fp16(
          mst->zp, state, stream, zero_points, static_cast<int>(N), ngk);
      if (!pre_zp_fp16)
        return -1;
    }
  }

  int result = 0;

  // A single row with short K skips the activation quantization below; the
  // kernel library declines shapes it does not serve.
  if (M == 1 && batch_count == 1 && bits == 4 && elem_size == 2 &&
      (!zero_points || (zp_elem_size == 1 && pre_zp_u8)) &&
      hip_matmul_nbits_m1_smallk(stream, A, B, scales, pre_zp_u8, bias, output,
                                 N, K, block_size) == 0) {
    result = 0;
    goto cleanup;
  }

  // Opt-in W4A8 dp4a fast path for narrow GEMV. Eligibility:
  //   - HIPDNN_EP_MATMUL_DP4A=1
  //   - 1 <= M <= HIPDNN_EP_MATMUL_DP4A_MAX_M && batch_count==1
  //   - bits==4, K%32==0, block_size>0, elem_size==2 (fp16 activation)
  //   - symmetric (no zero_points) OR asym with pre_zp_u8 already unpacked
  //   above
  // The kernel dynamically quantizes the activation rows into per-session
  // scratch (a_qb: M*K int8 bytes, a_scale: M*ceil(K/block_size) floats) sized
  // once and grown on demand, then runs an integer-dot GEMV. Quantizing once
  // (here) and reusing the compact int8 across all N/TILE_N GEMV blocks is
  // measurably faster than fusing the quant into the GEMV (which would re-read
  // fp16 A + re-convert in every block); the extra quant launch it saves is
  // dwarfed by that redundant work.
  //
  // M > 1 is the speculative verify pass, and it wants this path for a second
  // reason on top of the first: the fp M-blocked GEMV it would otherwise use
  // reads the weight once but dequantizes it once per row, which leaves it
  // ALU-bound at ~2.5x the per-byte cost of the single-row kernel. Here the
  // nibble split is two mask instructions shared by every row in the tile.
  // All other shapes fall through to hip_matmul_nbits.
  if (hipdnn_ep_matmul_dp4a_enabled() && M >= 1 &&
      M <= hipdnn_ep_matmul_dp4a_max_m() && batch_count == 1 && bits == 4 &&
      block_size > 0 && (K % 32 == 0) && elem_size == 2 &&
      (!zero_points || (zp_elem_size == 1 && pre_zp_u8) || zp_elem_size == 2)) {
    const size_t k_blocks =
        static_cast<size_t>((K + block_size - 1) / block_size);
    // a_qb at offset 0 (M*K bytes, hipMalloc base is over-aligned); a_scale
    // after a 64-byte-rounded gap so its float reads stay naturally aligned.
    const size_t a_qb_bytes = static_cast<size_t>(M) * static_cast<size_t>(K);
    const size_t scale_off = (a_qb_bytes + 63) & ~static_cast<size_t>(63);
    const size_t need =
        scale_off + static_cast<size_t>(M) * k_blocks * sizeof(float);
    if (hipdnn_ep_state_ensure_matmul_dp4a_scratch(state, need) == 0) {
      char *base =
          static_cast<char *>(hipdnn_ep_state_get_matmul_dp4a_scratch(state));
      if (base) {
        void *a_qb = base;
        void *a_scale = base + scale_off;
        int rc = (zero_points && zp_elem_size == 2)
                     ? hip_matmul_nbits_dp4a_f16zp(
                           stream, A, B, scales, zero_points, bias, output, M,
                           N, K, block_size, a_qb, a_scale)
                     : hip_matmul_nbits_dp4a(stream, A, B, scales, pre_zp_u8,
                                             bias, output, M, N, K, block_size,
                                             a_qb, a_scale);
        if (rc == 0) {
          result = 0;
          goto cleanup;
        }
        // Non-zero rc (e.g. unsupported geometry): fall through to fp path.
        RUNTIME_DEBUG_LOG(
            "[REAL] matmul_nbits dp4a rc=%d, falling back to fp GEMV\n", rc);
      }
    }
  }

  // CDNA/wave64 prefill fast path: dequantize B -> fp16 once and run a
  // hipBLASLt fp16 GEMM (MFMA). The kernel library's WMMA prefill path is
  // wave32-only, so on wave64 a large-M GEMM would otherwise hit the naive
  // fallback. Only int4 fp16 GEMM shapes (batch==1, K%32==0, M>=16) qualify.
  if (hipdnn_device_is_wave64() && bits == 4 && batch_count == 1 &&
      (K % 32 == 0) && M >= 16 && elem_size == 2 && block_size > 0) {
    const void *zeros_fp16 = nullptr;
    bool zeros_ok = true;
    if (zero_points) {
      if (zp_elem_size == 2)
        zeros_fp16 = zero_points; // already fp16 [N, num_groups_k]
      else if (pre_zp_fp16)
        zeros_fp16 = pre_zp_fp16; // asym packed -> converted above
      else
        zeros_ok = false; // asym but no fp16 zp available; use slow path
    }

    if (zeros_ok) {
      MatmulNbitsState *mst =
          MatmulNbitsState::get_op_state(state, op_state_slot);
      if (mst) {
        const void *b_fp16 = get_or_dequant_b_fp16(
            mst, state, stream, B, scales, zeros_fp16, static_cast<int>(N),
            static_cast<int>(K), static_cast<int>(block_size));
        if (b_fp16) {
          result = matmul_nbits_prefill_hipblaslt(mst, state, A, b_fp16, bias,
                                                  output, M, N, K);
          goto cleanup;
        }
      }
    }
    // Any miss (no op-state, alloc failure, unsupported zp) falls through to
    // the general kernel dispatch below.
  }

  // RDNA large-M prefill fast path (on by default; HIPDNN_RDNA_PREFILL_BLASLT=0
  // disables): dynamically dequantize B -> fp16 into the session's scratch
  // buffer and run hipBLASLt fp16 GEMM with the fixed default algo (~30-34 TF
  // vs ~18-22 TF for fused int4 WMMA on gfx1151). Only enabled for large M/N
  // where the O(N*K) dequant cost is amortized by the O(M*N*K) GEMM.
  if (rdna_prefill_blaslt_enabled() && !hipdnn_device_is_wave64() &&
      bits == 4 && batch_count == 1 && (K % 32 == 0) && M >= 256 && N >= 256 &&
      elem_size == 2 && block_size > 0 && (K % block_size == 0)) {
    const size_t need = static_cast<size_t>(N) * static_cast<size_t>(K) * 2;
    if (need <= 128ULL * 1024 * 1024) {
      const void *zeros_fp16 = nullptr;
      bool zeros_ok = true;
      if (zero_points) {
        if (zp_elem_size == 2)
          zeros_fp16 = zero_points;
        else if (pre_zp_fp16)
          zeros_fp16 = pre_zp_fp16;
        else
          zeros_ok = false;
      }
      if (zeros_ok) {
        MatmulNbitsState *mst =
            MatmulNbitsState::get_op_state(state, op_state_slot);
        if (mst &&
            hipdnn_ep_state_ensure_matmul_dequant_scratch(state, need) == 0) {
          void *dst = hipdnn_ep_state_get_matmul_dequant_scratch(state);
          if (dst) {
            // Clear any stale error so the check below sees this launch only.
            // If it failed, the scratch holds no weight: use the kernels below.
            (void)hipGetLastError();
            hip_matmul_nbits_dequant_b_fp16(
                stream, B, scales, zeros_fp16, dst, static_cast<int>(N),
                static_cast<int>(K), static_cast<int>(block_size));
            const hipError_t dequant_err = hipGetLastError();
            if (dequant_err == hipSuccess) {
              result = matmul_nbits_prefill_hipblaslt(
                  mst, state, A, dst, bias, output, M, N, K,
                  /*deterministic_default_algo=*/true);
              goto cleanup;
            }
            fprintf(stderr, "matmul_nbits: weight dequant launch failed: %s\n",
                    hipGetErrorString(dequant_err));
          }
        }
      }
    }
  }

  // RDNA int4 WMMA prefill against a row-padded B, for the K values where the
  // arrival stride aliases into a handful of cache sets (see shouldPadRow).
  // Worth 11-16% there and nothing elsewhere, hence the shape gate.
  //
  // block_size dividing K is required, not incidental: the repack copies rows
  // at a K/2 source stride, while the arrival layout is num_groups_k *
  // (block_size/2) bytes per row. The two agree only when the last quant group
  // is full. shouldPadRow already implies K % 2048 == 0, so this excludes
  // nothing in practice, but it keeps the assumption checked rather than
  // inferred.
  //
  // The repack goes into a single shared scratch inside the kernel (see
  // hip_matmul_nbits_u4_wmma_padrow), so padded-B memory is bounded to the
  // largest layer instead of a persistent per-weight copy of every matrix.
  // The stride-aware WMMA runs its own autotune keyed with the padded stride
  // and returns -1 if no fused config is eligible, in which case we fall
  // through unpadded.
  //
  // Decode (M=1) and bias shapes never enter: the M>=16 and !bias gates stop
  // them. wave64 (CDNA) has already taken the hipBLASLt path above.
  if (!hipdnn_device_is_wave64() && bits == 4 && batch_count == 1 &&
      (K % 32 == 0) && M >= 16 && elem_size == 2 && block_size > 0 &&
      (K % block_size == 0) && !bias && shouldPadRow(K) && padRowDevice()) {
    const void *zeros_fp16 = nullptr;
    bool zeros_ok = true;
    if (zero_points) {
      if (zp_elem_size == 2)
        zeros_fp16 = zero_points;
      else if (pre_zp_fp16)
        zeros_fp16 = pre_zp_fp16;
      else
        zeros_ok = false;
    }

    if (zeros_ok) {
      int rc = hip_matmul_nbits_u4_wmma_padrow(
          stream, /*cfg=*/-1, static_cast<int>(M), static_cast<int>(N),
          static_cast<int>(K), static_cast<int>(block_size), A,
          /*lda=*/static_cast<int>(K), B, scales, zeros_fp16, output,
          /*ldc=*/static_cast<int>(N));
      if (rc == 0)
        goto cleanup;
      RUNTIME_DEBUG_LOG("[REAL] matmul_nbits padrow wmma rc=%d, falling back\n",
                        rc);
    }
  }

  HIP_CHECK(hip_matmul_nbits(stream, A, B, scales, zero_points, bias, output, M,
                             N, K, batch_count, bits, block_size, elem_size,
                             zp_elem_size, pre_zp_u8, pre_zp_fp16));

cleanup:
  return result;
}

} // namespace

// hip.matmul_nbits_group: int4 weights without bias that share one
// activation, either all symmetric or all with packed uint8 zero points. A
// single decode row takes the grouped dp4a kernel, which quantizes the row
// once and runs every segment in one launch. The 2..8 rows of a speculative
// verify call do the same (hip_matmul_nbits_dp4a_group_rows, up to
// hipdnn_ep_matmul_group_max_m rows). Anything else runs each segment
// through the ordinary MatMulNBits path, so prefill keeps the kernels it had
// before the grouping.
int wrap_matmul_nbits_group(
    RuntimeState *state, int op_state_slot, const void *A, int64_t nseg,
    const void *B0, const void *B1, const void *B2, const void *B3,
    const void *scales0, const void *scales1, const void *scales2,
    const void *scales3, const void *zero_points0, const void *zero_points1,
    const void *zero_points2, const void *zero_points3, void *out0, void *out1,
    void *out2, void *out3, int64_t N0, int64_t N1, int64_t N2, int64_t N3,
    int64_t M, int64_t K, int64_t batch_count, int64_t bits, int64_t block_size,
    int64_t elem_size, int64_t zp_elem_size, int64_t scale_elem_size,
    int64_t epilogue, const void *a_quant, const void *a_scale) {
  OP_PROFILE(
      "matmul_nbits_group",
      [&] {
        char b[112];
        snprintf(b, sizeof(b), "m=%lld,n=%lld+%lld+%lld+%lld,k=%lld,epi=%lld",
                 (long long)M, (long long)N0, (long long)N1, (long long)N2,
                 (long long)N3, (long long)K, (long long)epilogue);
        return std::string(b);
      },
      state);

  const bool silu = (epilogue == HIP_MATMUL_GROUP_EPI_SILU_MUL);
  if (!state || !A || nseg < 1 || nseg > HIP_MATMUL_GROUP_MAX_SEGMENTS ||
      (epilogue != HIP_MATMUL_GROUP_EPI_CONCAT && !silu) ||
      (silu && (nseg != 2 || N0 != N1 || elem_size != 2))) {
    fprintf(
        stderr,
        "error: wrap_matmul_nbits_group: unsupported group (nseg=%lld epi=%lld "
        "elem=%lld)\n",
        (long long)nseg, (long long)epilogue, (long long)elem_size);
    return -1;
  }
  const void *Bs[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {B0, B1, B2, B3};
  const void *Ss[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {scales0, scales1, scales2,
                                                   scales3};
  const void *Zs[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {zero_points0, zero_points1,
                                                   zero_points2, zero_points3};
  void *Os[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {out0, out1, out2, out3};
  const int64_t Ns[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {N0, N1, N2, N3};
  const bool has_zp = zero_points0 != nullptr;
  for (int64_t s = 0; s < nseg; ++s) {
    if (!Bs[s] || !Ss[s] || (!Zs[s] && has_zp) ||
        (!Os[s] && (!silu || s == 0))) {
      fprintf(stderr, "error: wrap_matmul_nbits_group: null segment %lld\n",
              (long long)s);
      return -1;
    }
  }

  void *stream = hipdnn_ep_state_get_stream(state);
  if (!stream) {
    fprintf(stderr, "error: wrap_matmul_nbits_group: null stream\n");
    return -1;
  }

  // The grouped kernel reads one activation scale per 32-wide K step, so
  // block_size must be a power of two no smaller than 32.
  const void *zp_u8[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {};
  const bool fp16_zp = has_zp && (zp_elem_size == 2);
  bool zp_ready = !has_zp || fp16_zp;
  const bool dp4a_shape =
      batch_count == 1 && hipdnn_ep_matmul_dp4a_enabled() && bits == 4 &&
      block_size >= 32 && (block_size & (block_size - 1)) == 0 &&
      (K % block_size == 0) && elem_size == 2 && scale_elem_size == 2;
  const bool grouped_kernel = dp4a_shape && M == 1;
  // The rows of a verify call.
  const bool rows_kernel =
      dp4a_shape && M >= 2 && M <= hipdnn_ep_matmul_group_max_m() &&
      M <= hipdnn_ep_matmul_dp4a_max_m() &&
      hip_matmul_nbits_dp4a_group_rows_supported(M, K, block_size);
  if ((grouped_kernel || rows_kernel) && has_zp && !fp16_zp) {
    MatmulNbitsState *mst =
        MatmulNbitsState::get_op_state(state, op_state_slot);
    zp_ready = mst != nullptr;
    const int ngk = static_cast<int>(K / block_size);
    for (int64_t s = 0; zp_ready && s < nseg; ++s) {
      zp_u8[s] = hipdnn_ep_real::lookup_or_unpack_zp_u8(
          mst->zp, state, stream, Zs[s], static_cast<int>(Ns[s]), ngk);
      zp_ready = zp_u8[s] != nullptr;
    }
  }
  auto launch_dp4a_group = [&](int quantize_a, void *aq, void *asc) {
    if (fp16_zp)
      return hip_matmul_nbits_dp4a_group_f16zp(
          stream, A, static_cast<int>(nseg), Bs, Ss, Zs, Os, Ns, K, block_size,
          static_cast<int>(epilogue), quantize_a, aq, asc);
    return hip_matmul_nbits_dp4a_group(
        stream, A, static_cast<int>(nseg), Bs, Ss, has_zp ? zp_u8 : nullptr, Os,
        Ns, K, block_size, static_cast<int>(epilogue), quantize_a, aq, asc);
  };
  auto launch_dp4a_group_rows = [&](int quantize_a, void *aq, void *asc) {
    if (fp16_zp)
      return hip_matmul_nbits_dp4a_group_rows_f16zp(
          stream, A, M, static_cast<int>(nseg), Bs, Ss, Zs, Os, Ns, K,
          block_size, static_cast<int>(epilogue), quantize_a, aq, asc);
    return hip_matmul_nbits_dp4a_group_rows(
        stream, A, M, static_cast<int>(nseg), Bs, Ss, has_zp ? zp_u8 : nullptr,
        Os, Ns, K, block_size, static_cast<int>(epilogue), quantize_a, aq, asc);
  };
  if (grouped_kernel && zp_ready) {
    if (a_quant && a_scale && hip_norm_quant_supported(1, K, block_size)) {
      int rc = launch_dp4a_group(/*quantize_a=*/0, const_cast<void *>(a_quant),
                                 const_cast<void *>(a_scale));
      if (rc == 0)
        return 0;
      RUNTIME_DEBUG_LOG(
          "[REAL] matmul_nbits_group dp4a rc=%d, running per segment\n", rc);
    }
    const size_t k_blocks =
        static_cast<size_t>((K + block_size - 1) / block_size);
    const size_t scale_off =
        (static_cast<size_t>(K) + 63) & ~static_cast<size_t>(63);
    const size_t need = scale_off + k_blocks * sizeof(float);
    if (hipdnn_ep_state_ensure_matmul_dp4a_scratch(state, need) == 0) {
      char *base =
          static_cast<char *>(hipdnn_ep_state_get_matmul_dp4a_scratch(state));
      if (base) {
        int rc = launch_dp4a_group(/*quantize_a=*/1, base, base + scale_off);
        if (rc == 0)
          return 0;
        RUNTIME_DEBUG_LOG(
            "[REAL] matmul_nbits_group dp4a rc=%d, running per segment\n", rc);
      }
    }
  }
  if (rows_kernel && zp_ready && a_quant && a_scale &&
      hip_norm_quant_supported(M, K, block_size)) {
    int rc =
        launch_dp4a_group_rows(/*quantize_a=*/0, const_cast<void *>(a_quant),
                               const_cast<void *>(a_scale));
    if (rc == 0)
      return 0;
    RUNTIME_DEBUG_LOG(
        "[REAL] matmul_nbits_group dp4a rows rc=%d, quantizing here\n", rc);
  }
  if (rows_kernel && zp_ready) {
    // Same scratch layout as run_matmul_nbits: a_qb at offset 0 (M*K bytes),
    // a_scale after a 64-byte-rounded gap.
    const size_t k_blocks = static_cast<size_t>(K / block_size);
    const size_t a_qb_bytes = static_cast<size_t>(M) * static_cast<size_t>(K);
    const size_t scale_off = (a_qb_bytes + 63) & ~static_cast<size_t>(63);
    const size_t need =
        scale_off + static_cast<size_t>(M) * k_blocks * sizeof(float);
    if (hipdnn_ep_state_ensure_matmul_dp4a_scratch(state, need) == 0) {
      char *base =
          static_cast<char *>(hipdnn_ep_state_get_matmul_dp4a_scratch(state));
      if (base) {
        int rc =
            launch_dp4a_group_rows(/*quantize_a=*/1, base, base + scale_off);
        if (rc == 0)
          return 0;
        RUNTIME_DEBUG_LOG("[REAL] matmul_nbits_group dp4a rows rc=%d, running "
                          "per segment\n",
                          rc);
      }
    }
  }

  if (!silu) {
    // A group split from one projection's column slices can hold a member a
    // few columns wide, e.g. the 4-column branch gate next to the mix weights
    // of a hyper-connection. On its own it re-reads all of A for those columns,
    // so a prefill runs it together with the member whose weight rows it
    // continues, into scratch, and copies the two column ranges out.
    constexpr int64_t kGroupMergeMinRows = 16;
    constexpr int64_t kGroupMergeMaxNarrowN = 16;
    const int64_t k_blocks = (K + block_size - 1) / block_size;
    const int64_t b_row = k_blocks * block_size * bits / 8;
    const int64_t s_row = k_blocks * scale_elem_size;
    auto continues = [&](int64_t s) {
      return static_cast<const char *>(Bs[s + 1]) ==
                 static_cast<const char *>(Bs[s]) + Ns[s] * b_row &&
             static_cast<const char *>(Ss[s + 1]) ==
                 static_cast<const char *>(Ss[s]) + Ns[s] * s_row;
    };
    for (int64_t s = 0; s < nseg; ++s) {
      if (M >= kGroupMergeMinRows && batch_count == 1 && !has_zp &&
          s + 1 < nseg && std::min(Ns[s], Ns[s + 1]) < kGroupMergeMaxNarrowN &&
          continues(s)) {
        const int64_t n = Ns[s] + Ns[s + 1];
        void *both = nullptr;
        if (hipdnn_ep_state_ensure_matmul_group_scratch(
                state, static_cast<size_t>(M * n * elem_size)) == 0)
          both = hipdnn_ep_state_get_matmul_group_scratch(state);
        if (both &&
            run_matmul_nbits(state, op_state_slot, A, Bs[s], Ss[s], nullptr,
                             nullptr, nullptr, both, M, n, K, batch_count, bits,
                             block_size, elem_size, zp_elem_size,
                             scale_elem_size) == 0 &&
            wrap_strided_copy(state, Os[s], both, elem_size, M, n, Ns[s],
                              Ns[s]) == 0 &&
            wrap_strided_copy(state, Os[s + 1],
                              static_cast<char *>(both) + Ns[s] * elem_size,
                              elem_size, M, n, Ns[s + 1], Ns[s + 1]) == 0) {
          ++s;
          continue;
        }
      }
      int rc = run_matmul_nbits(state, op_state_slot, A, Bs[s], Ss[s], Zs[s],
                                nullptr, nullptr, Os[s], M, Ns[s], K,
                                batch_count, bits, block_size, elem_size,
                                zp_elem_size, scale_elem_size);
      if (rc != 0)
        return rc;
    }
    return 0;
  }

  // The gate projection goes straight into out0 and the SiLU*mul runs in
  // place, so only the up projection needs scratch.
  const int64_t n = batch_count * M * N0;
  if (hipdnn_ep_state_ensure_matmul_group_scratch(
          state, static_cast<size_t>(n) * 2) != 0)
    return -1;
  void *up = hipdnn_ep_state_get_matmul_group_scratch(state);
  void *proj[2] = {out0, up};
  for (int s = 0; s < 2; ++s) {
    int rc =
        run_matmul_nbits(state, op_state_slot, A, Bs[s], Ss[s], Zs[s], nullptr,
                         nullptr, proj[s], M, N0, K, batch_count, bits,
                         block_size, elem_size, zp_elem_size, scale_elem_size);
    if (rc != 0)
      return rc;
  }
  return hip_matmul_nbits_silu_mul(stream, out0, up, out0, n) == 0 ? 0 : -1;
}

/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "../op_state.h"
#include "../runtime_state_internal.h"
#include "cache_utils.h"
#include "error_check_macros.h"
#include "hip/device_memory_budget.h"
#include "hip_custom_kernels.h"
#include "runtime_types.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <unordered_map>

//===----------------------------------------------------------------------===//
// Per-shape descriptor cache with multi-algorithm auto-tune.
//
// On the first call for each unique (M, N, K, batch, data_type) shape we
// create descriptors, request up to MAX_ALGO_CANDIDATES algorithms from the
// heuristic, and store them. On the first actual matmul call (when real GPU
// pointers are available), we benchmark each candidate and cache the winner.
// Subsequent calls reuse the tuned algorithm with zero overhead.
//
// Auto-tune is enabled by default. Set HIPDNN_EP_AUTOTUNE=0 to disable.
//===----------------------------------------------------------------------===//

static constexpr int MAX_ALGO_CANDIDATES = 60;
static constexpr int AUTOTUNE_TIMING_ITERS = 3;

static bool autotune_enabled() {
  static const bool enabled = [] {
    const char *env = std::getenv("HIPDNN_EP_AUTOTUNE");
    return env && std::strcmp(env, "0") != 0;
  }();
  return enabled;
}

// HIPDNN_EP_DATATYPE_* -> hipBLASLt data type. Empty for types
// wrap_hipblasLtMatmul does not support.
static std::optional<hipDataType>
matmul_hipdnn_to_hip_data_type(int64_t hipdnn_type) {
  switch (hipdnn_type) {
  case HIPDNN_EP_DATATYPE_FLOAT:
    return HIP_R_32F;
  case HIPDNN_EP_DATATYPE_HALF:
    return HIP_R_16F;
  case HIPDNN_EP_DATATYPE_BFLOAT16:
    return HIP_R_16BF;
  default:
    return std::nullopt;
  }
}

struct MatmulCacheKey {
  int64_t M, N, K, batch_count, data_type, b_batch_stride, transA, transB;
  size_t workspace_limit;
  bool operator==(const MatmulCacheKey &o) const {
    return M == o.M && N == o.N && K == o.K && batch_count == o.batch_count &&
           data_type == o.data_type && b_batch_stride == o.b_batch_stride &&
           transA == o.transA && transB == o.transB &&
           workspace_limit == o.workspace_limit;
  }
};

struct MatmulCacheKeyHash {
  size_t operator()(const MatmulCacheKey &k) const {
    size_t h = 0;
    hash_combine_val(h, k.M);
    hash_combine_val(h, k.N);
    hash_combine_val(h, k.K);
    hash_combine_val(h, k.batch_count);
    hash_combine_val(h, k.data_type);
    hash_combine_val(h, k.b_batch_stride);
    hash_combine_val(h, k.transA);
    hash_combine_val(h, k.transB);
    hash_combine_val(h, k.workspace_limit);
    return h;
  }
};

/// Cached hipBLASLt descriptors + multi-algorithm auto-tune state for a
/// single (M, N, K, batch, data_type) shape. Descriptors are created in
/// queryOrCreateMatmul() and owned by the MatmulAlgoTable, which frees them
/// when the last session sharing it is destroyed.
struct MatmulCacheEntry {
  hipblasLtMatmulDesc_t desc;
  hipblasLtMatrixLayout_t layA, layB, layC;
  hipblasLtMatmulAlgo_t algo;
  size_t workspace_size;
  // Set true (with release ordering) once autotune has chosen `algo`. Atomic so
  // sessions sharing this entry can read it lock-free on the steady-state path.
  std::atomic<bool> tuned;
  int num_candidates;
  size_t max_candidate_workspace;
  // True if no heuristic algorithm could be found and we should fall back to
  // hipblasLtMatmul(..., algo=nullptr, ws=nullptr, ws_size=0). Lets gfx1151
  // outliers (e.g. lm_head M=128 N=201088 K=2880) use hipBLASLt's internal
  // default kernel when its Tensile library has no matching tile.
  bool use_default_algo;
  hipblasLtMatmulHeuristicResult_t candidates[MAX_ALGO_CANDIDATES];
  // Serialises the one-time autotune of this entry across all sessions sharing
  // it; pairs with the atomic `tuned` for a lock-free steady state.
  std::mutex tune_mu;
};

// One hipBLASLt algo table per device, shared across every session in the
// process and freed when the last session holding it is destroyed. The table
// owns the descriptors and frees them in its destructor, fixing the previous
// process-lifetime leak. Entries are stored by pointer so they keep a stable
// address (raw MatmulCacheEntry* handed out below) and can hold a non-movable
// std::once_flag.
struct MatmulAlgoTable {
  std::mutex mu;
  std::unordered_map<MatmulCacheKey, std::unique_ptr<MatmulCacheEntry>,
                     MatmulCacheKeyHash>
      map;
  ~MatmulAlgoTable() {
    for (auto &kv : map) {
      MatmulCacheEntry &e = *kv.second;
      if (e.layC)
        hipblasLtMatrixLayoutDestroy(e.layC);
      if (e.layB)
        hipblasLtMatrixLayoutDestroy(e.layB);
      if (e.layA)
        hipblasLtMatrixLayoutDestroy(e.layA);
      if (e.desc)
        hipblasLtMatmulDescDestroy(e.desc);
    }
  }
};

// Device memory the bf16 copies of f32 weights may take together:
// HIPDNN_EP_GGML_NARROW_WEIGHT_MB MiB, by default 512; 0 makes no copies.
static size_t narrowWeightBudgetBytes() {
  static const size_t bytes = [] {
    const std::string v =
        hipdnn_ep::env_string("HIPDNN_EP_GGML_NARROW_WEIGHT_MB");
    const int mebibytes = v.empty() ? 512 : atoi(v.c_str());
    return mebibytes > 0 ? static_cast<size_t>(mebibytes) << 20 : size_t{0};
  }();
  return bytes;
}
static std::atomic<size_t> narrowedBytes{0};

// Per-instance op state: each hip.matmul slot holds a shared_ptr to its
// device's shared table, keeping it alive for the session's lifetime. The table
// is reached through a global WeakStore keyed by device (see op_state.h); it is
// weak_ptr-backed, so it lives only while some session's MatmulState holds a
// shared_ptr to it.
struct MatmulState : OpStateT<MatmulState> {
  std::shared_ptr<MatmulAlgoTable> table;
  // A constant f32 weight's bf16 copy (hipdnn_ep_matmul_narrowed_weight):
  // made once from `narrowedFrom` when every value of it is a bf16 value, so
  // that the copy holds the same values; it lives as long as the session's
  // code. A derived copy of a model constant, not a transient: allocated
  // directly, with the int its check sets after the values.
  const void *narrowedFrom = nullptr;
  unsigned long long narrowedBuffer = 0; // HIP's id of its allocation
  void *narrowed = nullptr;
  int64_t narrowedElements = 0;
  int64_t narrowedReads = 0; // of this copy; -1 when no more are made
  // The weight (and its allocation) found to hold a value bf16 does not.
  const void *inexactFrom = nullptr;
  unsigned long long inexactBuffer = 0;
  MatmulState() {
    int dev = 0;
    hipGetDevice(&dev);
    table = WeakStore<int, MatmulAlgoTable>::get_or_create(
        dev, [] { return std::make_shared<MatmulAlgoTable>(); });
  }
  ~MatmulState() { freeNarrowed(); }
  void freeNarrowed() {
    if (!narrowed)
      return;
    (void)hipFree(narrowed);
    narrowedBytes -= static_cast<size_t>(narrowedElements) * 2;
    narrowed = nullptr;
    narrowedElements = 0;
  }
};

extern "C" const void *
hipdnn_ep_matmul_narrowed_weight(RuntimeState *state, int32_t slot,
                                 const float *weight, int64_t elements,
                                 hipdnn_ep_narrow_exact_fn narrow) {
  MatmulState *op = MatmulState::get_op_state(state, slot);
  const size_t budget = narrowWeightBudgetBytes();
  if (!op || !weight || elements <= 0 || !narrow || budget == 0 ||
      op->narrowedReads < 0)
    return nullptr;
  // Another weight may be loaded at a freed one's address: only the id of its
  // allocation tells them apart.
  unsigned long long buffer = 0;
  if (hipPointerGetAttribute(&buffer, HIP_POINTER_ATTRIBUTE_BUFFER_ID,
                             const_cast<float *>(weight)) != hipSuccess) {
    (void)hipGetLastError();
    return nullptr;
  }
  if (op->narrowed && op->narrowedFrom == weight &&
      op->narrowedBuffer == buffer && op->narrowedElements == elements) {
    ++op->narrowedReads;
    return op->narrowed;
  }
  if (op->inexactFrom == weight && op->inexactBuffer == buffer)
    return nullptr;
  // Equal splits share their code: one that runs on several weights in turn
  // would make a copy a run, which costs more than reading the f32 weight.
  constexpr int64_t kReadsToPayOff = 8;
  if (op->narrowed && op->narrowedReads < kReadsToPayOff) {
    op->freeNarrowed();
    op->narrowedReads = -1;
    return nullptr;
  }
  // The copy's bytes, then the int the check sets, aligned for it.
  const size_t flagOffset =
      (static_cast<size_t>(elements) * 2 + alignof(int) - 1) &
      ~(alignof(int) - 1);
  if (op->narrowedElements != elements) {
    op->freeNarrowed();
    const size_t bytes = static_cast<size_t>(elements) * 2;
    if ((narrowedBytes += bytes) > budget ||
        hipMalloc(&op->narrowed, flagOffset + sizeof(int)) != hipSuccess) {
      (void)hipGetLastError();
      narrowedBytes -= bytes;
      op->narrowed = nullptr;
      return nullptr;
    }
    op->narrowedElements = elements;
  }
  op->narrowedFrom = nullptr;
  auto stream = static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state));
  int *flag =
      reinterpret_cast<int *>(static_cast<char *>(op->narrowed) + flagOffset);
  // Once per weight: the check's answer is read back before the copy is used.
  int inexact = 1;
  if (hipMemsetAsync(flag, 0, sizeof(int), stream) != hipSuccess ||
      narrow(stream, weight, op->narrowed, elements, flag) != 0 ||
      hipMemcpyAsync(&inexact, flag, sizeof(int), hipMemcpyDeviceToHost,
                     stream) != hipSuccess ||
      hipStreamSynchronize(stream) != hipSuccess) {
    (void)hipGetLastError();
    return nullptr;
  }
  if (inexact) {
    // Its values need f32: the copy is no use, to this weight or another.
    op->freeNarrowed();
    op->inexactFrom = weight;
    op->inexactBuffer = buffer;
    return nullptr;
  }
  op->narrowedFrom = weight;
  op->narrowedBuffer = buffer;
  op->narrowedReads = 1;
  return op->narrowed;
}

extern "C" int8_t hipdnn_ep_op_state_construct_matmul(RuntimeState *state,
                                                      int32_t slot) {
  hipdnn_ep_op_state_set(state, slot, MatmulState::create().release());
  return 0;
}

static MatmulCacheEntry *queryOrCreateMatmul(MatmulAlgoTable &table,
                                             hipblasLtHandle_t handle,
                                             const MatmulCacheKey &key) {
  assert(handle && "queryOrCreateMatmul: null handle");
  // The table is shared across sessions via WeakStore, so guard find/insert.
  // Entries are never erased, so the returned raw pointer stays valid for
  // unlocked read/tune after this returns.
  std::lock_guard<std::mutex> tableGuard(table.mu);
  auto it = table.map.find(key);
  if (it != table.map.end())
    return it->second.get();

  std::optional<hipDataType> dtOpt =
      matmul_hipdnn_to_hip_data_type(key.data_type);
  if (!dtOpt)
    return nullptr;
  hipDataType dt = *dtOpt;
  int64_t M = key.M, N = key.N, K = key.K;
  int64_t transA = key.transA;
  int64_t transB = key.transB;

  auto entryPtr = std::make_unique<MatmulCacheEntry>();
  MatmulCacheEntry &entry = *entryPtr;
  entry.tuned = false;
  entry.num_candidates = 0;
  entry.max_candidate_workspace = 0;

  hipblasLtMatmulPreference_t pref = nullptr;
  hipblasStatus_t st;

#define MATMUL_CACHE_CHECK(call)                                               \
  do {                                                                         \
    st = (call);                                                               \
    if (st != HIPBLAS_STATUS_SUCCESS)                                          \
      goto cache_fail;                                                         \
  } while (0)

  MATMUL_CACHE_CHECK(
      hipblasLtMatmulDescCreate(&entry.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));

  {
    hipblasOperation_t opA = transB ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    hipblasOperation_t opB = transA ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    MATMUL_CACHE_CHECK(hipblasLtMatmulDescSetAttribute(
        entry.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)));
    MATMUL_CACHE_CHECK(hipblasLtMatmulDescSetAttribute(
        entry.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)));
  }

  // Row-major -> col-major trick (see wrap_hipblasLtMatmul banner). Layouts
  // follow the same transA/transB rules as wrap_gemm, with hipBLASLt "A" =
  // user's B and "B" = user's A.
  int64_t hblA_rows, hblA_cols, hblA_ld;
  if (!transB) {
    hblA_rows = N;
    hblA_cols = K;
    hblA_ld = N;
  } else {
    hblA_rows = K;
    hblA_cols = N;
    hblA_ld = K;
  }
  int64_t hblB_rows, hblB_cols, hblB_ld;
  if (!transA) {
    hblB_rows = K;
    hblB_cols = M;
    hblB_ld = K;
  } else {
    hblB_rows = M;
    hblB_cols = K;
    hblB_ld = M;
  }
  MATMUL_CACHE_CHECK(hipblasLtMatrixLayoutCreate(&entry.layA, dt, hblA_rows,
                                                 hblA_cols, hblA_ld));
  MATMUL_CACHE_CHECK(hipblasLtMatrixLayoutCreate(&entry.layB, dt, hblB_rows,
                                                 hblB_cols, hblB_ld));
  MATMUL_CACHE_CHECK(hipblasLtMatrixLayoutCreate(&entry.layC, dt, N, M, N));

  if (key.batch_count > 1) {
    int64_t bc = key.batch_count;
    // layA → user's B. The stride is whatever the compiler computed —
    // 0 for broadcast B (rank-2 [K,N] or rank-N [1,...,1,K,N]), K*N for
    // per-batch B (rank-N with leading-dim product > 1). Setting sA = K*N
    // for a broadcast weight reads K*N elements PAST the end of the
    // buffer on batch 1+ and feeds garbage into the GEMM — typical symptom
    // on vision models is image-0 correct, image-1+ NaN (the OOB read
    // often lands in a fp16-NaN pattern from adjacent pool slots /
    // constants). Mis-setting sA = 0 for a per-batch B does the opposite:
    // every batch reads matrix 0 instead of its own.
    // layB → user's A and layC → output are always per-batch (the BATCH
    // partition comes from A's leading dim by construction).
    int64_t sA = key.b_batch_stride;
    int64_t sB = M * K, sC = M * N;
    MATMUL_CACHE_CHECK(hipblasLtMatrixLayoutSetAttribute(
        entry.layA, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)));
    MATMUL_CACHE_CHECK(hipblasLtMatrixLayoutSetAttribute(
        entry.layA, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sA,
        sizeof(sA)));
    MATMUL_CACHE_CHECK(hipblasLtMatrixLayoutSetAttribute(
        entry.layB, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)));
    MATMUL_CACHE_CHECK(hipblasLtMatrixLayoutSetAttribute(
        entry.layB, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sB,
        sizeof(sB)));
    MATMUL_CACHE_CHECK(hipblasLtMatrixLayoutSetAttribute(
        entry.layC, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)));
    MATMUL_CACHE_CHECK(hipblasLtMatrixLayoutSetAttribute(
        entry.layC, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sC,
        sizeof(sC)));
  }

  // Algorithm selection with escalating fallback.
  //
  // hipblasLtMatmulAlgoGetHeuristic is sensitive to (workspace_limit,
  // request_count): for outlier shapes such as the gpt-oss-120b lm_head
  // (M=128 N=201088 K=2880, ld=N) it returns 0 algorithms / status 3 with
  // the default (256MB, 1) on gfx1151's Tensile library because no tiled
  // algorithm satisfies the leading-dimension constraint. Try a small
  // escalation ladder so common outlier shapes pick up a non-tiled or
  // larger-candidate-set algorithm:
  //   1. (256MB, requested)   original behaviour
  //   2. (0,     requested)   force non-workspace (often unblocks huge ld)
  //   3. (256MB, MAX)         broader candidate sweep
  //   4. (0,     MAX)         non-workspace + broader sweep
  {
    bool do_autotune = autotune_enabled();
    int request_count = do_autotune ? MAX_ALGO_CANDIDATES : 1;

    int returned = 0;
    auto try_heuristic = [&](size_t ws_bytes, int req_count) -> bool {
      hipblasLtMatmulPreference_t local_pref = nullptr;
      if (hipblasLtMatmulPreferenceCreate(&local_pref) !=
          HIPBLAS_STATUS_SUCCESS) {
        return false;
      }
      hipblasLtMatmulPreferenceSetAttribute(
          local_pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
          sizeof(ws_bytes));
      returned = 0;
      hipblasStatus_t s = hipblasLtMatmulAlgoGetHeuristic(
          handle, entry.desc, entry.layA, entry.layB, entry.layC, entry.layC,
          local_pref, req_count, entry.candidates, &returned);
      hipblasLtMatmulPreferenceDestroy(local_pref);
      if (s != HIPBLAS_STATUS_SUCCESS)
        return false;
      auto *end = std::remove_if(
          entry.candidates, entry.candidates + returned,
          [&](const hipblasLtMatmulHeuristicResult_t &candidate) {
            return candidate.workspaceSize > ws_bytes ||
                   candidate.state != HIPBLAS_STATUS_SUCCESS;
          });
      returned = static_cast<int>(end - entry.candidates);
      return returned > 0;
    };

    bool ok = try_heuristic(key.workspace_limit, request_count) ||
              try_heuristic(0, request_count) ||
              try_heuristic(key.workspace_limit, MAX_ALGO_CANDIDATES) ||
              try_heuristic(0, MAX_ALGO_CANDIDATES);

    if (!ok) {
      // Final fallback: let hipBLASLt pick its internal default kernel by
      // passing algo=nullptr at call time. This keeps the cached layout/desc
      // so we don't pay create cost again, but avoids the heuristic on a
      // shape gfx1151's Tensile library has no tile for.
      fprintf(stderr,
              "queryOrCreateMatmul: no algo from heuristic for M=%lld "
              "N=%lld K=%lld batch=%lld; falling back to default algo "
              "(algo=nullptr, ws=0)\n",
              (long long)M, (long long)N, (long long)K,
              (long long)key.batch_count);
      entry.num_candidates = 0;
      entry.workspace_size = 0;
      entry.max_candidate_workspace = 0;
      entry.use_default_algo = true;
      entry.tuned = true;
    } else {
      entry.num_candidates = returned;
      entry.algo = entry.candidates[0].algo;
      entry.workspace_size = entry.candidates[0].workspaceSize;
      entry.use_default_algo = false;

      if (do_autotune) {
        for (int i = 0; i < returned; i++)
          entry.max_candidate_workspace = std::max(
              entry.max_candidate_workspace, entry.candidates[i].workspaceSize);
        entry.tuned = (returned <= 1);
      } else {
        entry.tuned = true;
      }
    }
  }

#undef MATMUL_CACHE_CHECK
  goto cache_done;

cache_fail:
  if (pref)
    hipblasLtMatmulPreferenceDestroy(pref);
  if (entry.layC)
    hipblasLtMatrixLayoutDestroy(entry.layC);
  if (entry.layB)
    hipblasLtMatrixLayoutDestroy(entry.layB);
  if (entry.layA)
    hipblasLtMatrixLayoutDestroy(entry.layA);
  if (entry.desc)
    hipblasLtMatmulDescDestroy(entry.desc);
  return nullptr;

cache_done:
  auto [ins, _] = table.map.emplace(key, std::move(entryPtr));

  RUNTIME_DEBUG_LOG("[MATMUL] cached M=%lld N=%lld K=%lld batch=%lld: "
                    "%d algo(s), autotune=%s\n",
                    (long long)M, (long long)N, (long long)K,
                    (long long)key.batch_count, entry.num_candidates,
                    entry.tuned ? "skipped" : "pending");

  return ins->second.get();
}

//===----------------------------------------------------------------------===//
// Auto-tune: benchmark all candidate algorithms and select the fastest.
// Called once per shape on the first matmul invocation with real GPU pointers.
//===----------------------------------------------------------------------===//

static void autotuneMatmul(hipblasLtHandle_t handle, hipStream_t stream,
                           MatmulCacheEntry *entry, const void *blas_A,
                           const void *blas_B, void *blas_C, void *ws_ptr,
                           size_t ws_size, const MatmulCacheKey &key) {
  float alpha = 1.0f, beta = 0.0f;
  hipEvent_t ev_start = nullptr, ev_stop = nullptr;
  if (hipEventCreate(&ev_start) != hipSuccess ||
      hipEventCreate(&ev_stop) != hipSuccess) {
    if (ev_start)
      hipEventDestroy(ev_start);
    fprintf(stderr, "[AUTOTUNE] WARNING: hipEventCreate failed, skipping\n");
    entry->tuned = true;
    return;
  }

  float best_ms = std::numeric_limits<float>::max();
  int best_idx = 0;
  int tested = 0;

  for (int i = 0; i < entry->num_candidates; i++) {
    auto &cand = entry->candidates[i];

    if (cand.workspaceSize > ws_size)
      continue;

    // Warm-up
    hipblasStatus_t st =
        hipblasLtMatmul(handle, entry->desc, &alpha, blas_A, entry->layA,
                        blas_B, entry->layB, &beta, blas_C, entry->layC, blas_C,
                        entry->layC, &cand.algo, ws_ptr, ws_size, stream);
    if (st != HIPBLAS_STATUS_SUCCESS)
      continue;

    // Timed iterations
    hipEventRecord(ev_start, stream);
    for (int t = 0; t < AUTOTUNE_TIMING_ITERS; t++) {
      hipblasLtMatmul(handle, entry->desc, &alpha, blas_A, entry->layA, blas_B,
                      entry->layB, &beta, blas_C, entry->layC, blas_C,
                      entry->layC, &cand.algo, ws_ptr, ws_size, stream);
    }
    hipEventRecord(ev_stop, stream);
    hipEventSynchronize(ev_stop);

    float ms = 0.0f;
    hipEventElapsedTime(&ms, ev_start, ev_stop);
    tested++;

    if (ms < best_ms) {
      best_ms = ms;
      best_idx = i;
    }
  }

  hipEventDestroy(ev_start);
  hipEventDestroy(ev_stop);

  if (tested == 0) {
    fprintf(stderr,
            "[AUTOTUNE] WARNING: M=%lld N=%lld K=%lld batch=%lld: "
            "0/%d candidates passed, keeping heuristic #0\n",
            (long long)key.M, (long long)key.N, (long long)key.K,
            (long long)key.batch_count, entry->num_candidates);
    return;
  }

  entry->algo = entry->candidates[best_idx].algo;
  entry->workspace_size = entry->candidates[best_idx].workspaceSize;
  entry->tuned = true;

  RUNTIME_DEBUG_LOG("[AUTOTUNE] M=%lld N=%lld K=%lld batch=%lld: "
                    "tested %d/%d algos, best=#%d (%.3f ms/%d iters)\n",
                    (long long)key.M, (long long)key.N, (long long)key.K,
                    (long long)key.batch_count, tested, entry->num_candidates,
                    best_idx, best_ms, AUTOTUNE_TIMING_ITERS);
}

//===----------------------------------------------------------------------===//
// Batched MatMul via hipBLASLt
//===----------------------------------------------------------------------===//
//
// ONNX MatMul semantics: output = A @ B (row-major)
//   A: [batch_count x M x K]
//   B: [batch_count x K x N]  (or [K x N] with broadcast)
//   output: [batch_count x M x N]
//
// hipBLASLt expects column-major storage. To avoid explicit transposition we
// use the identity:  C_row = (B^T * A^T)^T
//
// In column-major terms, row-major matrix A(M,K) looks like A^T(K,M).
// So we tell hipBLASLt:
//   m = N, n = M, k = K
//   A_ptr = B (column-major view is B^T: N rows, K cols, ld = N)
//   B_ptr = A (column-major view is A^T: K rows, M cols, ld = K)
//   C_ptr = output (column-major view is C^T: N rows, M cols, ld = N)
//
// fp32, fp16 and bf16 all use HIPBLAS_COMPUTE_32F for accumulation precision.
//===----------------------------------------------------------------------===//

int wrap_hipblasLtMatmul(RuntimeState *state, int op_state_slot, const void *A,
                         const void *B, void *output, int64_t M, int64_t N,
                         int64_t K, int64_t batch_count, int64_t data_type,
                         int64_t b_batch_stride, int64_t transA,
                         int64_t transB) {
  OP_PROFILE(
      "matmul",
      [&] {
        char b[64];
        snprintf(b, sizeof(b), "m=%lld,n=%lld,k=%lld", (long long)M,
                 (long long)N, (long long)K);
        return std::string(b);
      },
      state);
  if (!state || !A || !B || !output) {
    fprintf(stderr, "error: Invalid arguments to wrap_hipblasLtMatmul\n");
    return -1;
  }

  hipblasLtHandle_t handle =
      static_cast<hipblasLtHandle_t>(hipdnn_ep_state_get_hipblas_handle(state));
  hipStream_t stream =
      static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state));

  if (!handle || !stream) {
    fprintf(stderr, "error: wrap_hipblasLtMatmul: null handle or stream\n");
    return -1;
  }

  if (!matmul_hipdnn_to_hip_data_type(data_type)) {
    fprintf(stderr,
            "error: wrap_hipblasLtMatmul: unsupported data_type %s (%lld)\n",
            hipdnn_ep_datatype_name(data_type), (long long)data_type);
    return -1;
  }

  // One row against a row-major B: one GEMV launch, for MoE routers (fp16
  // N=128, K=2880; fp32 N=256, K=2048) and fp16 decode projections. A hipBLASLt
  // call costs 5-12 us of host time on gfx1151, about as much as a whole router
  // GEMV, and its M=1 kernels reached only 150-190 GB/s on the dense fp16
  // projections (N=1024..6144, K=1024..3584) where the GEMV streams B at
  // 210-235 GB/s. fp16 N above 16384 (an LM head) gains nothing measurable;
  // fp32 N above 512 and K above 8192 are unmeasured. With M=1 the activation
  // is K contiguous elements whatever transA says.
  // The kernels are fp16 and fp32 only: bf16 is also 2 bytes, so gate on the
  // dtype, not the element size.
  //
  // Up to hipdnn_ep_matmul_gemv_max_m fp16 rows (4: a speculative-decoding
  // verify call) run the same GEMV once per row when B is narrow (N <= 512), so
  // a row re-reads it from cache; a wider B would be streamed from memory once
  // per row. Every row gets exactly the result its own one-row call would give,
  // which a GEMM does not promise. Rows are contiguous only without transA.
  const bool gemv_f16 = data_type == HIPDNN_EP_DATATYPE_HALF;
  const bool gemv_f32 = data_type == HIPDNN_EP_DATATYPE_FLOAT;
  const int64_t elem_size = hipdnn_ep_datatype_size(data_type);
  const int64_t gemv_max_m = gemv_f16 ? hipdnn_ep_matmul_gemv_max_m() : 1;
  const int64_t gemv_max_n = gemv_f16 && M == 1 ? 16384 : 512;
  if ((gemv_f16 || gemv_f32) && M >= 1 && M <= gemv_max_m &&
      (M == 1 || !transA) && batch_count == 1 && !transB && N > 0 &&
      N <= gemv_max_n && K > 0 && K <= 8192 && N % (16 / elem_size) == 0 &&
      reinterpret_cast<uintptr_t>(B) % 16 == 0) {
    RUNTIME_DEBUG_LOG("[REAL] wrap_hipblasLtMatmul: GEMV N=%lld K=%lld %s\n",
                      (long long)N, (long long)K, gemv_f16 ? "f16" : "f32");
    OP_ROCTX_MARK("hip_ep.op.matmul.run.gemv");
    const auto *a = static_cast<const uint8_t *>(A);
    auto *o = static_cast<uint8_t *>(output);
    for (int64_t r = 0; r < M; r++) {
      const void *ar = a + r * K * elem_size;
      void *outr = o + r * N * elem_size;
      const int rc = gemv_f16 ? hip_gemv_f16_kn(stream, ar, B, outr, K, N)
                              : hip_gemv_f32_kn(stream, ar, B, outr, K, N);
      if (rc != 0)
        return -1;
    }
    return 0;
  }

  // One fp32 row against a transposed B (a mixture of experts' f32 router
  // gate): a dot product per output beats hipBLASLt's algorithms for one row
  // and saves its host time. N and K above 16384 are unmeasured.
  if (data_type == HIPDNN_EP_DATATYPE_FLOAT && M == 1 && batch_count == 1 &&
      transB && N > 0 && N <= 16384 && K > 0 && K <= 16384) {
    RUNTIME_DEBUG_LOG("[REAL] wrap_hipblasLtMatmul: f32 GEMV N=%lld K=%lld\n",
                      (long long)N, (long long)K);
    OP_ROCTX_MARK("hip_ep.op.matmul.run.gemv");
    return hip_gemv_f32_nk(stream, A, B, output, K, N) == 0 ? 0 : -1;
  }

  const char *type_name = hipdnn_ep_datatype_name(data_type);
  RUNTIME_DEBUG_LOG("[REAL] wrap_hipblasLtMatmul: M=%lld, N=%lld, K=%lld, "
                    "batch=%lld, b_batch_stride=%lld, transA=%lld, "
                    "transB=%lld, data_type=%lld (%s), total_bytes=%lld\n",
                    (long long)M, (long long)N, (long long)K,
                    (long long)batch_count, (long long)b_batch_stride,
                    (long long)transA, (long long)transB, (long long)data_type,
                    type_name, (long long)(batch_count * M * N * elem_size));

  MatmulState *ms = MatmulState::get_op_state(state, op_state_slot);
  if (!ms || !ms->table) {
    fprintf(stderr,
            "error: wrap_hipblasLtMatmul: missing op-state for slot %d\n",
            op_state_slot);
    return -1;
  }

  HipBudgetSnapshot budget{};
  const bool bounded = hipdnn_ep_budget_snapshot(&budget);
  // Later operators can grow model-budget scratch during the first run.
  // A workspace-free algorithm keeps the same math on subsequent runs.
  const size_t workspaceLimit = bounded ? 0 : kMaxWorkspaceBytes;
  MatmulCacheKey key{M,           N,         K,
                     batch_count, data_type, b_batch_stride,
                     transA,      transB,    workspaceLimit};
  MatmulCacheEntry *cached = nullptr;
  // One-row batches against a shared, untransposed B ([batch, 1, K] @ [K, N])
  // are the dense [batch, K] @ [K, N]: A's batch stride is K and the output's
  // is N, so batch b is row b of both. Run them as one M = batch GEMM. On
  // gfx1151 a MiniCPM-V decode step (lm_head N=248094 K=1024) goes from 24.8
  // to 17.9 ms at 4 rows and from 42.0 to 26.1 ms at 8. The batched call stays
  // for the dense shapes hipBLASLt has no algorithm for.
  if (M == 1 && batch_count > 1 && b_batch_stride == 0 && !transA && !transB &&
      hipdnn_ep_matmul_fold_batch_rows_enabled()) {
    MatmulCacheKey dense = key;
    dense.M = batch_count;
    dense.batch_count = 1;
    MatmulCacheEntry *folded = queryOrCreateMatmul(*ms->table, handle, dense);
    if (folded && !folded->use_default_algo) {
      key = dense;
      cached = folded;
      OP_ROCTX_MARK("hip_ep.op.matmul.batch_rows_folded");
    }
  }
  if (!cached)
    cached = queryOrCreateMatmul(*ms->table, handle, key);
  if (!cached) {
    fprintf(stderr,
            "error: wrap_hipblasLtMatmul: failed to create/find cached "
            "descriptors for M=%lld N=%lld K=%lld batch=%lld\n",
            (long long)M, (long long)N, (long long)K, (long long)batch_count);
    return -1;
  }

  // Ensure workspace is large enough for auto-tune candidates (if pending)
  // or the selected algorithm.
  size_t needed_ws =
      cached->tuned ? cached->workspace_size : cached->max_candidate_workspace;
  if (needed_ws > 0 && !bounded) {
    if (int status = hipdnn_ep_state_ensure_workspace(state, needed_ws))
      return status;
  }

  void *ws_ptr = bounded ? nullptr : hipdnn_ep_state_get_workspace(state);
  size_t ws_size = bounded ? 0 : hipdnn_ep_state_get_workspace_size(state);

  // Auto-tune once per shape across all sessions sharing this entry: the
  // winning algo is device-specific and identical for every session, so the
  // first caller benchmarks (with its own stream/workspace/data) and the rest
  // reuse the result. Double-checked locking on the per-entry mutex keeps the
  // steady state a lock-free atomic read; only concurrent first-touch of the
  // same shape blocks. (std::call_once is deliberately avoided: its MSVC
  // __std_init_once_* support symbols are unresolvable in the JIT-linked
  // runtime bitcode.)
  if (!cached->tuned.load(std::memory_order_acquire)) {
    std::lock_guard<std::mutex> tuneGuard(cached->tune_mu);
    if (!cached->tuned.load(std::memory_order_relaxed)) {
      // The candidates' timed runs are launched inside this op's range; the
      // mark keeps them apart from the op's own GEMM (run.hipblaslt below).
      OP_ROCTX_MARK("hip_ep.op.matmul.select.benchmark");
      autotuneMatmul(handle, stream, cached, B, A, output, ws_ptr, ws_size,
                     key);
    }
  }

  float alpha = 1.0f;
  float beta = 0.0f;

  // For shapes the heuristic could not satisfy (use_default_algo), pass
  // algo=nullptr and zero workspace to let hipBLASLt use its internal default.
  hipblasLtMatmulAlgo_t *algo_ptr =
      cached->use_default_algo
          ? nullptr
          : const_cast<hipblasLtMatmulAlgo_t *>(&cached->algo);
  void *call_ws_ptr = cached->use_default_algo ? nullptr : ws_ptr;
  size_t call_ws_size = cached->use_default_algo ? 0 : ws_size;

  OP_ROCTX_MARK("hip_ep.op.matmul.run.hipblaslt");
  hipblasStatus_t st =
      hipblasLtMatmul(handle, cached->desc, &alpha, B,
                      cached->layA,    // "A" = B (row->col trick)
                      A, cached->layB, // "B" = A (row->col trick)
                      &beta, output, cached->layC, output, cached->layC,
                      algo_ptr, call_ws_ptr, call_ws_size, stream);

  if (st != HIPBLAS_STATUS_SUCCESS) {
    fprintf(stderr,
            "error: wrap_hipblasLtMatmul: hipblasLtMatmul failed (%d)\n", st);
    if (cached->use_default_algo)
      hipep_report_default_algo_failure("wrap_hipblasLtMatmul", (long long)M,
                                        (long long)N, (long long)K, st);
    return -1;
  }

  RUNTIME_DEBUG_LOG("[REAL] wrap_hipblasLtMatmul: completed successfully\n");
  return 0;
}

int wrap_matmul_i32(RuntimeState *state, const void *A, const void *B,
                    void *output, int64_t M, int64_t N, int64_t K,
                    int64_t batch_count, int64_t b_batch_stride) {
  if (!state || !A || !B || !output) {
    fprintf(stderr, "error: wrap_matmul_i32: null argument\n");
    return -1;
  }
  void *stream = hipdnn_ep_state_get_stream(state);
  int rc = hip_matmul_i32(stream, A, B, output, M, N, K, batch_count,
                          b_batch_stride);
  if (rc != 0)
    fprintf(stderr, "wrap_matmul_i32: hip_matmul_i32 failed (%d)\n", rc);
  return rc;
}

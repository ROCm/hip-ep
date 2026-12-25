/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "../op_state.h"
#include "dense_gemm.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>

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

// Per-instance op state: the hip.matmul slot. Custom dense GEMM keeps no
// per-shape state; the slot holds a constant f32 weight's bf16 copy for
// wrap_dense_weight_matmul (hipdnn_ep_matmul_narrowed_weight).
struct MatmulState : OpStateT<MatmulState> {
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

// Historical symbol/ABI retained for tight, flat batches. elem_size is an
// element-kind marker: 2=f16, 4=f32, 8=f64, -2=bf16.
int wrap_matmul_typed(RuntimeState *state, int op_state_slot, const void *A,
                      const void *B, void *output, int64_t M, int64_t N,
                      int64_t K, int64_t batch_count, int64_t elem_size,
                      int64_t b_batch_stride, int64_t transA, int64_t transB,
                      int64_t outputCode) {
  OP_PROFILE(
      "matmul",
      [&] {
        char text[64];
        snprintf(text, sizeof(text), "m=%lld,n=%lld,k=%lld", (long long)M,
                 (long long)N, (long long)K);
        return std::string(text);
      },
      state);
  (void)op_state_slot;
  using namespace hipdnn_ep::dense_gemm;
  const int code = typeCode(elem_size);
  int64_t aStride, bMatrix, yStride, aElements, bLast, bElements, yElements;
  size_t aBytes, bBytes, yBytes;
  if (!state || outputCode < 0 || outputCode > 3 ||
      (outputCode != code && !((code == 0 || code == 3) && outputCode == 1)) ||
      !geometry(M, N, K, transA, transB, code) || batch_count < 0 ||
      b_batch_stride < 0 || !multiply(M, K, aStride) ||
      !multiply(K, N, bMatrix) || !multiply(M, N, yStride) ||
      !multiply(aStride, batch_count, aElements) ||
      !multiply(b_batch_stride, batch_count ? batch_count - 1 : 0, bLast) ||
      !add(bLast, batch_count ? bMatrix : 0, bElements) ||
      !multiply(yStride, batch_count, yElements) ||
      !byteSize(aElements, elementBytes(code), aBytes) ||
      !byteSize(bElements, elementBytes(code), bBytes) ||
      !byteSize(yElements, elementBytes(static_cast<int>(outputCode)), yBytes))
    return hipdnn_ep::dense_gemm::flagFailure(state, -1);
  if (!batch_count || !M || !N)
    return 0;
  if ((K && (!A || !B)) || !output)
    return hipdnn_ep::dense_gemm::flagFailure(state, -1);
  // A few fp16 rows against a narrow weight (a speculative-decoding verify
  // call) run one row at a time, so every row gets exactly the result its own
  // one-row call gives. HIPDNN_EP_MATMUL_GEMV_MAX_M sets the row cap.
  if (code == 0 && outputCode == 0 && M > 1 &&
      M <= hipdnn_ep_matmul_gemv_max_m() && !transA && !transB &&
      batch_count == 1 && N <= 512 && N % 8 == 0 && K > 0 && K <= 8192 &&
      reinterpret_cast<uintptr_t>(B) % 16 == 0) {
    const auto *a = static_cast<const uint8_t *>(A);
    auto *y = static_cast<uint8_t *>(output);
    for (int64_t row = 0; row < M; ++row) {
      int rc = wrap_matmul_typed(state, op_state_slot, a + row * K * 2, B,
                                 y + row * N * 2, 1, N, K, 1, elem_size,
                                 b_batch_stride, transA, transB, outputCode);
      if (rc)
        return rc;
    }
    return 0;
  }
  void *stream = hipdnn_ep_state_get_stream(state);
  OP_ROCTX_MARK("hip_ep.op.matmul.run.custom_gemm");
  size_t workspaceBytes;
  if (!workspaceSize(M, N, K, transA, transB, code,
                     static_cast<int>(outputCode), batch_count, workspaceBytes))
    return hipdnn_ep::dense_gemm::flagFailure(state, -1);
  if (workspaceBytes && hipdnn_ep_state_ensure_workspace(state, workspaceBytes))
    return hipdnn_ep::dense_gemm::flagFailure(state, -1);
  return flagFailure(
      state,
      launchBatched(stream, A, B, nullptr, output, M, N, K, 1.0f, 0.0f, transA,
                    transB, code, static_cast<int>(outputCode), batch_count,
                    aStride, b_batch_stride, 0, yStride,
                    hipdnn_ep_state_get_workspace(state), workspaceBytes));
}

int wrap_matmul_broadcast_typed(
    RuntimeState *state, int op_state_slot, const void *A, const void *B,
    void *output, int64_t M, int64_t N, int64_t K, int64_t elem_size,
    int64_t transA, int64_t transB, int64_t a_batch_rank,
    const int64_t *a_batch_dims, int64_t b_batch_rank,
    const int64_t *b_batch_dims, int64_t outputCode) {
  OP_PROFILE(
      "matmul",
      [&] {
        char text[64];
        snprintf(text, sizeof(text), "m=%lld,n=%lld,k=%lld", (long long)M,
                 (long long)N, (long long)K);
        return std::string(text);
      },
      state);
  (void)op_state_slot;
  using namespace hipdnn_ep::dense_gemm;
  const int code = typeCode(elem_size);
  int64_t aMatrix, bMatrix, yMatrix, yElements;
  size_t aBytes, bBytes, yBytes;
  BatchLayout layout;
  if (!state || outputCode < 0 || outputCode > 3 ||
      (outputCode != code && !((code == 0 || code == 3) && outputCode == 1)) ||
      !geometry(M, N, K, transA, transB, code) || a_batch_rank < 0 ||
      a_batch_rank > INT_MAX || b_batch_rank < 0 || b_batch_rank > INT_MAX ||
      !multiply(M, K, aMatrix) || !multiply(K, N, bMatrix) ||
      !multiply(M, N, yMatrix) ||
      !layout.initialize(static_cast<int>(a_batch_rank), a_batch_dims,
                         static_cast<int>(b_batch_rank), b_batch_dims, aMatrix,
                         bMatrix) ||
      !multiply(yMatrix, layout.count, yElements) ||
      !byteSize(layout.aElements, elementBytes(code), aBytes) ||
      !byteSize(layout.bElements, elementBytes(code), bBytes) ||
      !byteSize(yElements, elementBytes(static_cast<int>(outputCode)),
                yBytes)) {
    fprintf(stderr, "MatMul: invalid or unsupported batch broadcast\n");
    return hipdnn_ep::dense_gemm::flagFailure(state, -1);
  }
  if (!layout.count || !M || !N)
    return 0;
  if ((K && (!A || !B)) || !output)
    return hipdnn_ep::dense_gemm::flagFailure(state, -1);
  void *stream = hipdnn_ep_state_get_stream(state);
  OP_ROCTX_MARK("hip_ep.op.matmul.run.custom_gemm");
  const size_t bytes = elementBytes(code);
  const size_t outputBytes = elementBytes(static_cast<int>(outputCode));
  int64_t aStride, bStride;
  const bool uniform =
      layout.count <= 65535 && layout.uniformStrides(aStride, bStride);
  size_t workspaceBytes;
  if (!workspaceSize(M, N, K, transA, transB, code,
                     static_cast<int>(outputCode), uniform ? layout.count : 1,
                     workspaceBytes))
    return hipdnn_ep::dense_gemm::flagFailure(state, -1);
  if (workspaceBytes && hipdnn_ep_state_ensure_workspace(state, workspaceBytes))
    return hipdnn_ep::dense_gemm::flagFailure(state, -1);
  void *workspace = hipdnn_ep_state_get_workspace(state);
  if (uniform)
    return flagFailure(
        state, launchBatched(stream, A, B, nullptr, output, M, N, K, 1.0f, 0.0f,
                             transA, transB, code, static_cast<int>(outputCode),
                             layout.count, aStride, bStride, 0, yMatrix,
                             workspace, workspaceBytes));
  for (int64_t batch = 0; batch < layout.count; ++batch) {
    int64_t aOffset, bOffset;
    layout.offsets(batch, aOffset, bOffset);
    size_t aByteOffset, bByteOffset;
    if (!byteSize(aOffset, bytes, aByteOffset) ||
        !byteSize(bOffset, bytes, bByteOffset))
      return hipdnn_ep::dense_gemm::flagFailure(state, -1);
    int rc = launchBatched(
        stream, A ? static_cast<const char *>(A) + aByteOffset : nullptr,
        B ? static_cast<const char *>(B) + bByteOffset : nullptr, nullptr,
        static_cast<char *>(output) + batch * yMatrix * outputBytes, M, N, K,
        1.0f, 0.0f, transA, transB, code, static_cast<int>(outputCode), 1, 0, 0,
        0, yMatrix, workspace, workspaceBytes);
    if (rc)
      return flagFailure(state, rc);
  }
  return 0;
}

// Historical symbol: `data_type` is HIPDNN_EP_DATATYPE_* of A, B and the
// output (#1479; f16 and bf16 are both 2 bytes, so not a byte size). It is
// mapped to the typed entries' element kind (2=f16, 4=f32, 8=f64, -2=bf16);
// the values of the two encodings overlap, so they must never be mixed.
int wrap_hipblasLtMatmul(RuntimeState *state, int op_state_slot, const void *A,
                         const void *B, void *output, int64_t M, int64_t N,
                         int64_t K, int64_t batch_count, int64_t data_type,
                         int64_t b_batch_stride, int64_t transA,
                         int64_t transB) {
  // One fp32 row against a narrow row-major B (an fp32 MoE router, e.g.
  // N=64..288, K=2048..4096): main's GEMV launch (#1667), kept within main's
  // bounds. Every other request, fp16 rows included, uses the custom dense
  // GEMM below.
  if (data_type == HIPDNN_EP_DATATYPE_FLOAT && state && A && B && output &&
      M == 1 && batch_count == 1 && !transB && N > 0 && N <= 512 && K > 0 &&
      K <= 8192 && N % 4 == 0 && reinterpret_cast<uintptr_t>(B) % 16 == 0) {
    void *stream = hipdnn_ep_state_get_stream(state);
    if (!stream)
      return hipdnn_ep::dense_gemm::flagFailure(state, -1);
    RUNTIME_DEBUG_LOG("[REAL] wrap_hipblasLtMatmul: GEMV N=%lld K=%lld f32\n",
                      (long long)N, (long long)K);
    OP_ROCTX_MARK("hip_ep.op.matmul.run.gemv");
    return hip_gemv_f32_kn(stream, A, B, output, K, N) == 0
               ? 0
               : hipdnn_ep::dense_gemm::flagFailure(state, -1);
  }
  int64_t elem_size;
  switch (data_type) {
  case HIPDNN_EP_DATATYPE_HALF:
    elem_size = 2;
    break;
  case HIPDNN_EP_DATATYPE_FLOAT:
    elem_size = 4;
    break;
  case HIPDNN_EP_DATATYPE_DOUBLE:
    elem_size = 8;
    break;
  case HIPDNN_EP_DATATYPE_BFLOAT16:
    elem_size = -2;
    break;
  default:
    fprintf(stderr,
            "error: wrap_hipblasLtMatmul: unsupported data_type %s (%lld)\n",
            hipdnn_ep_datatype_name(data_type), (long long)data_type);
    return hipdnn_ep::dense_gemm::flagFailure(state, -1);
  }
  return wrap_matmul_typed(state, op_state_slot, A, B, output, M, N, K,
                           batch_count, elem_size, b_batch_stride, transA,
                           transB, hipdnn_ep::dense_gemm::typeCode(elem_size));
}

int wrap_matmul_broadcast(RuntimeState *state, int op_state_slot, const void *A,
                          const void *B, void *output, int64_t M, int64_t N,
                          int64_t K, int64_t elem_size, int64_t transA,
                          int64_t transB, int64_t a_batch_rank,
                          const int64_t *a_batch_dims, int64_t b_batch_rank,
                          const int64_t *b_batch_dims) {
  return wrap_matmul_broadcast_typed(
      state, op_state_slot, A, B, output, M, N, K, elem_size, transA, transB,
      a_batch_rank, a_batch_dims, b_batch_rank, b_batch_dims,
      hipdnn_ep::dense_gemm::typeCode(elem_size));
}

int wrap_matmul_i32(RuntimeState *state, const void *A, const void *B,
                    void *output, int64_t M, int64_t N, int64_t K,
                    int64_t batch_count, int64_t b_batch_stride) {
  if (!state || !A || !B || !output) {
    fprintf(stderr, "wrap_matmul_i32: null argument\n");
    return -1;
  }
  void *stream = hipdnn_ep_state_get_stream(state);
  int rc = hip_matmul_i32(stream, A, B, output, M, N, K, batch_count,
                          b_batch_stride);
  if (rc != 0)
    fprintf(stderr, "wrap_matmul_i32: hip_matmul_i32 failed (%d)\n", rc);
  return rc;
}

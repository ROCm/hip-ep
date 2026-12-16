/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Runtime wrappers of hip.quantize_q8_1, hip.skip_rms_norm_q8_1,
// hip.kquant_matmul, hip.kquant_matmul_q8_1, hip.kquant_swiglu_q8_1 and the
// routed hip.kquant_mul_mat_id_*: the operands' extents checked, scratch taken
// from the session, and the MMQ tile product chosen where it takes the shape.

#include "../hipdnn_ep_runtime.h"
#include "../runtime_state_internal.h"
#include "hip/kquant_abi.h"
#include "hip_custom_kernels.h"
#include "kquant_contract.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>

// A failed call's status is also left in the state's error flag
// (hipdnn_ep_state_set_error_flag) for compatibility with older artifacts.
static int flagFailure(RuntimeState *state, int status) {
  if (status != 0)
    hipdnn_ep_state_set_error_flag(state, status);
  return status;
}

namespace {

int kernelFormat(int64_t formatId) {
  switch (formatId) {
  case HIP_KQUANT_FORMAT_Q4_K:
  case HIP_KQUANT_FORMAT_Q5_K:
  case HIP_KQUANT_FORMAT_Q6_K:
    return static_cast<int>(formatId);
  default:
    return -1;
  }
}

bool hasPositiveRows(int64_t M, int64_t batchCount) {
  int64_t totalRows = 0;
  return hipdnn_ep::kquant::checkedMultiply(M, batchCount, totalRows);
}

bool getMatmulBufferBytes(int64_t M, int64_t N, int64_t K, int64_t batchCount,
                          int64_t formatId, size_t &q8Bytes,
                          size_t &packedWeightBytes, size_t &outputBytes) {
  int64_t blockElements = 0;
  int64_t blockBytes = 0;
  int64_t rows = 0;
  int64_t q8Blocks = 0;
  int64_t packedBlocks = 0;
  int64_t outputElements = 0;
  int64_t q8ByteCount = 0;
  int64_t packedByteCount = 0;
  int64_t outputByteCount = 0;
  if (!hipdnn_ep::kquant::getKQuantBlockElements(formatId, blockElements) ||
      !hipdnn_ep::kquant::getKQuantBlockBytes(formatId, blockBytes) ||
      !hipdnn_ep::kquant::checkedMultiply(batchCount, M, rows) ||
      !hipdnn_ep::kquant::checkedMultiply(rows, K / HIP_Q8_1_BLOCK_ELEMENTS,
                                          q8Blocks) ||
      !hipdnn_ep::kquant::checkedMultiply(q8Blocks, HIP_Q8_1_BLOCK_SIZE,
                                          q8ByteCount) ||
      !hipdnn_ep::kquant::checkedMultiply(N, K / blockElements, packedBlocks) ||
      !hipdnn_ep::kquant::checkedMultiply(packedBlocks, blockBytes,
                                          packedByteCount) ||
      !hipdnn_ep::kquant::checkedMultiply(rows, N, outputElements) ||
      !hipdnn_ep::kquant::checkedMultiply(
          outputElements, int64_t{sizeof(float)}, outputByteCount)) {
    return false;
  }
  if (static_cast<uint64_t>(q8ByteCount) > std::numeric_limits<size_t>::max() ||
      static_cast<uint64_t>(packedByteCount) >
          std::numeric_limits<size_t>::max() ||
      static_cast<uint64_t>(outputByteCount) >
          std::numeric_limits<size_t>::max()) {
    return false;
  }
  q8Bytes = static_cast<size_t>(q8ByteCount);
  packedWeightBytes = static_cast<size_t>(packedByteCount);
  outputBytes = static_cast<size_t>(outputByteCount);
  return true;
}

bool getMmqWorkspaceBytes(size_t q8Bytes, size_t &workspaceBytes) {
  if (size_t{HIP_KQUANT_MMQ_PADDING_BYTES} >
      std::numeric_limits<size_t>::max() - q8Bytes)
    return false;
  workspaceBytes = q8Bytes + HIP_KQUANT_MMQ_PADDING_BYTES;
  return true;
}

void *getMmqWorkspace(RuntimeState *state, size_t bytes, const void *q8,
                      size_t q8Bytes, const void *packedWeights,
                      size_t packedWeightBytes, const void *output,
                      size_t outputBytes) {
  void *oldWorkspace = hipdnn_ep_state_get_workspace(state);
  const size_t oldWorkspaceBytes = hipdnn_ep_state_get_workspace_size(state);
  if (oldWorkspace && oldWorkspaceBytes > 0 &&
      (hipdnn_ep::kquant::rangesOverlap(oldWorkspace, oldWorkspaceBytes, q8,
                                        q8Bytes) ||
       hipdnn_ep::kquant::rangesOverlap(oldWorkspace, oldWorkspaceBytes,
                                        packedWeights, packedWeightBytes) ||
       hipdnn_ep::kquant::rangesOverlap(oldWorkspace, oldWorkspaceBytes, output,
                                        outputBytes))) {
    return nullptr;
  }
  if (hipdnn_ep_state_ensure_workspace(state, bytes) != 0)
    return nullptr;
  void *workspace = hipdnn_ep_state_get_workspace(state);
  if (!workspace || !hipdnn_ep::kquant::hasQ8Alignment(workspace) ||
      hipdnn_ep::kquant::rangesOverlap(workspace, bytes, q8, q8Bytes) ||
      hipdnn_ep::kquant::rangesOverlap(workspace, bytes, packedWeights,
                                       packedWeightBytes) ||
      hipdnn_ep::kquant::rangesOverlap(workspace, bytes, output, outputBytes)) {
    return nullptr;
  }
  return workspace;
}

} // namespace

int wrap_quantize_q8_1(RuntimeState *state, const float *activation,
                       void *quantizedActivation, int64_t M, int64_t K,
                       int64_t batchCount) {
  return flagFailure(state, [&]() -> int {
    if (!state || !activation || !quantizedActivation) {
      std::fprintf(stderr,
                   "error: wrap_quantize_q8_1: null required argument\n");
      return -1;
    }
    if (!hasPositiveRows(M, batchCount) || K <= 0 ||
        K % HIP_Q8_1_BLOCK_ELEMENTS != 0) {
      std::fprintf(stderr,
                   "error: wrap_quantize_q8_1: dimensions must be positive and "
                   "K must be divisible by 32\n");
      return -1;
    }
    if (!hipdnn_ep::kquant::hasQ8Alignment(quantizedActivation)) {
      std::fprintf(stderr,
                   "error: wrap_quantize_q8_1: output has invalid alignment\n");
      return -1;
    }

    void *stream = hipdnn_ep_state_get_stream(state);
    if (!stream) {
      std::fprintf(stderr, "error: wrap_quantize_q8_1: null HIP stream\n");
      return -1;
    }
    return hip_quantize_q8_1(stream, activation, quantizedActivation, M, K,
                             batchCount);
  }());
}

int wrap_skip_rms_norm_q8_1(RuntimeState *state, const float *lhs,
                            const float *rhs, const float *scale,
                            float *residual, void *quantizedActivation,
                            int64_t lhsDim0, int64_t lhsDim1, int64_t lhsDim2,
                            int64_t rhsDim0, int64_t rhsDim1, int64_t rhsDim2,
                            int64_t scaleElements, int64_t residualDim0,
                            int64_t residualDim1, int64_t residualDim2,
                            int64_t quantizedDim0, int64_t quantizedDim1,
                            int64_t quantizedDim2, int64_t K, float epsilon) {
  return flagFailure(state, [&]() -> int {
    if (!state || !lhs || !rhs || !scale || !residual || !quantizedActivation) {
      std::fprintf(stderr,
                   "error: wrap_skip_rms_norm_q8_1: null required argument\n");
      return -1;
    }
    if (scaleElements != K || !std::isfinite(epsilon) || epsilon < 0.0f) {
      std::fprintf(stderr,
                   "error: wrap_skip_rms_norm_q8_1: inconsistent dimensions or "
                   "invalid epsilon\n");
      return -1;
    }
    hipdnn_ep::kquant::AddRmsNormQ8Layout layout{};
    if (!hipdnn_ep::kquant::validateAddRmsNormQ8Layout(
            {lhsDim0, lhsDim1, lhsDim2}, {rhsDim0, rhsDim1, rhsDim2},
            {residualDim0, residualDim1, residualDim2},
            {quantizedDim0, quantizedDim1, quantizedDim2}, K, layout)) {
      std::fprintf(stderr,
                   "error: wrap_skip_rms_norm_q8_1: mismatched or overflowing "
                   "tensor dimensions\n");
      return -1;
    }
    if (reinterpret_cast<uintptr_t>(quantizedActivation) %
            HIP_Q8_1_BLOCK_ALIGNMENT !=
        0) {
      std::fprintf(
          stderr,
          "error: wrap_skip_rms_norm_q8_1: output has invalid alignment\n");
      return -1;
    }
    if (!hipdnn_ep::kquant::hasDisjointAddRmsNormQ8Outputs(
            lhs, rhs, scale, residual, quantizedActivation, layout)) {
      std::fprintf(stderr,
                   "error: wrap_skip_rms_norm_q8_1: output buffers must not "
                   "overlap inputs or each other\n");
      return -1;
    }

    void *stream = hipdnn_ep_state_get_stream(state);
    if (!stream) {
      std::fprintf(stderr, "error: wrap_skip_rms_norm_q8_1: null HIP stream\n");
      return -1;
    }
    return hip_skip_rms_norm_q8_1(stream, lhs, rhs, scale, residual,
                                  quantizedActivation, layout.rowCount, K,
                                  epsilon);
  }());
}

int wrap_kquant_matmul_q8_1(RuntimeState *state,
                            const void *quantizedActivation,
                            const void *packedWeights, float *output, int64_t M,
                            int64_t N, int64_t K, int64_t batchCount,
                            int64_t formatId) {
  return flagFailure(state, [&]() -> int {
    if (!state || !quantizedActivation || !packedWeights || !output) {
      std::fprintf(stderr,
                   "error: wrap_kquant_matmul_q8_1: null required argument\n");
      return -1;
    }
    int64_t blockElements = 0;
    if (!hasPositiveRows(M, batchCount) || N <= 0 || K <= 0 ||
        !hipdnn_ep::kquant::getKQuantBlockElements(formatId, blockElements) ||
        K % blockElements != 0) {
      std::fprintf(
          stderr, "error: wrap_kquant_matmul_q8_1: dimensions must be positive "
                  "and K must be divisible by the selected format's block "
                  "size\n");
      return -1;
    }
    const int mappedFormat = kernelFormat(formatId);
    if (mappedFormat < 0) {
      std::fprintf(
          stderr,
          "error: wrap_kquant_matmul_q8_1: unsupported format_id=%lld\n",
          static_cast<long long>(formatId));
      return -1;
    }

    void *stream = hipdnn_ep_state_get_stream(state);
    if (!stream) {
      std::fprintf(stderr, "error: wrap_kquant_matmul_q8_1: null HIP stream\n");
      return -1;
    }
    if (hip_kquant_mmq_is_supported(M, N, K, batchCount, mappedFormat)) {
      size_t q8Bytes = 0;
      size_t packedWeightBytes = 0;
      size_t outputBytes = 0;
      size_t mmqWorkspaceBytes = 0;
      if (!getMatmulBufferBytes(M, N, K, batchCount, formatId, q8Bytes,
                                packedWeightBytes, outputBytes) ||
          !getMmqWorkspaceBytes(q8Bytes, mmqWorkspaceBytes)) {
        std::fprintf(stderr, "error: wrap_kquant_matmul_q8_1: buffer size "
                             "overflow\n");
        return -1;
      }
      void *mmqWorkspace = getMmqWorkspace(
          state, mmqWorkspaceBytes, quantizedActivation, q8Bytes, packedWeights,
          packedWeightBytes, output, outputBytes);
      if (mmqWorkspace)
        return hip_kquant_mmq_from_q8_1(stream, quantizedActivation,
                                        mmqWorkspace, packedWeights, output, M,
                                        N, K, batchCount, mappedFormat);
    }
    return hip_kquant_matmul_q8_1(stream, quantizedActivation, packedWeights,
                                  output, M, N, K, batchCount, mappedFormat);
  }());
}

int wrap_kquant_swiglu_q8_1(RuntimeState *state,
                            const void *quantizedActivation,
                            const void *gateWeights, const void *upWeights,
                            float *output, int64_t q8Dim0, int64_t q8Dim1,
                            int64_t q8Dim2, int64_t gateWeightBytes,
                            int64_t upWeightBytes, int64_t outputDim0,
                            int64_t outputDim1, int64_t outputDim2, int64_t K,
                            int64_t N, int64_t gateFormatId,
                            int64_t upFormatId) {
  return flagFailure(state, [&]() -> int {
    if (!state || !quantizedActivation || !gateWeights || !upWeights ||
        !output) {
      std::fprintf(stderr,
                   "error: wrap_kquant_swiglu_q8_1: null required argument\n");
      return -1;
    }
    if (!hipdnn_ep::kquant::isKQuantSwiGluFormat(gateFormatId) ||
        !hipdnn_ep::kquant::isKQuantSwiGluFormat(upFormatId)) {
      std::fprintf(stderr, "error: wrap_kquant_swiglu_q8_1: only Q4_K and Q6_K "
                           "weights are supported\n");
      return -1;
    }
    hipdnn_ep::kquant::KQuantSwiGluQ8Layout layout{};
    if (!hipdnn_ep::kquant::validateKQuantSwiGluQ8Layout(
            {q8Dim0, q8Dim1, q8Dim2}, gateWeightBytes, upWeightBytes,
            {outputDim0, outputDim1, outputDim2}, K, N, gateFormatId,
            upFormatId, layout)) {
      std::fprintf(stderr,
                   "error: wrap_kquant_swiglu_q8_1: invalid or overflowing "
                   "shape, format, or packed byte count\n");
      return -1;
    }
    if (!hipdnn_ep::kquant::hasQ8Alignment(quantizedActivation) ||
        !hipdnn_ep::kquant::hasKQuantWeightAlignment(gateWeights,
                                                     gateFormatId) ||
        !hipdnn_ep::kquant::hasKQuantWeightAlignment(upWeights, upFormatId) ||
        !hipdnn_ep::kquant::hasF32Alignment(output)) {
      std::fprintf(stderr,
                   "error: wrap_kquant_swiglu_q8_1: invalid input alignment\n");
      return -1;
    }
    if (!hipdnn_ep::kquant::hasDisjointKQuantSwiGluQ8Output(
            quantizedActivation, gateWeights, upWeights, output,
            /*scratch=*/nullptr, layout)) {
      std::fprintf(
          stderr, "error: wrap_kquant_swiglu_q8_1: output overlaps an input\n");
      return -1;
    }

    void *scratch = nullptr;
    size_t scratchBytes = 0;
    if (layout.M > 1) {
      scratchBytes = layout.outputBytes;
      if (hipdnn_ep_state_ensure_matmul_dp4a_scratch(state, scratchBytes) !=
          0) {
        std::fprintf(stderr,
                     "error: wrap_kquant_swiglu_q8_1: cannot allocate fallback "
                     "scratch\n");
        return -1;
      }
      scratch = hipdnn_ep_state_get_matmul_dp4a_scratch(state);
      if (!scratch || !hipdnn_ep::kquant::hasF32Alignment(scratch) ||
          !hipdnn_ep::kquant::hasDisjointKQuantSwiGluQ8Output(
              quantizedActivation, gateWeights, upWeights, output, scratch,
              layout)) {
        std::fprintf(stderr,
                     "error: wrap_kquant_swiglu_q8_1: invalid or overlapping "
                     "fallback scratch\n");
        return -1;
      }
    }

    void *stream = hipdnn_ep_state_get_stream(state);
    if (!stream) {
      std::fprintf(stderr, "error: wrap_kquant_swiglu_q8_1: null HIP stream\n");
      return -1;
    }
    const int mappedGateFormat = kernelFormat(gateFormatId);
    const int mappedUpFormat = kernelFormat(upFormatId);
    if (mappedGateFormat == mappedUpFormat &&
        hip_kquant_mmq_is_supported(layout.M, N, K, layout.batchCount,
                                    mappedGateFormat)) {
      size_t mmqWorkspaceBytes = 0;
      if (!getMmqWorkspaceBytes(layout.q8Bytes, mmqWorkspaceBytes)) {
        std::fprintf(stderr,
                     "error: wrap_kquant_swiglu_q8_1: MMQ workspace size "
                     "overflow\n");
        return -1;
      }
      void *mmqWorkspace = getMmqWorkspace(
          state, mmqWorkspaceBytes, quantizedActivation, layout.q8Bytes,
          gateWeights, layout.gateWeightBytes, output, layout.outputBytes);
      if (mmqWorkspace &&
          !hipdnn_ep::kquant::rangesOverlap(mmqWorkspace, mmqWorkspaceBytes,
                                            upWeights, layout.upWeightBytes) &&
          !hipdnn_ep::kquant::rangesOverlap(mmqWorkspace, mmqWorkspaceBytes,
                                            scratch, scratchBytes)) {
        int status = hip_kquant_mmq_from_q8_1(
            stream, quantizedActivation, mmqWorkspace, gateWeights,
            static_cast<float *>(scratch), layout.M, N, K, layout.batchCount,
            mappedGateFormat);
        if (status != 0)
          return status;
        // The up product reuses the packed activations.
        status = hip_kquant_mmq_packed_q8_1(stream, mmqWorkspace, upWeights,
                                            output, layout.M, N, K,
                                            layout.batchCount, mappedUpFormat);
        if (status != 0)
          return status;
        return hip_swiglu(stream, scratch, output, output,
                          layout.outputElements, HIP_DTYPE_FLOAT32);
      }
    }
    return hip_kquant_swiglu_q8_1(
        stream, quantizedActivation, gateWeights, upWeights, output, layout.M,
        N, K, layout.batchCount, kernelFormat(gateFormatId),
        kernelFormat(upFormatId), scratch, scratchBytes);
  }());
}

namespace {

/// Whether the current device is gfx11 (RDNA3 / 3.5), where the binary16
/// path was measured (gfx1151): its WMMA has no f32 GEMM, and hipBLASLt's
/// f32 GEMM runs at a small fraction of its binary16 rate.
bool deviceIsGfx11() {
  constexpr int kDevices = 16;
  static std::atomic<int> cached[kDevices] = {}; // 0 unknown, 1 yes, 2 no
  int device = 0;
  if (hipGetDevice(&device) != hipSuccess || device < 0)
    return false;
  auto probe = [](int d) {
    hipDeviceProp_t properties;
    return hipGetDeviceProperties(&properties, d) == hipSuccess &&
           std::strncmp(properties.gcnArchName, "gfx11", 5) == 0;
  };
  if (device >= kDevices)
    return probe(device);
  int known = cached[device].load(std::memory_order_relaxed);
  if (known == 0) {
    known = probe(device) ? 1 : 2;
    cached[device].store(known, std::memory_order_relaxed);
  }
  return known == 1;
}

/// Rows from which a binary16 matrix multiplies binary16 rows (the f32 rows
/// rounded, the products rounded back), as ggml's HIP backend multiplies
/// them: 256 on gfx11, never elsewhere (unmeasured).
/// HIPDNN_EP_DENSE_HALF_MIN_ROWS sets it on any device: a positive count,
/// or 0 for never; anything else is never, with a warning.
int64_t denseHalfMinRows() {
  constexpr int64_t kNever = std::numeric_limits<int64_t>::max();
  static const int64_t configured = [] {
    const char *value = std::getenv("HIPDNN_EP_DENSE_HALF_MIN_ROWS");
    if (value == nullptr || *value == 0)
      return int64_t{-1}; // the device's default
    errno = 0;
    char *end = nullptr;
    const long long parsed = std::strtoll(value, &end, 10);
    if (errno != 0 || end == value || *end != 0 || parsed < 0) {
      std::fprintf(stderr,
                   "warning: HIPDNN_EP_DENSE_HALF_MIN_ROWS='%s' is not a "
                   "row count; the binary16 path is off\n",
                   value);
      return kNever;
    }
    return parsed == 0 ? kNever : static_cast<int64_t>(parsed);
  }();
  if (configured >= 0)
    return configured;
  return deviceIsGfx11() ? int64_t{256} : kNever;
}

/// The scratch of `rows` binary16 rows of K (aligned to 256 bytes) and of
/// their N products; false when it does not fit size_t.
bool halfScratchBytes(int64_t rows, int64_t N, int64_t K, size_t &inputBytes,
                      size_t &bytes) {
  size_t rowElements = 0, productElements = 0, aligned = 0;
  if (__builtin_mul_overflow(static_cast<size_t>(rows), static_cast<size_t>(K),
                             &rowElements) ||
      __builtin_mul_overflow(static_cast<size_t>(rows), static_cast<size_t>(N),
                             &productElements) ||
      __builtin_mul_overflow(rowElements, size_t{2}, &inputBytes) ||
      __builtin_add_overflow(inputBytes, size_t{255}, &aligned))
    return false;
  inputBytes = aligned / 256 * 256;
  size_t productBytes = 0;
  return !__builtin_mul_overflow(productElements, size_t{2}, &productBytes) &&
         !__builtin_add_overflow(inputBytes, productBytes, &bytes);
}

/// state->dense_half_scratch of at least `bytes` (grown by half again).
int ensureDenseHalfScratch(RuntimeState *state, size_t bytes) {
  if (state->dense_half_scratch_size >= bytes)
    return 0;
  size_t grown = 0;
  if (__builtin_add_overflow(state->dense_half_scratch_size,
                             state->dense_half_scratch_size / 2, &grown))
    grown = bytes;
  const size_t size = std::max(bytes, grown);
  if (state->dense_half_scratch) {
    if (state->stream && hipStreamSynchronize(state->stream) != hipSuccess)
      return -1;
    if (hipdnn_ep_state_device_free(state, state->dense_half_scratch) !=
        hipSuccess)
      return -1;
    state->dense_half_scratch = nullptr;
    state->dense_half_scratch_size = 0;
  }
  if (hipdnn_ep_state_device_alloc(state, &state->dense_half_scratch, size) !=
      hipSuccess) {
    std::fprintf(
        stderr,
        "warning: wrap_ggml_dense_matmul: no scratch of %zu bytes; the "
        "f32 path instead\n",
        size);
    return -1;
  }
  state->dense_half_scratch_size = size;
  return 0;
}

} // namespace

int wrap_ggml_dense_matmul(RuntimeState *state, const float *input,
                           const void *weight, float *output, float *widened,
                           int64_t rows, int64_t N, int64_t K,
                           int64_t weight_type, int32_t op_state_slot) {
  return flagFailure(state, [&]() -> int {
    const bool f32 = weight_type == HIPDNN_EP_DATATYPE_FLOAT;
    if (!state || !input || !weight || !output || (!f32 && !widened) ||
        rows < 0 || N <= 0 || K <= 0 ||
        (!f32 && weight_type != HIPDNN_EP_DATATYPE_HALF &&
         weight_type != HIPDNN_EP_DATATYPE_BFLOAT16)) {
      std::fprintf(stderr,
                   "error: wrap_ggml_dense_matmul: invalid arguments\n");
      return -1;
    }
    if (rows == 0)
      return 0;
    void *stream = hipdnn_ep_state_get_stream(state);
    if (!stream)
      return -1;
    // A few rows (decode) read the weight once, as it is.
    const int format = f32 ? HIP_GGML_GEMV_F32
                       : weight_type == HIPDNN_EP_DATATYPE_HALF
                           ? HIP_GGML_GEMV_F16
                           : HIP_GGML_GEMV_BF16;
    if (hip_ggml_gemv_supported(input, weight, rows, N, K, format))
      return hip_ggml_gemv(stream, input, weight, output, rows, N, K, format);
    // More rows by a weight of a few outputs: the rows read in order, the
    // weight as it is.
    if (hip_ggml_narrow_matmul_supported(input, weight, rows, N, K, format))
      return hip_ggml_narrow_matmul(stream, input, weight, output, rows, N, K,
                                    format);
    // Many rows by a binary16 matrix: binary16 rows and products, the
    // products widened into the result. (Without its scratch - sizes past
    // size_t, no memory - the f32 path below.)
    size_t inputBytes = 0, bytes = 0;
    if (weight_type == HIPDNN_EP_DATATYPE_HALF && rows >= denseHalfMinRows() &&
        halfScratchBytes(rows, N, K, inputBytes, bytes) &&
        ensureDenseHalfScratch(state, bytes) == 0) {
      char *rowsHalf = static_cast<char *>(state->dense_half_scratch);
      char *productsHalf = rowsHalf + inputBytes;
      if (wrap_cast(state, const_cast<float *>(input), rowsHalf, rows * K,
                    HIPDNN_EP_DATATYPE_FLOAT, HIPDNN_EP_DATATYPE_HALF) != 0 ||
          wrap_hipblasLtMatmul(state, op_state_slot, rowsHalf, weight,
                               productsHalf, rows, N, K, /*batch_count=*/1,
                               /*elem_size=*/2, /*b_batch_stride=*/0,
                               /*transA=*/0, /*transB=*/1) != 0)
        return -1;
      return wrap_cast(state, productsHalf, output, rows * N,
                       HIPDNN_EP_DATATYPE_HALF, HIPDNN_EP_DATATYPE_FLOAT);
    }
    const void *matrix = weight;
    if (!f32) {
      if (wrap_cast(state, const_cast<void *>(weight), widened, N * K,
                    weight_type, HIPDNN_EP_DATATYPE_FLOAT) != 0)
        return -1;
      matrix = widened;
    }
    return wrap_hipblasLtMatmul(state, op_state_slot, input, matrix, output,
                                rows, N, K, /*batch_count=*/1,
                                /*elem_size=*/4, /*b_batch_stride=*/0,
                                /*transA=*/0, /*transB=*/1);
  }());
}

int wrap_kquant_matmul(RuntimeState *state, const float *activation,
                       const void *packedWeights, float *output, int64_t M,
                       int64_t N, int64_t K, int64_t batchCount,
                       int64_t formatId) {
  return flagFailure(state, [&]() -> int {
    if (!state || !activation || !packedWeights || !output) {
      std::fprintf(stderr,
                   "error: wrap_kquant_matmul: null required argument\n");
      return -1;
    }
    int64_t blockElements = 0;
    if (M <= 0 || N <= 0 || K <= 0 || batchCount <= 0 ||
        !hipdnn_ep::kquant::getKQuantBlockElements(formatId, blockElements) ||
        K % blockElements != 0) {
      std::fprintf(stderr,
                   "error: wrap_kquant_matmul: dimensions must be positive and "
                   "K must be divisible by the selected format's block size\n");
      return -1;
    }
    const int mappedFormat = kernelFormat(formatId);
    if (mappedFormat < 0) {
      std::fprintf(stderr,
                   "error: wrap_kquant_matmul: unsupported format_id=%lld\n",
                   static_cast<long long>(formatId));
      return -1;
    }

    void *stream = hipdnn_ep_state_get_stream(state);
    if (!stream) {
      std::fprintf(stderr, "error: wrap_kquant_matmul: null HIP stream\n");
      return -1;
    }
    void *q8Scratch = nullptr;
    size_t q8DataBytes = 0;
    size_t packedWeightBytes = 0;
    size_t outputBytes = 0;
    if (!getMatmulBufferBytes(M, N, K, batchCount, formatId, q8DataBytes,
                              packedWeightBytes, outputBytes)) {
      std::fprintf(stderr,
                   "error: wrap_kquant_matmul: Q8_1 scratch size overflow\n");
      return -1;
    }
    bool useMmq =
        hip_kquant_mmq_is_supported(M, N, K, batchCount, mappedFormat);
    // Products that read partial sums go through standard Q8_1 blocks; the
    // others quantize straight into the MMQ layout.
    const bool mmqFromQ8 = useMmq && hip_kquant_mmq_reads_q8_1(mappedFormat);
    if (useMmq && !mmqFromQ8 &&
        reinterpret_cast<uintptr_t>(activation) %
                HIP_KQUANT_MMQ_F32_ALIGNMENT !=
            0) {
      // The direct MMQ quantizer loads float4 values. Preserve the general
      // wrapper contract by falling back when an otherwise valid F32 input does
      // not satisfy that fast-path alignment.
      useMmq = false;
    }
    size_t q8ScratchBytes = q8DataBytes;
    if (useMmq && !mmqFromQ8) {
      if (!getMmqWorkspaceBytes(q8DataBytes, q8ScratchBytes)) {
        std::fprintf(stderr, "error: wrap_kquant_matmul: MMQ scratch size "
                             "overflow\n");
        return -1;
      }
    }
    // A successful ensure guarantees at least the requested size. When the MMQ
    // layout's larger scratch cannot be had, fall back to plain Q8_1 blocks.
    if (hipdnn_ep_state_ensure_matmul_dp4a_scratch(state, q8ScratchBytes) !=
        0) {
      if (!useMmq || q8ScratchBytes == q8DataBytes ||
          hipdnn_ep_state_ensure_matmul_dp4a_scratch(state, q8DataBytes) != 0) {
        std::fprintf(
            stderr,
            "error: wrap_kquant_matmul: cannot allocate Q8_1 scratch\n");
        return -1;
      }
      useMmq = false;
      q8ScratchBytes = q8DataBytes;
    }
    q8Scratch = hipdnn_ep_state_get_matmul_dp4a_scratch(state);
    if (!q8Scratch) {
      std::fprintf(
          stderr,
          "error: wrap_kquant_matmul: allocated Q8_1 scratch is null\n");
      return -1;
    }
    if (reinterpret_cast<uintptr_t>(q8Scratch) % HIP_Q8_1_BLOCK_ALIGNMENT !=
        0) {
      std::fprintf(stderr,
                   "error: wrap_kquant_matmul: Q8_1 scratch has invalid "
                   "alignment\n");
      return -1;
    }
    if (useMmq && mmqFromQ8) {
      size_t mmqWorkspaceBytes = 0;
      if (!getMmqWorkspaceBytes(q8DataBytes, mmqWorkspaceBytes)) {
        std::fprintf(stderr, "error: wrap_kquant_matmul: MMQ workspace size "
                             "overflow\n");
        return -1;
      }
      void *mmqWorkspace = getMmqWorkspace(
          state, mmqWorkspaceBytes, q8Scratch, q8DataBytes, packedWeights,
          packedWeightBytes, output, outputBytes);
      if (mmqWorkspace) {
        int status =
            hip_quantize_q8_1(stream, activation, q8Scratch, M, K, batchCount);
        if (status != 0)
          return status;
        return hip_kquant_mmq_from_q8_1(stream, q8Scratch, mmqWorkspace,
                                        packedWeights, output, M, N, K,
                                        batchCount, mappedFormat);
      }
    }
    if (useMmq && !mmqFromQ8) {
      return hip_kquant_mmq_f32(stream, activation, q8Scratch, packedWeights,
                                output, M, N, K, batchCount, mappedFormat);
    }
    return hip_kquant_matmul(stream, activation, packedWeights, output, M, N, K,
                             batchCount, mappedFormat, q8Scratch,
                             q8ScratchBytes);
  }());
}

namespace {

/// The checks the routed wrappers share; `name` for the message.
bool validRoutedCall(const char *name, RuntimeState *state, int64_t token_count,
                     int64_t activation_routes, int64_t selected_experts,
                     int64_t expert_count, int64_t N, int64_t K,
                     std::initializer_list<int64_t> formats) {
  int64_t rows = 0;
  bool valid =
      state && expert_count > 0 && N > 0 && K > 0 && activation_routes > 0 &&
      selected_experts > 0 && selected_experts % activation_routes == 0 &&
      hipdnn_ep::kquant::checkedMultiply(token_count, selected_experts, rows);
  for (int64_t format : formats) {
    int64_t blockElements = 0;
    valid = valid && kernelFormat(format) >= 0 &&
            hipdnn_ep::kquant::getKQuantBlockElements(format, blockElements) &&
            K % blockElements == 0;
  }
  if (!valid)
    std::fprintf(stderr,
                 "%s: dimensions must be positive, the routes a multiple of "
                 "the activation's, and K whole blocks of a K-quant\n",
                 name);
  return valid;
}

} // namespace

int wrap_kquant_mul_mat_id_q8_1(RuntimeState *state,
                                const void *quantized_activations,
                                const void *packed_weights,
                                const int32_t *expert_ids, float *output,
                                int64_t token_count, int64_t activation_routes,
                                int64_t selected_experts, int64_t expert_count,
                                int64_t N, int64_t K, int64_t format_id) {
  return flagFailure(state, [&]() -> int {
    if (!quantized_activations || !packed_weights || !expert_ids || !output ||
        !validRoutedCall("wrap_kquant_mul_mat_id_q8_1", state, token_count,
                         activation_routes, selected_experts, expert_count, N,
                         K, {format_id}))
      return -1;
    void *stream = hipdnn_ep_state_get_stream(state);
    void *flag = hipdnn_ep_state_get_error_flag_device_ptr(state);
    if (!stream || !flag)
      return -1;
    return hip_kquant_mul_mat_id_q8_1(
        stream, quantized_activations, packed_weights, expert_ids, output,
        token_count, activation_routes, selected_experts, expert_count, N, K,
        kernelFormat(format_id), flag);
  }());
}

int wrap_kquant_mul_mat_id_swiglu_q8_1(
    RuntimeState *state, const void *quantized_activations,
    const void *gate_weights, const void *up_weights, const int32_t *expert_ids,
    float *output, int64_t token_count, int64_t activation_routes,
    int64_t selected_experts, int64_t expert_count, int64_t N, int64_t K,
    int64_t gate_format_id, int64_t up_format_id) {
  return flagFailure(state, [&]() -> int {
    if (!quantized_activations || !gate_weights || !up_weights || !expert_ids ||
        !output ||
        !validRoutedCall("wrap_kquant_mul_mat_id_swiglu_q8_1", state,
                         token_count, activation_routes, selected_experts,
                         expert_count, N, K, {gate_format_id, up_format_id}))
      return -1;
    void *stream = hipdnn_ep_state_get_stream(state);
    void *flag = hipdnn_ep_state_get_error_flag_device_ptr(state);
    if (!stream || !flag)
      return -1;
    return hip_kquant_mul_mat_id_swiglu_q8_1(
        stream, quantized_activations, gate_weights, up_weights, expert_ids,
        output, token_count, activation_routes, selected_experts, expert_count,
        N, K, kernelFormat(gate_format_id), kernelFormat(up_format_id), flag);
  }());
}

int wrap_kquant_mul_mat_id_weighted_sum_q8_1(
    RuntimeState *state, const void *quantized_activations,
    const void *packed_weights, const int32_t *expert_ids,
    const float *route_weights, float *output, int64_t token_count,
    int64_t selected_experts, int64_t expert_count, int64_t N, int64_t K,
    int64_t format_id) {
  return flagFailure(state, [&]() -> int {
    if (!quantized_activations || !packed_weights || !expert_ids ||
        !route_weights || !output ||
        !validRoutedCall("wrap_kquant_mul_mat_id_weighted_sum_q8_1", state,
                         token_count, selected_experts, selected_experts,
                         expert_count, N, K, {format_id}))
      return -1;
    void *stream = hipdnn_ep_state_get_stream(state);
    void *flag = hipdnn_ep_state_get_error_flag_device_ptr(state);
    if (!stream || !flag)
      return -1;
    return hip_kquant_mul_mat_id_weighted_sum_q8_1(
        stream, quantized_activations, packed_weights, expert_ids,
        route_weights, output, token_count, selected_experts, expert_count, N,
        K, kernelFormat(format_id), flag);
  }());
}

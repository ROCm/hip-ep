/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Runtime wrappers of hip.quantize_q8_1, hip.skip_rms_norm_q8_1,
// hip.kquant_matmul, hip.kquant_matmul_q8_1, hip.kquant_swiglu_q8_1 and the
// routed hip.kquant_mul_mat_id_*: the operands' extents checked, scratch taken
// from the session, and the MMQ tile product chosen where it takes the shape.

#include "../hipdnn_ep_runtime.h"
#include "hip/kquant_abi.h"
#include "hip_custom_kernels.h"
#include "kquant_contract.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
  int64_t ignored = 0;
  return hipdnn_ep::kquant::getKQuantBlockElements(formatId, ignored)
             ? static_cast<int>(formatId)
             : -1;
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

bool getMmqWorkspaceBytes(int64_t rows, int64_t N, int64_t K, int format,
                          size_t &workspaceBytes) {
  workspaceBytes = hip_kquant_mmq_scratch_bytes(rows, N, K, format);
  return workspaceBytes != 0;
}

/// The MMQ scratch parts of one activation share: the most any part takes,
/// a narrower part being split over K into more sums than a wider one.
bool getPartsMmqWorkspaceBytes(int64_t rows, const int64_t *Ns, int64_t parts,
                               int64_t K, int format, size_t &workspaceBytes) {
  workspaceBytes = 0;
  for (int64_t p = 0; p < parts; ++p) {
    size_t partBytes = 0;
    if (!getMmqWorkspaceBytes(rows, Ns[p], K, format, partBytes))
      return false;
    workspaceBytes = std::max(workspaceBytes, partBytes);
  }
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
                       int64_t batchCount, float inputScale,
                       int64_t inputActivation, const float *gate,
                       int64_t gateActivation) {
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
    if (gate || inputActivation != 0 || inputScale != 1.0f)
      return hip_quantize_q8_1_prologue(stream, activation, quantizedActivation,
                                        M, K, batchCount, inputScale,
                                        static_cast<int>(inputActivation), gate,
                                        static_cast<int>(gateActivation));
    return hip_quantize_q8_1(stream, activation, quantizedActivation, M, K,
                             batchCount);
  }());
}

int wrap_quantize_q8_1_row_scaled(RuntimeState *state, const float *activation,
                                  void *quantizedActivation, float *scales,
                                  int64_t rows, int64_t K, float amaxScale,
                                  float logScale, float exponentMin,
                                  float exponentMax, float expScale,
                                  const float *multipliers) {
  return flagFailure(state, [&]() -> int {
    if (!state || !activation || !quantizedActivation || !scales) {
      std::fprintf(stderr, "error: wrap_quantize_q8_1_row_scaled: null "
                           "required argument\n");
      return -1;
    }
    if (!hasPositiveRows(rows, 1) || K <= 0 ||
        K % HIP_Q8_1_BLOCK_ELEMENTS != 0) {
      std::fprintf(stderr,
                   "error: wrap_quantize_q8_1_row_scaled: dimensions must be "
                   "positive and K must be divisible by 32\n");
      return -1;
    }
    if (!hipdnn_ep::kquant::hasQ8Alignment(quantizedActivation)) {
      std::fprintf(stderr, "error: wrap_quantize_q8_1_row_scaled: output has "
                           "invalid alignment\n");
      return -1;
    }
    void *stream = hipdnn_ep_state_get_stream(state);
    if (!stream) {
      std::fprintf(stderr,
                   "error: wrap_quantize_q8_1_row_scaled: null HIP stream\n");
      return -1;
    }
    return hip_quantize_q8_1_row_scaled(
        stream, activation, quantizedActivation, scales, rows, K, amaxScale,
        logScale, exponentMin, exponentMax, expScale, multipliers);
  }());
}

int wrap_rms_norm_q8_1(RuntimeState *state, const float *input,
                       const float *gamma, void *quantizedActivation, int64_t M,
                       int64_t batchCount, int64_t K, int64_t groupWidth,
                       int64_t gammaElements, int64_t inputElements,
                       float epsilon, const float *gate) {
  return flagFailure(state, [&]() -> int {
    if (!state || !input || !gamma || !quantizedActivation) {
      std::fprintf(stderr,
                   "error: wrap_rms_norm_q8_1: null required argument\n");
      return -1;
    }
    int64_t rows = 0;
    if (!hasPositiveRows(M, batchCount) ||
        __builtin_mul_overflow(M, batchCount, &rows) || K <= 0 ||
        inputElements / K != rows || inputElements % K != 0 ||
        (gammaElements != groupWidth && gammaElements != K)) {
      std::fprintf(stderr, "error: wrap_rms_norm_q8_1: inconsistent "
                           "dimensions\n");
      return -1;
    }
    if (!hipdnn_ep::kquant::hasQ8Alignment(quantizedActivation)) {
      std::fprintf(stderr,
                   "error: wrap_rms_norm_q8_1: output has invalid alignment\n");
      return -1;
    }
    void *stream = hipdnn_ep_state_get_stream(state);
    if (!stream) {
      std::fprintf(stderr, "error: wrap_rms_norm_q8_1: null HIP stream\n");
      return -1;
    }
    return hip_rms_norm_q8_1(stream, input, gate, gamma, gammaElements,
                             quantizedActivation, rows, K, groupWidth, epsilon);
  }());
}

int wrap_skip_rms_norm_q8_1(
    RuntimeState *state, const float *lhs, const float *rhs, const float *scale,
    float *residual, void *quantizedActivation, int64_t lhsDim0,
    int64_t lhsDim1, int64_t lhsDim2, int64_t rhsDim0, int64_t rhsDim1,
    int64_t rhsDim2, int64_t scaleElements, int64_t residualDim0,
    int64_t residualDim1, int64_t residualDim2, int64_t quantizedDim0,
    int64_t quantizedDim1, int64_t quantizedDim2, int64_t K, float epsilon,
    float *normalized, const float *skipGamma, float skipEpsilon) {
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
                                  epsilon, normalized, skipGamma, skipEpsilon);
  }());
}

int wrap_row_program(RuntimeState *state, const void *const *rows,
                     const float *const *vectors, void *const *outputs,
                     const int32_t *code, int64_t row_inputs,
                     int64_t vector_count, int64_t output_count,
                     int64_t instructions, int64_t registers,
                     int64_t rows_count, int64_t K, int64_t half_rows) {
  void *stream = state ? hipdnn_ep_state_get_stream(state) : nullptr;
  return flagFailure(
      state, !stream
                 ? -1
                 : hip_row_program(stream, rows, static_cast<int>(row_inputs),
                                   static_cast<int>(half_rows), vectors,
                                   static_cast<int>(vector_count), outputs,
                                   static_cast<int>(output_count), code,
                                   static_cast<int>(instructions),
                                   static_cast<int>(registers), rows_count, K));
}

namespace {

/// The zero counters a product quantizing its `rows` rows of N values as it
/// writes them keeps, or null.
unsigned *q8BlockCounters(RuntimeState *state, int64_t rows, int64_t N) {
  return hipdnn_ep_state_get_q8_block_counters(
      state, static_cast<size_t>(rows * (N / HIP_Q8_1_BLOCK_ELEMENTS)));
}

/// A product's Q8_1 copy of its F32 output `rows` x N, when it has one that
/// its kernel did not make as it wrote (`quantized`): quantized after.
int quantizeAfter(RuntimeState *state, int status, bool quantized,
                  const float *output, void *quantizedOutput, int64_t rows,
                  int64_t N, int64_t activation) {
  if (status != 0 || !quantizedOutput || quantized)
    return status;
  void *stream = hipdnn_ep_state_get_stream(state);
  if (!stream)
    return -1;
  return activation == 0
             ? hip_quantize_q8_1(stream, output, quantizedOutput, rows, N, 1)
             : hip_quantize_q8_1_prologue(
                   stream, output, quantizedOutput, rows, N, 1, 1.0f,
                   static_cast<int>(activation), nullptr, 0);
}

} // namespace

int wrap_kquant_matmul_q8_1(RuntimeState *state,
                            const void *quantizedActivation,
                            const void *packedWeights, float *output, int64_t M,
                            int64_t N, int64_t K, int64_t batchCount,
                            int64_t formatId, void *quantizedOutput,
                            int64_t outputActivation, int64_t quantizedRows,
                            const float *values, int64_t valuesRows) {
  // A prompt's rows: its quantized output left to its readers' F32 values,
  // and its own activation read from its F32 values when it has them.
  if (quantizedRows > 0 && M * batchCount > quantizedRows)
    quantizedOutput = nullptr;
  if (values && M * batchCount > valuesRows)
    return wrap_kquant_matmul(state, values, packedWeights, output, M, N, K,
                              batchCount, formatId) != 0
               ? -1
               : quantizeAfter(state, 0, false, output, quantizedOutput,
                               M * batchCount, N, outputActivation);
  bool quantized = false;
  const int status = [&]() -> int {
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
          !getMmqWorkspaceBytes(M * batchCount, N, K, mappedFormat,
                                mmqWorkspaceBytes)) {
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
    if (quantizedOutput) {
      unsigned *counters = q8BlockCounters(state, M * batchCount, N);
      if (!counters)
        return -1;
      quantized = true;
      return hip_kquant_matmul_q8_1_q8out(
          stream, quantizedActivation, packedWeights, output, M, N, K,
          batchCount, mappedFormat, quantizedOutput,
          static_cast<int>(outputActivation), counters);
    }
    return hip_kquant_matmul_q8_1(stream, quantizedActivation, packedWeights,
                                  output, M, N, K, batchCount, mappedFormat);
  }();
  return flagFailure(state, quantizeAfter(state, status, quantized, output,
                                          quantizedOutput, M * batchCount, N,
                                          outputActivation));
}

int wrap_kquant_matmul_q8_1_parts(
    RuntimeState *state, const void *quantized_activation, const void *weights0,
    const void *weights1, const void *weights2, const void *weights3,
    float *output0, float *output1, float *output2, float *output3, int64_t M,
    int64_t K, int64_t batch_count, int64_t format_id, int64_t parts,
    int64_t N0, int64_t N1, int64_t N2, int64_t N3) {
  const void *weights[HIP_KQUANT_MAX_PARTS] = {weights0, weights1, weights2,
                                               weights3};
  float *outputs[HIP_KQUANT_MAX_PARTS] = {output0, output1, output2, output3};
  const int64_t Ns[HIP_KQUANT_MAX_PARTS] = {N0, N1, N2, N3};
  if (parts < 1 || parts > HIP_KQUANT_MAX_PARTS) {
    std::fprintf(stderr, "error: wrap_kquant_matmul_q8_1_parts: %lld parts\n",
                 static_cast<long long>(parts));
    return flagFailure(state, -1);
  }
  // Up to eight rows: one launch. More: MMQ, or each part as its own
  // product.
  constexpr int64_t kMaxPartsRows = 8;
  if (M <= kMaxPartsRows && batch_count == 1) {
    const int mappedFormat = kernelFormat(format_id);
    void *stream = state ? hipdnn_ep_state_get_stream(state) : nullptr;
    return flagFailure(state, mappedFormat < 0 || !stream
                                  ? -1
                                  : hip_kquant_matmul_q8_1_parts(
                                        stream, quantized_activation, weights,
                                        outputs, Ns, static_cast<int>(parts), M,
                                        K, mappedFormat));
  }
  // A prompt's parts in MMQ over the activation packed once, where MMQ takes
  // them all.
  if (batch_count == 1 && state && quantized_activation) {
    const int mappedFormat = kernelFormat(format_id);
    void *stream = hipdnn_ep_state_get_stream(state);
    bool mmq = mappedFormat >= 0 && stream;
    for (int64_t p = 0; p < parts && mmq; ++p)
      mmq = weights[p] && outputs[p] &&
            hip_kquant_mmq_is_supported(M, Ns[p], K, 1, mappedFormat);
    size_t q8Bytes = 0, weightBytes = 0, outputBytes = 0, workspaceBytes = 0;
    void *workspace = nullptr;
    if (mmq &&
        getMatmulBufferBytes(M, Ns[0], K, 1, format_id, q8Bytes, weightBytes,
                             outputBytes) &&
        getPartsMmqWorkspaceBytes(M, Ns, parts, K, mappedFormat,
                                  workspaceBytes))
      workspace =
          getMmqWorkspace(state, workspaceBytes, quantized_activation, q8Bytes,
                          weights[0], weightBytes, outputs[0], outputBytes);
    for (int64_t p = 1; p < parts && workspace; ++p) {
      size_t partWeightBytes = 0, partOutputBytes = 0, ignored = 0;
      if (!getMatmulBufferBytes(M, Ns[p], K, 1, format_id, ignored,
                                partWeightBytes, partOutputBytes) ||
          hipdnn_ep::kquant::rangesOverlap(workspace, workspaceBytes,
                                           weights[p], partWeightBytes) ||
          hipdnn_ep::kquant::rangesOverlap(workspace, workspaceBytes,
                                           outputs[p], partOutputBytes))
        workspace = nullptr;
    }
    if (workspace &&
        hip_kquant_mmq_parts_from_q8_1(
            stream, quantized_activation, workspace, weights, outputs, Ns,
            static_cast<int>(parts), M, K, mappedFormat) == 0)
      return 0;
  }
  for (int64_t p = 0; p < parts; ++p)
    if (int status = wrap_kquant_matmul_q8_1(
            state, quantized_activation, weights[p], outputs[p], M, Ns[p], K,
            batch_count, format_id, /*quantizedOutput=*/nullptr, 0, 0,
            /*values=*/nullptr, 0))
      return status;
  return 0;
}

int wrap_kquant_swiglu_q8_1(RuntimeState *state,
                            const void *quantizedActivation,
                            const void *gateWeights, const void *upWeights,
                            float *output, int64_t q8Dim0, int64_t q8Dim1,
                            int64_t q8Dim2, int64_t gateWeightBytes,
                            int64_t upWeightBytes, int64_t outputDim0,
                            int64_t outputDim1, int64_t outputDim2, int64_t K,
                            int64_t N, int64_t gateFormatId, int64_t upFormatId,
                            int64_t activation, void *quantizedOutput,
                            int64_t outputActivation, int64_t quantizedRows) {
  (void)outputActivation; // A GLU's output is quantized as it is.
  bool quantized = false;
  const int64_t rows = outputDim0 * outputDim1 * outputDim2;
  if (quantizedRows > 0 && rows > quantizedRows)
    quantizedOutput = nullptr;
  const int status = [&]() -> int {
    if (!state || !quantizedActivation || !gateWeights || !upWeights ||
        !output) {
      std::fprintf(stderr,
                   "error: wrap_kquant_swiglu_q8_1: null required argument\n");
      return -1;
    }
    if (activation != HIP_KQUANT_GLU_SILU &&
        activation != HIP_KQUANT_GLU_GELU_TANH) {
      std::fprintf(stderr, "wrap_kquant_swiglu_q8_1: unknown activation %lld\n",
                   static_cast<long long>(activation));
      return -1;
    }
    if (!hipdnn_ep::kquant::isKQuantSwiGluFormatPair(gateFormatId,
                                                     upFormatId)) {
      std::fprintf(
          stderr,
          "error: wrap_kquant_swiglu_q8_1: no fused kernel for formats "
          "%lld and %lld\n",
          static_cast<long long>(gateFormatId),
          static_cast<long long>(upFormatId));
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
      if (!getMmqWorkspaceBytes(layout.M * layout.batchCount, N, K,
                                mappedGateFormat, mmqWorkspaceBytes)) {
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
        // Both projections in one pass, the activation in its epilogue.
        if (hip_kquant_mmq_glu_is_supported(layout.M, N, K, layout.batchCount,
                                            mappedGateFormat))
          return hip_kquant_mmq_glu_from_q8_1(
              stream, quantizedActivation, mmqWorkspace, gateWeights, upWeights,
              output, layout.M, N, K, layout.batchCount, mappedGateFormat,
              static_cast<int>(activation));
        int status = hip_kquant_mmq_from_q8_1(
            stream, quantizedActivation, mmqWorkspace, gateWeights,
            static_cast<float *>(scratch), layout.M, N, K, layout.batchCount,
            mappedGateFormat);
        if (status != 0)
          return status;
        // The up product reuses the packed activations, but for a tail past
        // K's whole 256-value steps, which reads the Q8_1 rows again.
        status =
            K % 256 == 0
                ? hip_kquant_mmq_packed_q8_1(stream, mmqWorkspace, upWeights,
                                             output, layout.M, N, K,
                                             layout.batchCount, mappedUpFormat)
                : hip_kquant_mmq_from_q8_1(stream, quantizedActivation,
                                           mmqWorkspace, upWeights, output,
                                           layout.M, N, K, layout.batchCount,
                                           mappedUpFormat);
        if (status != 0)
          return status;
        return hip_kquant_glu_f32(stream, static_cast<const float *>(scratch),
                                  output, output, layout.outputElements,
                                  static_cast<int>(activation));
      }
    }
    if (quantizedOutput) {
      unsigned *counters = q8BlockCounters(state, rows, N);
      if (!counters)
        return -1;
      quantized = true;
      return hip_kquant_swiglu_q8_1_q8out(
          stream, quantizedActivation, gateWeights, upWeights, output, layout.M,
          N, K, layout.batchCount, kernelFormat(gateFormatId),
          kernelFormat(upFormatId), static_cast<int>(activation), scratch,
          scratchBytes, quantizedOutput, counters);
    }
    return hip_kquant_swiglu_q8_1(
        stream, quantizedActivation, gateWeights, upWeights, output, layout.M,
        N, K, layout.batchCount, kernelFormat(gateFormatId),
        kernelFormat(upFormatId), static_cast<int>(activation), scratch,
        scratchBytes);
  }();
  return flagFailure(state, quantizeAfter(state, status, quantized, output,
                                          quantizedOutput, rows, N, 0));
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
    const bool mmqFromQ8 = useMmq && hip_kquant_mmq_reads_q8_1(K, mappedFormat);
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
      if (!getMmqWorkspaceBytes(M * batchCount, N, K, mappedFormat,
                                q8ScratchBytes)) {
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
      if (!getMmqWorkspaceBytes(M * batchCount, N, K, mappedFormat,
                                mmqWorkspaceBytes)) {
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

/// The bytes a routed product's operands span: its Q8_1 activations
/// [T, R, K], E packed [N, K] matrices of `format`, and `outputFloats`.
struct RoutedBytes {
  size_t q8 = 0;
  size_t weights = 0;
  size_t output = 0;
};

bool getRoutedBytes(int64_t tokenCount, int64_t activationRoutes,
                    int64_t expertCount, int64_t N, int64_t K, int64_t format,
                    int64_t outputFloats, RoutedBytes &bytes) {
  int64_t blockElements = 0;
  int64_t blockBytes = 0;
  int64_t q8 = 0;
  int64_t weights = 0;
  int64_t output = 0;
  using hipdnn_ep::kquant::checkedMultiply;
  if (!hipdnn_ep::kquant::getKQuantBlockElements(format, blockElements) ||
      !hipdnn_ep::kquant::getKQuantBlockBytes(format, blockBytes) ||
      !checkedMultiply(tokenCount, activationRoutes, q8) ||
      !checkedMultiply(q8, K / HIP_Q8_1_BLOCK_ELEMENTS * HIP_Q8_1_BLOCK_SIZE,
                       q8) ||
      !checkedMultiply(expertCount, N, weights) ||
      !checkedMultiply(weights, K / blockElements * blockBytes, weights) ||
      !checkedMultiply(outputFloats, int64_t{sizeof(float)}, output))
    return false;
  bytes = {static_cast<size_t>(q8), static_cast<size_t>(weights),
           static_cast<size_t>(output)};
  return true;
}

/// The routed MMQ path's buffers: the session workspace for the sorted rows
/// and packed activations, and `scratchFloats` floats of F32 scratch, none
/// overlapping the live operands; false when it cannot have them.
bool getRoutedMmqBuffers(RuntimeState *state, int64_t tokenCount,
                         int64_t selectedExperts, int64_t expertCount,
                         int64_t K, const void *quantizedActivations,
                         const void *weights, const void *otherWeights,
                         const void *output, const RoutedBytes &bytes,
                         size_t scratchFloats, void *&workspace,
                         float *&scratch) {
  const size_t workspaceBytes = hip_kquant_mmq_moe_workspace_bytes(
      tokenCount, selectedExperts, expertCount, K);
  workspace =
      getMmqWorkspace(state, workspaceBytes, quantizedActivations, bytes.q8,
                      weights, bytes.weights, output, bytes.output);
  using hipdnn_ep::kquant::rangesOverlap;
  if (!workspace ||
      (otherWeights &&
       rangesOverlap(workspace, workspaceBytes, otherWeights, bytes.weights)))
    return false;
  scratch = nullptr;
  if (scratchFloats == 0)
    return true;
  const size_t scratchBytes = scratchFloats * sizeof(float);
  if (hipdnn_ep_state_ensure_matmul_dp4a_scratch(state, scratchBytes) != 0)
    return false;
  void *candidate = hipdnn_ep_state_get_matmul_dp4a_scratch(state);
  if (!candidate || !hipdnn_ep::kquant::hasF32Alignment(candidate) ||
      rangesOverlap(candidate, scratchBytes, workspace, workspaceBytes) ||
      rangesOverlap(candidate, scratchBytes, quantizedActivations, bytes.q8) ||
      rangesOverlap(candidate, scratchBytes, output, bytes.output))
    return false;
  scratch = static_cast<float *>(candidate);
  return true;
}

} // namespace

int wrap_kquant_mul_mat_id_q8_1(
    RuntimeState *state, const void *quantized_activations,
    const void *packed_weights, const int32_t *expert_ids, float *output,
    int64_t token_count, int64_t activation_routes, int64_t selected_experts,
    int64_t expert_count, int64_t N, int64_t K, int64_t format_id,
    const void *bias, void *quantized_output, int64_t output_activation,
    int64_t quantized_rows) {
  if (quantized_rows > 0 && token_count * selected_experts > quantized_rows)
    quantized_output = nullptr;
  bool quantized = false;
  const int status = [&]() -> int {
    if (!quantized_activations || !packed_weights || !expert_ids || !output ||
        !validRoutedCall("wrap_kquant_mul_mat_id_q8_1", state, token_count,
                         activation_routes, selected_experts, expert_count, N,
                         K, {format_id}))
      return -1;
    void *stream = hipdnn_ep_state_get_stream(state);
    void *flag = hipdnn_ep_state_get_error_flag_device_ptr(state);
    if (!stream || !flag)
      return -1;
    const int format = kernelFormat(format_id);
    RoutedBytes bytes;
    void *workspace = nullptr;
    float *scratch = nullptr;
    if (hip_kquant_mmq_moe_is_supported(token_count, selected_experts,
                                        expert_count, N, K, format) &&
        getRoutedBytes(token_count, activation_routes, expert_count, N, K,
                       format_id, token_count * selected_experts * N, bytes) &&
        getRoutedMmqBuffers(state, token_count, selected_experts, expert_count,
                            K, quantized_activations, packed_weights, nullptr,
                            output, bytes, 0, workspace, scratch)) {
      const int status = hip_kquant_mmq_moe_prepare(
          stream, quantized_activations, expert_ids, token_count,
          activation_routes, selected_experts, expert_count, K, format,
          workspace, flag);
      if (status != 0)
        return status;
      const int matmulStatus = hip_kquant_mmq_moe_matmul(
          stream, workspace, quantized_activations, packed_weights, output,
          token_count, selected_experts, expert_count, N, K, format);
      if (matmulStatus != 0 || !bias)
        return matmulStatus;
      return hip_kquant_moe_bias_f32(
          stream, output, expert_ids, static_cast<const float *>(bias),
          token_count * selected_experts, N, expert_count, flag);
    }
    if (quantized_output) {
      unsigned *counters =
          q8BlockCounters(state, token_count * selected_experts, N);
      if (!counters)
        return -1;
      quantized = true;
      return hip_kquant_mul_mat_id_q8_1_q8out(
          stream, quantized_activations, packed_weights, expert_ids,
          static_cast<const float *>(bias), output, token_count,
          activation_routes, selected_experts, expert_count, N, K, format, flag,
          quantized_output, static_cast<int>(output_activation), counters);
    }
    return hip_kquant_mul_mat_id_q8_1(
        stream, quantized_activations, packed_weights, expert_ids,
        static_cast<const float *>(bias), output, token_count,
        activation_routes, selected_experts, expert_count, N, K, format, flag);
  }();
  return flagFailure(state, quantizeAfter(state, status, quantized, output,
                                          quantized_output,
                                          token_count * selected_experts, N,
                                          output_activation));
}

int wrap_kquant_mul_mat_id_swiglu_q8_1(
    RuntimeState *state, const void *quantized_activations,
    const void *gate_weights, const void *up_weights, const int32_t *expert_ids,
    float *output, int64_t token_count, int64_t activation_routes,
    int64_t selected_experts, int64_t expert_count, int64_t N, int64_t K,
    int64_t gate_format_id, int64_t up_format_id, const void *gate_bias,
    const void *up_bias, float alpha, float beta, float limit,
    void *quantized_output, int64_t output_activation, int64_t quantized_rows,
    int64_t gelu, int64_t expert_rows, int64_t gate_row_offset,
    int64_t up_row_offset) {
  (void)output_activation; // A GLU's output is quantized as it is.
  if (quantized_rows > 0 && token_count * selected_experts > quantized_rows)
    quantized_output = nullptr;
  // A fused gate-up weight: each expert's matrix of expert_rows rows.
  const bool fused = expert_rows != 0;
  const int64_t matrixRows = fused ? expert_rows : N;
  bool quantized = false;
  const int status = [&]() -> int {
    if (!quantized_activations || !gate_weights || !up_weights || !expert_ids ||
        !output ||
        !validRoutedCall("wrap_kquant_mul_mat_id_swiglu_q8_1", state,
                         token_count, activation_routes, selected_experts,
                         expert_count, matrixRows, K,
                         {gate_format_id, up_format_id}))
      return -1;
    void *stream = hipdnn_ep_state_get_stream(state);
    void *flag = hipdnn_ep_state_get_error_flag_device_ptr(state);
    if (!stream || !flag)
      return -1;
    const int gateFormat = kernelFormat(gate_format_id);
    const int upFormat = kernelFormat(up_format_id);
    const int64_t rows = token_count * selected_experts;
    const int64_t outputFloats = rows * N;
    RoutedBytes bytes;
    void *workspace = nullptr;
    float *scratch = nullptr;
    // A prompt: MMQ. Gate and up of one format share the prepared
    // activations; a fused weight's product is made whole, then its halves
    // gated.
    if (gateFormat == upFormat &&
        hip_kquant_mmq_moe_is_supported(token_count, selected_experts,
                                        expert_count, matrixRows, K,
                                        gateFormat) &&
        getRoutedBytes(token_count, activation_routes, expert_count, matrixRows,
                       K, std::max(gate_format_id, up_format_id), outputFloats,
                       bytes) &&
        getRoutedMmqBuffers(state, token_count, selected_experts, expert_count,
                            K, quantized_activations, gate_weights,
                            fused ? nullptr : up_weights, output, bytes,
                            static_cast<size_t>(rows * matrixRows), workspace,
                            scratch)) {
      int status = hip_kquant_mmq_moe_prepare(
          stream, quantized_activations, expert_ids, token_count,
          activation_routes, selected_experts, expert_count, K, gateFormat,
          workspace, flag);
      if (fused) {
        if (status == 0)
          status = hip_kquant_mmq_moe_matmul(
              stream, workspace, quantized_activations, gate_weights, scratch,
              token_count, selected_experts, expert_count, matrixRows, K,
              gateFormat);
        return status != 0 ? status
                           : hip_kquant_moe_glu_fused_f32(
                                 stream, scratch, output, expert_ids, rows, N,
                                 expert_count, expert_rows, gate_row_offset,
                                 up_row_offset, static_cast<int>(gelu), alpha,
                                 beta, limit, flag);
      }
      if (status != 0)
        return status;
      // A plain GLU: both products and the GLU in one pass, where a tile
      // takes them.
      if (!gate_bias && !up_bias &&
          (gelu || (alpha == 1.0f && beta == 0.0f && limit == 0.0f)) &&
          hip_kquant_mmq_moe_glu(
              stream, workspace, gate_weights, up_weights, output, token_count,
              selected_experts, expert_count, N, K, gateFormat,
              gelu ? HIP_KQUANT_GLU_GELU_TANH : HIP_KQUANT_GLU_SILU) == 0)
        return 0;
      status = hip_kquant_mmq_moe_matmul(
          stream, workspace, quantized_activations, gate_weights, scratch,
          token_count, selected_experts, expert_count, N, K, gateFormat);
      if (status == 0)
        status = hip_kquant_mmq_moe_matmul(
            stream, workspace, quantized_activations, up_weights, output,
            token_count, selected_experts, expert_count, N, K, upFormat);
      if (status != 0)
        return status;
      if (!gelu && !gate_bias && !up_bias && alpha == 1.0f && beta == 0.0f &&
          limit == 0.0f)
        return hip_swiglu(stream, scratch, output, output, outputFloats,
                          HIP_DTYPE_FLOAT32);
      if (gelu && !gate_bias && !up_bias)
        return hip_kquant_glu_f32(stream, scratch, output, output, outputFloats,
                                  HIP_KQUANT_GLU_GELU_TANH);
      return hip_kquant_moe_glu_f32(stream, scratch, output, output, expert_ids,
                                    static_cast<const float *>(gate_bias),
                                    static_cast<const float *>(up_bias), rows,
                                    N, expert_count, alpha, beta, limit, flag);
    }
    unsigned *counters = nullptr;
    if (quantized_output) {
      counters = q8BlockCounters(state, rows, N);
      if (!counters)
        return -1;
      quantized = true;
    }
    return hip_kquant_mul_mat_id_glu_q8_1(
        stream, quantized_activations, gate_weights, up_weights, expert_ids,
        output, token_count, activation_routes, selected_experts, expert_count,
        N, K, gateFormat, upFormat, static_cast<const float *>(gate_bias),
        static_cast<const float *>(up_bias), alpha, beta, limit,
        static_cast<int>(gelu), expert_rows, gate_row_offset, up_row_offset,
        flag, quantized ? quantized_output : nullptr, counters);
  }();
  return flagFailure(
      state, quantizeAfter(state, status, quantized, output, quantized_output,
                           token_count * selected_experts, N, 0));
}

int wrap_prefetch(RuntimeState *state, const void *data, int64_t bytes,
                  int64_t limit, int64_t competing_bytes, int64_t rows) {
  // HIPDNN_EP_PREFETCH_SCALE scales every budget (0: no prefetches).
  static const double scale = [] {
    if (const char *value = std::getenv("HIPDNN_EP_PREFETCH_SCALE"))
      return std::atof(value);
#ifdef _WIN32
    return 0.0;
#else
    return 1.0;
#endif
  }();
  // Attention streaming more than the last-level cache holds would evict
  // what this reads before the projection reads it.
  constexpr int64_t kMaxCompetingBytes = int64_t{16} << 20;
  // A prompt's work in between keeps the device busy.
  constexpr int64_t kMaxRows = 4;
  if (!state || !data || scale <= 0.0 || bytes <= 0 ||
      competing_bytes > kMaxCompetingBytes || rows > kMaxRows)
    return 0;
  const int64_t scaled = std::min<int64_t>(
      limit, static_cast<int64_t>(static_cast<double>(bytes) * scale));
  // A prefetch only speeds what follows: its failure is not the run's.
  (void)hipdnn_ep_state_prefetch(state, data, static_cast<size_t>(scaled));
  return 0;
}

int wrap_kquant_mul_mat_id_weighted_sum_q8_1(
    RuntimeState *state, const void *quantized_activations,
    const void *packed_weights, const int32_t *expert_ids,
    const float *route_weights, float *output, int64_t token_count,
    int64_t selected_experts, int64_t expert_count, int64_t N, int64_t K,
    int64_t format_id, const void *bias, const float *addend,
    const float *addend_gate, const void *shared_activation,
    const void *shared_weights, int64_t shared_K, int64_t shared_format_id,
    const float *expert_scale) {
  return flagFailure(state, [&]() -> int {
    if (!quantized_activations || !packed_weights || !expert_ids ||
        !route_weights || !output ||
        (addend_gate && !addend && !shared_activation) ||
        !validRoutedCall("wrap_kquant_mul_mat_id_weighted_sum_q8_1", state,
                         token_count, selected_experts, selected_experts,
                         expert_count, N, K, {format_id}))
      return -1;
    void *stream = hipdnn_ep_state_get_stream(state);
    void *flag = hipdnn_ep_state_get_error_flag_device_ptr(state);
    if (!stream || !flag)
      return -1;
    const int format = kernelFormat(format_id);
    const int64_t projectedFloats = token_count * selected_experts * N;
    RoutedBytes bytes;
    // A shared expert's down projection: made by the decode kernel when its
    // weights are Q8_0, else made into the output first and added from
    // there (each element read before it is written).
    const bool mmq = hip_kquant_mmq_moe_is_supported(
        token_count, selected_experts, expert_count, N, K, format);
    const bool sharedQ8 = shared_activation && kernelFormat(shared_format_id) ==
                                                   HIP_KQUANT_FORMAT_Q8_0;
    // A few tokens: the routes expert by expert into F32 scratch, then their
    // weighted sum - but up to eight tokens with a Q8_0 shared expert, whose
    // down projection the per-route kernel makes in the same pass.
    constexpr int64_t kMaxTokensFusingShared = 8;
    float *rowsScratch = nullptr;
    if (!mmq &&
        hip_kquant_mul_mat_id_rows_is_supported(token_count, selected_experts,
                                                expert_count) &&
        !(sharedQ8 && token_count <= kMaxTokensFusingShared) &&
        getRoutedBytes(token_count, selected_experts, expert_count, N, K,
                       format_id, token_count * N, bytes)) {
      const size_t scratchBytes =
          static_cast<size_t>(projectedFloats) * sizeof(float);
      void *candidate =
          hipdnn_ep_state_ensure_matmul_dp4a_scratch(state, scratchBytes) == 0
              ? hipdnn_ep_state_get_matmul_dp4a_scratch(state)
              : nullptr;
      using hipdnn_ep::kquant::rangesOverlap;
      if (candidate && hipdnn_ep::kquant::hasF32Alignment(candidate) &&
          !rangesOverlap(candidate, scratchBytes, quantized_activations,
                         bytes.q8) &&
          !rangesOverlap(candidate, scratchBytes, output, bytes.output) &&
          !rangesOverlap(candidate, scratchBytes, packed_weights,
                         bytes.weights))
        rowsScratch = static_cast<float *>(candidate);
    }
    const bool sharedInKernel = sharedQ8 && !mmq && !rowsScratch;
    if (shared_activation && !sharedInKernel) {
      if (int status = wrap_kquant_matmul_q8_1(
              state, shared_activation, shared_weights, output, token_count, N,
              shared_K, 1, shared_format_id, /*quantizedOutput=*/nullptr, 0, 0,
              /*values=*/nullptr, 0))
        return status;
      addend = output;
    }
    if (rowsScratch) {
      if (int status = hip_kquant_mul_mat_id_q8_1(
              stream, quantized_activations, packed_weights, expert_ids,
              /*bias=*/nullptr, rowsScratch, token_count, selected_experts,
              selected_experts, expert_count, N, K, format, flag))
        return status;
      return hip_kquant_moe_weighted_sum_f32(
          stream, rowsScratch, expert_ids, route_weights,
          static_cast<const float *>(bias), output, token_count,
          selected_experts, N, expert_count, flag, addend, addend_gate,
          expert_scale);
    }
    void *workspace = nullptr;
    float *scratch = nullptr;
    if (mmq &&
        getRoutedBytes(token_count, selected_experts, expert_count, N, K,
                       format_id, token_count * N, bytes) &&
        getRoutedMmqBuffers(state, token_count, selected_experts, expert_count,
                            K, quantized_activations, packed_weights, nullptr,
                            output, bytes, static_cast<size_t>(projectedFloats),
                            workspace, scratch)) {
      int status = hip_kquant_mmq_moe_prepare(
          stream, quantized_activations, expert_ids, token_count,
          selected_experts, selected_experts, expert_count, K, format,
          workspace, flag);
      if (status == 0)
        status = hip_kquant_mmq_moe_matmul(
            stream, workspace, quantized_activations, packed_weights, scratch,
            token_count, selected_experts, expert_count, N, K, format);
      if (status != 0)
        return status;
      return hip_kquant_moe_weighted_sum_f32(
          stream, scratch, expert_ids, route_weights,
          static_cast<const float *>(bias), output, token_count,
          selected_experts, N, expert_count, flag, addend, addend_gate,
          expert_scale);
    }
    return hip_kquant_mul_mat_id_weighted_sum_q8_1(
        stream, quantized_activations, packed_weights, expert_ids,
        route_weights, static_cast<const float *>(bias), output, token_count,
        selected_experts, expert_count, N, K, format, flag,
        sharedInKernel ? nullptr : addend, addend_gate,
        sharedInKernel ? shared_activation : nullptr, shared_weights, shared_K,
        kernelFormat(shared_format_id), expert_scale);
  }());
}

int wrap_hyper_connection_pre_mix_q8_1(
    RuntimeState *state, const float *streams, const float *pre_mix,
    float *output, void *quantized, int64_t stream_num_elements,
    int64_t branches, int64_t hidden, int64_t feature_gate,
    int64_t gate_sigmoid, float reduction_scale) {
  return flagFailure(state, [&]() -> int {
    const int64_t span = branches * hidden;
    if (!state || !streams || !pre_mix || !output || !quantized ||
        branches <= 0 || hidden <= 0 || stream_num_elements < 0 ||
        stream_num_elements % span != 0 || hidden % HIP_Q8_1_BLOCK_ELEMENTS ||
        !hipdnn_ep::kquant::hasQ8Alignment(quantized)) {
      std::fprintf(stderr, "error: wrap_hyper_connection_pre_mix_q8_1: invalid "
                           "arguments\n");
      return -1;
    }
    void *stream = hipdnn_ep_state_get_stream(state);
    if (!stream)
      return -1;
    const int64_t rows = stream_num_elements / span;
    return hip_hyper_connection_pre_mix_q8_1(
        stream, streams, pre_mix, output, quantized, rows, branches, hidden,
        static_cast<int>(feature_gate), static_cast<int>(gate_sigmoid),
        reduction_scale, rows == 1);
  }());
}

int wrap_hyper_connection_post_mix_norm_q8_1(
    RuntimeState *state, const float *streams, const float *block_output,
    const float *gate, const float *stream_mix, const float *norm_scale,
    float *residual, float *normed, void *quantized,
    int64_t stream_num_elements, int64_t branches, int64_t hidden,
    int64_t feature_gate, int64_t gate_activation, float epsilon) {
  return flagFailure(state, [&]() -> int {
    const int64_t span = branches * hidden;
    if (!state || !streams || !block_output || !gate || !norm_scale ||
        !residual || !normed || !quantized || branches <= 0 || hidden <= 0 ||
        stream_num_elements < 0 || stream_num_elements % span != 0 ||
        hidden % HIP_Q8_1_BLOCK_ELEMENTS ||
        !hipdnn_ep::kquant::hasQ8Alignment(quantized)) {
      std::fprintf(stderr,
                   "error: wrap_hyper_connection_post_mix_norm_q8_1: invalid "
                   "arguments\n");
      return -1;
    }
    void *stream = hipdnn_ep_state_get_stream(state);
    if (!stream)
      return -1;
    const int64_t rows = stream_num_elements / span;
    return hip_hyper_connection_post_mix_norm_q8_1(
        stream, streams, block_output, gate, stream_mix, norm_scale, residual,
        normed, quantized, rows, branches, hidden,
        static_cast<int>(feature_gate), static_cast<int>(gate_activation),
        epsilon, rows == 1);
  }());
}

int wrap_dense_weight_matmul(RuntimeState *state, int32_t op_state_slot,
                             const void *A, const void *B, void *output,
                             int64_t M, int64_t N, int64_t K,
                             int64_t batch_count, int64_t b_batch_stride,
                             int64_t transA, int64_t transB, int64_t a_type,
                             int64_t b_type, int64_t constant_b) {
  return flagFailure(state, [&]() -> int {
    const bool f32 = b_type == HIPDNN_EP_DATATYPE_FLOAT;
    if (!state || !A || !B || !output || M < 0 || N <= 0 || K <= 0 ||
        batch_count < 0 || a_type != HIPDNN_EP_DATATYPE_FLOAT ||
        (!f32 && b_type != HIPDNN_EP_DATATYPE_HALF &&
         b_type != HIPDNN_EP_DATATYPE_BFLOAT16)) {
      std::fprintf(stderr,
                   "error: wrap_dense_weight_matmul: invalid arguments\n");
      return -1;
    }
    if (M == 0 || batch_count == 0)
      return 0;
    void *stream = hipdnn_ep_state_get_stream(state);
    if (!stream)
      return -1;
    const auto *input = static_cast<const float *>(A);
    auto *product = static_cast<float *>(output);
    const int format = f32                                 ? HIP_GGML_GEMV_F32
                       : b_type == HIPDNN_EP_DATATYPE_HALF ? HIP_GGML_GEMV_F16
                                                           : HIP_GGML_GEMV_BF16;
    // One matrix for every batch: the batches' rows are one run of rows.
    const bool oneMatrix = b_batch_stride == 0;
    // Rows of K by the matrix's rows [N, K], what the kernels below read.
    if (transA == 0 && transB != 0) {
      const int64_t rows = oneMatrix ? batch_count * M : M;
      const int64_t batches = oneMatrix ? 1 : batch_count;
      // A few rows (decode) read the weight once, as it is - a constant f32
      // one as its bf16 copy when that holds the same values, at half the
      // bytes.
      if (f32 && constant_b && oneMatrix &&
          hip_ggml_gemv_supported(input, B, rows, N, K, 1, HIP_GGML_GEMV_BF16))
        if (const void *narrowed = hipdnn_ep_matmul_narrowed_weight(
                state, op_state_slot, static_cast<const float *>(B), N * K,
                hip_ggml_narrow_exact))
          return hip_ggml_gemv(stream, input, narrowed, product, rows, N, K, 1,
                               HIP_GGML_GEMV_BF16);
      if (hip_ggml_gemv_supported(input, B, rows, N, K, batches, format))
        return hip_ggml_gemv(stream, input, B, product, rows, N, K, batches,
                             format);
      // More rows by a weight of a few outputs: the rows read in order, the
      // weight as it is.
      if (oneMatrix &&
          hip_ggml_narrow_matmul_supported(input, B, rows, N, K, format))
        return hip_ggml_narrow_matmul(stream, input, B, product, rows, N, K,
                                      format);
      // Many rows by an f16 weight (a vision encoder's projections): the rows
      // rounded to f16 and hipBLASLt's f16 product, as ggml-hip computes it,
      // rather than an f32 product by the weight widened. Each row is scaled
      // so that its product stays in f16's range.
      constexpr int64_t kHalfProductRows = 64;
      if (b_type == HIPDNN_EP_DATATYPE_HALF && oneMatrix &&
          rows >= kHalfProductRows) {
        const size_t inputBytes = static_cast<size_t>(rows * K) * 2;
        const size_t productBytes = static_cast<size_t>(rows * N) * 2;
        // The product's start aligned for hipBLASLt.
        const size_t productOffset = (inputBytes + 255) & ~size_t{255};
        const size_t scalesOffset =
            (productOffset + productBytes + 3) & ~size_t{3};
        if (hipdnn_ep_state_ensure_matmul_dp4a_scratch(
                state, scalesOffset + static_cast<size_t>(rows) * 4) != 0)
          return -1;
        auto *scratch =
            static_cast<char *>(hipdnn_ep_state_get_matmul_dp4a_scratch(state));
        if (!scratch)
          return -1;
        void *halfInput = scratch;
        void *halfProduct = scratch + productOffset;
        auto *scales = reinterpret_cast<float *>(scratch + scalesOffset);
        if (hip_ggml_half_rows(stream, input, halfInput, scales, rows, K) !=
                0 ||
            wrap_hipblasLtMatmul(state, op_state_slot, halfInput, B,
                                 halfProduct, rows, N, K, /*batch_count=*/1,
                                 HIPDNN_EP_DATATYPE_HALF, /*b_batch_stride=*/0,
                                 /*transA=*/0, /*transB=*/1) != 0)
          return -1;
        return hip_ggml_scale_rows(stream, halfProduct, scales, product, rows,
                                   N);
      }
    }
    // hipBLASLt's f32 product, as hip.matmul's own call makes it; a
    // half-precision weight - its matrices, one or one a batch - widened to
    // f32 into the scratch first.
    const void *matrix = B;
    if (!f32) {
      const int64_t elements = (oneMatrix ? 1 : batch_count) * N * K;
      if (hipdnn_ep_state_ensure_matmul_dp4a_scratch(
              state, static_cast<size_t>(elements) * sizeof(float)) != 0)
        return -1;
      void *widened = hipdnn_ep_state_get_matmul_dp4a_scratch(state);
      if (!widened || wrap_cast(state, const_cast<void *>(B), widened, elements,
                                b_type, HIPDNN_EP_DATATYPE_FLOAT) != 0)
        return -1;
      matrix = widened;
    }
    return wrap_hipblasLtMatmul(state, op_state_slot, A, matrix, output, M, N,
                                K, batch_count, HIPDNN_EP_DATATYPE_FLOAT,
                                b_batch_stride, transA, transB);
  }());
}

int wrap_kquant_get_rows(RuntimeState *state, const void *table,
                         const int32_t *indices, float *output,
                         int64_t index_count, int64_t row_count, int64_t width,
                         int64_t format_id) {
  return flagFailure(state, [&]() -> int {
    if (!state || !table || !indices || !output) {
      std::fprintf(stderr, "wrap_kquant_get_rows: null required argument\n");
      return -1;
    }
    const int format = kernelFormat(format_id);
    if (format < 0 || index_count < 0 || row_count <= 0 || width <= 0) {
      std::fprintf(stderr, "wrap_kquant_get_rows: invalid format or extents\n");
      return -1;
    }
    void *stream = hipdnn_ep_state_get_stream(state);
    void *flag = hipdnn_ep_state_get_error_flag_device_ptr(state);
    if (!stream || !flag)
      return -1;
    return hip_kquant_get_rows(stream, table, indices, output, index_count,
                               row_count, width, format,
                               static_cast<int *>(flag));
  }());
}

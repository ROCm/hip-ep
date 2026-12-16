/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "kquant_mmq_launch.h"

#include "hip/kquant_abi.h"
#include "hip_custom_kernels.h"

#include <atomic>
#include <cstddef>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

using kquant_mmq::ActivationBlock;
using kquant_mmq::kActivationBlockValues;
using kquant_mmq::MmqProblem;

namespace {

constexpr int kMaximumCachedDevices = 16;
// Up to eight rows go to MMVQ (hip_kquant_matmul_q8_1), as in llama.cpp.
constexpr int64_t kMinInputRows = 9;
// hip_kquant_mmq_parts_from_q8_1's parts, as hip_kquant_matmul_q8_1_parts'.
constexpr int kMaxMmqParts = 4;

static_assert(HIP_KQUANT_MMQ_PADDING_BYTES ==
              kquant_mmq::kMaxTileWidth * sizeof(ActivationBlock));
static_assert(alignof(float4) == HIP_KQUANT_MMQ_F32_ALIGNMENT);
static_assert(alignof(hip_q8_1_block_t) == HIP_Q8_1_BLOCK_ALIGNMENT);

std::atomic<int> deviceSupport[kMaximumCachedDevices]{};

bool currentDeviceSupportsMmq() {
#if HIP_KQUANT_MMQ_DEVICE_ENABLED
  int device = -1;
  if (hipGetDevice(&device) != hipSuccess || device < 0 ||
      device >= kMaximumCachedDevices)
    return false;
  int cached = deviceSupport[device].load(std::memory_order_acquire);
  if (cached != 0)
    return cached > 0;

  hipDeviceProp_t properties{};
  const bool supported =
      hipGetDeviceProperties(&properties, device) == hipSuccess &&
      properties.warpSize == 32 &&
      properties.sharedMemPerBlock >=
          kquant_mmq::sharedBytes(HIP_KQUANT_FORMAT_Q6_K, 128) &&
      std::strncmp(properties.gcnArchName, "gfx1151", 7) == 0 &&
      (properties.gcnArchName[7] == '\0' || properties.gcnArchName[7] == ':');
  deviceSupport[device].store(supported ? 1 : -1, std::memory_order_release);
  return supported;
#else
  // This slice has no MMQ device code (kquant_mmq_device.h).
  return false;
#endif
}

/// Whether MMQ runs a weight format: all but IQ1_M.
bool isMmqFormat(int formatId) {
  return kquant_mmq::tileThreads(formatId, 16) != 0;
}

/// Formats of 32-value blocks, whose rows may end in part of a 256-value step
/// (MMQ's last step then shifted back into the rows).
bool hasReductionTail(int formatId) {
  return kquant_mmq::blockValues(formatId) == HIP_KQUANT_SMALL_BLOCK_ELEMENTS;
}

/// The alignment MMQ's tile loads need of a format's blocks.
size_t blockAlignment(int formatId) {
  switch (formatId) {
#define HIP_KQUANT_MMQ_ALIGNMENT(NAME, name, id, values, bytes, alignment)     \
  case id:                                                                     \
    return alignment;
    HIP_KQUANT_FORMATS(HIP_KQUANT_MMQ_ALIGNMENT)
#undef HIP_KQUANT_MMQ_ALIGNMENT
  default:
    return 16;
  }
}

bool isWholeSteps(int64_t K) {
  return K % kquant_mmq::kReductionStep == 0;
}

/// Whether MMQ takes K for the format: whole 256-value steps, or for a
/// 32-value format at least one step and whole blocks, a last part of a step
/// shifted back into the rows.
bool reducesK(int64_t K, int formatId) {
  return K >= kquant_mmq::kReductionStep &&
         (isWholeSteps(K) ||
          (hasReductionTail(formatId) && K % HIP_Q8_1_BLOCK_ELEMENTS == 0));
}

/// The part of K MMQ reduces: its whole 256-value steps.
int64_t wholeSteps(int64_t K) {
  return K - K % kquant_mmq::kReductionStep;
}

/// The part of K MMQ reduces of a format's rows: all of a 32-value format's
/// (a last part of a 256-value step as mmqKernel shifts it), else whole
/// 256-value steps.
int64_t mmqValues(int64_t K, int formatId) {
  if (!hasReductionTail(formatId))
    return wholeSteps(K);
  return K;
}

/// The activation values MMQ's packed layout holds for rows of K values:
/// whole 128-value blocks (packMmqQ8_1Kernel's).
__host__ __device__ int64_t packedValues(int64_t K) {
  return (K + kActivationBlockValues - 1) / kActivationBlockValues *
         kActivationBlockValues;
}

int launchMmq(hipStream_t stream, int formatId, const MmqProblem &problem) {
  switch (formatId) {
  case HIP_KQUANT_FORMAT_Q4_K:
  case HIP_KQUANT_FORMAT_Q5_K:
  case HIP_KQUANT_FORMAT_Q6_K:
  case HIP_KQUANT_FORMAT_Q3_K:
  case HIP_KQUANT_FORMAT_Q2_K:
    return kquant_mmq::launchMmqKQuant(stream, formatId, problem);
  case HIP_KQUANT_FORMAT_Q8_0:
  case HIP_KQUANT_FORMAT_Q4_0:
  case HIP_KQUANT_FORMAT_Q4_1:
  case HIP_KQUANT_FORMAT_Q5_0:
  case HIP_KQUANT_FORMAT_Q5_1:
  case HIP_KQUANT_FORMAT_MXFP4:
    return kquant_mmq::launchMmqSmallBlock(stream, formatId, problem);
  default:
    return kquant_mmq::launchMmqIQuant(stream, formatId, problem);
  }
}

__device__ int loadWord(const void *address) {
  int value;
  __builtin_memcpy(&value, address, sizeof(value));
  return value;
}

__device__ float halfBitsToFloat(uint16_t bits) {
  __half_raw raw;
  raw.x = bits;
  return __half2float(__half(raw));
}

/// A dense product of one sample (whole 256-value steps, at least
/// kSplitMinK of them) split over K into as many parts as keep its tiles at
/// most kSplitTiles in all, each part at least kSplitMinSteps steps: a
/// product of few row and column tiles leaves most of the GPU idle over a
/// long reduction otherwise. 1: not split.
constexpr int kMaxSplits = 8;
constexpr int64_t kSplitTiles = 128;
constexpr int64_t kSplitMinK = 4096;
constexpr int64_t kSplitMinSteps = 4;

int splitsOf(int formatId, int64_t M, int64_t N, int64_t K) {
  if (K < kSplitMinK || !isWholeSteps(K) || !isMmqFormat(formatId) ||
      M > std::numeric_limits<int>::max() ||
      N > std::numeric_limits<int>::max() ||
      K > std::numeric_limits<int>::max())
    return 1;
  MmqProblem problem;
  problem.rows = static_cast<int>(N);
  problem.K = static_cast<int>(K);
  problem.rowLength = static_cast<int>(K);
  problem.columns = static_cast<int>(M);
  const int width = kquant_mmq::tileWidthOf(formatId, problem);
  if (width < 0)
    return 1;
  // (0 is the bounded tile's width.)
  const int J = width == 0 ? kquant_mmq::kBoundedTileWidth : width;
  const int I = kquant_mmq::tileRows(formatId, J);
  if (I <= 0)
    return 1;
  const int64_t tiles = ((N + I - 1) / I) * ((M + J - 1) / J);
  const int64_t steps = K / kquant_mmq::kReductionStep;
  int splits = 1;
  while (splits < kMaxSplits && tiles * splits * 2 <= kSplitTiles &&
         steps % (splits * 2) == 0 && steps / (splits * 2) >= kSplitMinSteps)
    splits *= 2;
  return splits;
}

/// Where a split product's parts' sums go in an MMQ scratch of `rows` rows
/// of K: past the packed activations and their padding.
int64_t splitSumsOffset(int64_t rows, int64_t K) {
  const int64_t bytes = rows * (packedValues(K) / kActivationBlockValues) *
                            int64_t{sizeof(ActivationBlock)} +
                        HIP_KQUANT_MMQ_PADDING_BYTES;
  return (bytes + 255) / 256 * 256;
}

/// Each output value: its split parts' sums [splits][count], in part order.
template <int V>
__global__ void sumSplitsKernel(const float *__restrict__ parts,
                                float *__restrict__ output, int64_t count,
                                int splits) {
  using Vector = float __attribute__((ext_vector_type(V)));
  const int64_t i =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * V;
  if (i >= count)
    return;
  Vector sum = *reinterpret_cast<const Vector *>(parts + i);
  for (int part = 1; part < splits; ++part)
    sum += *reinterpret_cast<const Vector *>(parts + part * count + i);
  *reinterpret_cast<Vector *>(output + i) = sum;
}

/// A dense product over K's packed values of rows `rowLength` long:
/// one channel, weights shared across samples. With `inScratch` the packed
/// activations start an MMQ scratch (hip_kquant_mmq_scratch_bytes) whose
/// rest may hold the parts of a product split over K.
int launchDense(void *stream, int formatId, const void *mmqActivation,
                const void *packedWeights, float *output, int64_t M, int64_t N,
                int64_t K, int64_t rowLength, int64_t batchCount,
                int tileWidth = 0, const void *upWeights = nullptr,
                int gluActivation = 0, bool inScratch = false) {
  MmqProblem problem;
  problem.tileWidth = tileWidth;
  problem.weights = packedWeights;
  problem.upWeights = upWeights;
  problem.gluActivation = gluActivation;
  problem.activation = static_cast<const int *>(mmqActivation);
  problem.output = output;
  problem.rows = static_cast<int>(N);
  problem.K = static_cast<int>(K);
  problem.rowLength = static_cast<int>(rowLength);
  problem.columns = static_cast<int>(M);
  problem.samples = static_cast<int>(batchCount);
  problem.activationSampleStride =
      M * (K / kActivationBlockValues) * (sizeof(ActivationBlock) / sizeof(int));
  problem.outputSampleStride = M * N;
  const int splits = inScratch && batchCount == 1 && !upWeights &&
                             tileWidth == 0 && rowLength == K
                         ? splitsOf(formatId, M, N, K)
                         : 1;
  float *parts = nullptr;
  if (splits > 1) {
    // Each part a sample: its share of K's steps of the activations and of
    // the weights' rows, its sums into the scratch.
    parts = reinterpret_cast<float *>(
        static_cast<char *>(const_cast<void *>(mmqActivation)) +
        splitSumsOffset(M, K));
    const int64_t partK = K / splits;
    problem.samples = splits;
    problem.K = static_cast<int>(partK);
    problem.activationSampleStride = M * (partK / kActivationBlockValues) *
                                     (sizeof(ActivationBlock) / sizeof(int));
    problem.weightSampleStride = partK / kquant_mmq::blockValues(formatId);
    problem.output = parts;
  }
  const int status =
      launchMmq(static_cast<hipStream_t>(stream), formatId, problem);
  if (status < 0)
    std::fprintf(stderr, "[custom_kernels] hip_kquant_mmq: no MMQ "
                         "kernel for format %d\n",
                 formatId);
  if (status != 0 || splits == 1)
    return status;
  constexpr int threads = 256;
  const int64_t count = M * N;
  const auto sum = [&](auto kernel, int64_t perThread) {
    const int64_t blocks = (count / perThread + threads - 1) / threads;
    hipLaunchKernelGGL(kernel, dim3(static_cast<unsigned>(blocks)),
                       dim3(threads), 0, static_cast<hipStream_t>(stream),
                       parts, output, count, splits);
  };
  if (count % 4 == 0 && reinterpret_cast<uintptr_t>(output) % 16 == 0)
    sum(sumSplitsKernel<4>, 4);
  else
    sum(sumSplitsKernel<1>, 1);
  return static_cast<int>(hipGetLastError());
}

/// Copies the first `packedK` values (whole Q8_1 blocks) of standard Q8_1
/// rows `sourceK` long into the MMQ layout, `[sample][packedValues(packedK)
/// / 128][row]`, `destinationRows` rows a block; row r from source row
/// sourceRows[r] when given. A last part of a 256-value step is
/// packed as mmqKernel reads it: the step shifted back to end at packedK, in
/// the halves of it past the last whole step, the values the whole steps
/// already hold zero (zero quants and scales).
template <bool StoreSums>
__device__ __forceinline__ void
packMmqQ8_1Word(const hip_q8_1_block_t *__restrict__ source,
                ActivationBlock *__restrict__ destination,
                const int32_t *__restrict__ sourceRows, int64_t M,
                int64_t packedK, int64_t sourceK, int64_t destinationRows,
                int64_t row, int64_t batch, int64_t valueBase) {
  const int64_t packed = packedValues(packedK);
  if (valueBase >= packed)
    return;

  // The value this one holds: itself up to the last step, else the shifted
  // step's.
  const int64_t lastStep =
      (packedK - 1) / kquant_mmq::kReductionStep * kquant_mmq::kReductionStep;
  int64_t value = valueBase;
  if (valueBase >= lastStep)
    value = packedK - (packed - lastStep) + (valueBase - lastStep);
  const bool zero = valueBase >= lastStep && value < lastStep;

  const int64_t sourceRow = sourceRows ? sourceRows[row] : batch * M + row;
  const int64_t sourceBlock = value / HIP_Q8_1_BLOCK_ELEMENTS;
  const int quantIndex = static_cast<int>(valueBase % kActivationBlockValues);
  const int blockInMmq = quantIndex / HIP_Q8_1_BLOCK_ELEMENTS;
  const int wordInBlock =
      (quantIndex % HIP_Q8_1_BLOCK_ELEMENTS) / sizeof(int);
  const hip_q8_1_block_t &sourceValue =
      source[sourceRow * (sourceK / HIP_Q8_1_BLOCK_ELEMENTS) + sourceBlock];
  ActivationBlock &destinationValue =
      destination[(batch * (packed / kActivationBlockValues) +
                   valueBase / kActivationBlockValues) *
                      destinationRows +
                  row];
  reinterpret_cast<int *>(destinationValue.qs)[quantIndex / sizeof(int)] =
      zero ? 0 : loadWord(sourceValue.qs + wordInBlock * sizeof(int));
  if (wordInBlock == 0) {
    if constexpr (StoreSums) {
      reinterpret_cast<int *>(destinationValue.ds4)[blockInMmq] =
          zero ? 0 : loadWord(&sourceValue);
    } else {
      destinationValue.d4[blockInMmq] =
          zero ? 0.0f : halfBitsToFloat(sourceValue.d);
    }
  }
}

template <bool StoreSums>
__global__ void
packMmqQ8_1Kernel(const hip_q8_1_block_t *__restrict__ source,
                  ActivationBlock *__restrict__ destination,
                  const int32_t *__restrict__ sourceRows, int64_t M,
                  int64_t packedK, int64_t sourceK, int64_t destinationRows) {
  packMmqQ8_1Word<StoreSums>(
      source, destination, sourceRows, M, packedK, sourceK, destinationRows,
      blockIdx.x, blockIdx.z,
      (static_cast<int64_t>(blockDim.x) * blockIdx.y + threadIdx.x) * 4);
}

int packMmqQ8_1(void *stream, bool storeSums, const void *quantizedActivation,
                void *mmqActivation, const int32_t *sourceRows, int64_t M,
                int64_t K, int64_t packedK, int64_t batchCount,
                int64_t destinationRows = 0) {
  if (destinationRows == 0)
    destinationRows = M;
  constexpr int threads = 128;
  const int64_t gridY =
      (packedValues(packedK) + threads * 4 - 1) / (threads * 4);
  if (gridY <= 0 || gridY > std::numeric_limits<unsigned>::max() ||
      M > std::numeric_limits<unsigned>::max() ||
      batchCount > std::numeric_limits<unsigned>::max())
    return -1;
  const dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>(gridY),
                  static_cast<unsigned>(batchCount));
  const auto *source =
      static_cast<const hip_q8_1_block_t *>(quantizedActivation);
  auto *destination = static_cast<ActivationBlock *>(mmqActivation);
  if (storeSums)
    hipLaunchKernelGGL((packMmqQ8_1Kernel<true>), grid, dim3(threads), 0,
                       static_cast<hipStream_t>(stream), source, destination,
                       sourceRows, M, packedK, K, destinationRows);
  else
    hipLaunchKernelGGL((packMmqQ8_1Kernel<false>), grid, dim3(threads), 0,
                       static_cast<hipStream_t>(stream), source, destination,
                       sourceRows, M, packedK, K, destinationRows);
  return static_cast<int>(hipGetLastError());
}

__global__ void quantizeMmqQ8_1D4Kernel(const float *__restrict__ activation,
                                        ActivationBlock *__restrict__ quantized,
                                        int64_t M, int64_t K) {
  const int64_t valueBase =
      (static_cast<int64_t>(blockDim.x) * blockIdx.y + threadIdx.x) * 4;
  if (valueBase >= K)
    return;

  const int64_t batch = blockIdx.z;
  const int64_t row = blockIdx.x;
  const float4 values = reinterpret_cast<const float4 *>(
      activation + (batch * M + row) * K)[valueBase / 4];
  float maximum = fabsf(values.x);
  maximum = fmaxf(maximum, fabsf(values.y));
  maximum = fmaxf(maximum, fabsf(values.z));
  maximum = fmaxf(maximum, fabsf(values.w));
#pragma unroll
  for (int offset = 4; offset > 0; offset >>= 1)
    maximum = fmaxf(maximum, __shfl_xor(maximum, offset, 32));

  const float inverseScale = maximum == 0.0f ? 0.0f : 127.0f / maximum;
  const float scale = inverseScale == 0.0f ? 0.0f : 1.0f / inverseScale;
  char4 packed;
  packed.x = static_cast<int8_t>(roundf(values.x * inverseScale));
  packed.y = static_cast<int8_t>(roundf(values.y * inverseScale));
  packed.z = static_cast<int8_t>(roundf(values.z * inverseScale));
  packed.w = static_cast<int8_t>(roundf(values.w * inverseScale));

  const int64_t block = valueBase / kActivationBlockValues;
  const int quantIndex = static_cast<int>(valueBase % kActivationBlockValues);
  ActivationBlock &destination =
      quantized[(batch * (K / kActivationBlockValues) + block) * M + row];
  reinterpret_cast<char4 *>(destination.qs)[quantIndex / 4] = packed;
  if (quantIndex % HIP_Q8_1_BLOCK_ELEMENTS == 0) {
    const int scaleIndex = quantIndex / HIP_Q8_1_BLOCK_ELEMENTS;
    destination.d4[scaleIndex] = scale;
  }
}

/// quantizeMmqQ8_1D4Kernel for the formats that read the blocks' sums: each
/// 32 values quantized as hip_quantize_q8_1 quantizes them (its scale, its
/// rounding, its scaled sum), straight into the MMQ layout's ds4 pairs.
__global__ void quantizeMmqQ8_1Ds4Kernel(const float *__restrict__ activation,
                                         ActivationBlock *__restrict__ quantized,
                                         int64_t M, int64_t K) {
  const int64_t valueBase =
      (static_cast<int64_t>(blockDim.x) * blockIdx.y + threadIdx.x) * 4;
  if (valueBase >= K)
    return;

  const int64_t batch = blockIdx.z;
  const int64_t row = blockIdx.x;
  const float4 values = reinterpret_cast<const float4 *>(
      activation + (batch * M + row) * K)[valueBase / 4];
  float maximum = fmaxf(fmaxf(fabsf(values.x), fabsf(values.y)),
                        fmaxf(fabsf(values.z), fabsf(values.w)));
#pragma unroll
  for (int offset = 4; offset > 0; offset >>= 1)
    maximum = fmaxf(maximum, __shfl_xor(maximum, offset, 32));

  const float scale = maximum / 127.0f;
  const auto quantize = [&](float value) {
    const int quant = scale == 0.0f ? 0 : static_cast<int>(roundf(value / scale));
    return quant < -127 ? -127 : (quant > 127 ? 127 : quant);
  };
  const int qx = quantize(values.x), qy = quantize(values.y),
            qz = quantize(values.z), qw = quantize(values.w);
  int quantizedSum = qx + qy + qz + qw;
#pragma unroll
  for (int offset = 4; offset > 0; offset >>= 1)
    quantizedSum += __shfl_xor(quantizedSum, offset, 32);

  const int64_t block = valueBase / kActivationBlockValues;
  const int quantIndex = static_cast<int>(valueBase % kActivationBlockValues);
  ActivationBlock &destination =
      quantized[(batch * (K / kActivationBlockValues) + block) * M + row];
  reinterpret_cast<char4 *>(destination.qs)[quantIndex / 4] =
      make_char4(static_cast<int8_t>(qx), static_cast<int8_t>(qy),
                 static_cast<int8_t>(qz), static_cast<int8_t>(qw));
  if (quantIndex % HIP_Q8_1_BLOCK_ELEMENTS == 0)
    destination.ds4[quantIndex / HIP_Q8_1_BLOCK_ELEMENTS] = make_half2(
        __float2half_rn(scale),
        __float2half_rn(scale * static_cast<float>(quantizedSum)));
}

int launchFromF32(void *stream, int formatId, const float *activation,
                  void *q8Scratch, const void *packedWeights, float *output,
                  int64_t M, int64_t N, int64_t K, int64_t batchCount) {
  constexpr int quantizeThreads = 128;
  const int64_t quantizeGridY =
      (K + quantizeThreads * 4 - 1) / (quantizeThreads * 4);
  if (quantizeGridY <= 0 ||
      quantizeGridY > std::numeric_limits<unsigned>::max()) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_kquant_mmq_f32: quantization "
                 "grid overflow\n");
    return -1;
  }
  hipLaunchKernelGGL(
      kquant_mmq::readsSums(formatId) ? quantizeMmqQ8_1Ds4Kernel
                                      : quantizeMmqQ8_1D4Kernel,
      dim3(static_cast<unsigned>(M), static_cast<unsigned>(quantizeGridY),
           static_cast<unsigned>(batchCount)),
      dim3(quantizeThreads), 0, static_cast<hipStream_t>(stream), activation,
      static_cast<ActivationBlock *>(q8Scratch), M, K);
  const hipError_t quantizeError = hipGetLastError();
  if (quantizeError != hipSuccess)
    return static_cast<int>(quantizeError);
  return launchDense(stream, formatId, q8Scratch, packedWeights, output, M, N,
                     K, K, batchCount, /*tileWidth=*/0, /*upWeights=*/nullptr,
                     /*gluActivation=*/0, /*inScratch=*/true);
}

bool hasValidPackedMmqArguments(const void *mmqActivation,
                                const void *packedWeights, const float *output,
                                int64_t M, int64_t N, int64_t K,
                                int64_t batchCount, int formatId) {
  return mmqActivation && packedWeights && output && isMmqFormat(formatId) &&
         reinterpret_cast<uintptr_t>(packedWeights) %
                 blockAlignment(formatId) ==
             0 &&
         reinterpret_cast<uintptr_t>(mmqActivation) %
                 HIP_Q8_1_BLOCK_ALIGNMENT ==
             0 &&
         reinterpret_cast<uintptr_t>(output) % alignof(float) == 0 &&
         hip_kquant_mmq_is_supported(M, N, K, batchCount, formatId);
}

} // namespace

extern "C" int hip_kquant_mmq_is_supported(int64_t M, int64_t N,
                                                 int64_t K, int64_t batchCount,
                                                 int formatId) {
  if (!isMmqFormat(formatId) || M < kMinInputRows || N <= 0 ||
      !reducesK(K, formatId) || batchCount <= 0 ||
      M > std::numeric_limits<int>::max() ||
      N > std::numeric_limits<int>::max() ||
      K > std::numeric_limits<int>::max() ||
      batchCount > std::numeric_limits<uint16_t>::max())
    return 0;
  const uint64_t activationStride = static_cast<uint64_t>(M) *
                                    (packedValues(K) / kActivationBlockValues) *
                                    (sizeof(ActivationBlock) / sizeof(int));
  const uint64_t outputStride = static_cast<uint64_t>(M) * N;
  const uint64_t weightBlocks =
      static_cast<uint64_t>(N) * (K / kquant_mmq::blockValues(formatId));
  return weightBlocks <=
             static_cast<uint64_t>(std::numeric_limits<int>::max()) &&
         activationStride * batchCount <=
             static_cast<uint64_t>(std::numeric_limits<int>::max()) &&
         outputStride * batchCount <=
             static_cast<uint64_t>(std::numeric_limits<int>::max()) &&
         currentDeviceSupportsMmq();
}

extern "C" size_t hip_kquant_mmq_scratch_bytes(int64_t rows, int64_t N,
                                               int64_t K, int format_id) {
  if (rows <= 0 || N <= 0 || K <= 0 ||
      rows > std::numeric_limits<int>::max() ||
      N > std::numeric_limits<int>::max() ||
      K > std::numeric_limits<int>::max())
    return 0;
  // (At most 2^31 rows of at most 2^31 / 128 blocks: no overflow below.)
  const int64_t splits = splitsOf(format_id, rows, N, K);
  const int64_t bytes =
      splits == 1 ? rows * (packedValues(K) / kActivationBlockValues) *
                            int64_t{sizeof(ActivationBlock)} +
                        HIP_KQUANT_MMQ_PADDING_BYTES
                  : splitSumsOffset(rows, K) +
                        splits * rows * N * int64_t{sizeof(float)};
  return static_cast<size_t>(bytes);
}

extern "C" int hip_kquant_mmq_reads_q8_1(int64_t K, int formatId) {
  return isMmqFormat(formatId) && !isWholeSteps(K);
}

extern "C" int hip_kquant_mmq_packed_q8_1_configured(
    void *stream, const void *mmqActivation, const void *packedWeights,
    float *output, int64_t M, int64_t N, int64_t K, int64_t batchCount,
    int formatId, int tileWidth) {
  if (!isMmqFormat(formatId) || !isWholeSteps(K) || tileWidth < 0 ||
      !hasValidPackedMmqArguments(mmqActivation, packedWeights, output, M, N, K,
                                  batchCount, formatId)) {
    return -1;
  }
  return launchDense(stream, formatId, mmqActivation, packedWeights, output, M,
                     N, K, K, batchCount, tileWidth);
}

extern "C" int
hip_kquant_mmq_packed_q8_1(void *stream, const void *mmqActivation,
                                 const void *packedWeights, float *output,
                                 int64_t M, int64_t N, int64_t K,
                                 int64_t batchCount, int formatId) {
  return hip_kquant_mmq_packed_q8_1_configured(
      stream, mmqActivation, packedWeights, output, M, N, K, batchCount,
      formatId, /*tileWidth=*/0);
}

extern "C" int
hip_kquant_mmq_from_q8_1(void *stream, const void *quantizedActivation,
                               void *mmqScratch, const void *packedWeights,
                               float *output, int64_t M, int64_t N, int64_t K,
                               int64_t batchCount, int formatId) {
  if (!quantizedActivation || !isMmqFormat(formatId) ||
      reinterpret_cast<uintptr_t>(quantizedActivation) %
              HIP_Q8_1_BLOCK_ALIGNMENT !=
          0 ||
      !hasValidPackedMmqArguments(mmqScratch, packedWeights, output, M, N, K,
                                  batchCount, formatId)) {
    return -1;
  }
  const int status =
      packMmqQ8_1(stream, kquant_mmq::readsSums(formatId),
                  quantizedActivation, mmqScratch, /*sourceRows=*/nullptr, M,
                  K, K, batchCount);
  if (status != 0)
    return status;
  return launchDense(stream, formatId, mmqScratch, packedWeights, output, M,
                     N, K, K, batchCount, /*tileWidth=*/0, /*upWeights=*/nullptr,
                     /*gluActivation=*/0, /*inScratch=*/true);
}

extern "C" int hip_kquant_mmq_glu_is_supported(int64_t M, int64_t N,
                                               int64_t K, int64_t batch_count,
                                               int format_id) {
  if (!hip_kquant_mmq_is_supported(M, N, K, batch_count, format_id) ||
      mmqValues(K, format_id) != K)
    return 0;
  // The planned width (0 the bounded tile, which no gated product has) of a
  // product of these dimensions: the resolver reads no pointer but whether
  // there is an up projection.
  MmqProblem problem;
  problem.upWeights = &problem;
  problem.rows = static_cast<int>(N);
  problem.K = static_cast<int>(K);
  problem.rowLength = static_cast<int>(K);
  problem.columns = static_cast<int>(M);
  return kquant_mmq::tileWidthOf(format_id, problem) > 0;
}

extern "C" int hip_kquant_mmq_glu_from_q8_1(
    void *stream, const void *quantized_activation, void *mmq_scratch,
    const void *gate_weights, const void *up_weights, float *output, int64_t M,
    int64_t N, int64_t K, int64_t batch_count, int format_id, int activation) {
  if (!quantized_activation || !up_weights ||
      (activation != HIP_KQUANT_GLU_SILU &&
       activation != HIP_KQUANT_GLU_GELU_TANH) ||
      reinterpret_cast<uintptr_t>(quantized_activation) %
              HIP_Q8_1_BLOCK_ALIGNMENT !=
          0 ||
      reinterpret_cast<uintptr_t>(up_weights) % blockAlignment(format_id) !=
          0 ||
      !hip_kquant_mmq_glu_is_supported(M, N, K, batch_count, format_id) ||
      !hasValidPackedMmqArguments(mmq_scratch, gate_weights, output, M, N, K,
                                  batch_count, format_id))
    return -1;
  const int status =
      packMmqQ8_1(stream, kquant_mmq::readsSums(format_id),
                  quantized_activation, mmq_scratch, /*sourceRows=*/nullptr, M,
                  K, K, batch_count);
  if (status != 0)
    return status;
  return launchDense(stream, format_id, mmq_scratch, gate_weights, output, M,
                     N, K, K, batch_count, /*tileWidth=*/0, up_weights,
                     activation);
}

extern "C" int hip_kquant_mmq_parts_from_q8_1(
    void *stream, const void *quantized_activation, void *mmq_scratch,
    const void *const *weights, float *const *outputs, const int64_t *Ns,
    int parts, int64_t M, int64_t K, int format_id) {
  if (!quantized_activation || !weights || !outputs || !Ns || parts < 1 ||
      parts > kMaxMmqParts ||
      reinterpret_cast<uintptr_t>(quantized_activation) %
              HIP_Q8_1_BLOCK_ALIGNMENT !=
          0 ||
      !isMmqFormat(format_id) || mmqValues(K, format_id) != K)
    return -1;
  for (int p = 0; p < parts; ++p)
    if (!hasValidPackedMmqArguments(mmq_scratch, weights[p], outputs[p], M,
                                    Ns[p], K, 1, format_id))
      return -1;
  int status =
      packMmqQ8_1(stream, kquant_mmq::readsSums(format_id),
                  quantized_activation, mmq_scratch, /*sourceRows=*/nullptr, M,
                  K, K, /*batchCount=*/1);
  // One launch per part, each in its own tiles: a launch of every part's
  // tiles must bound each part's last one, which costs every tile registers.
  for (int p = 0; status == 0 && p < parts; ++p)
    status = launchDense(stream, format_id, mmq_scratch, weights[p],
                         outputs[p], M, Ns[p], K, K, /*batchCount=*/1,
                         /*tileWidth=*/0, /*upWeights=*/nullptr,
                         /*gluActivation=*/0, /*inScratch=*/true);
  return status;
}

extern "C" int hip_kquant_mmq_f32(void *stream, const float *activation,
                                        void *q8Scratch,
                                        const void *packedWeights,
                                        float *output, int64_t M, int64_t N,
                                        int64_t K, int64_t batchCount,
                                        int formatId) {
  if (!activation || !q8Scratch || !isMmqFormat(formatId) ||
      !isWholeSteps(K) ||
      reinterpret_cast<uintptr_t>(activation) %
              HIP_KQUANT_MMQ_F32_ALIGNMENT !=
          0 ||
      !hasValidPackedMmqArguments(q8Scratch, packedWeights, output, M, N, K,
                                  batchCount, formatId)) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_mmq_f32: invalid "
                         "arguments\n");
    return -1;
  }
  return launchFromF32(stream, formatId, activation, q8Scratch,
                       packedWeights, output, M, N, K, batchCount);
}

// Routed (MUL_MAT_ID) products: MMQ over expert-sorted rows.

namespace {

constexpr int64_t kWorkspaceAlignment = 256;

int64_t alignUp(int64_t value) {
  return (value + kWorkspaceAlignment - 1) / kWorkspaceAlignment *
         kWorkspaceAlignment;
}

/// Where the routing tables and the packed activations live in the routed
/// workspace.
struct MoeWorkspaceLayout {
  int64_t expertBounds = 0;
  int64_t idsDst = 0;
  int64_t idsSrc = 0;
  int64_t packed = 0;
  int64_t tiles = 0;
  // The tile tables _prepare lists for the narrow widths (16 and 32).
  int64_t preparedTiles[2] = {0, 0};
  int64_t bytes = 0;
};

MoeWorkspaceLayout moeWorkspaceLayout(int64_t rows, int64_t expertCount,
                                      int64_t K) {
  MoeWorkspaceLayout layout;
  int64_t offset = 0;
  layout.expertBounds = offset;
  offset += alignUp((expertCount + 1) * int64_t{sizeof(int32_t)});
  layout.idsDst = offset;
  // MMQ reads a whole tile of destination ids past the last row.
  offset += alignUp((rows + kquant_mmq::kMaxTileWidth) *
                    int64_t{sizeof(int32_t)});
  layout.idsSrc = offset;
  offset += alignUp(rows * int64_t{sizeof(int32_t)});
  layout.packed = offset;
  offset += alignUp((rows * (packedValues(K) / kActivationBlockValues) +
                     kquant_mmq::kMaxTileWidth) *
                    int64_t{sizeof(ActivationBlock)});
  // The routed tiles' table: at most a column tile a narrowest tile of rows
  // and one more an expert.
  layout.tiles = offset;
  offset += alignUp((rows / 16 + 1 + expertCount) * int64_t{sizeof(int32_t)});
  for (int64_t &prepared : layout.preparedTiles) {
    prepared = offset;
    offset += alignUp((rows / 16 + 1 + expertCount) * int64_t{sizeof(int32_t)});
  }
  layout.bytes = offset;
  return layout;
}

/// One workgroup per expert lists, in row order, the routed rows
/// (`token * selected + route`) that chose it: their output rows, the
/// activation rows they read, and the expert's bounds in that order. Each
/// wave scans a contiguous segment of the rows, so the segments' counts give
/// each wave where its own rows go.
constexpr int kRoutesThreads = 256;
constexpr int kRoutesMaxWaves = kRoutesThreads / 32;
__global__ void __launch_bounds__(kRoutesThreads)
    moeRoutesKernel(const int32_t *__restrict__ expertIds,
                    int32_t *__restrict__ expertBounds,
                    int32_t *__restrict__ idsDst, int32_t *__restrict__ idsSrc,
                    int rows, int selectedExperts, int activationRoutes,
                    int expertCount, int *deviceErrorFlag) {
  __shared__ int waveBefore[kRoutesMaxWaves];
  __shared__ int waveOwn[kRoutesMaxWaves];
  const int expert = blockIdx.x;
  const int lane = threadIdx.x % warpSize;
  const int wave = threadIdx.x / warpSize;
  const int waves = blockDim.x / warpSize;
  const int segment = (rows + waves - 1) / waves;
  const int begin = min(rows, wave * segment);
  const int end = min(rows, begin + segment);
  int before = 0;
  int own = 0;
#pragma unroll 4
  for (int base = begin; base < end; base += warpSize) {
    const int row = base + lane;
    const int id = row < end ? expertIds[row] : -1;
    if (expert == 0 && row < end && (id < 0 || id >= expertCount))
      atomicCAS(deviceErrorFlag, 0, -1);
    before += id >= 0 && id < expert;
    own += __popcll(__ballot(id == expert));
  }
  for (int offset = warpSize / 2; offset > 0; offset >>= 1)
    before += __shfl_xor(before, offset);
  if (lane == 0) {
    waveBefore[wave] = before;
    waveOwn[wave] = own;
  }
  __syncthreads();
  int totalBefore = 0;
  int ownBefore = 0;
  int totalOwn = 0;
  for (int w = 0; w < waves; ++w) {
    totalBefore += waveBefore[w];
    ownBefore += w < wave ? waveOwn[w] : 0;
    totalOwn += waveOwn[w];
  }

  int written = totalBefore + ownBefore;
#pragma unroll 4
  for (int base = begin; base < end; base += warpSize) {
    const int row = base + lane;
    const bool match = row < end && expertIds[row] == expert;
    const unsigned long long mask = __ballot(match);
    if (match) {
      const int slot = written + __popcll(mask & ((1ull << lane) - 1ull));
      idsDst[slot] = row;
      idsSrc[slot] = row / selectedExperts * activationRoutes +
                     row % selectedExperts % activationRoutes;
    }
    written += __popcll(mask);
  }
  if (threadIdx.x == 0) {
    expertBounds[expert] = totalBefore;
    if (expert == expertCount - 1)
      expertBounds[expertCount] = totalBefore + totalOwn;
  }
}

/// moeRoutesKernel's tables and the activation pack in one launch: block 0
/// lists the routed rows (a histogram of the experts, its scan, and a
/// scatter, all in shared memory), the other blocks pack, so the routing
/// (latency-bound, one pass over the ids) runs beside the pack (bandwidth-
/// bound) instead of before it. An expert's rows are listed in no particular
/// order: each output row is its own column's products, whatever its tile.
constexpr int kPrepareThreads = 1024;
constexpr int kPreparePackWords = 2;
constexpr int kPrepareIds = 8;
template <bool StoreSums>
__global__ void __launch_bounds__(kPrepareThreads)
    moePrepareKernel(const int32_t *__restrict__ expertIds,
                     int32_t *__restrict__ expertBounds,
                     int32_t *__restrict__ idsDst,
                     int32_t *__restrict__ idsSrc, int rows,
                     int selectedExperts, int activationRoutes,
                     int expertCount, int *deviceErrorFlag, bool vectorIds,
                     const hip_q8_1_block_t *__restrict__ source,
                     ActivationBlock *__restrict__ destination, int64_t M,
                     int packedK, int sourceK,
                     int32_t *__restrict__ tileTable16,
                     int32_t *__restrict__ tileTable32) {
  if (blockIdx.x != 0) {
    // kPreparePackWords words a thread, a block's threads' consecutive: all
    // the reads issued before the writes. Word w of a row is its values
    // [4w, 4w + 4) in the packed layout (packMmqQ8_1Kernel's).
    const int packed = static_cast<int>(packedValues(packedK));
    const int rowWords = packed / 4;
    const int total = static_cast<int>(M) * rowWords;
    const int lastStep =
        (packedK - 1) / kquant_mmq::kReductionStep * kquant_mmq::kReductionStep;
    const int sourceBlocks = sourceK / HIP_Q8_1_BLOCK_ELEMENTS;
    const int base = (blockIdx.x - 1) * kPrepareThreads * kPreparePackWords +
                     threadIdx.x;
    int qs[kPreparePackWords];
    int ds[kPreparePackWords];
    int at[kPreparePackWords];
#pragma unroll
    for (int k = 0; k < kPreparePackWords; ++k) {
      const int linear = min(base + k * kPrepareThreads, total - 1);
      const int row = linear / rowWords;
      const int valueBase = (linear - row * rowWords) * 4;
      int value = valueBase;
      if (valueBase >= lastStep)
        value = packedK - (packed - lastStep) + (valueBase - lastStep);
      const bool zero = valueBase >= lastStep && value < lastStep;
      const int *block = reinterpret_cast<const int *>(
          source + static_cast<int64_t>(row) * sourceBlocks +
          value / HIP_Q8_1_BLOCK_ELEMENTS);
      const int q = block[1 + value % HIP_Q8_1_BLOCK_ELEMENTS / 4];
      const int d = block[0];
      qs[k] = zero ? 0 : q;
      if constexpr (StoreSums)
        ds[k] = zero ? 0 : d;
      else
        ds[k] = zero ? 0
                     : __float_as_int(halfBitsToFloat(
                           static_cast<uint16_t>(d & 0xffff)));
      // The destination word, and whether it also stores its block's scale.
      const int quantIndex = valueBase % kActivationBlockValues;
      at[k] = ((valueBase / kActivationBlockValues) * rows + row) *
                  (static_cast<int>(sizeof(ActivationBlock)) / 4) * 2 +
              (quantIndex % HIP_Q8_1_BLOCK_ELEMENTS == 0 ? 1 : 0);
    }
#pragma unroll
    for (int k = 0; k < kPreparePackWords; ++k) {
      if (base + k * kPrepareThreads >= total)
        break;
      int *block = reinterpret_cast<int *>(destination) + (at[k] >> 1);
      const int quantIndex = (base + k * kPrepareThreads) % rowWords * 4 %
                             kActivationBlockValues;
      block[4 + quantIndex / 4] = qs[k];
      if (at[k] & 1)
        block[quantIndex / HIP_Q8_1_BLOCK_ELEMENTS] = ds[k];
    }
    return;
  }
  extern __shared__ int prepareShared[];
  int *bins = prepareShared;
  // (Each thread's rows, and its 16- and 32-column tiles.)
  int *partial = prepareShared + expertCount;
  int *partial16 = partial + kPrepareThreads;
  int *partial32 = partial16 + kPrepareThreads;
  const int t = threadIdx.x;
  for (int e = t; e < expertCount; e += kPrepareThreads)
    bins[e] = 0;
  __syncthreads();
  // Every routed row's expert id, in an order of the rows: a chunk of
  // kPrepareIds a thread at a time, its reads issued at once (in registers),
  // as each dependent round trip runs beside the pack's traffic.
  const auto forEachId = [&](auto &&f) {
    constexpr int chunkRows = kPrepareThreads * kPrepareIds;
    for (int chunk = 0; chunk < rows; chunk += chunkRows) {
      int ids[kPrepareIds];
      if (vectorIds) {
        const int4 *ids4 = reinterpret_cast<const int4 *>(expertIds + chunk);
        const int last = (min(rows - chunk, chunkRows) + 3) / 4 - 1;
#pragma unroll
        for (int v = 0; v < kPrepareIds / 4; ++v) {
          const int4 q = ids4[min(t + v * kPrepareThreads, last)];
          ids[4 * v + 0] = q.x;
          ids[4 * v + 1] = q.y;
          ids[4 * v + 2] = q.z;
          ids[4 * v + 3] = q.w;
        }
      } else {
        const int last = min(rows - chunk, chunkRows) - 1;
#pragma unroll
        for (int i = 0; i < kPrepareIds; ++i)
          ids[i] = expertIds[chunk + min(t + i * kPrepareThreads, last)];
      }
#pragma unroll
      for (int i = 0; i < kPrepareIds; ++i) {
        const int row =
            chunk + (vectorIds ? 4 * (t + i / 4 * kPrepareThreads) + i % 4
                               : t + i * kPrepareThreads);
        if (row < rows && row < chunk + chunkRows)
          f(row, ids[i]);
      }
    }
  };
  bool invalid = false;
  forEachId([&](int, int id) {
    if (id < 0 || id >= expertCount)
      invalid = true;
    else
      atomicAdd(&bins[id], 1);
  });
  if (invalid)
    atomicCAS(deviceErrorFlag, 0, -1);
  __syncthreads();
  // Exclusive scan: each thread a contiguous chunk of the experts.
  const int chunk = (expertCount + kPrepareThreads - 1) / kPrepareThreads;
  const int first = min(expertCount, t * chunk);
  const int last = min(expertCount, first + chunk);
  int own = 0;
  int own16 = 0;
  int own32 = 0;
  for (int e = first; e < last; ++e) {
    const int count = bins[e];
    own += count;
    own16 += (count + 15) / 16;
    own32 += (count + 31) / 32;
  }
  partial[t] = own;
  partial16[t] = own16;
  partial32[t] = own32;
  __syncthreads();
  for (int offset = 1; offset < kPrepareThreads; offset <<= 1) {
    const bool add = t >= offset;
    const int value = add ? partial[t - offset] : 0;
    const int value16 = add ? partial16[t - offset] : 0;
    const int value32 = add ? partial32[t - offset] : 0;
    __syncthreads();
    partial[t] += value;
    partial16[t] += value16;
    partial32[t] += value32;
    __syncthreads();
  }
  int running = partial[t] - own;
  int running16 = partial16[t] - own16;
  int running32 = partial32[t] - own32;
  for (int e = first; e < last; ++e) {
    const int count = bins[e];
    bins[e] = running;
    expertBounds[e] = running;
    running += count;
    // moeTileTableKernel's tables for J = 16 and 32: (expert, tile) pairs.
    for (int tile = 0; tile < (count + 15) / 16; ++tile)
      tileTable16[running16 + tile] = (e << 16) | tile;
    running16 += (count + 15) / 16;
    for (int tile = 0; tile < (count + 31) / 32; ++tile)
      tileTable32[running32 + tile] = (e << 16) | tile;
    running32 += (count + 31) / 32;
  }
  if (t == kPrepareThreads - 1)
    expertBounds[expertCount] = partial[t];
  // The grid's column tiles past the experts' run none.
  const int entries16 = (rows + 15) / 16 + expertCount;
  const int entries32 = (rows + 31) / 32 + expertCount;
  for (int i = partial16[kPrepareThreads - 1] + t; i < entries16;
       i += kPrepareThreads)
    tileTable16[i] = -1;
  for (int i = partial32[kPrepareThreads - 1] + t; i < entries32;
       i += kPrepareThreads)
    tileTable32[i] = -1;
  __syncthreads();
  forEachId([&](int row, int id) {
    if (id < 0 || id >= expertCount)
      return;
    const int slot = atomicAdd(&bins[id], 1);
    idsDst[slot] = row;
    idsSrc[slot] = row / selectedExperts * activationRoutes +
                   row % selectedExperts % activationRoutes;
  });
}

/// Whether moePrepareKernel runs a routed product's prepare (its shared
/// tables and 32-bit indices fit) - and lists the tile tables of 16 and 32
/// columns the products then read - for `rows` routed rows of K values.
/// The shared memory a workgroup may take on the current device (the fused
/// preparation does not raise the kernel's limit), queried once per device.
int64_t sharedMemoryPerBlock() {
  constexpr int kDevices = 64;
  static std::atomic<int64_t> cached[kDevices] = {};
  int device = 0;
  if (hipGetDevice(&device) != hipSuccess || device < 0)
    return 0;
  if (device < kDevices && cached[device].load() > 0)
    return cached[device].load();
  int bytes = 0;
  if (hipDeviceGetAttribute(&bytes, hipDeviceAttributeMaxSharedMemoryPerBlock,
                            device) != hipSuccess)
    return 0;
  if (device < kDevices)
    cached[device].store(bytes);
  return bytes;
}

bool preparesInOneLaunch(int64_t rows, int64_t expertCount, int64_t K,
                         int formatId) {
  const int64_t packed = packedValues(mmqValues(K, formatId));
  const int64_t sharedLimit = sharedMemoryPerBlock();
  return packed > 0 &&
         (expertCount + 3 * kPrepareThreads) * int64_t{sizeof(int)} <=
             std::min<int64_t>(64 * 1024, sharedLimit) &&
         rows * (K / HIP_Q8_1_BLOCK_ELEMENTS) * HIP_Q8_1_BLOCK_SIZE /
                 int64_t{sizeof(int)} <=
             std::numeric_limits<int>::max() &&
         rows * (packed / kActivationBlockValues) *
                 int64_t{sizeof(ActivationBlock)} / 2 <=
             std::numeric_limits<int>::max();
}

} // namespace

extern "C" int hip_kquant_mmq_moe_is_supported(int64_t token_count,
                                               int64_t selected_experts,
                                               int64_t expert_count, int64_t N,
                                               int64_t K, int format_id) {
  const int64_t rows = token_count * selected_experts;
  // The grid spans every expert's column tiles, of 16 rows at the narrowest.
  if (token_count < kMinInputRows || selected_experts <= 0 ||
      expert_count <= 0 || rows > std::numeric_limits<int>::max() / 2 ||
      (rows + 15) / 16 + expert_count > 65535 ||
      // A tile table entry holds its expert in the top 15 bits of an int32_t.
      expert_count > 32768)
    return 0;
  // The tile width is chosen for the rows an expert sees on average, as
  // llama.cpp does on RDNA 3; any width runs any row count.
  return hip_kquant_mmq_is_supported(
      std::max<int64_t>((rows + expert_count - 1) / expert_count,
                        kMinInputRows),
      N, K, 1, format_id);
}

extern "C" size_t hip_kquant_mmq_moe_workspace_bytes(int64_t token_count,
                                                     int64_t selected_experts,
                                                     int64_t expert_count,
                                                     int64_t K) {
  return static_cast<size_t>(
      moeWorkspaceLayout(token_count * selected_experts, expert_count, K)
          .bytes);
}

extern "C" int hip_kquant_mmq_moe_prepare(
    void *stream, const void *quantized_activations, const int32_t *expert_ids,
    int64_t token_count, int64_t activation_routes, int64_t selected_experts,
    int64_t expert_count, int64_t K, int format_id, void *workspace,
    void *device_error_flag) {
  if (!stream || !quantized_activations || !expert_ids || !workspace ||
      !device_error_flag || !isMmqFormat(format_id) || !reducesK(K, format_id) ||
      activation_routes <= 0 || selected_experts % activation_routes != 0)
    return -1;
  const int64_t rows = token_count * selected_experts;
  const MoeWorkspaceLayout layout = moeWorkspaceLayout(rows, expert_count, K);
  char *base = static_cast<char *>(workspace);
  auto *expertBounds = reinterpret_cast<int32_t *>(base + layout.expertBounds);
  auto *idsDst = reinterpret_cast<int32_t *>(base + layout.idsDst);
  auto *idsSrc = reinterpret_cast<int32_t *>(base + layout.idsSrc);
  (void)hipGetLastError();
  // Routes and pack in one launch, where its grid and shared tables fit.
  const int64_t packedK = mmqValues(K, format_id);
  const int64_t tokenRows = token_count * activation_routes;
  const int64_t packWords = tokenRows * (packedValues(packedK) / 4);
  const int64_t packBlocks = (packWords + kPrepareThreads * kPreparePackWords - 1) /
                             (kPrepareThreads * kPreparePackWords);
  const size_t prepareShared =
      static_cast<size_t>(expert_count + 3 * kPrepareThreads) * sizeof(int);
  auto *tileTable16 =
      reinterpret_cast<int32_t *>(base + layout.preparedTiles[0]);
  auto *tileTable32 =
      reinterpret_cast<int32_t *>(base + layout.preparedTiles[1]);
  // (Activations at a 4-byte boundary: the pack reads them a word at a
  // time.)
  const bool fast = kquant_mmq::fastRouted(format_id);
  const bool oneLaunch =
      fast && preparesInOneLaunch(rows, expert_count, K, format_id);
  if (oneLaunch &&
      reinterpret_cast<uintptr_t>(quantized_activations) % sizeof(int) == 0) {
    const bool vectorIds =
        rows % 4 == 0 && reinterpret_cast<uintptr_t>(expert_ids) % 16 == 0;
    const auto launch = [&](auto kernel) {
      hipLaunchKernelGGL(
          kernel, dim3(static_cast<unsigned>(1 + packBlocks)),
          dim3(kPrepareThreads), prepareShared,
          static_cast<hipStream_t>(stream), expert_ids, expertBounds, idsDst,
          idsSrc, static_cast<int>(rows), static_cast<int>(selected_experts),
          static_cast<int>(activation_routes), static_cast<int>(expert_count),
          static_cast<int *>(device_error_flag), vectorIds,
          static_cast<const hip_q8_1_block_t *>(quantized_activations),
          reinterpret_cast<ActivationBlock *>(base + layout.packed), tokenRows,
          static_cast<int>(packedK), static_cast<int>(K), tileTable16,
          tileTable32);
    };
    if (kquant_mmq::readsSums(format_id))
      launch(moePrepareKernel<true>);
    else
      launch(moePrepareKernel<false>);
    return static_cast<int>(hipGetLastError());
  }
  hipLaunchKernelGGL(moeRoutesKernel, dim3(static_cast<unsigned>(expert_count)),
                     dim3(kRoutesThreads), 0, static_cast<hipStream_t>(stream),
                     expert_ids,
                     expertBounds, idsDst, idsSrc, static_cast<int>(rows),
                     static_cast<int>(selected_experts),
                     static_cast<int>(activation_routes),
                     static_cast<int>(expert_count),
                     static_cast<int *>(device_error_flag));
  // The narrow widths' tile tables, as moePrepareKernel lists them, where
  // the products read them.
  if (oneLaunch)
    for (const int J : {16, 32})
      kquant_mmq::moeTileTableKernel<><<<1, kquant_mmq::kTileTableThreads, 0,
                                         static_cast<hipStream_t>(stream)>>>(
          expertBounds, static_cast<int>(expert_count), J,
          J == 16 ? tileTable16 : tileTable32,
          static_cast<int>((rows + J - 1) / J + expert_count));
  if (const hipError_t error = hipGetLastError(); error != hipSuccess)
    return static_cast<int>(error);
  // Other formats: the rows sorted by expert, each route's own (the
  // products read them in order).
  if (!fast)
    return packMmqQ8_1(stream, kquant_mmq::readsSums(format_id),
                       quantized_activations, base + layout.packed, idsSrc,
                       rows, K, mmqValues(K, format_id), /*batchCount=*/1);
  // Each distinct activation row once, unsorted: the products gather the
  // rows through idsSrc. A gated product's routes share their token's row.
  return packMmqQ8_1(stream, kquant_mmq::readsSums(format_id),
                     quantized_activations, base + layout.packed,
                     /*sourceRows=*/nullptr, token_count * activation_routes, K,
                     mmqValues(K, format_id), /*batchCount=*/1,
                     /*destinationRows=*/rows);
}

namespace {

/// A routed product's problem over the workspace _prepare filled.
MmqProblem routedProblem(const void *workspace, const void *packed_weights,
                         float *output, int64_t token_count,
                         int64_t selected_experts, int64_t expert_count,
                         int64_t N, int64_t K, int format_id) {
  const int64_t rows = token_count * selected_experts;
  const MoeWorkspaceLayout layout = moeWorkspaceLayout(rows, expert_count, K);
  const char *base = static_cast<const char *>(workspace);

  MmqProblem problem;
  problem.weights = packed_weights;
  problem.activation = reinterpret_cast<const int *>(base + layout.packed);
  problem.idsDst = reinterpret_cast<const int32_t *>(base + layout.idsDst);
  // (Gathered only by the fast-path formats, which _prepare packs unsorted.)
  if (kquant_mmq::fastRouted(format_id))
    problem.idsSrc = reinterpret_cast<const int32_t *>(base + layout.idsSrc);
  problem.expertBounds =
      reinterpret_cast<const int32_t *>(base + layout.expertBounds);
  // (The matmul lists its tiles in the workspace's last region.)
  problem.tileTable =
      reinterpret_cast<int32_t *>(const_cast<char *>(base) + layout.tiles);
  if (kquant_mmq::fastRouted(format_id) &&
      preparesInOneLaunch(rows, expert_count, K, format_id)) {
    problem.preparedTileTables[0] =
        reinterpret_cast<const int32_t *>(base + layout.preparedTiles[0]);
    problem.preparedTileTables[1] =
        reinterpret_cast<const int32_t *>(base + layout.preparedTiles[1]);
  }
  problem.output = output;
  problem.rows = static_cast<int>(N);
  problem.K = static_cast<int>(mmqValues(K, format_id));
  problem.rowLength = static_cast<int>(K);
  problem.columns = static_cast<int>(rows);
  problem.channels = static_cast<int>(expert_count);
  problem.weightChannelStride = N * (K / kquant_mmq::blockValues(format_id));
  problem.columnsForTile = static_cast<int>(std::max<int64_t>(
      (rows + expert_count - 1) / expert_count, kMinInputRows));
  return problem;
}

} // namespace

extern "C" int hip_kquant_mmq_moe_glu(
    void *stream, const void *workspace, const void *gate_weights,
    const void *up_weights, float *output, int64_t token_count,
    int64_t selected_experts, int64_t expert_count, int64_t N, int64_t K,
    int format_id, int activation) {
  if (!stream || !workspace || !gate_weights || !up_weights || !output ||
      (activation != HIP_KQUANT_GLU_SILU &&
       activation != HIP_KQUANT_GLU_GELU_TANH) ||
      reinterpret_cast<uintptr_t>(up_weights) % blockAlignment(format_id) !=
          0 ||
      !hip_kquant_mmq_moe_is_supported(token_count, selected_experts,
                                       expert_count, N, K, format_id) ||
      mmqValues(K, format_id) != K)
    return -1;
  MmqProblem problem =
      routedProblem(workspace, gate_weights, output, token_count,
                    selected_experts, expert_count, N, K, format_id);
  problem.upWeights = up_weights;
  problem.gluActivation = activation;
  // A gated product has no bounded tile: none runs it where no tile divides
  // the rows.
  if (kquant_mmq::tileWidthOf(format_id, problem) <= 0)
    return -1;
  return launchMmq(static_cast<hipStream_t>(stream), format_id, problem);
}

extern "C" int hip_kquant_mmq_moe_matmul_configured(
    void *stream, const void *workspace, const void *quantized_activations,
    const void *packed_weights, float *output, int64_t token_count,
    int64_t selected_experts, int64_t expert_count, int64_t N, int64_t K,
    int format_id, int tile_width) {
  if (!stream || !workspace || !quantized_activations || !packed_weights ||
      !output || tile_width < 0 ||
      !hip_kquant_mmq_moe_is_supported(token_count, selected_experts,
                                       expert_count, N, K, format_id))
    return -1;
  MmqProblem problem =
      routedProblem(workspace, packed_weights, output, token_count,
                    selected_experts, expert_count, N, K, format_id);
  problem.tileWidth = tile_width;
  return launchMmq(static_cast<hipStream_t>(stream), format_id, problem);
}

extern "C" int hip_kquant_mmq_moe_matmul(
    void *stream, const void *workspace, const void *quantized_activations,
    const void *packed_weights, float *output, int64_t token_count,
    int64_t selected_experts, int64_t expert_count, int64_t N, int64_t K,
    int format_id) {
  return hip_kquant_mmq_moe_matmul_configured(
      stream, workspace, quantized_activations, packed_weights, output,
      token_count, selected_experts, expert_count, N, K, format_id,
      /*tile_width=*/0);
}

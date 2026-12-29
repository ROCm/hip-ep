/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// A chain of row-wise operations on rows of K values in one launch
// (hip_row_program): RMS and layer norms, products by weight vectors and
// scalars, sums of rows, GELU, loads of F32 or F16 rows and stores of rows in
// F32, F16 or Q8_1 - a sandwich-norm block's post-norms, residual adds and
// the next norm and its quantization, or an encoder block's bias, residual
// and layer norm around its half-precision products, which separate kernels
// would each read and write. A workgroup a row, each
// thread `P` values of it held in registers across the whole program. The
// rows and vectors the program reads are loaded at its start, all at once:
// an instruction at a time, each load would wait for the one before.

#include "hip/kquant_abi.h"
#include "hip/row_program_abi.h"
#include "hip_custom_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr int kMaxThreads = 1024;
constexpr int kQ8Values = 32;

struct Program {
  const void *rows[HIP_ROW_PROGRAM_MAX_ROWS];
  const float *vectors[HIP_ROW_PROGRAM_MAX_VECTORS];
  void *outputs[HIP_ROW_PROGRAM_MAX_OUTPUTS];
  int code[HIP_ROW_PROGRAM_MAX_INSTRUCTIONS * 4];
  int instructions;
  int rowCount;
  // Bit i: rows[i] holds F16 values.
  int halfRows;
  int vectorCount;
  // The vectors the program reads one value of (MUL_SCALAR's).
  int scalarVectors;
};

__device__ uint16_t halfBits(float value) {
  __half_raw raw = __half(value);
  return raw.x;
}

/// A file of N rows' values, one value a row: indexed with a uniform index
/// it stays in VGPRs (an indirect register move), where an array indexed at
/// run time would go to scratch memory.
template <int N> using RowFile = float __attribute__((ext_vector_type(N)));

/// Row `r`'s P values of `file` into `out`.
template <int N, int P>
__device__ __forceinline__ void readRow(const RowFile<N> (&file)[P], int r,
                                        float (&out)[P]) {
#pragma unroll
  for (int p = 0; p < P; ++p)
    out[p] = file[p][r];
}

template <int N, int P>
__device__ __forceinline__ void writeRow(RowFile<N> (&file)[P], int r,
                                         const float (&in)[P]) {
#pragma unroll
  for (int p = 0; p < P; ++p)
    file[p][r] = in[p];
}

template <int P, int R>
__global__ void __launch_bounds__(kMaxThreads)
    rowProgramKernel(Program program, int64_t K, int sumMode) {
  // Two buffers of the waves' partial sums, an RMS's the one the RMS before
  // did not use: one barrier an RMS.
  __shared__ float partials[2][kMaxThreads / 32];
  int parity = 0;
  // The code in LDS: an instruction's read from kernel arguments at a
  // varying offset waits for memory each time.
  __shared__ int4 code[HIP_ROW_PROGRAM_MAX_INSTRUCTIONS];
  if (threadIdx.x < program.instructions)
    code[threadIdx.x] = make_int4(
        program.code[4 * threadIdx.x], program.code[4 * threadIdx.x + 1],
        program.code[4 * threadIdx.x + 2], program.code[4 * threadIdx.x + 3]);
  const int64_t row = blockIdx.x;
  const int threads = blockDim.x;
  const int tid = threadIdx.x;
  const int lane = tid % warpSize;
  const int wave = tid / warpSize;
  const int waves = (threads + warpSize - 1) / warpSize;
  RowFile<R> regs[P];
  // The scalar slots (an RMS's inverse until a SCALE reads it): kept in
  // registers by constant indices only.
  RowFile<HIP_ROW_PROGRAM_MAX_SCALARS> scalars = 0.0f;
#pragma unroll
  for (int p = 0; p < P; ++p)
    regs[p] = 0.0f;
  // Every row and vector the program reads, loaded before it runs.
  RowFile<HIP_ROW_PROGRAM_MAX_ROWS> inputs[P];
  RowFile<HIP_ROW_PROGRAM_MAX_VECTORS> vectors[P];
#pragma unroll
  for (int i = 0; i < HIP_ROW_PROGRAM_MAX_ROWS; ++i)
#pragma unroll
    for (int p = 0; p < P; ++p) {
      const int64_t column = static_cast<int64_t>(p) * threads + tid;
      inputs[p][i] =
          i < program.rowCount && column < K
              ? ((program.halfRows >> i) & 1
                     ? __half2float(static_cast<const __half *>(
                           program.rows[i])[row * K + column])
                     : static_cast<const float *>(
                           program.rows[i])[row * K + column])
              : 0.0f;
    }
#pragma unroll
  for (int v = 0; v < HIP_ROW_PROGRAM_MAX_VECTORS; ++v) {
    const bool scalar = (program.scalarVectors >> v) & 1;
#pragma unroll
    for (int p = 0; p < P; ++p) {
      const int64_t column = static_cast<int64_t>(p) * threads + tid;
      vectors[p][v] =
          v < program.vectorCount
              ? (scalar ? program.vectors[v][0]
                        : (column < K ? program.vectors[v][column] : 0.0f))
              : 0.0f;
    }
  }

  __syncthreads();
  for (int at = 0; at < program.instructions; ++at) {
    const int4 instruction = code[at];
    const int op = __builtin_amdgcn_readfirstlane(instruction.x);
    const int dst = __builtin_amdgcn_readfirstlane(instruction.y);
    const int a = __builtin_amdgcn_readfirstlane(instruction.z);
    const int b = __builtin_amdgcn_readfirstlane(instruction.w);
    float x[P], y[P];
    switch (op) {
    case HIP_ROW_LOAD:
      readRow(inputs, a, x);
      writeRow(regs, dst, x);
      break;
    case HIP_ROW_RMS: {
      readRow(regs, a, x);
      float squares = 0.0f;
#pragma unroll
      for (int p = 0; p < P; ++p)
        squares += x[p] * x[p];
      for (int offset = warpSize / 2; offset > 0; offset /= 2)
        squares += __shfl_xor(squares, offset);
      if (lane == 0)
        partials[parity][wave] = squares;
      __syncthreads();
      // Each wave sums the partials, a lane each (waves <= 32).
      float total = lane < waves ? partials[parity][lane] : 0.0f;
      for (int offset = warpSize / 2; offset > 0; offset /= 2)
        total += __shfl_xor(total, offset);
      parity ^= 1;
      float epsilon;
      __builtin_memcpy(&epsilon, &b, sizeof(epsilon));
      const float inverse = rsqrtf(total / static_cast<float>(K) + epsilon);
      scalars[dst] = inverse;
      break;
    }
    case HIP_ROW_CENTER: {
      // The values past K stay 0: a norm after sums them.
      readRow(regs, a, x);
      float sum = 0.0f;
#pragma unroll
      for (int p = 0; p < P; ++p)
        sum += x[p];
      for (int offset = warpSize / 2; offset > 0; offset /= 2)
        sum += __shfl_xor(sum, offset);
      if (lane == 0)
        partials[parity][wave] = sum;
      __syncthreads();
      float total = lane < waves ? partials[parity][lane] : 0.0f;
      for (int offset = warpSize / 2; offset > 0; offset /= 2)
        total += __shfl_xor(total, offset);
      parity ^= 1;
      const float mean = total / static_cast<float>(K);
#pragma unroll
      for (int p = 0; p < P; ++p) {
        const int64_t column = static_cast<int64_t>(p) * threads + tid;
        x[p] = column < K ? x[p] - mean : 0.0f;
      }
      writeRow(regs, dst, x);
      break;
    }
    case HIP_ROW_GELU: {
      // GGML's GELU: erf's, or the tanh form.
      readRow(regs, a, x);
#pragma unroll
      for (int p = 0; p < P; ++p) {
        const float v = x[p];
        x[p] = b ? 0.5f * v *
                       (1.0f + tanhf(0.7978845608028654f *
                                     (v + 0.044715f * v * v * v)))
                 : 0.5f * v * (1.0f + erff(v * 0.7071067811865476f));
      }
      writeRow(regs, dst, x);
      break;
    }
    case HIP_ROW_SCALE: {
      const float scale = scalars[b];
      readRow(regs, a, x);
#pragma unroll
      for (int p = 0; p < P; ++p)
        x[p] *= scale;
      writeRow(regs, dst, x);
      break;
    }
    case HIP_ROW_MUL_VECTOR:
    case HIP_ROW_MUL_SCALAR:
    case HIP_ROW_ADD_VECTOR:
      readRow(regs, a, x);
      readRow(vectors, b, y);
#pragma unroll
      for (int p = 0; p < P; ++p)
        x[p] = op == HIP_ROW_ADD_VECTOR ? x[p] + y[p] : x[p] * y[p];
      writeRow(regs, dst, x);
      break;
    case HIP_ROW_MIN_SCALAR:
    case HIP_ROW_MAX_SCALAR:
      // hip.min's and hip.max's NaN; the values past K stay 0 (a norm after
      // sums them).
      readRow(regs, a, x);
      readRow(vectors, b, y);
#pragma unroll
      for (int p = 0; p < P; ++p) {
        const int64_t column = static_cast<int64_t>(p) * threads + tid;
        const bool keep = x[p] != x[p] || (op == HIP_ROW_MIN_SCALAR
                                               ? x[p] < y[p]
                                               : x[p] > y[p]);
        x[p] = column < K ? (keep ? x[p] : y[p]) : 0.0f;
      }
      writeRow(regs, dst, x);
      break;
    case HIP_ROW_ADD:
    case HIP_ROW_MUL:
      readRow(regs, a, x);
      readRow(regs, b, y);
#pragma unroll
      for (int p = 0; p < P; ++p)
        x[p] = op == HIP_ROW_ADD ? x[p] + y[p] : x[p] * y[p];
      writeRow(regs, dst, x);
      break;
    case HIP_ROW_STORE: {
      readRow(regs, a, x);
      float *out = static_cast<float *>(program.outputs[dst]) + row * K;
#pragma unroll
      for (int p = 0; p < P; ++p) {
        const int64_t column = static_cast<int64_t>(p) * threads + tid;
        if (column < K)
          out[column] = x[p];
      }
      break;
    }
    case HIP_ROW_STORE_F16: {
      readRow(regs, a, x);
      __half *out = static_cast<__half *>(program.outputs[dst]) + row * K;
#pragma unroll
      for (int p = 0; p < P; ++p) {
        const int64_t column = static_cast<int64_t>(p) * threads + tid;
        if (column < K)
          out[column] = __float2half(x[p]);
      }
      break;
    }
    case HIP_ROW_STORE_Q8: {
      readRow(regs, a, x);
      auto *blocks = static_cast<hip_q8_1_block_t *>(program.outputs[dst]) +
                     row * (K / kQ8Values);
#pragma unroll
      for (int p = 0; p < P; ++p) {
        // 32 adjacent threads hold a block's 32 values (threads is a
        // multiple of 32, K too): the whole group is in or out of the row.
        const int64_t column = static_cast<int64_t>(p) * threads + tid;
        const float value = column < K ? x[p] : 0.0f;
        float maximum = fabsf(value);
        for (int offset = kQ8Values / 2; offset > 0; offset /= 2)
          maximum = fmaxf(maximum, __shfl_xor(maximum, offset, kQ8Values));
        const float scale = maximum / 127.0f;
        int quant = scale == 0.0f ? 0 : static_cast<int>(roundf(value / scale));
        quant = quant < -127 ? -127 : (quant > 127 ? 127 : quant);
        int sum = quant;
        for (int offset = kQ8Values / 2; offset > 0; offset /= 2)
          sum += __shfl_xor(sum, offset, kQ8Values);
        if (column < K) {
          hip_q8_1_block_t &block = blocks[column / kQ8Values];
          block.qs[column % kQ8Values] = static_cast<int8_t>(quant);
          if (column % kQ8Values == 0) {
            block.d = halfBits(scale);
            if (sumMode == 1) {
              const int16_t signedSum = static_cast<int16_t>(sum);
              __builtin_memcpy(&block.s, &signedSum, sizeof(signedSum));
            } else {
              block.s = halfBits(scale * static_cast<float>(sum));
            }
          }
        }
      }
      break;
    }
    default:
      break;
    }
  }
}

template <int P>
int launch(hipStream_t stream, const Program &program, int registers,
           int64_t rows, int64_t K, int threads, int sumMode) {
  const dim3 grid(static_cast<unsigned>(rows));
  if (registers <= 4)
    hipLaunchKernelGGL((rowProgramKernel<P, 4>), grid, dim3(threads), 0, stream,
                       program, K, sumMode);
  else
    hipLaunchKernelGGL((rowProgramKernel<P, HIP_ROW_PROGRAM_MAX_REGISTERS>),
                       grid, dim3(threads), 0, stream, program, K, sumMode);
  return 0;
}

} // namespace

extern "C" int hip_row_program(void *stream, const void *const *rows,
                               int row_count_inputs, int half_rows,
                               const float *const *vectors, int vector_count,
                               void *const *outputs, int output_count,
                               const int32_t *code, int instructions,
                               int registers, int64_t rows_count, int64_t K) {
  if (!rows || !outputs || !code || row_count_inputs < 0 ||
      row_count_inputs > HIP_ROW_PROGRAM_MAX_ROWS || vector_count < 0 ||
      vector_count > HIP_ROW_PROGRAM_MAX_VECTORS || output_count <= 0 ||
      output_count > HIP_ROW_PROGRAM_MAX_OUTPUTS || instructions <= 0 ||
      instructions > HIP_ROW_PROGRAM_MAX_INSTRUCTIONS || registers <= 0 ||
      registers > HIP_ROW_PROGRAM_MAX_REGISTERS || rows_count < 0 || K <= 0 ||
      rows_count > 0x7fffffff) {
    std::fprintf(stderr, "[custom_kernels] hip_row_program: invalid "
                         "arguments\n");
    return -1;
  }
  if (rows_count == 0)
    return 0;
  Program program{};
  for (int i = 0; i < row_count_inputs; ++i)
    program.rows[i] = rows[i];
  for (int i = 0; i < vector_count; ++i)
    program.vectors[i] = vectors[i];
  for (int i = 0; i < output_count; ++i)
    program.outputs[i] = outputs[i];
  // A Q8_1 store writes whole 32-value blocks.
  for (int at = 0; at < instructions; ++at)
    if (code[4 * at] == HIP_ROW_STORE_Q8 && K % kQ8Values != 0) {
      std::fprintf(stderr, "[custom_kernels] hip_row_program: Q8_1 rows of "
                           "%lld values, not whole blocks\n",
                   static_cast<long long>(K));
      return -1;
    }
  std::memcpy(program.code, code, sizeof(int32_t) * 4 * instructions);
  program.instructions = instructions;
  program.rowCount = row_count_inputs;
  program.halfRows = half_rows;
  program.vectorCount = vector_count;
  for (int at = 0; at < instructions; ++at)
    if (code[4 * at] == HIP_ROW_MUL_SCALAR ||
        code[4 * at] == HIP_ROW_MIN_SCALAR ||
        code[4 * at] == HIP_ROW_MAX_SCALAR)
      program.scalarVectors |= 1 << code[4 * at + 3];
  // The fewest values a thread that keep the threads within a workgroup.
  // (More threads with fewer values each: an instruction's work a thread
  // is serial.)
  int perThread = 0;
  for (int candidate : {1, 2, 3, 4, 6, 8})
    if (perThread == 0 && (K + candidate - 1) / candidate <= kMaxThreads)
      perThread = candidate;
  if (perThread == 0)
    perThread = 8;
  const int64_t columns = (K + perThread - 1) / perThread;
  if (columns > kMaxThreads) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_row_program: rows of %lld "
                 "values exceed a workgroup\n",
                 static_cast<long long>(K));
    return -1;
  }
  const int threads = static_cast<int>((columns + 31) / 32 * 32);
  // One row's Q8_1 sums are integers (hip/kquant_abi.h).
  const int sumMode = rows_count == 1 ? 1 : 0;
  auto *s = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  switch (perThread) {
  case 1:
    launch<1>(s, program, registers, rows_count, K, threads, sumMode);
    break;
  case 2:
    launch<2>(s, program, registers, rows_count, K, threads, sumMode);
    break;
  case 3:
    launch<3>(s, program, registers, rows_count, K, threads, sumMode);
    break;
  case 4:
    launch<4>(s, program, registers, rows_count, K, threads, sumMode);
    break;
  case 6:
    launch<6>(s, program, registers, rows_count, K, threads, sumMode);
    break;
  default:
    launch<8>(s, program, registers, rows_count, K, threads, sumMode);
    break;
  }
  return static_cast<int>(hipGetLastError());
}

#if defined(HIP_EP_STATIC_LDS)
namespace {

__device__ __forceinline__ const float *pickRowPtr(int idx, const float *r0,
                                                   const float *r1,
                                                   const float *r2,
                                                   const float *r3) {
  return idx == 0 ? r0 : (idx == 1 ? r1 : (idx == 2 ? r2 : r3));
}

__device__ __forceinline__ const float *
pickVecPtr(int idx, const float *v0, const float *v1, const float *v2,
           const float *v3, const float *v4, const float *v5, const float *v6,
           const float *v7) {
  switch (idx) {
  case 0:
    return v0;
  case 1:
    return v1;
  case 2:
    return v2;
  case 3:
    return v3;
  case 4:
    return v4;
  case 5:
    return v5;
  case 6:
    return v6;
  default:
    return v7;
  }
}

__device__ __forceinline__ void *pickOutPtr(int dst, void *sec0, void *sec1,
                                            void *sec2, void *primaryOut,
                                            int primarySlot) {
  if (dst == primarySlot)
    return primaryOut;
  const int secIdx = dst < primarySlot ? dst : (dst - 1);
  return secIdx == 0 ? sec0 : (secIdx == 1 ? sec1 : sec2);
}

template <int P, int R>
__device__ __forceinline__ void nativeRowProgramDevice(
    const float *__restrict__ r0, const float *__restrict__ r1,
    const float *__restrict__ r2, const float *__restrict__ r3,
    const float *__restrict__ v0, const float *__restrict__ v1,
    const float *__restrict__ v2, const float *__restrict__ v3,
    const float *__restrict__ v4, const float *__restrict__ v5,
    const float *__restrict__ v6, const float *__restrict__ v7,
    const int32_t *__restrict__ codeBuf, void *__restrict__ sec0,
    void *__restrict__ sec1, void *__restrict__ sec2,
    void *__restrict__ primaryOut, int64_t K, int32_t instructions,
    int32_t rowCount, int32_t vectorCount, int32_t scalarVectors,
    int32_t sumMode, int32_t primarySlot) {
  __shared__ float partials[2][kMaxThreads / 32];
  int parity = 0;
  __shared__ int4 code[HIP_ROW_PROGRAM_MAX_INSTRUCTIONS];
  for (int idx = static_cast<int>(threadIdx.x); idx < instructions;
       idx += static_cast<int>(blockDim.x)) {
    code[idx] = make_int4(codeBuf[4 * idx + 0], codeBuf[4 * idx + 1],
                          codeBuf[4 * idx + 2], codeBuf[4 * idx + 3]);
  }
  const int64_t row = blockIdx.x;
  const int threads = blockDim.x;
  const int tid = threadIdx.x;
  const int lane = tid % warpSize;
  const int wave = tid / warpSize;
  const int waves = (threads + warpSize - 1) / warpSize;
  RowFile<R> regs[P];
  RowFile<HIP_ROW_PROGRAM_MAX_SCALARS> scalars = 0.0f;
#pragma unroll
  for (int p = 0; p < P; ++p)
    regs[p] = 0.0f;
  RowFile<HIP_ROW_PROGRAM_MAX_ROWS> inputs[P];
  RowFile<HIP_ROW_PROGRAM_MAX_VECTORS> vectors[P];
#pragma unroll
  for (int i = 0; i < HIP_ROW_PROGRAM_MAX_ROWS; ++i) {
    const float *rp = pickRowPtr(i, r0, r1, r2, r3);
#pragma unroll
    for (int p = 0; p < P; ++p) {
      const int64_t column = static_cast<int64_t>(p) * threads + tid;
      inputs[p][i] =
          (i < rowCount && rp && column < K) ? rp[row * K + column] : 0.0f;
    }
  }
#pragma unroll
  for (int v = 0; v < HIP_ROW_PROGRAM_MAX_VECTORS; ++v) {
    const float *vp = pickVecPtr(v, v0, v1, v2, v3, v4, v5, v6, v7);
    const bool scalar = (scalarVectors >> v) & 1;
#pragma unroll
    for (int p = 0; p < P; ++p) {
      const int64_t column = static_cast<int64_t>(p) * threads + tid;
      vectors[p][v] = (v < vectorCount && vp)
                          ? (scalar ? vp[0] : (column < K ? vp[column] : 0.0f))
                          : 0.0f;
    }
  }

  __syncthreads();
  for (int at = 0; at < instructions; ++at) {
    const int4 instruction = code[at];
    const int op = __builtin_amdgcn_readfirstlane(instruction.x);
    const int dst = __builtin_amdgcn_readfirstlane(instruction.y);
    const int a = __builtin_amdgcn_readfirstlane(instruction.z);
    const int b = __builtin_amdgcn_readfirstlane(instruction.w);
    float x[P], y[P];
    switch (op) {
    case HIP_ROW_LOAD:
      readRow(inputs, a, x);
      writeRow(regs, dst, x);
      break;
    case HIP_ROW_RMS: {
      readRow(regs, a, x);
      float squares = 0.0f;
#pragma unroll
      for (int p = 0; p < P; ++p)
        squares += x[p] * x[p];
      for (int offset = warpSize / 2; offset > 0; offset /= 2)
        squares += __shfl_xor(squares, offset);
      if (lane == 0)
        partials[parity][wave] = squares;
      __syncthreads();
      float total = lane < waves ? partials[parity][lane] : 0.0f;
      for (int offset = warpSize / 2; offset > 0; offset /= 2)
        total += __shfl_xor(total, offset);
      parity ^= 1;
      float epsilon;
      __builtin_memcpy(&epsilon, &b, sizeof(epsilon));
      scalars[dst] = rsqrtf(total / static_cast<float>(K) + epsilon);
      break;
    }
    case HIP_ROW_SCALE: {
      const float scale = scalars[b];
      readRow(regs, a, x);
#pragma unroll
      for (int p = 0; p < P; ++p)
        x[p] *= scale;
      writeRow(regs, dst, x);
      break;
    }
    case HIP_ROW_MUL_VECTOR:
    case HIP_ROW_MUL_SCALAR:
    case HIP_ROW_ADD_VECTOR:
      readRow(regs, a, x);
      readRow(vectors, b, y);
#pragma unroll
      for (int p = 0; p < P; ++p)
        x[p] = op == HIP_ROW_ADD_VECTOR ? x[p] + y[p] : x[p] * y[p];
      writeRow(regs, dst, x);
      break;
    case HIP_ROW_ADD:
    case HIP_ROW_MUL:
      readRow(regs, a, x);
      readRow(regs, b, y);
#pragma unroll
      for (int p = 0; p < P; ++p)
        x[p] = op == HIP_ROW_ADD ? x[p] + y[p] : x[p] * y[p];
      writeRow(regs, dst, x);
      break;
    case HIP_ROW_STORE: {
      readRow(regs, a, x);
      void *rawOut = pickOutPtr(dst, sec0, sec1, sec2, primaryOut, primarySlot);
      if (rawOut) {
        float *out = static_cast<float *>(rawOut) + row * K;
#pragma unroll
        for (int p = 0; p < P; ++p) {
          const int64_t column = static_cast<int64_t>(p) * threads + tid;
          if (column < K)
            out[column] = x[p];
        }
      }
      break;
    }
    case HIP_ROW_STORE_Q8: {
      readRow(regs, a, x);
      void *rawOut = pickOutPtr(dst, sec0, sec1, sec2, primaryOut, primarySlot);
      if (rawOut) {
        auto *blocks =
            static_cast<hip_q8_1_block_t *>(rawOut) + row * (K / kQ8Values);
#pragma unroll
        for (int p = 0; p < P; ++p) {
          const int64_t column = static_cast<int64_t>(p) * threads + tid;
          const float value = column < K ? x[p] : 0.0f;
          float maximum = fabsf(value);
          for (int offset = kQ8Values / 2; offset > 0; offset /= 2)
            maximum = fmaxf(maximum, __shfl_xor(maximum, offset, kQ8Values));
          const float scale = maximum / 127.0f;
          int quant =
              scale == 0.0f ? 0 : static_cast<int>(roundf(value / scale));
          quant = quant < -127 ? -127 : (quant > 127 ? 127 : quant);
          int sum = quant;
          for (int offset = kQ8Values / 2; offset > 0; offset /= 2)
            sum += __shfl_xor(sum, offset, kQ8Values);
          if (column < K) {
            hip_q8_1_block_t &block = blocks[column / kQ8Values];
            block.qs[column % kQ8Values] = static_cast<int8_t>(quant);
            if (column % kQ8Values == 0) {
              block.d = halfBits(scale);
              if (sumMode == 1) {
                const int16_t signedSum = static_cast<int16_t>(sum);
                __builtin_memcpy(&block.s, &signedSum, sizeof(signedSum));
              } else {
                block.s = halfBits(scale * static_cast<float>(sum));
              }
            }
          }
        }
      }
      break;
    }
    default:
      break;
    }
  }
}

} // namespace

#define HIPEP_DEFINE_ROW_PROGRAM_NATIVE(P_VAL, R_VAL)                          \
  extern "C" __global__ __launch_bounds__(kMaxThreads) void                    \
      hipep_native_row_program_p##P_VAL##_r##R_VAL(                            \
          const float *__restrict__ r0, const float *__restrict__ r1,          \
          const float *__restrict__ r2, const float *__restrict__ r3,          \
          const float *__restrict__ v0, const float *__restrict__ v1,          \
          const float *__restrict__ v2, const float *__restrict__ v3,          \
          const float *__restrict__ v4, const float *__restrict__ v5,          \
          const float *__restrict__ v6, const float *__restrict__ v7,          \
          const int32_t *__restrict__ codeBuf, void *__restrict__ sec0,        \
          void *__restrict__ sec1, void *__restrict__ sec2,                    \
          void *__restrict__ primaryOut, int64_t K, int32_t instructions,      \
          int32_t rowCount, int32_t vectorCount, int32_t scalarVectors,        \
          int32_t sumMode, int32_t primarySlot) {                              \
    nativeRowProgramDevice<P_VAL, R_VAL>(                                      \
        r0, r1, r2, r3, v0, v1, v2, v3, v4, v5, v6, v7, codeBuf, sec0, sec1,   \
        sec2, primaryOut, K, instructions, rowCount, vectorCount,              \
        scalarVectors, sumMode, primarySlot);                                  \
  }

HIPEP_DEFINE_ROW_PROGRAM_NATIVE(1, 4)
HIPEP_DEFINE_ROW_PROGRAM_NATIVE(1, 8)
HIPEP_DEFINE_ROW_PROGRAM_NATIVE(2, 4)
HIPEP_DEFINE_ROW_PROGRAM_NATIVE(2, 8)
HIPEP_DEFINE_ROW_PROGRAM_NATIVE(3, 4)
HIPEP_DEFINE_ROW_PROGRAM_NATIVE(3, 8)
HIPEP_DEFINE_ROW_PROGRAM_NATIVE(4, 4)
HIPEP_DEFINE_ROW_PROGRAM_NATIVE(4, 8)
HIPEP_DEFINE_ROW_PROGRAM_NATIVE(6, 4)
HIPEP_DEFINE_ROW_PROGRAM_NATIVE(6, 8)
HIPEP_DEFINE_ROW_PROGRAM_NATIVE(8, 4)
HIPEP_DEFINE_ROW_PROGRAM_NATIVE(8, 8)

#undef HIPEP_DEFINE_ROW_PROGRAM_NATIVE
#endif // HIP_EP_STATIC_LDS

/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIPDNN_EP_HIPBLASLT_GEMM_LUT_H
#define HIPDNN_EP_HIPBLASLT_GEMM_LUT_H

#include <cstddef>
#include <cstdint>

// wrap_gemm's offline hipBLASLt LUT
// (lib/Runtime/Kernels/hip/autotune/hipblaslt_gemm/README.md). The tables
// (lut/<arch>.fb) and their resolver live in custom_kernels_<arch>;
// real/gemm.cpp, compiled to bitcode, reaches them through the extern "C"
// functions below, as real/gqa.cpp does the GQA tables. Only functions cross
// the JIT boundary: a data symbol in runtime.bc does not cross it safely on
// Windows. The resolver reads no device state, so the arch and CU count come
// from the caller and the unit test needs no GPU.
#ifndef HIP_KERNEL_API
#if defined(_WIN32)
#if defined(HIP_CUSTOM_KERNELS_EXPORTS)
#define HIP_KERNEL_API __declspec(dllexport)
#else
#define HIP_KERNEL_API
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define HIP_KERNEL_API __attribute__((visibility("default")))
#else
#define HIP_KERNEL_API
#endif
#endif // HIP_KERNEL_API

// One embedded table's header.
struct HipblasltGemmLutInfo {
  char gpu_arch[32];
  int32_t cu_count; // 0 = any
  int32_t hipblaslt_version;
  char hipblaslt_revision[64];
  uint32_t rows;
};

// One row of a table.
struct HipblasltGemmLutRow {
  int64_t m, n, k;
  int32_t trans_a, trans_b;
  int32_t type_code; // wrap_gemm typeCode
  int32_t bias;      // fused bias epilogue
  int32_t solution;
  uint64_t kernel_hash;
};

extern "C" {

// The table measured on this GPU (arch and multiProcessorCount; a table with
// cu_count 0 fits any) with this hipBLASLt build: its index, with its header
// in *info. Returns -1 when there is none; *info then holds a table that fits
// this GPU but was measured with another hipBLASLt build (an SDK or packaging
// mismatch), or rows == 0 when no table fits the GPU at all.
HIP_KERNEL_API int hip_hipblaslt_gemm_lut_select(const char *gpu_arch,
                                                 int cu_count,
                                                 int hipblaslt_version,
                                                 const char *hipblaslt_revision,
                                                 HipblasltGemmLutInfo *info);

// The row of table `table` for this exact problem: 1 with its solution index
// and kernel name hash, or 0 when the table has none.
HIP_KERNEL_API int hip_hipblaslt_gemm_lut_find(int table, int64_t m, int64_t n,
                                               int64_t k, int trans_a,
                                               int trans_b, int type_code,
                                               int bias, int32_t *solution,
                                               uint64_t *kernel_hash);

// Diagnostics and tests: the tables embedded in this DLL that passed
// verification, and their rows.
HIP_KERNEL_API int hip_hipblaslt_gemm_lut_table_count();
HIP_KERNEL_API int
hip_hipblaslt_gemm_lut_table_info(int table, HipblasltGemmLutInfo *info);
HIP_KERNEL_API int hip_hipblaslt_gemm_lut_row(int table, uint32_t index,
                                              HipblasltGemmLutRow *row);

// 64-bit FNV-1a of a kernel name, as the tables store it.
HIP_KERNEL_API uint64_t hip_hipblaslt_gemm_lut_kernel_hash(const char *name,
                                                           size_t len);

} // extern "C"

#endif // HIPDNN_EP_HIPBLASLT_GEMM_LUT_H

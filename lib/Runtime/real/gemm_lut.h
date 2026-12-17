/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once
// wrap_gemm's offline hipBLASLt LUT (gemm_lut/README.md). The rows come from
// gemm_lut/lut/<arch>.json, turned into gemm_lut_tables.inc at configure time
// by lib/Runtime/CMakeLists.txt. Nothing here touches HIP, so the GPU-free
// unit test reads the same tables through the same lookups.

#include <cstddef>
#include <cstdint>
#include <cstring>

struct GemmLutRow {
  int64_t m, n, k;
  int8_t trans_a, trans_b;
  int8_t type_code;     // wrap_gemm typeCode
  int8_t bias_epilogue; // the GemmCacheKey flag
  int32_t solution;     // hipblaslt_ext::getIndexFromAlgo of the measured algo
  uint64_t kernel_hash; // gemmLutKernelHash of its getKernelNameFromAlgo
};

struct GemmLutTable {
  const char *gpu_arch;           // gcnArchName up to the first ':'
  int32_t cu_count;               // multiProcessorCount measured on; 0 = any
  int32_t hipblaslt_version;      // hipblasLtGetVersion
  const char *hipblaslt_revision; // hipblasLtGetGitRevision
  const GemmLutRow *rows;
  size_t count;
};

#include "gemm_lut_tables.inc" // kGemmLutTables, kGemmLutTableCount

// 64-bit FNV-1a. hipBLASLt kernel names run to a kilobyte, so a row carries
// this hash of the name (scripts/gemm_lut.py writes the same) instead.
inline uint64_t gemmLutKernelHash(const char *name, size_t len) {
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < len; ++i) {
    h ^= static_cast<unsigned char>(name[i]);
    h *= 0x100000001b3ULL;
  }
  return h;
}

// Whether `t` was measured on this GPU: its arch and, when the table records
// one, its multiProcessorCount. The fastest tile depends on how many
// workgroups fill the GPU, so a table measured on one SKU of an arch does not
// speak for another.
inline bool gemmLutTableFitsGpu(const GemmLutTable &t, const char *arch,
                                int32_t cu_count) {
  return std::strcmp(t.gpu_arch, arch) == 0 &&
         (t.cu_count == 0 || t.cu_count == cu_count);
}

// The table measured on this GPU with this hipBLASLt build, or null. A
// solution index names a kernel only within the hipBLASLt build and kernel
// library it was read from, so another build gets no table rather than other
// kernels.
inline const GemmLutTable *findGemmLutTable(const char *arch, int32_t cu_count,
                                            int32_t version,
                                            const char *revision) {
  for (size_t i = 0; i < kGemmLutTableCount; ++i) {
    const GemmLutTable &t = kGemmLutTables[i];
    if (t.hipblaslt_version == version &&
        gemmLutTableFitsGpu(t, arch, cu_count) &&
        std::strcmp(t.hipblaslt_revision, revision) == 0)
      return &t;
  }
  return nullptr;
}

// A table measured on this GPU with any hipBLASLt build, or null. When
// findGemmLutTable finds none but this does, the loaded hipBLASLt is not the
// one the table was measured with: an SDK or packaging mismatch.
inline const GemmLutTable *findGemmLutTableAnyBuild(const char *arch,
                                                    int32_t cu_count) {
  for (size_t i = 0; i < kGemmLutTableCount; ++i)
    if (gemmLutTableFitsGpu(kGemmLutTables[i], arch, cu_count))
      return &kGemmLutTables[i];
  return nullptr;
}

inline const GemmLutRow *findGemmLutRow(const GemmLutTable &t, int64_t m,
                                        int64_t n, int64_t k, int64_t trans_a,
                                        int64_t trans_b, int64_t type_code,
                                        bool bias_epilogue) {
  for (size_t i = 0; i < t.count; ++i) {
    const GemmLutRow &r = t.rows[i];
    if (r.m == m && r.n == n && r.k == k && r.trans_a == trans_a &&
        r.trans_b == trans_b && r.type_code == type_code &&
        (r.bias_epilogue != 0) == bias_epilogue)
      return &r;
  }
  return nullptr;
}

/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

/* GPU-free checks of wrap_gemm's offline hipBLASLt LUT through the resolver
 * that ships in custom_kernels_<arch> (hipblaslt_gemm_lut.cpp), linked here
 * with every committed lut/<arch>.fb: each table loads, holds only rows
 * wrap_gemm can ask for, finds each row by its own key, and is selected only
 * for the GPU (arch and CU count) and hipBLASLt build it was measured on.
 */
#include "hipblaslt_gemm_lut.h"

#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <tuple>

static int failures = 0;

#define CHECK(cond, msg)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__);   \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

static void testKernelHash() {
  // FNV-1a test vectors.
  CHECK(hip_hipblaslt_gemm_lut_kernel_hash("", 0) == 0xcbf29ce484222325ULL,
        "empty string");
  CHECK(hip_hipblaslt_gemm_lut_kernel_hash("a", 1) == 0xaf63dc4c8601ec8cULL,
        "\"a\"");
  CHECK(hip_hipblaslt_gemm_lut_kernel_hash("foobar", 6) ==
            0x85944171f73967e8ULL,
        "\"foobar\"");
}

static void testTables() {
  const int count = hip_hipblaslt_gemm_lut_table_count();
#ifdef GEMM_LUT_FB_COUNT
  CHECK(count == GEMM_LUT_FB_COUNT, "every committed lut/*.fb loads");
#endif
  HipblasltGemmLutInfo none;
  CHECK(hip_hipblaslt_gemm_lut_select("gfx0", 0, 0, "", &none) < 0 &&
            none.rows == 0,
        "an unknown GPU gets no table");
  for (int t = 0; t < count; ++t) {
    HipblasltGemmLutInfo info;
    CHECK(hip_hipblaslt_gemm_lut_table_info(t, &info), "table info");
    const std::string arch = info.gpu_arch;
    const int cu = info.cu_count;
    CHECK(arch.rfind("gfx", 0) == 0 && arch.find(':') == std::string::npos,
          "gpu_arch is a bare gfx name");
    CHECK(cu >= 0, "cu_count is 0 (any) or a CU count");
    CHECK(info.hipblaslt_version > 0, "hipblaslt_version is set");
    CHECK(info.hipblaslt_revision[0] != '\0', "hipblaslt_revision is set");
    CHECK(info.rows > 0, "a table has rows");

    HipblasltGemmLutInfo got;
    CHECK(hip_hipblaslt_gemm_lut_select(info.gpu_arch, cu,
                                        info.hipblaslt_version,
                                        info.hipblaslt_revision, &got) == t,
          "a table is the only one for its GPU and hipBLASLt build");
    CHECK(hip_hipblaslt_gemm_lut_select(info.gpu_arch, cu,
                                        info.hipblaslt_version + 1,
                                        info.hipblaslt_revision, &got) < 0 &&
              got.rows == info.rows,
          "another hipBLASLt version gets no table, and reports this one");
    CHECK(hip_hipblaslt_gemm_lut_select(info.gpu_arch, cu,
                                        info.hipblaslt_version, "", &got) < 0,
          "another hipBLASLt revision gets no table");
    CHECK(hip_hipblaslt_gemm_lut_select("gfx0", cu, info.hipblaslt_version,
                                        info.hipblaslt_revision, &got) < 0 &&
              got.rows == 0,
          "another arch gets no table");
    if (cu != 0)
      CHECK(hip_hipblaslt_gemm_lut_select(info.gpu_arch, cu + 1,
                                          info.hipblaslt_version,
                                          info.hipblaslt_revision, &got) < 0 &&
                got.rows == 0,
            "another CU count gets no table");

    std::set<std::tuple<int64_t, int64_t, int64_t, int, int, int, int>> keys;
    for (uint32_t i = 0; i < info.rows; ++i) {
      HipblasltGemmLutRow r;
      CHECK(hip_hipblaslt_gemm_lut_row(t, i, &r), "row");
      CHECK(r.m > 0 && r.n > 0 && r.k > 0, "positive M, N, K");
      CHECK(r.type_code >= 0 && r.type_code <= 3, "a wrap_gemm typeCode");
      CHECK(r.bias == 0 || r.type_code != 2,
            "wrap_gemm has no f64 bias epilogue");
      CHECK(r.solution >= 0, "a hipBLASLt solution index");
      CHECK(keys.insert(
                    {r.m, r.n, r.k, r.trans_a, r.trans_b, r.type_code, r.bias})
                .second,
            "one row per key");
      int32_t solution = -1;
      uint64_t hash = 0;
      CHECK(hip_hipblaslt_gemm_lut_find(t, r.m, r.n, r.k, r.trans_a, r.trans_b,
                                        r.type_code, r.bias, &solution,
                                        &hash) &&
                solution == r.solution && hash == r.kernel_hash,
            "a row is found by its key");
      const bool other_bias =
          hip_hipblaslt_gemm_lut_find(t, r.m, r.n, r.k, r.trans_a, r.trans_b,
                                      r.type_code, !r.bias, &solution, &hash);
      CHECK(!other_bias || solution != r.solution || hash != r.kernel_hash ||
                keys.count({r.m, r.n, r.k, r.trans_a, r.trans_b, r.type_code,
                            !r.bias}),
            "the bias epilogue is part of the key");
    }
    int32_t solution;
    uint64_t hash;
    CHECK(
        !hip_hipblaslt_gemm_lut_find(t, 0, 0, 0, 0, 0, 0, 0, &solution, &hash),
        "an absent key misses");
  }
  int32_t solution;
  uint64_t hash;
  CHECK(!hip_hipblaslt_gemm_lut_find(count, 1, 1, 1, 0, 0, 0, 0, &solution,
                                     &hash),
        "an invalid table index misses");
}

int main() {
  testKernelHash();
  testTables();
  if (failures) {
    std::fprintf(stderr, "%d check(s) failed\n", failures);
    return 1;
  }
  std::printf("gemm LUT: %d table(s) ok\n",
              hip_hipblaslt_gemm_lut_table_count());
  return 0;
}

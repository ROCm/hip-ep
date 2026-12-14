/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

/* GPU-free checks of wrap_gemm's offline LUT (lib/Runtime/real/gemm_lut.h):
 * the committed tables, compiled from lib/Runtime/real/gemm_lut/lut/*.json by
 * the same configure step that feeds the runtime bitcode, hold only rows
 * wrap_gemm can ask for, each found by its own key, and a table answers only
 * the arch and hipBLASLt build it is stamped with (the one it was measured on,
 * or the SDK's when that ships the same Tensile library).
 */
#include "gemm_lut.h"

#include <cstdio>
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
  // FNV-1a test vectors; scripts/gemm_lut.py kernel_hash writes the same.
  CHECK(gemmLutKernelHash("", 0) == 0xcbf29ce484222325ULL, "empty string");
  CHECK(gemmLutKernelHash("a", 1) == 0xaf63dc4c8601ec8cULL, "\"a\"");
  CHECK(gemmLutKernelHash("foobar", 6) == 0x85944171f73967e8ULL, "\"foobar\"");
}

static void testTables() {
  CHECK(kGemmLutTableCount > 0, "at least one table is committed");
  for (size_t t = 0; t < kGemmLutTableCount; ++t) {
    const GemmLutTable &table = kGemmLutTables[t];
    const std::string arch = table.gpu_arch;
    CHECK(arch.rfind("gfx", 0) == 0 && arch.find(':') == std::string::npos,
          "gpu_arch is a bare gfx name");
    CHECK(table.hipblaslt_version > 0, "hipblaslt_version is set");
    CHECK(table.hipblaslt_revision[0] != '\0', "hipblaslt_revision is set");
    CHECK(table.count > 0, "a table has rows");
    CHECK(findGemmLutTable(table.gpu_arch, table.hipblaslt_version,
                           table.hipblaslt_revision) == &table,
          "a table is the only one for its arch and hipBLASLt build");
    CHECK(!findGemmLutTable(table.gpu_arch, table.hipblaslt_version + 1,
                            table.hipblaslt_revision),
          "another hipBLASLt version gets no table");
    CHECK(!findGemmLutTable(table.gpu_arch, table.hipblaslt_version, ""),
          "another hipBLASLt revision gets no table");
    CHECK(!findGemmLutTable("gfx0", table.hipblaslt_version,
                            table.hipblaslt_revision),
          "another arch gets no table");

    std::set<std::tuple<int64_t, int64_t, int64_t, int, int, int, int>> keys;
    for (size_t i = 0; i < table.count; ++i) {
      const GemmLutRow &r = table.rows[i];
      CHECK(r.m > 0 && r.n > 0 && r.k > 0, "positive M, N, K");
      CHECK((r.trans_a == 0 || r.trans_a == 1) &&
                (r.trans_b == 0 || r.trans_b == 1),
            "transposes are 0 or 1");
      CHECK(r.type_code >= 0 && r.type_code <= 3, "a wrap_gemm typeCode");
      CHECK(r.bias_epilogue == 0 || (r.bias_epilogue == 1 && r.type_code != 2),
            "wrap_gemm has no f64 bias epilogue");
      CHECK(r.solution >= 0, "a hipBLASLt solution index");
      CHECK(keys.insert({r.m, r.n, r.k, r.trans_a, r.trans_b, r.type_code,
                         r.bias_epilogue})
                .second,
            "one row per key");
      CHECK(findGemmLutRow(table, r.m, r.n, r.k, r.trans_a, r.trans_b,
                           r.type_code, r.bias_epilogue != 0) == &r,
            "a row is found by its key");
      CHECK(findGemmLutRow(table, r.m, r.n, r.k, r.trans_a, r.trans_b,
                           r.type_code, r.bias_epilogue == 0) != &r,
            "the bias epilogue is part of the key");
    }
    CHECK(!findGemmLutRow(table, 0, 0, 0, 0, 0, 0, false),
          "an absent key misses");
  }
}

int main() {
  testKernelHash();
  testTables();
  if (failures) {
    std::fprintf(stderr, "%d check(s) failed\n", failures);
    return 1;
  }
  std::printf("gemm LUT: %zu table(s) ok\n", kGemmLutTableCount);
  return 0;
}

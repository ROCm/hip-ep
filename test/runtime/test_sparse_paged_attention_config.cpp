/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "../../lib/Runtime/Kernels/hip/autotune/sparse_paged_attention/sparse_paged_attention_autotune.h"
#include <cstdlib>
#include <iostream>
#include <set>
#include <stdexcept>
using namespace hipdnn_ep;
static int checks = 0;
static void expect(bool yes, const char *message) {
  ++checks;
  if (!yes)
    throw std::runtime_error(message);
}
int main() {
  try {
    expect(sparsePagedSplitCapacity(0, 2, 2048) == 1, "zero-row capacity");
    expect(sparsePagedSplitCapacity(1, 2, 0) == 1, "empty selection");
    expect(sparsePagedSplitCapacity(1, 2, 32) == 1, "one tile");
    expect(sparsePagedSplitCapacity(1, 2, 33) == 2, "unaligned tile");
    expect(sparsePagedSplitCapacity(1, 2, 2048) == 64,
           "legacy decode capacity");
    expect(sparsePagedSplitCapacity(8192, 2, 2048) == 1,
           "prefill grid capacity");
    expect(sparsePagedSplitCapacity(INT64_MAX, INT64_MAX, INT64_MAX) == 1,
           "overflow-safe public workspace bound");
    SparsePagedRequest q{1, 1, 16, 2, 256, 256, 2048, 0, 8192}, parsed{};
    expect(sparsePagedParseKey(sparsePagedKey(q).c_str(), parsed),
           "key roundtrip");
    expect(parsed.selected_capacity == 2048 && parsed.tokens == 1 &&
               parsed.kv_capacity == 8192,
           "capacity retained");
    for (const char *bad :
         {"b1_t1_h16_g2_d256_s256_k2048_z0_tail",
          "b1_t1_h16_g2_d256_s256_k99999999999999999999999999999_z0",
          "b1_t1_h16_g2_d256_s256_k-1_z0", "b1_t1_h16_g3_d256_s256_k2048_z0",
          "b1_t1_h16_g2_d512_s256_k2048_z0", "b0_t1_h16_g2_d256_s256_k2048_z0"})
      expect(!sparsePagedParseKey(bad, parsed), "malformed or unsupported key");
    expect(!sparsePagedConfigValid(q, {3, 1}), "uncompiled wave count");
    expect(!sparsePagedConfigValid(q, {4, 65}), "workspace capacity limit");
    expect(!sparsePagedConfigValid(q, {4, -1}), "negative split count");
    expect(!sparsePagedConfigValid(q, {2, 1}),
           "spilling D256 wave count excluded");
    SparsePagedRequest small = q;
    small.dim = 128;
    expect(!sparsePagedConfigValid(small, {1, 1}),
           "spilling D128 wave count excluded");
    expect(!sparsePagedParseKey("b1_t1_h16_g2_d256_s256_k2048_z0_c0", parsed),
           "zero logical capacity rejected");
    const int lengths[] = {0, 1, 3, 16, 129, 8192};
    const int caps[] = {0, 1, 31, 32, 33, 65, 511, 2048};
    for (int d : {128, 256})
      for (int b : {1, 3})
        for (int t : lengths)
          for (int k : caps) {
            SparsePagedRequest r{b, t, 16, 2, d, 31, k, 0};
            const auto candidates = sparsePagedCandidates(r);
            expect(!candidates.empty(), "catalog default");
            const auto original = sparsePagedDefault(r);
            expect(candidates[0].waves == original.waves &&
                       candidates[0].splits == 0,
                   "default remains candidate zero");
            const int max_splits = sparsePagedSplitCapacity(t, 2, k);
            std::set<std::string> seen;
            for (auto c : candidates) {
              expect(sparsePagedConfigValid(r, c), "candidate legal");
              expect(sparsePagedSplits(r, c) <= max_splits,
                     "unchanged workspace sufficient");
              expect(seen.insert(sparsePagedConfigText(r, c)).second,
                     "catalog normalized identity unique");
            }
            const auto key = sparsePagedKey(r);
            expect(sparsePagedParseKey(key.c_str(), parsed),
                   "all categorical keys roundtrip");
            expect(sparsePagedKey(parsed) == key, "lossless key");
            auto different = r;
            different.selected_capacity += 1;
            expect(sparsePagedKey(different) != key,
                   "selection width is a key field");
            different = r;
            different.zero_scale = 1;
            expect(sparsePagedKey(different) != key,
                   "zero scale is categorical");
          }
    std::cout << "PASS SparsePaged config contract: " << checks << " checks\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << "\n";
    return 1;
  }
}

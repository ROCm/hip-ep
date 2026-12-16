/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "constant_chunks.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace {

struct Entry {
  int64_t start, bytes;
  bool disk = false;
  int64_t offset() const { return start; }
  int64_t size() const { return bytes; }
  bool disk_resident() const { return disk; }
};

struct Constants {
  std::vector<Entry> entries;
  size_t size() const { return entries.size(); }
  const Entry *Get(size_t i) const { return &entries[i]; }
};

#define CHECK(expr)                                                            \
  do {                                                                         \
    if (!(expr)) {                                                             \
      std::fprintf(stderr, "Failed at line %d: %s\n", __LINE__, #expr);        \
      return 1;                                                                \
    }                                                                          \
  } while (false)

} // namespace

int main() {
  using namespace hipdnn_ep;
  // Two exact-fit chunks separated by padding, with a disk-only entry in
  // between. Reuse the original file offsets for both upload paths.
  Constants constants{
      {{0, 3}, {4, 4}, {0, 1024, true}, {8, 0}, {12, 2}, {16, 4}}};
  ConstantChunk chunks[6]{};
  CHECK(planConstantChunks(constants, 8, chunks) == 2);
  CHECK(chunks[0].offset == 0 && chunks[0].size == 8);
  CHECK(chunks[1].offset == 12 && chunks[1].size == 8);
  char first[8], second[8];
  chunks[0].base = first;
  chunks[1].base = second;
  void *ptrs[6]{};
  fixupConstantPointers(constants, chunks, 2, ptrs);
  CHECK(ptrs[0] == first && ptrs[1] == first + 4);
  CHECK(!ptrs[2] && !ptrs[3]);
  CHECK(ptrs[4] == second && ptrs[5] == second + 4);
  char file[] = "0123456789abcdefghij";
  for (size_t i = 0; i < 2; ++i)
    std::memcpy(chunks[i].base, file + chunks[i].offset, chunks[i].size);
  CHECK(!std::memcmp(ptrs[5], "ghij", 4));
  ConstantChunk single{0, 20, file};
  fixupConstantPointers(constants, &single, 1, ptrs);
  CHECK(ptrs[4] == file + 12 && ptrs[5] == file + 16);

  // No multi-GiB allocation is needed to exercise 64-bit arithmetic.
  constexpr int64_t limit = int64_t{4} << 30;
  Constants large{{{0, limit}, {limit, limit + 64}, {2 * limit + 64, 1}}};
  CHECK(planConstantChunks(large, limit, chunks) == 3);
  CHECK(chunks[1].size == limit + 64 && chunks[2].offset == 2 * limit + 64);
  CHECK(planConstantChunks(Constants{{{0, 64, true}}}, limit, chunks) == 0);
  CHECK(planConstantChunks(Constants{{{0, 12}, {8, 4}}}, limit, chunks) == 0);
  return 0;
}

/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// gunzip() on small streams of every block type, on damaged ones, and on the
// checked-in problem-cache tables. Arguments: pairs of <table.fb> <table.gz>.

#include "gunzip.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

using Bytes = std::vector<uint8_t>;

int gFailures = 0;

void expect(bool cond, const std::string &message) {
  if (cond)
    return;
  std::fprintf(stderr, "FAIL: %s\n", message.c_str());
  ++gFailures;
}

// Written by zlib: "tile tile tile tile" with the fixed code, "tile" stored,
// nothing, and "named" with an extra field, a file name, and a comment.
const std::vector<uint8_t> kFixed = {0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00,
                                     0x00, 0x02, 0x03, 0x2b, 0xc9, 0xcc, 0x49,
                                     0x55, 0x28, 0x41, 0x21, 0x00, 0xb0, 0xd8,
                                     0xab, 0xa0, 0x13, 0x00, 0x00, 0x00};
const std::vector<uint8_t> kStored = {0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00,
                                      0x00, 0x04, 0x03, 0x01, 0x04, 0x00, 0xfb,
                                      0xff, 0x74, 0x69, 0x6c, 0x65, 0x04, 0xa9,
                                      0x8f, 0x76, 0x04, 0x00, 0x00, 0x00};
const std::vector<uint8_t> kEmpty = {0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00,
                                     0x00, 0x02, 0x03, 0x03, 0x00, 0x00, 0x00,
                                     0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
const std::vector<uint8_t> kNamed = {
    0x1f, 0x8b, 0x08, 0x1c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03,
    0x03, 0x00, 0x61, 0x62, 0x63, 0x74, 0x2e, 0x66, 0x62, 0x00,
    0x6e, 0x6f, 0x74, 0x65, 0x00, 0xcb, 0x4b, 0xcc, 0x4d, 0x4d,
    0x01, 0x00, 0x87, 0xcc, 0xe0, 0x71, 0x05, 0x00, 0x00, 0x00};

constexpr size_t kLimit = size_t(64) << 20;

bool unpack(const Bytes &data, Bytes &output, size_t limit = kLimit) {
  std::string error;
  const bool ok =
      mlir::hip::gunzip(data.data(), data.size(), limit, output, error);
  expect(ok || (output.empty() && !error.empty()),
         "a refused stream leaves no output and says why");
  return ok;
}

void expectText(const Bytes &data, const std::string &text) {
  Bytes output;
  expect(unpack(data, output) &&
             std::string(output.begin(), output.end()) == text,
         "unpacks to \"" + text + "\"");
}

// No damaged stream may unpack to something else. A flipped bit in a header
// field that carries no data (time, OS, name) is harmless.
void expectDamageRefused(const Bytes &data, const Bytes &original, size_t step,
                         const std::string &name) {
  Bytes output;
  for (size_t i = 0; i < data.size(); i += step) {
    Bytes flipped = data;
    flipped[i] ^= 0x55;
    expect(!unpack(flipped, output) || output == original,
           name + ": a flipped byte gives other data at " + std::to_string(i));
    const Bytes cut(data.begin(), data.begin() + ptrdiff_t(i));
    expect(!unpack(cut, output),
           name + ": a cut stream is refused at " + std::to_string(i));
  }
}

Bytes readFile(const char *path) {
  std::ifstream file(path, std::ios::binary);
  return Bytes(std::istreambuf_iterator<char>(file), {});
}

} // namespace

int main(int argc, char **argv) {
  expectText(kFixed, "tile tile tile tile");
  expectText(kStored, "tile");
  expectText(kEmpty, "");
  expectText(kNamed, "named");

  Bytes output;
  std::string error;
  expect(!mlir::hip::gunzip(nullptr, 0, kLimit, output, error),
         "no data is refused");
  expect(!unpack(kFixed, output, 18), "more than the limit is refused");
  expect(unpack(kFixed, output, 19), "exactly the limit is accepted");
  Bytes longer = kFixed;
  longer.insert(longer.end() - 8, 0);
  expect(!unpack(longer, output), "bytes after the last block are refused");

  for (const Bytes *data : {&kFixed, &kStored, &kEmpty, &kNamed}) {
    Bytes original;
    expect(unpack(*data, original), "the undamaged stream is accepted");
    expectDamageRefused(*data, original, 1, "small stream");
  }

  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string name = argv[i];
    const Bytes table = readFile(argv[i]);
    const Bytes packed = readFile(argv[i + 1]);
    expect(!table.empty() && !packed.empty(), name + ": both files are read");
    expect(packed.size() < table.size(), name + ": gzip makes it smaller");
    expect(unpack(packed, output) && output == table,
           name + ": unpacks to the checked-in table");
    if (!packed.empty())
      expectDamageRefused(packed, table, packed.size() / 16 + 1, name);
  }

  if (gFailures != 0) {
    std::fprintf(stderr, "%d gunzip checks failed\n", gFailures);
    return 1;
  }
  return 0;
}

/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Structural checks of packed-matmul images (lib/Runtime/real/
// packed_matmul_image.h). GPU-free; plain main().

#include "packed_matmul_image.h"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

namespace {

using namespace hip::packed;

struct Spec {
  uint32_t version = 1;
  std::string processor = "gfx1151";
  uint32_t computeUnits = 40;
  uint32_t n = 65, k = 256;
  uint64_t packedBytes = 65 * 144;
  uint32_t storageBytes = 4;
  uint32_t resultCount = 3;
  std::vector<uint8_t> tables = {1, 2, 3, 4};
  std::vector<uint8_t> code = {0x7f, 'E', 'L', 'F', 0};
  std::string entry = "kernel";
  std::vector<uint32_t> workgroup = {64, 1, 1};
  uint32_t gridResult = 0;
  std::vector<std::pair<ArgumentSource, uint32_t>> arguments = {
      {ArgumentSource::Tables, 0},
      {ArgumentSource::Activation, 0},
      {ArgumentSource::Weights, 0},
      {ArgumentSource::Output, 0},
      {ArgumentSource::HostIndex, 2}};
};

std::vector<uint64_t> build(const Spec &s) {
  flatbuffers::FlatBufferBuilder b;
  std::vector<flatbuffers::Offset<Argument>> args;
  for (auto [source, index] : s.arguments)
    args.push_back(CreateArgument(b, source, index, UINT64_MAX));
  auto dispatch = CreateDispatch(
      b, b.CreateString(s.entry), b.CreateVector(s.code), s.gridResult,
      b.CreateVector(s.workgroup), b.CreateVector(args));
  std::vector<flatbuffers::Offset<Dispatch>> dispatches{dispatch};
  auto image =
      CreateImage(b, s.version, b.CreateString(s.processor), s.computeUnits,
                  s.n, s.k, s.packedBytes, s.storageBytes, s.resultCount,
                  b.CreateVector(s.tables), b.CreateVector(dispatches));
  FinishImageBuffer(b, image);
  // Copy into 8-byte aligned storage, as an LLVM global with alignment 8.
  std::vector<uint64_t> aligned((b.GetSize() + 7) / 8);
  std::memcpy(aligned.data(), b.GetBufferPointer(), b.GetSize());
  aligned.push_back(b.GetSize()); // remember the size in the last word
  return aligned;
}

bool accepts(const Spec &s) {
  auto words = build(s);
  int64_t size = static_cast<int64_t>(words.back());
  return verifyImage(words.data(), size) != nullptr;
}

int failures = 0;
void expect(bool ok, const char *what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

} // namespace

int main() {
  expect(accepts(Spec{}), "a well-formed image is accepted");

  auto rejects = [](const char *what, std::function<void(Spec &)> change) {
    Spec s;
    change(s);
    expect(!accepts(s), what);
  };
  rejects("version 2", [](Spec &s) { s.version = 2; });
  rejects("empty processor", [](Spec &s) { s.processor.clear(); });
  rejects("zero compute units", [](Spec &s) { s.computeUnits = 0; });
  rejects("zero N", [](Spec &s) { s.n = 0; });
  rejects("storage of 3 bytes", [](Spec &s) { s.storageBytes = 3; });
  rejects("code object that is not ELF", [](Spec &s) {
    s.code = {1, 2, 3, 4};
  });
  rejects("empty entry name", [](Spec &s) { s.entry.clear(); });
  rejects("two workgroup axes", [](Spec &s) { s.workgroup = {64, 1}; });
  rejects("workgroup over 1024 threads", [](Spec &s) {
    s.workgroup = {64, 32, 1};
  });
  rejects("grid tuple past the results", [](Spec &s) { s.gridResult = 1; });
  rejects("host index past the results", [](Spec &s) {
    s.arguments.back() = {ArgumentSource::HostIndex, 3};
  });
  rejects("table argument without tables", [](Spec &s) { s.tables.clear(); });
  rejects("17 arguments", [](Spec &s) {
    s.arguments.assign(17, {ArgumentSource::Activation, 0});
  });

  // A table-free image is fine when no argument reads tables.
  Spec noTables;
  noTables.tables.clear();
  noTables.arguments.erase(noTables.arguments.begin());
  expect(accepts(noTables), "an image without tables or table arguments");

  // Truncated and misaligned buffers.
  auto words = build(Spec{});
  int64_t size = static_cast<int64_t>(words.back());
  expect(!verifyImage(words.data(), size / 2), "a truncated buffer");
  expect(
      !verifyImage(reinterpret_cast<const char *>(words.data()) + 4, size - 4),
      "a misaligned buffer");
  expect(!verifyImage(nullptr, size), "a null buffer");

  if (failures)
    return EXIT_FAILURE;
  std::printf("packed matmul image checks passed\n");
  return EXIT_SUCCESS;
}

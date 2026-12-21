/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Checks that every encoding the Loom recipes decode
// (lib/Loom/Formats/Formats.def) has the block layout that
// hip.matmul_packed owns (hip/Dialect/Hip/IR/BlockEncodings.h). A layout change
// in core must not let the backend decode the wrong bytes. Plain main().

#include "hip/Dialect/Hip/IR/BlockEncodings.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>

namespace {

struct Decoder {
  llvm::StringLiteral name;
  int64_t ggufType;
  int64_t blockBytes;
  int64_t blockElements;
  bool paired;
};

constexpr Decoder kDecoders[] = {
#define HIP_LOOM_PACKED_DECODER(NAME, TYPE, BYTES, ELEMENTS, PAIRED)           \
  {NAME, TYPE, BYTES, ELEMENTS, PAIRED},
#include "Formats.def"
#undef HIP_LOOM_PACKED_DECODER
};

} // namespace

int main() {
  int failures = 0;
  llvm::StringSet<> names;
  llvm::DenseSet<int64_t> types;
  for (const Decoder &decoder : kDecoders) {
    if (!names.insert(decoder.name).second ||
        !types.insert(decoder.ggufType).second) {
      llvm::errs() << decoder.name << ": duplicate name or GGUF type id\n";
      ++failures;
    }
    std::optional<mlir::hip::BlockEncoding> core =
        mlir::hip::getBlockEncoding(decoder.name);
    if (!core) {
      llvm::errs() << decoder.name << ": not a hip.matmul_packed encoding\n";
      ++failures;
      continue;
    }
    if (core->blockBytes != decoder.blockBytes ||
        core->blockElements != decoder.blockElements) {
      llvm::errs() << decoder.name << ": decoder layout " << decoder.blockBytes
                   << " bytes / " << decoder.blockElements
                   << " elements, core layout " << core->blockBytes
                   << " bytes / " << core->blockElements << " elements\n";
      ++failures;
    }
  }
  if (failures)
    return 1;
  llvm::outs() << "loom decoder layouts: " << std::size(kDecoders)
               << " match\n";
  return 0;
}

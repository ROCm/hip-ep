/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- GgmlBlockLayout.h - The bytes a block of each GGML type takes ------===//
//
// Needs nothing but LLVM's ADT: the split frontend reads it without the
// dialect.
//
//===----------------------------------------------------------------------===//

#ifndef HIP_DIALECT_GGML_IR_GGMLBLOCKLAYOUT_H
#define HIP_DIALECT_GGML_IR_GGMLBLOCKLAYOUT_H

#include "hip/Dialect/Hip/IR/BlockEncodings.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"

#include <cstdint>
#include <optional>

namespace mlir::ggml {

/// Bytes per stored block and elements per block.
///
/// Quantized types are block-based, and a block is always a whole number of
/// bytes even when an element is not: q4_K averages four and a half bits, but
/// two hundred and fifty-six of them occupy exactly one hundred and
/// forty-four bytes. That is what lets a stride stay in bytes.
struct BlockLayout {
  int64_t typeSize;
  int64_t blockElements;
};

/// The block geometry of a GGML encoding, named as `ggml_type_name` names it.
///
/// Quantized layouts come from `mlir::hip::getBlockEncoding`. This is a
/// second spelling of what ggml knows -- `ggml_type_size` and
/// `ggml_blck_size` -- and has to be, because nothing here links ggml. The
/// numbers are those of the block layouts GGUF files store, which do not
/// change; `test/unit/hipep_backend` checks the K-quants' against the
/// kernels' (hip/kquant_abi.h).
inline std::optional<BlockLayout> getBlockLayout(llvm::StringRef name) {
  // Block-quantized encodings are owned by the HIP dialect (one table).
  if (auto block = mlir::hip::getBlockEncoding(name))
    return BlockLayout{block->blockBytes, block->blockElements};
  return llvm::StringSwitch<std::optional<BlockLayout>>(name)
      // Dense.
      .Case("f32", BlockLayout{4, 1})
      .Case("f16", BlockLayout{2, 1})
      .Case("bf16", BlockLayout{2, 1})
      .Case("f64", BlockLayout{8, 1})
      .Case("i8", BlockLayout{1, 1})
      .Case("i16", BlockLayout{2, 1})
      .Case("i32", BlockLayout{4, 1})
      .Case("i64", BlockLayout{8, 1})
      // OCP 8-bit float, one byte an element.
      .Case("f8_e4m3", BlockLayout{1, 1})
      .Default(std::nullopt);
}

} // namespace mlir::ggml

#endif // HIP_DIALECT_GGML_IR_GGMLBLOCKLAYOUT_H

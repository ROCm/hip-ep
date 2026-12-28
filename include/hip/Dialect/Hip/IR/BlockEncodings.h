/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- BlockEncodings.h - Byte layouts of block-quantized weights ---------===//
//
// The block encodings `hip.matmul_packed` accepts, named as GGUF names them.
// Needs nothing but LLVM's ADT, so frontends can read it without a dialect.
//
//===----------------------------------------------------------------------===//

#ifndef HIP_DIALECT_HIP_IR_BLOCKENCODINGS_H
#define HIP_DIALECT_HIP_IR_BLOCKENCODINGS_H

#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"

#include <cstdint>
#include <optional>

namespace mlir::hip {

/// Elements per block and bytes per stored block, including the block's
/// quantization metadata (scales, minimums, sign bits).
struct BlockEncoding {
  int64_t blockBytes;
  int64_t blockElements;
};

/// The layout of a block-quantized encoding, or nullopt for an unknown name
/// or a dense element type. These are the block layouts GGUF files store;
/// they do not change between GGUF versions.
inline std::optional<BlockEncoding> getBlockEncoding(llvm::StringRef name) {
  return llvm::StringSwitch<std::optional<BlockEncoding>>(name)
      // Round-number quantization, one scale per block.
      .Case("q4_0", BlockEncoding{18, 32})
      .Case("q4_1", BlockEncoding{20, 32})
      .Case("q5_0", BlockEncoding{22, 32})
      .Case("q5_1", BlockEncoding{24, 32})
      .Case("q8_0", BlockEncoding{34, 32})
      .Case("q8_1", BlockEncoding{36, 32})
      .Case("q1_0", BlockEncoding{18, 128})
      .Case("q2_0", BlockEncoding{18, 64})
      // K-quants: a super-block of 256 with per-sub-block scales.
      .Case("q2_K", BlockEncoding{84, 256})
      .Case("q3_K", BlockEncoding{110, 256})
      .Case("q4_K", BlockEncoding{144, 256})
      .Case("q5_K", BlockEncoding{176, 256})
      .Case("q6_K", BlockEncoding{210, 256})
      .Case("q8_K", BlockEncoding{292, 256})
      // I-quants: codebook lookups, same super-block.
      .Case("iq1_s", BlockEncoding{50, 256})
      .Case("iq1_m", BlockEncoding{56, 256})
      .Case("iq2_xxs", BlockEncoding{66, 256})
      .Case("iq2_xs", BlockEncoding{74, 256})
      .Case("iq2_s", BlockEncoding{82, 256})
      .Case("iq3_xxs", BlockEncoding{98, 256})
      .Case("iq3_s", BlockEncoding{110, 256})
      .Case("iq4_nl", BlockEncoding{18, 32})
      .Case("iq4_xs", BlockEncoding{136, 256})
      // Ternary.
      .Case("tq1_0", BlockEncoding{54, 256})
      .Case("tq2_0", BlockEncoding{66, 256})
      // Microscaling floating point.
      .Case("mxfp4", BlockEncoding{17, 32})
      .Case("nvfp4", BlockEncoding{36, 64})
      .Default(std::nullopt);
}

} // namespace mlir::hip

#endif // HIP_DIALECT_HIP_IR_BLOCKENCODINGS_H

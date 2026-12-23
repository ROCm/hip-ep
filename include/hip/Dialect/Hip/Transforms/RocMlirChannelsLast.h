/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The options of hip-rocmlir-channels-last, for a caller that runs the
// rewrite on a module without the pass manager.

#ifndef HIP_DIALECT_TRANSFORMS_ROCMLIRCHANNELSLAST_H
#define HIP_DIALECT_TRANSFORMS_ROCMLIRCHANNELSLAST_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <string>

namespace mlir {
namespace hip {

struct RocMlirChannelsLastOptions {
  // The element types, printed as in IR (f16, bf16, ...), that the target
  // runs on matrix cores. Only a float tensor of one of these types is a
  // candidate: the channels-last gain comes from the vector loads that feed
  // the matrix instruction, and a type without one loses with NHWC. Empty:
  // no candidate, the module is unchanged.
  llvm::SmallVector<std::string, 4> accelTypes;
  // The width of one vector load in bytes. The channel count of a candidate
  // must fill whole loads: channels * element bytes % vectorBytes == 0.
  int64_t vectorBytes = 16;
  // Print where the chains end: the tensors a convolution reads that stay
  // channels-first, counted by reason (stderr, "[channels-last] ...").
  bool verbose = false;
  // KYXC filters: a reader whose convolution reads a rewritten tensor as its
  // input also takes its constant filter OHWI (permuted at compile time) and
  // transposes it back to OIHW at the top of its body, as the activation. So
  // rocMLIR sees an NHWC input with a KYXC filter, whose GEMM K order
  // (y, x, c) is the order it already uses for an NHWC input with an OIHW
  // filter, viewed; only the filter loads change. A filter that is not a
  // readable hip.constant passed to this kernel alone stays OIHW. A constant
  // other dispatches also pass keeps its OIHW copy for them.
  bool kyxcFilters = false;
  // Read memory-address hip.constant carriers (the EP, where they are live).
  bool memorySources = false;
};

// Stores channels-last every tensor of \p module that the pass's rules
// qualify at \p minSpatial. Returns the reader kernels whose filter it stored
// OHWI.
llvm::SmallVector<std::string>
applyRocMlirChannelsLast(ModuleOp module, int64_t minSpatial,
                         const RocMlirChannelsLastOptions &options);

} // namespace hip
} // namespace mlir

#endif // HIP_DIALECT_TRANSFORMS_ROCMLIRCHANNELSLAST_H

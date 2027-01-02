/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The options of hip-rocmlir-channels-last, for a caller that runs the
// rewrite on a module without the pass manager.

#ifndef HIP_DIALECT_TRANSFORMS_ROCMLIRCHANNELSLAST_H
#define HIP_DIALECT_TRANSFORMS_ROCMLIRCHANNELSLAST_H

#include "hip/RocMlir/Transforms/ConvLayoutParams.h"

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
  // Winograd convs start chains: a hip.winograd_conv in the class of the
  // channels-last store instances (a bias and K a multiple of 8, no view
  // read; with a fused residual, a residual that is stored channels-last
  // too) whose result only convolution kernels read stores it [N, H, W, K]
  // (output_nhwc), at the cost of its channels-first store. Off: a Winograd
  // conv ends every chain.
  bool winogradStore = false;
  // The parameter set that picks the instance of a Winograd conv. A conv
  // takes the store or the load form only when that leaves it on the
  // instance of its channels-first form (winogradFormKeepsInstance).
  const ConvLayoutParams *instanceParams = &convLayoutParamsNone();
  // Winograd convs continue chains: a hip.winograd_conv in the same shape
  // class that reads a channels-last candidate as its input, with C a
  // multiple of 8 and a shape the rule's clause list admits, loads it
  // [N, H, W, C] (input_nhwc) instead of ending the chain. A conv the rule
  // does not admit refuses the tensor and it stays channels-first, as
  // without a list (off). The list is per arch (ConvLayoutParams.h): the
  // 8-channel vector load wins for few channels and on small images and
  // loses for many channels on large ones. Unless the rule says
  // behindWinograd, the load is offered only behind a producer that is not
  // a Winograd conv (a convolution kernel, directly or through carriers).
  WinogradLoadRule winogradLoad;
  // A hip.winograd_conv that reads a DepthToSpace source in place
  // (input_view "d2s", C % 8 == 0) takes the source channels-last: the conv
  // input's channels of one position are then contiguous in the source, one
  // vector load instead of loads from four planes per channel. Neither the
  // channel limit nor the producer rule above applies: the alternative here
  // is the packed view read, not a row load. Off: such a conv ends the chain.
  bool winogradViewLoad = false;
  // Print where the chains end: the tensors a convolution reads that stay
  // channels-first, counted by reason (stderr, "[channels-last] ...").
  bool verbose = false;
  // Carriers keep a chain going: a hip.pad with compile-time pads between
  // two members of a chain reads and writes the tensor channels-last (its
  // pads are reordered; it moves the same bytes as before, so it adds no
  // relayout copy). It is a carrier only when its input is channels-last and
  // every reader of its result takes it channels-last; otherwise it stays
  // as it is and the tensors around it stay channels-first. Its edge's
  // producer is named "hip.pad@<n>". Off: a pad ends every chain.
  bool padCarrier = false;
  // A hip.resize is a carrier the same way: a static rank-4 resize (nearest
  // or linear) that keeps N and C and changes both H and W, with
  // compile-time scales. The runtime kernel reads the layout from the
  // extents that change, so the op is only retyped (its `scales`, when
  // present, are reordered). Its edge's producer is named "hip.resize@<n>".
  // Off: a resize ends every chain.
  bool resizeCarrier = false;
  // A hip.pool is a carrier too when it is in the class that has a
  // channels-last kernel: a static K x K stride-K average or max pool
  // without padding, K 2 or 4 (PoolOp::getChannelsLastClassKernel). The op
  // gets `channels_last = 1`; the kernel reduces the same elements in the
  // same order, so the values do not change. Its edge's producer is named
  // "hip.pool@<n>". Off: a pool ends every chain.
  bool poolCarrier = false;
  // A reader that absorbed a nearest integer upsample of a rewritten tensor
  // reads it through a repeat view (expand_shape, hip.expand,
  // collapse_shape). On: the view is rebuilt on the channels-last argument
  // and the NCHW transpose follows it, so the convolution reads a transposed
  // channels-last tensor as without the view and its filter can go KYXC.
  // Off: the transpose stays in front of the view and the filter stays OIHW.
  bool commuteViews = false;
  // KYXC filters: a reader whose convolution reads a rewritten tensor as its
  // input, or a tensor the model itself stores channels-last (through a
  // Transpose the fusion took into the kernel, of a type this pass stores
  // channels-last), also takes its constant filter OHWI (permuted at compile
  // time) and transposes it back to OIHW at the top of its body, as the
  // activation. So rocMLIR sees an NHWC input with a KYXC filter, whose GEMM K
  // order (y, x, c) is the order it already uses for an NHWC input with an OIHW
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

/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip-rocmlir-channels-last one edge at a time, for the channels-last gate. An
// edge is one result of a convolution kernel that the pass may store NHWC,
// together with every kernel that reads it: storing it NHWC changes the
// signature (and so the problem key) of the producer and of each reader, and
// of nothing else. The pass itself rewrites every edge.

#ifndef HIP_DIALECT_TRANSFORMS_ROCMLIRCHANNELSLAST_H
#define HIP_DIALECT_TRANSFORMS_ROCMLIRCHANNELSLAST_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <string>

namespace mlir {
namespace hip {

struct RocMlirChannelsLastEdge {
  // The producer kernel's symbol. The pass only rewrites a kernel that one
  // dispatch calls, so the symbol names the dispatch too. For a Winograd
  // conv that stores the edge: "hip.winograd_conv@<n>".
  std::string producer;
  unsigned result = 0;
  // The symbols of the kernels that read the result, each once.
  llvm::SmallVector<std::string, 2> readers;
};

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
  // Winograd convs start chains: a hip.winograd_conv in the shape class of
  // the channels-last store instances (a bias, an even H and W, K a multiple
  // of 8, no residual) whose result only convolution kernels read stores it
  // [N, H, W, K] (output_nhwc), at the cost of its channels-first store. Its
  // edge's producer is named "hip.winograd_conv@<n>". Off: a Winograd conv
  // ends every chain.
  bool winogradStore = false;
  // Winograd convs continue chains: a hip.winograd_conv in the same shape
  // class that reads a channels-last candidate as its input, with C a
  // multiple of 8 and at most this many channels, loads it [N, H, W, C]
  // (input_nhwc) instead of ending the chain. Above the limit the reader
  // refuses the tensor and it stays channels-first, as with 0 (off). The
  // limit is per arch: the 8-channel vector load wins for few channels and
  // loses for many. A Winograd reader has no problem key, so the row gate
  // decides such an edge by its other kernels only.
  int64_t winogradLoadMaxChannels = 0;
  // The size part of the limit (WinogradNhwcLoadRule): a conv with more
  // channels than winogradLoadMaxChannels still loads channels-last when
  // its image has at most winogradLoadMaxPixels (H * W) and its filter
  // fewer than winogradLoadMaxFilter (C * K) elements; on a small image the
  // vector load wins for many channels too. 0: the channel limit alone.
  int64_t winogradLoadMaxPixels = 0;
  int64_t winogradLoadMaxFilter = 0;
  // Off: the load is offered only behind a producer that is not a Winograd
  // conv (a convolution kernel, directly or through carriers). On: behind
  // any producer; the fitted rule is the same behind both, so the layout
  // turns this on.
  bool winogradLoadAnyProducer = false;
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
  // Readers (by kernel symbol) whose filter stays OIHW, e.g. because the gate
  // found no row for their KYXC key.
  llvm::function_ref<bool(llvm::StringRef)> keepOihwFilter;
};

// The edges hip-rocmlir-channels-last would rewrite in \p module at
// \p minSpatial, in the order it rewrites them. Each is decided on the module
// as it is, so any subset of them can be rewritten.
llvm::SmallVector<RocMlirChannelsLastEdge>
findRocMlirChannelsLastEdges(ModuleOp module, int64_t minSpatial,
                             const RocMlirChannelsLastOptions &options);

// Rewrites the edges of findRocMlirChannelsLastEdges(module, minSpatial) for
// which \p keep is true. Keeping every edge is the pass. Returns the reader
// kernels whose filter it stored OHWI.
llvm::SmallVector<std::string> applyRocMlirChannelsLast(
    ModuleOp module, int64_t minSpatial,
    llvm::function_ref<bool(const RocMlirChannelsLastEdge &)> keep,
    const RocMlirChannelsLastOptions &options);

} // namespace hip
} // namespace mlir

#endif // HIP_DIALECT_TRANSFORMS_ROCMLIRCHANNELSLAST_H

/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- CollectPoolMetadata.cpp - module pool summary from @main_graph -----===//
//
// hip-pool-allocs runs once per function, in parallel when MLIR threading is
// on, and records each function's pool summary on that function:
//
//   hipdnn.pool_size, hipdnn.buffer_count, hipdnn.buffer_offsets
//   hipdnn.domain_count, hipdnn.pool_sizes, hipdnn.buffer_domains
//                                          (only with several domains)
//
// A function pass may not write its parent module: other threads may be
// writing it at the same time, and writes get lost or mixed. This module pass
// runs right after hip-pool-allocs, alone, and copies the entry function's
// summary onto the module, where hip-generate-interface reads it to size
// pool 0 at session start (hipdnn_ep_pool_init). Only @main_graph's summary
// is used at run time; outlined If/Loop/Scan bodies get their pools from
// hip.get_pool when they run. The per-function copies are then removed, so
// later passes see the module summary only.
//
// The eager pool that hipdnn_ep_pool_init sizes from this summary is the
// runtime's domain 0, which is @main_graph's domain 0. If hip.get_pool ids are
// ever made unique across the module (one id range per function), @main_graph
// must keep the range that starts at 0 for this to stay true. Today it does:
// the outline passes append bodies after @main_graph.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"

#include "llvm/ADT/StringRef.h"

namespace mlir {
namespace hip {

#define GEN_PASS_DEF_COLLECTPOOLMETADATAPASS
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

namespace {

constexpr llvm::StringLiteral kPoolMetadataAttrs[] = {
    "hipdnn.pool_size",    "hipdnn.buffer_count", "hipdnn.buffer_offsets",
    "hipdnn.domain_count", "hipdnn.pool_sizes",   "hipdnn.buffer_domains"};

struct CollectPoolMetadataPass
    : public impl::CollectPoolMetadataPassBase<CollectPoolMetadataPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto entry = module.lookupSymbol<func::FuncOp>("main_graph");

    // The module mirrors the entry function: copy what it has, drop the rest.
    for (llvm::StringRef name : kPoolMetadataAttrs) {
      if (Attribute value = entry ? entry->getAttr(name) : Attribute())
        module->setAttr(name, value);
      else
        module->removeAttr(name);
    }
    for (func::FuncOp func : module.getOps<func::FuncOp>())
      for (llvm::StringRef name : kPoolMetadataAttrs)
        func->removeAttr(name);
  }
};

} // namespace
} // namespace hip
} // namespace mlir

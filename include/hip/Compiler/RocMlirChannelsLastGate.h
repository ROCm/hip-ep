/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The no-row gate of hip-rocmlir-channels-last. Storing a tensor NHWC between
// two convolution kernels gives both kernels new problem keys. A key with a
// tuned problem-cache row usually wins; one without is searched (quick-tuned)
// at session creation, which costs seconds there, and the quick tile usually
// loses to the NCHW kernel's tuned one. A table can also leave out the row of
// an NHWC key on purpose, where that kernel loses in-model.
//
// Per edge (the default): an edge is one tensor the pass would store NHWC,
// with its producer and its readers. The gate starts from every edge and drops
// the edges of each kernel whose key has no row, then looks up the kernels
// whose keys that changed, until every changed kernel has a row. The rest of
// the model stays NCHW. Without rows for the mixed kernels this keeps exactly
// the connected groups of edges ("islands") whose kernels all have rows.
//
// Per model: the layout is kept only when every kernel the pass changed has a
// row, otherwise the model is built as if the pass had not run.
//
// Either way every kernel the gate leaves changed has a tuned row, every
// kernel it leaves NCHW is exactly the kernel built without the pass, and the
// transposes are views folded into the kernels' loads and stores, so the gate
// adds no work and never changes numerics against the layout it picks for each
// tensor.
//
// KYXC filters (RocMlirChannelsLastOptions::kyxcFilters): a reader whose KYXC
// key has no row first falls back to its OIHW filter, i.e. today's NHWC key,
// before its edges are dropped. So a table without KYXC rows gives the layout
// the gate gives without KYXC.
//
// Only built when ENABLE_ROCMLIRTRITON is on.

#ifndef HIP_COMPILER_ROCMLIRCHANNELSLASTGATE_H
#define HIP_COMPILER_ROCMLIRCHANNELSLASTGATE_H

#include "hip/Dialect/Hip/Transforms/Passes.h"
#include "hip/Dialect/Hip/Transforms/Pipelines.h"
#include "hip/Dialect/Hip/Transforms/RocMlirChannelsLast.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <string>
#include <vector>

namespace mlir {
namespace hip {

struct RocMlirChannelsLastKernelKey {
  std::string kernel;
  std::string key; // "<kernel>: no problem key" when it could not be computed
  bool hasRow = false;
};

struct RocMlirChannelsLastGateResult {
  // The module keeps the channels-last layout on at least one edge. Also true
  // when the pass changed nothing, since both layouts are then the same
  // module.
  bool channelsLast = false;
  // Edges the pass would rewrite, and those the gate kept NHWC.
  unsigned edges = 0;
  unsigned edgesKept = 0;
  // Kernels whose signature the kept edges change (all edges per model):
  // producers that store a result NHWC and readers that load one.
  unsigned changedKernels = 0;
  // Problem keys looked up (each kernel signature once). Per model the check
  // stops at the first key without a row unless every key was asked for, so
  // a model that falls back pays for one lowering, not one per changed kernel.
  unsigned keysChecked = 0;
  // Rounds of lookups; per edge, each round after the first looks up the
  // kernels that dropping edges changed again.
  unsigned rounds = 0;
  std::vector<std::string> keysWithoutRows;
  // Every key looked up, in order, for the log.
  std::vector<RocMlirChannelsLastKernelKey> lookups;
  // The edges kept NHWC, as "<producer>#<result>".
  std::vector<std::string> keptEdges;
  // KYXC: readers left with an OHWI filter, and readers whose KYXC key had no
  // row and that fell back to their OIHW filter.
  std::vector<std::string> kyxcKernels;
  std::vector<std::string> oihwFallbacks;
  // Wall time of the gate itself: the module clones, the channels-last pass,
  // the key lookups and the finishes of the fusion after the first.
  double gateMs = 0;
  // Parts of it, for the report: every finish of the fusion the gate ran
  // (the first included, which gateMs leaves out because a build without the
  // gate runs it too), and the lowerings and lookups of the problem keys.
  double finishMs = 0;
  double lookupMs = 0;
};

// Runs the rocMLIR fusion of addRocMlirFusionPasses on \p module, without the
// report pass, with hip-rocmlir-channels-last at \p minSpatial (> 0), keeping
// NHWC per edge (\p perEdge) or per model as described above. \p reportPath,
// \p winograd, \p attentionOptions and \p extra are addRocMlirFusionPasses'.
// \p hasRow answers for the problem key of a changed kernel. A kernel's key is
// computed as the embed computes it: hip -> tosa with rock.arch = \p arch and
// rock.num_cu = \p numCU, tosa -> rock, then rocMlirProblemKey. A key that
// cannot be computed counts as a miss. Per model with \p checkAll every key is
// looked up (for the log); otherwise the check stops at the first miss. Per
// edge every key is looked up. Failure only when a fusion pass fails.
LogicalResult runRocMlirFusionWithChannelsLastGate(
    ModuleOp module, const FuseRocMlirAnchorPassOptions &fuseOptions,
    StringRef reportPath, bool winograd,
    const FuseRocMlirAttentionPassOptions &attentionOptions, int64_t minSpatial,
    StringRef arch, int64_t numCU, llvm::function_ref<bool(StringRef)> hasRow,
    bool checkAll, bool perEdge, RocMlirChannelsLastGateResult &result,
    const RocMlirChannelsLastOptions &layoutOptions,
    const RocMlirFusionExtraOptions &extra = {});

} // namespace hip
} // namespace mlir

#endif // HIP_COMPILER_ROCMLIRCHANNELSLASTGATE_H

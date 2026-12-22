/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_PASSES_H
#define HIP_PASSES_H

#include "mlir/Pass/Pass.h"
#include <cstdint>
#include <memory>
#include <string>

namespace morphizen {
class FileSystem;
} // namespace morphizen

namespace mlir {
namespace hip {

struct CompilationOptionsT;

/// Integer encoding used by the temporary module metadata exchanged between
/// hip-externalize-constants and hip-generate-interface.
enum class ConstantMetadataSourceKind : int32_t {
  Bulk = 0,
  Splat = 1,
  File = 2,
  Memory = 3,
  DiskFile = 4,
};

#define GEN_PASS_DECL
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

/// Creates hip-externalize-constants for the production EP path. The supplied
/// FileSystem receives constant artifacts, and the production caller normally
/// passes kDefaultExternalizeMinNumElements (1). Supplying the FileSystem also
/// authorizes process-local memory-address carriers while their backing
/// storage is live. The generated no-arg/options overload keeps the direct-pass
/// threshold default at 0, uses DiskFileSystem, and rejects memory addresses.
std::unique_ptr<mlir::Pass> createExternalizeConstantsPass(
    morphizen::FileSystem *fs, int64_t minNumElements,
    bool skipConstantData = false, bool qmoeExpertOffload = true);

/// hip-fold-qdq-to-quant-types that may also read Q/DQ parameters held in
/// memory-address hip.constants. Only for an in-process compile that knows the
/// addresses are live (the one that injects a FileSystem into
/// hip-externalize-constants); textual invocations never resolve them.
std::unique_ptr<mlir::Pass>
createFoldQdqToGraphDialectPass(const FoldQdqToGraphDialectPassOptions &options,
                                bool resolveMemorySources);

/// convert-hip-to-llvm with the lowerings of the compiler backends this build
/// includes (lib/Dialect/Hip/Transforms/Pipelines.cpp); the registered pass.
std::unique_ptr<mlir::Pass> createConvertHipToLLVMWithBackendsPass();

/// convert-hip-to-llvm with the lowerings of the compiler backends this build
/// includes (lib/Dialect/Hip/Transforms/Pipelines.cpp); the registered pass.
std::unique_ptr<mlir::Pass> createConvertHipToLLVMWithBackendsPass();

#define GEN_PASS_REGISTRATION
#include "hip/Dialect/Hip/Transforms/Passes.h.inc"

/// Creates a pass that generates the C interface for the compiled module.
/// Transforms @main_graph to produce four C-ABI wrapper functions:
/// inference_init, inference_compute, inference_cleanup,
/// inference_get_metadata_json. inference_compute has the 2-arg
/// (state, inputs) ABI: graph outputs are allocated in-graph via
/// hip.alloc_output (the hipdnn_ep_alloc_output runtime callback) rather than
/// passed as out-params.
std::unique_ptr<mlir::Pass>
createGenerateInterfacePass(const CompilationOptionsT &options);

/// Whether hip-to-tosa can convert a pointwise hip op or hip.transpose: every
/// tensor element type is one rocMLIR lowers (f16, bf16, f32, or signless
/// i1/i8/i16/i32/i64) and the op meets the type, shape and attribute checks of
/// its converter. False for any other op. The rocMLIR fusion keeps an op that
/// fails this out of a rock kernel, where one unconverted op fails the kernel.
bool isTosaExpressiblePointwiseOp(mlir::Operation *op);

} // namespace hip
} // namespace mlir

#endif // HIP_PASSES_H

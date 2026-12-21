//
// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//

#ifndef HIP_CONVERSION_GGMLTOHIP_PASSES_TD
#define HIP_CONVERSION_GGMLTOHIP_PASSES_TD

include "mlir/Pass/PassBase.td"

def ConvertGgmlToHipPass
    : Pass<"convert-ggml-to-hip", "mlir::ModuleOp"> {
  let summary = "Convert GGML operations to HIP target dialects";
  let description = [{
    Converts registered `ggml.*` operations directly to tensor-form `hip.*`
    and standard MLIR operations without routing through ONNX. The conversion is all-or-nothing: any GGML operation
    without a semantics-preserving lowering causes the pass to fail instead of
    leaving a mixed source/target module.

    The pass expects `hip-add-context-arg` to have inserted `!hip.context` as
    argument zero of each function containing a lowered compute operation.
    A packed K-quant weight input stays packed: the native kernels read its
    bytes where the caller put them.

    A matmul whose weight is a packed model constant in one of
    `packed-encodings` becomes `hip.matmul_packed` instead, for a compiler
    backend to compile. The pipeline fills the option with the encodings the
    enabled backends accept; it is empty by default.
  }];
  let options = [
    ListOption<"packedEncodings", "packed-encodings", "std::string",
               "Weight encodings (GGUF names) to lower to hip.matmul_packed">
  ];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::bufferization::BufferizationDialect",
    "::mlir::func::FuncDialect",
    "::mlir::ggml::GgmlDialect",
    "::mlir::hip::HipDialect",
    "::mlir::scf::SCFDialect",
    "::mlir::tensor::TensorDialect"
  ];
}

def HipGgmlWeightPrefetchPass
    : Pass<"hip-ggml-weight-prefetch", "mlir::func::FuncOp"> {
  let summary = "Read projections' weights ahead while the memory idles";
  let description = [{
    On a ggml graph's bufferized HIP IR: after each op that streams memory (a
    projection, routed or not), reads the leading weights of the next dense
    projection into the last-level cache on a side stream (`hip.prefetch`),
    as many as the latency-bound kernels in between should take to run; an
    attention in between passes the bytes it streams, so that a long cache
    drops the prefetch.
  }];
  let dependentDialects = [
    "::mlir::arith::ArithDialect",
    "::mlir::memref::MemRefDialect",
    "::mlir::hip::HipDialect"
  ];
}

#endif // HIP_CONVERSION_GGMLTOHIP_PASSES_TD

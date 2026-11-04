// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
//===----------------------------------------------------------------------===//
// NonZero -> Transpose -> GatherND through the production ONNX-to-HIP pipeline.
//
// - onnx.NonZero reports positions as tensor<rank x ? x i64>.
// - GatherND reads indices.shape[-1] as the number of data axes each tuple
//   consumes, and that extent must be static. The [rank, N] layout cannot be
//   the indices, so the conversion transposes it to [? x rank].
// - The dynamic N is the scanned count: hip.readback_dim of the nonzero count
//   sizes both the transposed indices and the graph output.
//===----------------------------------------------------------------------===//

// RUN: split-file %s %t
// RUN: hip-mlir-opt %t/rank1.mlir --onnx-to-hip-pipeline --verify-each | FileCheck %s --check-prefix=RANK1
// RUN: hip-mlir-opt %t/rank1.mlir --hipdnn-pipeline --verify-each | FileCheck %s --check-prefix=LLVM
// RUN: hip-mlir-opt %t/rank2.mlir --onnx-to-hip-pipeline --verify-each | FileCheck %s --check-prefix=RANK2
// RUN: not hip-mlir-opt %t/dyn-k.mlir --onnx-to-hip-pipeline 2>&1 | FileCheck %s --check-prefix=DYNK

// RANK1: hipdnn.input_count = 2
// RANK1-SAME: hipdnn.output_count = 1
// RANK1-LABEL: func.func @main_graph
// RANK1: hip.nonzero{{.*}}memref<4xi1>
// RANK1: %[[N:.*]] = hip.readback_dim
// RANK1: hip.transpose{{.*}}memref<?x1xi64>{{.*}}perm = [1, 0]
// RANK1: %[[OUT:.*]] = hip.alloc_output(%{{.*}}, %[[N]]) {out_idx = 0 : i64} : memref<?xf32>
// RANK1: hip.gather_nd({{.*}}) ins({{.*}}, {{.*}} : memref<4xf32>, memref<?x1xi64>) outs(%[[OUT]] : memref<?xf32>)
// RANK1-NOT: onnx.NonZero
// RANK1-NOT: onnx.Transpose
// RANK1-NOT: onnx.GatherND

// The same module lowered the rest of the way: each HIP op becomes its
// runtime call, and the C-ABI entry point is still emitted.
// Declarations are emitted in an order that does not follow the graph.
// LLVM-DAG: llvm.func @wrap_nonzero
// LLVM-DAG: llvm.func @wrap_transpose
// LLVM-DAG: llvm.func @wrap_gather_nd
// LLVM: llvm.call @wrap_nonzero
// LLVM: llvm.call @wrap_transpose
// LLVM: llvm.call @wrap_gather_nd
// LLVM: llvm.func @inference_compute
// LLVM-NOT: hip.nonzero
// LLVM-NOT: onnx.GatherND

// Rank-2 mask: NonZero is tensor<2x?xi64>, transpose makes tensor<?x2xi64>,
// and each index pair consumes both data axes.
// RANK2-LABEL: func.func @main_graph
// RANK2: hip.nonzero{{.*}}memref<2x3xi1>
// RANK2: %[[N:.*]] = hip.readback_dim
// RANK2: hip.transpose{{.*}}memref<?x2xi64>{{.*}}perm = [1, 0]
// RANK2: %[[OUT:.*]] = hip.alloc_output(%{{.*}}, %[[N]]) {out_idx = 0 : i64} : memref<?xf32>
// RANK2: hip.gather_nd({{.*}}) ins({{.*}}, {{.*}} : memref<2x3xf32>, memref<?x2xi64>) outs(%[[OUT]] : memref<?xf32>)
// RANK2-NOT: onnx.NonZero
// RANK2-NOT: onnx.GatherND

// indices.shape[-1] is dynamic, so the conversion cannot name the data axes
// one tuple consumes. The op is left in place and bufferization rejects it.
// DYNK: error: op was not bufferized
// DYNK: onnx.GatherND

//--- rank1.mlir
module {
  func.func @main_graph(%data: tensor<4xf32> {onnx.name = "data"},
                        %mask: tensor<4xi1> {onnx.name = "mask"})
      -> (tensor<?xf32> {onnx.name = "output"}) {
    %nz = "onnx.NonZero"(%mask) {onnx_node_name = "nonzero"}
        : (tensor<4xi1>) -> tensor<1x?xi64>
    %idx = "onnx.Transpose"(%nz) {perm = [1, 0], onnx_node_name = "transpose"}
        : (tensor<1x?xi64>) -> tensor<?x1xi64>
    %out = "onnx.GatherND"(%data, %idx) {onnx_node_name = "gather"}
        : (tensor<4xf32>, tensor<?x1xi64>) -> tensor<?xf32>
    "onnx.Return"(%out) : (tensor<?xf32>) -> ()
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}

//--- rank2.mlir
module {
  func.func @main_graph(%data: tensor<2x3xf32> {onnx.name = "data"},
                        %mask: tensor<2x3xi1> {onnx.name = "mask"})
      -> (tensor<?xf32> {onnx.name = "output"}) {
    %nz = "onnx.NonZero"(%mask) {onnx_node_name = "nonzero"}
        : (tensor<2x3xi1>) -> tensor<2x?xi64>
    %idx = "onnx.Transpose"(%nz) {perm = [1, 0], onnx_node_name = "transpose"}
        : (tensor<2x?xi64>) -> tensor<?x2xi64>
    %out = "onnx.GatherND"(%data, %idx) {onnx_node_name = "gather"}
        : (tensor<2x3xf32>, tensor<?x2xi64>) -> tensor<?xf32>
    "onnx.Return"(%out) : (tensor<?xf32>) -> ()
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}

//--- dyn-k.mlir
module {
  func.func @main_graph(%data: tensor<4xf32> {onnx.name = "data"},
                        %indices: tensor<?x?xi64> {onnx.name = "indices"})
      -> (tensor<?xf32> {onnx.name = "output"}) {
    %out = "onnx.GatherND"(%data, %indices) {onnx_node_name = "gather"}
        : (tensor<4xf32>, tensor<?x?xi64>) -> tensor<?xf32>
    "onnx.Return"(%out) : (tensor<?xf32>) -> ()
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}

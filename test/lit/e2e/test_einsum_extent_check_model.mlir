// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hipdnn-pipeline | FileCheck %s

// Binary einsum through the full pipeline where the second operand leaves the
// batch open and the first one states it. The lowering reads the second
// operand with the first one's batch, so the generated graph has to compare
// the two first: a run-time batch of 1 is valid ONNX, which would broadcast,
// and would otherwise be read past its end.
//
// The comparison is a call on host values: the batch field of B's descriptor
// against 3. It comes before the output is allocated and before the matmul,
// and its status takes the failure edge that ends the inference.
//
// CHECK: llvm.func @wrap_check_extent(i64, i64) -> i32
// CHECK-LABEL: llvm.func private @main_graph_internal(
// CHECK-SAME: -> i32
// CHECK: %[[C3:.*]] = llvm.mlir.constant(3 : i64) : i64
// CHECK: %[[BATCH:.*]] = llvm.extractvalue %{{.*}}[3, 0]
// CHECK: %[[STATUS:.*]] = llvm.call @wrap_check_extent(%[[BATCH]], %[[C3]]) : (i64, i64) -> i32
// CHECK-NEXT: %[[ZERO:.*]] = llvm.mlir.zero : i32
// CHECK-NEXT: %[[FAILED:.*]] = llvm.icmp "ne" %[[STATUS]], %[[ZERO]] : i32
// CHECK-NEXT: llvm.cond_br %[[FAILED]], ^[[ERR:bb[0-9]+]](%[[STATUS]] : i32), ^{{bb[0-9]+}}
// CHECK: llvm.call @hipdnn_ep_alloc_output
// CHECK: llvm.call @wrap_hipblasLtMatmul
// CHECK: ^[[ERR]](%[[RC:.*]]: i32):
// CHECK-NEXT: llvm.return %[[RC]] : i32
// CHECK-NOT: onnx.Einsum
module {
  func.func @main_graph(%arg0: tensor<3x2x4xf32> {onnx.name = "A"}, %arg1: tensor<?x4x2xf32> {onnx.name = "B"}) -> (tensor<3x2x2xf32> {onnx.name = "Y"}) {
    %0 = "onnx.Einsum"(%arg0, %arg1) {equation = "...ij,...jk->...ik", onnx_node_name = "einsum_node"} : (tensor<3x2x4xf32>, tensor<?x4x2xf32>) -> tensor<3x2x2xf32>
    "onnx.Return"(%0) : (tensor<3x2x2xf32>) -> ()
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}

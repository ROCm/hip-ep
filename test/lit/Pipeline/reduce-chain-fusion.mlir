// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --onnx-to-hip-pipeline --verify-each %s | FileCheck %s

// What this file tests: the merge of two reductions in a row
// (lib/Dialect/Hip/Transforms/fusion_pattern/reduce_chain_fusion.cpp) where
// buildOnnxToHipPipelineTail runs hip-fusion-transform, through the buffer
// passes behind it. The merged reduction takes a new axes operand, which must
// come out of the pipeline as a buffer like the axes the conversion writes.

// ReduceMax over the last axis, then over the last axis again: one
// hip.reduce_max over axes 2 and 3 writes the graph output.
// CHECK-LABEL: func.func @main_graph
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: memref<8x64x7x7xf32>)
// CHECK:         %[[OUT:.*]] = hip.alloc_output(%[[CTX]]) {out_idx = 0 : i64} : memref<8x64xf32>
// CHECK:         hip.reduce_max(%[[CTX]]) ins(%[[X]], %{{.*}} : memref<8x64x7x7xf32>, memref<2xi64>) outs(%[[OUT]] : memref<8x64xf32>) {keepdims = 0 : i64, quant_types = [f32, i64, f32], reduced_axes = array<i64: 2, 3>}
// CHECK-NOT:     hip.reduce_max
// CHECK:         return %[[OUT]]
module {
  func.func @main_graph(%x: tensor<8x64x7x7xf32>) -> tensor<8x64xf32> {
    %a = "onnx.Constant"() {value = dense<[-1]> : tensor<1xi64>} : () -> tensor<1xi64>
    %t = "onnx.ReduceMax"(%x, %a) {keepdims = 0 : si64} : (tensor<8x64x7x7xf32>, tensor<1xi64>) -> tensor<8x64x7xf32>
    %y = "onnx.ReduceMax"(%t, %a) {keepdims = 0 : si64} : (tensor<8x64x7xf32>, tensor<1xi64>) -> tensor<8x64xf32>
    return %y : tensor<8x64xf32>
  }
}

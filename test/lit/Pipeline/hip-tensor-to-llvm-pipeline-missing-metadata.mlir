// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
//===----------------------------------------------------------------------===//
// hip-tensor-to-llvm-pipeline has no ONNX head to record the graph I/O
// metadata, so a module without it fails with an error that names the missing
// attribute.
//===----------------------------------------------------------------------===//

// RUN: not hip-mlir-opt %s --hip-tensor-to-llvm-pipeline 2>&1 | FileCheck %s

// CHECK: error: [GenerateInterface] module attribute 'hipdnn.input_count' is missing
// CHECK-SAME: hip_mlir.compiler.record_graph_io_metadata
// CHECK-NOT: wrong signature

module {
  func.func @main_graph(%arg0: !hip.context, %arg1: tensor<2x3xf32>) -> tensor<2x3xf32> {
    %0 = tensor.empty() : tensor<2x3xf32>
    %1 = hip.gelu(%arg0) ins(%arg1 : tensor<2x3xf32>) outs(%0 : tensor<2x3xf32>) : tensor<2x3xf32>
    return %1 : tensor<2x3xf32>
  }
}

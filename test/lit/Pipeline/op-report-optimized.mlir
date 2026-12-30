// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The op report says so when optimization changes how many HIP ops an op is.

// RUN: env HIPDNN_EP_DEBUG=1 hip-mlir-opt %s --onnx-to-hip-pipeline -o /dev/null 2>&1 | FileCheck %s

// CHECK:      [hip-ep report] ONNX: 1 ops (1 types) -> 5 HIP ops after conversion -> 3 after optimization
// CHECK-NEXT: SPLIT: 1 of 1 ops
// CHECK-NEXT: 1 LpNormalization -> 3 HIP ops: 1 mul + 1 reciprocal + 1 reduce_l2 (5 before optimization)

module {
  func.func @main_graph(%x: tensor<2x4x8xf32> {onnx.name = "x"})
      -> (tensor<2x4x8xf32> {onnx.name = "y"}) {
    %0 = "onnx.LpNormalization"(%x) {axis = 1 : si64, p = 2 : si64} : (tensor<2x4x8xf32>) -> tensor<2x4x8xf32>
    return %0 : tensor<2x4x8xf32>
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}

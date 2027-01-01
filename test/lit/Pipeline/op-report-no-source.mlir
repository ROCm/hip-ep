// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// HIP ops that no op of the model stands for are listed under their full names.
// The report then does not claim that the other ops need no HIP op.

// RUN: env HIPDNN_EP_DEBUG=1 hip-mlir-opt %s --convert-onnx-to-hip -o /dev/null 2>&1 | FileCheck %s

// CHECK:      [hip-ep report] ONNX: 1 ops (1 types) -> 2 HIP ops
// CHECK-NEXT: NO HIP OP: 1 of 1 ops have no known HIP op
// CHECK-NEXT: 1 Reshape{{$}}
// CHECK-NEXT: NO SOURCE: 2 HIP ops come from no known op of the model
// CHECK-NEXT: 1 add{{$}}
// CHECK-NEXT: 1 miopen.add{{$}}

module {
  func.func @main_graph(%ctx: !hip.context, %x: tensor<2x4xf32> {onnx.name = "x"})
      -> (tensor<8xf32> {onnx.name = "y"}) {
    %shape = "onnx.Constant"() {value = dense<8> : tensor<1xi64>} : () -> tensor<1xi64>
    %init = tensor.empty() : tensor<2x4xf32>
    %0 = hip.add(%ctx) ins(%x, %x : tensor<2x4xf32>, tensor<2x4xf32>) outs(%init : tensor<2x4xf32>) -> tensor<2x4xf32>
    %1 = hip.miopen.add(%ctx) ins(%0, %x : tensor<2x4xf32>, tensor<2x4xf32>) outs(%init : tensor<2x4xf32>) -> tensor<2x4xf32>
    %2 = "onnx.Reshape"(%1, %shape) : (tensor<2x4xf32>, tensor<1xi64>) -> tensor<8xf32>
    return %2 : tensor<8xf32>
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}

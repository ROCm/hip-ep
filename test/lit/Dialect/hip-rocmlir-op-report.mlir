// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// A rocMLIR dispatch counts as one HIP op, shared by every op it runs. Equal
// groups are one line.

// RUN: env HIPDNN_EP_DEBUG=1 hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip --hip-rocmlir-pre-fusion --hip-rocmlir-fusion -o /dev/null 2>&1 | FileCheck %s

// CHECK:      [hip-ep report] ONNX: 6 ops (4 types) -> 6 HIP ops after conversion -> 3 after optimization
// CHECK-NEXT: SHARED: 6 of 6 ops run together with other ops
// CHECK-NEXT: 2 Conv + Relu -> rocmlir
// CHECK-NEXT: 1 Add + MatMul -> rocmlir
// CHECK-NOT:  {{^  +[A-Z0-9]}}

// The Add of a LayerNorm between two convolutions: a HIP op of its own, and a
// part of both kernels.
// RUN: env HIPDNN_EP_DEBUG=1 hip-mlir-opt %S/../Transforms/fold-layer-norm-inner-axis-rocmlir.mlir --hip-add-context-arg --convert-onnx-to-hip --hip-fold-layer-norm --hip-rocmlir-fusion -o /dev/null 2>&1 | FileCheck %s --check-prefix=PARTLY

// PARTLY:      -> 11 HIP ops after conversion -> 3 after optimization
// PARTLY-NEXT: SPLIT: 1 of 11 ops
// PARTLY-NEXT: 1 Add -> 3 HIP ops: 2 shared rocmlir + 1 layer_norm (1 before optimization)
// PARTLY-NEXT: SHARED: 3 of 11 ops
// PARTLY-NEXT: 2 Add + Conv -> rocmlir

module {
  func.func @main_graph(%x: tensor<1x8x4x4xf32> {onnx.name = "x"},
                        %w: tensor<8x8x3x3xf32> {onnx.name = "w"},
                        %a: tensor<4x8xf32> {onnx.name = "a"},
                        %b: tensor<8x8xf32> {onnx.name = "b"})
      -> (tensor<1x8x4x4xf32> {onnx.name = "y"}, tensor<4x8xf32> {onnx.name = "z"}) {
    %none = "onnx.NoValue"() {value} : () -> none
    %0 = "onnx.Conv"(%x, %w, %none) {dilations = [1, 1], group = 1 : si64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : (tensor<1x8x4x4xf32>, tensor<8x8x3x3xf32>, none) -> tensor<1x8x4x4xf32>
    %1 = "onnx.Relu"(%0) : (tensor<1x8x4x4xf32>) -> tensor<1x8x4x4xf32>
    %2 = "onnx.Conv"(%1, %w, %none) {dilations = [1, 1], group = 1 : si64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : (tensor<1x8x4x4xf32>, tensor<8x8x3x3xf32>, none) -> tensor<1x8x4x4xf32>
    %3 = "onnx.Relu"(%2) : (tensor<1x8x4x4xf32>) -> tensor<1x8x4x4xf32>
    %4 = "onnx.MatMul"(%a, %b) : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %5 = "onnx.Add"(%4, %a) : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    return %3, %5 : tensor<1x8x4x4xf32>, tensor<4x8xf32>
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}

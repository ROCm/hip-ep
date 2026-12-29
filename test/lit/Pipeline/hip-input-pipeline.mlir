// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// HIP-dialect input, as a frontend delivers it, runs the folds of the ONNX
// head before the common tail: a 1x1 convolution merges into the convolution
// it reads, and a product read only by a sum becomes one reduction.

// RUN: hip-mlir-opt %s --hip-input-pipeline | FileCheck %s
// RUN: hip-mlir-opt %s --hip-input-pipeline --hip-to-llvm-pipeline -o /dev/null
// RUN: hip-mlir-opt %s --hip-input-pipeline --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=ORDER

// ORDER: hip-normalize
// ORDER: hip-recognize-nearest-upsample
// ORDER: hip-fold-layer-norm
// ORDER: hip-fuse-reduce-of-product
// ORDER-NOT: hip-normalize

module attributes {
  hipdnn.input_count = 3 : i64,
  hipdnn.input_shapes = [array<i64: 1, 4, 8, 8>, array<i64: 4, 8>, array<i64: 4, 8>],
  hipdnn.input_element_sizes = array<i64: 4, 4, 4>,
  hipdnn.input_element_types = ["f32", "f32", "f32"],
  hipdnn.output_count = 2 : i64,
  hipdnn.output_shapes = [array<i64: 1, 2, 8, 8>, array<i64: 4>],
  hipdnn.output_element_sizes = array<i64: 4, 4>,
  hipdnn.output_element_types = ["f32", "f32"]
} {
// CHECK-LABEL: func.func @main_graph
// CHECK: hip.conv
// CHECK-NOT: hip.conv
// CHECK-NOT: hip.mul
// CHECK: hip.reduce_product
// CHECK-NOT: hip.reduce_sum
  func.func @main_graph(%ctx: !hip.context, %x: tensor<1x4x8x8xf32>,
      %a: tensor<4x8xf32>, %b: tensor<4x8xf32>)
      -> (tensor<1x2x8x8xf32>, tensor<4xf32>) {
    %w1 = hip.constant {value = dense<1.0> : tensor<8x4x3x3xf32>} : tensor<8x4x3x3xf32>
    %b1 = hip.constant {value = dense<1.0> : tensor<8xf32>} : tensor<8xf32>
    %e1 = tensor.empty() : tensor<1x8x8x8xf32>
    %t = hip.conv(%ctx) ins(%x, %w1, %b1 : tensor<1x4x8x8xf32>, tensor<8x4x3x3xf32>, tensor<8xf32>) outs(%e1 : tensor<1x8x8x8xf32>)
        {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1], dilations = [1, 1], group = 1 : i64} : tensor<1x8x8x8xf32>
    %w2 = hip.constant {value = dense<0.5> : tensor<2x8x1x1xf32>} : tensor<2x8x1x1xf32>
    %b2 = hip.constant {value = dense<0.25> : tensor<2xf32>} : tensor<2xf32>
    %e2 = tensor.empty() : tensor<1x2x8x8xf32>
    %y = hip.conv(%ctx) ins(%t, %w2, %b2 : tensor<1x8x8x8xf32>, tensor<2x8x1x1xf32>, tensor<2xf32>) outs(%e2 : tensor<1x2x8x8xf32>)
        {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : tensor<1x2x8x8xf32>

    %e3 = tensor.empty() : tensor<4x8xf32>
    %p = hip.mul(%ctx) ins(%a, %b : tensor<4x8xf32>, tensor<4x8xf32>) outs(%e3 : tensor<4x8xf32>) -> tensor<4x8xf32>
    %axes = hip.constant {value = dense<[1]> : tensor<1xi64>} : tensor<1xi64>
    %e4 = tensor.empty() : tensor<4xf32>
    %s = hip.reduce_sum(%ctx) ins(%p, %axes : tensor<4x8xf32>, tensor<1xi64>) outs(%e4 : tensor<4xf32>)
        {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<4xf32>
    return %y, %s : tensor<1x2x8x8xf32>, tensor<4xf32>
  }
}

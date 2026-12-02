// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// onnx.Elu has no HIP op of its own: it decomposes to
// Max(x, 0) + alpha * (Exp(Min(x, 0)) - 1), so a converted Elu is observable as
// max, min, exp, sub, mul, add with no onnx.* op left behind. The alpha
// constant is asserted so a dropped attribute or a wrong default fails here.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // DeepSORT's activation: alpha left at its schema default of 1.0.
  func.func @test_elu_default_alpha(%input: tensor<1x32x64x32xf32>)
      -> tensor<1x32x64x32xf32> {
    // CHECK-LABEL: func.func @test_elu_default_alpha
    %y = "onnx.Elu"(%input) : (tensor<1x32x64x32xf32>) -> tensor<1x32x64x32xf32>

    // CHECK-NOT: onnx.Elu
    // CHECK-NOT: onnx.Max
    // CHECK-NOT: onnx.Exp
    // CHECK: hip.max
    // CHECK: hip.min
    // CHECK: hip.exp
    // CHECK: hip.constant {{.*}}value = dense<1.000000e+00> : tensor<f32>
    // CHECK: hip.sub
    // CHECK: hip.constant {{.*}}value = dense<1.000000e+00> : tensor<f32>
    // CHECK: hip.mul
    // CHECK: hip.add

    return %y : tensor<1x32x64x32xf32>
  }

  // Non-default alpha must reach the multiply.
  func.func @test_elu_explicit_alpha(%input: tensor<2x8xf16>)
      -> tensor<2x8xf16> {
    // CHECK-LABEL: func.func @test_elu_explicit_alpha
    %y = "onnx.Elu"(%input) {alpha = 0.5 : f32}
        : (tensor<2x8xf16>) -> tensor<2x8xf16>

    // CHECK-NOT: onnx.Elu
    // CHECK: hip.exp
    // CHECK: hip.sub
    // CHECK: hip.constant {{.*}}value = dense<5.000000e-01> : tensor<f16>
    // CHECK: hip.mul
    // CHECK: hip.add

    return %y : tensor<2x8xf16>
  }
}

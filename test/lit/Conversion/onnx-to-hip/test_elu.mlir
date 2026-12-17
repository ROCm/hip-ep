// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// onnx.Elu has no HIP op of its own: it decomposes to
// Where(x < 0, alpha * (exp(x) - 1), x). See EluConversion.cpp.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  func.func @test_elu(%input: tensor<1x32x63x31xf32>) -> tensor<1x32x63x31xf32> {
    // CHECK-LABEL: func.func @test_elu
    %y = "onnx.Elu"(%input) {alpha = 1.0 : f32}
        : (tensor<1x32x63x31xf32>) -> tensor<1x32x63x31xf32>
    // CHECK-NOT: onnx.Elu
    // CHECK: hip.exp
    // CHECK: hip.where
    return %y : tensor<1x32x63x31xf32>
  }

  // f16 path: alpha defaults to 1.0 when the attribute is absent, and the
  // constants are emitted in f16.
  func.func @test_elu_f16(%input: tensor<8x16xf16>) -> tensor<8x16xf16> {
    // CHECK-LABEL: func.func @test_elu_f16
    %y = "onnx.Elu"(%input) : (tensor<8x16xf16>) -> tensor<8x16xf16>
    // CHECK-NOT: onnx.Elu
    // CHECK: hip.exp
    // CHECK: hip.constant {{.*}}value = dense<1.000000e+00> : tensor<f16>
    // CHECK: hip.sub
    // CHECK: hip.mul
    // CHECK: hip.less
    // CHECK: hip.where
    return %y : tensor<8x16xf16>
  }

  // bf16 is left unconverted so another EP can take it.
  func.func @test_elu_bf16(%input: tensor<8x16xbf16>) -> tensor<8x16xbf16> {
    // CHECK-LABEL: func.func @test_elu_bf16
    // CHECK: onnx.Elu
    %y = "onnx.Elu"(%input) : (tensor<8x16xbf16>) -> tensor<8x16xbf16>
    return %y : tensor<8x16xbf16>
  }
}

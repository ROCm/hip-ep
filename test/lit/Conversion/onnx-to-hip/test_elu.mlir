// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// onnx.Elu has no HIP op of its own: it decomposes to
// Where(x < 0, alpha * (exp(x) - 1), x), with f16 computing the negative
// branch in f32 before casting back. See EluConversion.cpp.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @test_elu(%arg0: !hip.context, %arg1: tensor<1x32x63x31xf32>) -> tensor<1x32x63x31xf32> {
  // CHECK-NEXT: %[[EINIT:.*]] = tensor.empty() : tensor<1x32x63x31xf32>
  // CHECK-NEXT: %[[EXP:.*]] = hip.exp(%arg0) ins(%arg1 : tensor<1x32x63x31xf32>) outs(%[[EINIT]] : tensor<1x32x63x31xf32>) : tensor<1x32x63x31xf32>
  // CHECK-NEXT: %[[ONE:.*]] = hip.constant {serialization_order = {{[0-9]+}} : i64, value = dense<1.000000e+00> : tensor<f32>} : tensor<f32>
  // CHECK-NEXT: %[[SINIT:.*]] = tensor.empty() : tensor<1x32x63x31xf32>
  // CHECK-NEXT: %[[SUB:.*]] = hip.sub(%arg0) ins(%[[EXP]], %[[ONE]] : tensor<1x32x63x31xf32>, tensor<f32>) outs(%[[SINIT]] : tensor<1x32x63x31xf32>) : tensor<1x32x63x31xf32>
  // CHECK-NEXT: %[[ALPHA:.*]] = hip.constant {serialization_order = {{[0-9]+}} : i64, value = dense<1.000000e+00> : tensor<f32>} : tensor<f32>
  // CHECK-NEXT: %[[MINIT:.*]] = tensor.empty() : tensor<1x32x63x31xf32>
  // CHECK-NEXT: %[[MUL:.*]] = hip.mul(%arg0) ins(%[[SUB]], %[[ALPHA]] : tensor<1x32x63x31xf32>, tensor<f32>) outs(%[[MINIT]] : tensor<1x32x63x31xf32>) -> tensor<1x32x63x31xf32>
  // CHECK-NEXT: %[[ZERO:.*]] = hip.constant {serialization_order = {{[0-9]+}} : i64, value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
  // CHECK-NEXT: %[[LINIT:.*]] = tensor.empty() : tensor<1x32x63x31xi1>
  // CHECK-NEXT: %[[LT:.*]] = hip.less(%arg0) ins(%arg1, %[[ZERO]] : tensor<1x32x63x31xf32>, tensor<f32>) outs(%[[LINIT]] : tensor<1x32x63x31xi1>) : tensor<1x32x63x31xi1>
  // CHECK-NEXT: %[[WINIT:.*]] = tensor.empty() : tensor<1x32x63x31xf32>
  // CHECK-NEXT: %[[Y:.*]] = hip.where(%arg0) ins(%[[LT]], %[[MUL]], %arg1 : tensor<1x32x63x31xi1>, tensor<1x32x63x31xf32>, tensor<1x32x63x31xf32>) outs(%[[WINIT]] : tensor<1x32x63x31xf32>) : tensor<1x32x63x31xf32>
  // CHECK-NEXT: return %[[Y]] : tensor<1x32x63x31xf32>
  func.func @test_elu(%input: tensor<1x32x63x31xf32>) -> tensor<1x32x63x31xf32> {
    %y = "onnx.Elu"(%input) {alpha = 1.0 : f32}
        : (tensor<1x32x63x31xf32>) -> tensor<1x32x63x31xf32>
    return %y : tensor<1x32x63x31xf32>
  }

  // f16 path: alpha defaults to 1.0 when the attribute is absent, and the
  // negative branch (including alpha) is computed in f32 before casting back.
  // CHECK-LABEL: func.func @test_elu_f16(%arg0: !hip.context, %arg1: tensor<8x16xf16>) -> tensor<8x16xf16> {
  // CHECK-NEXT: %[[C1INIT:.*]] = tensor.empty() : tensor<8x16xf32>
  // CHECK-NEXT: %[[X32:.*]] = hip.cast(%arg0) ins(%arg1 : tensor<8x16xf16>) outs(%[[C1INIT]] : tensor<8x16xf32>) {to = 1 : i64} : tensor<8x16xf32>
  // CHECK-NEXT: %[[EINIT:.*]] = tensor.empty() : tensor<8x16xf32>
  // CHECK-NEXT: %[[EXP:.*]] = hip.exp(%arg0) ins(%[[X32]] : tensor<8x16xf32>) outs(%[[EINIT]] : tensor<8x16xf32>) : tensor<8x16xf32>
  // CHECK-NEXT: %[[ONE:.*]] = hip.constant {serialization_order = {{[0-9]+}} : i64, value = dense<1.000000e+00> : tensor<f32>} : tensor<f32>
  // CHECK-NEXT: %[[SINIT:.*]] = tensor.empty() : tensor<8x16xf32>
  // CHECK-NEXT: %[[SUB:.*]] = hip.sub(%arg0) ins(%[[EXP]], %[[ONE]] : tensor<8x16xf32>, tensor<f32>) outs(%[[SINIT]] : tensor<8x16xf32>) : tensor<8x16xf32>
  // CHECK-NEXT: %[[ALPHA:.*]] = hip.constant {serialization_order = {{[0-9]+}} : i64, value = dense<1.000000e+00> : tensor<f32>} : tensor<f32>
  // CHECK-NEXT: %[[MINIT:.*]] = tensor.empty() : tensor<8x16xf32>
  // CHECK-NEXT: %[[MUL:.*]] = hip.mul(%arg0) ins(%[[SUB]], %[[ALPHA]] : tensor<8x16xf32>, tensor<f32>) outs(%[[MINIT]] : tensor<8x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT: %[[C2INIT:.*]] = tensor.empty() : tensor<8x16xf16>
  // CHECK-NEXT: %[[NEG:.*]] = hip.cast(%arg0) ins(%[[MUL]] : tensor<8x16xf32>) outs(%[[C2INIT]] : tensor<8x16xf16>) {to = 10 : i64} : tensor<8x16xf16>
  // CHECK-NEXT: %[[ZERO:.*]] = hip.constant {serialization_order = {{[0-9]+}} : i64, value = dense<0.000000e+00> : tensor<f16>} : tensor<f16>
  // CHECK-NEXT: %[[LINIT:.*]] = tensor.empty() : tensor<8x16xi1>
  // CHECK-NEXT: %[[LT:.*]] = hip.less(%arg0) ins(%arg1, %[[ZERO]] : tensor<8x16xf16>, tensor<f16>) outs(%[[LINIT]] : tensor<8x16xi1>) : tensor<8x16xi1>
  // CHECK-NEXT: %[[WINIT:.*]] = tensor.empty() : tensor<8x16xf16>
  // CHECK-NEXT: %[[Y:.*]] = hip.where(%arg0) ins(%[[LT]], %[[NEG]], %arg1 : tensor<8x16xi1>, tensor<8x16xf16>, tensor<8x16xf16>) outs(%[[WINIT]] : tensor<8x16xf16>) : tensor<8x16xf16>
  // CHECK-NEXT: return %[[Y]] : tensor<8x16xf16>
  func.func @test_elu_f16(%input: tensor<8x16xf16>) -> tensor<8x16xf16> {
    %y = "onnx.Elu"(%input) : (tensor<8x16xf16>) -> tensor<8x16xf16>
    return %y : tensor<8x16xf16>
  }

  // f16 with an f32 alpha beyond f16 max keeps alpha finite in f32.
  // CHECK-LABEL: func.func @test_elu_f16_large_alpha(%arg0: !hip.context, %arg1: tensor<8x16xf16>) -> tensor<8x16xf16> {
  // CHECK-NEXT: %[[C1INIT:.*]] = tensor.empty() : tensor<8x16xf32>
  // CHECK-NEXT: %[[X32:.*]] = hip.cast(%arg0) ins(%arg1 : tensor<8x16xf16>) outs(%[[C1INIT]] : tensor<8x16xf32>) {to = 1 : i64} : tensor<8x16xf32>
  // CHECK-NEXT: %[[EINIT:.*]] = tensor.empty() : tensor<8x16xf32>
  // CHECK-NEXT: %[[EXP:.*]] = hip.exp(%arg0) ins(%[[X32]] : tensor<8x16xf32>) outs(%[[EINIT]] : tensor<8x16xf32>) : tensor<8x16xf32>
  // CHECK-NEXT: %[[ONE:.*]] = hip.constant {serialization_order = {{[0-9]+}} : i64, value = dense<1.000000e+00> : tensor<f32>} : tensor<f32>
  // CHECK-NEXT: %[[SINIT:.*]] = tensor.empty() : tensor<8x16xf32>
  // CHECK-NEXT: %[[SUB:.*]] = hip.sub(%arg0) ins(%[[EXP]], %[[ONE]] : tensor<8x16xf32>, tensor<f32>) outs(%[[SINIT]] : tensor<8x16xf32>) : tensor<8x16xf32>
  // CHECK-NEXT: %[[ALPHA:.*]] = hip.constant {serialization_order = {{[0-9]+}} : i64, value = dense<1.000000e+05> : tensor<f32>} : tensor<f32>
  // CHECK-NEXT: %[[MINIT:.*]] = tensor.empty() : tensor<8x16xf32>
  // CHECK-NEXT: %[[MUL:.*]] = hip.mul(%arg0) ins(%[[SUB]], %[[ALPHA]] : tensor<8x16xf32>, tensor<f32>) outs(%[[MINIT]] : tensor<8x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT: %[[C2INIT:.*]] = tensor.empty() : tensor<8x16xf16>
  // CHECK-NEXT: %[[NEG:.*]] = hip.cast(%arg0) ins(%[[MUL]] : tensor<8x16xf32>) outs(%[[C2INIT]] : tensor<8x16xf16>) {to = 10 : i64} : tensor<8x16xf16>
  // CHECK-NEXT: %[[ZERO:.*]] = hip.constant {serialization_order = {{[0-9]+}} : i64, value = dense<0.000000e+00> : tensor<f16>} : tensor<f16>
  // CHECK-NEXT: %[[LINIT:.*]] = tensor.empty() : tensor<8x16xi1>
  // CHECK-NEXT: %[[LT:.*]] = hip.less(%arg0) ins(%arg1, %[[ZERO]] : tensor<8x16xf16>, tensor<f16>) outs(%[[LINIT]] : tensor<8x16xi1>) : tensor<8x16xi1>
  // CHECK-NEXT: %[[WINIT:.*]] = tensor.empty() : tensor<8x16xf16>
  // CHECK-NEXT: %[[Y:.*]] = hip.where(%arg0) ins(%[[LT]], %[[NEG]], %arg1 : tensor<8x16xi1>, tensor<8x16xf16>, tensor<8x16xf16>) outs(%[[WINIT]] : tensor<8x16xf16>) : tensor<8x16xf16>
  // CHECK-NEXT: return %[[Y]] : tensor<8x16xf16>
  func.func @test_elu_f16_large_alpha(%input: tensor<8x16xf16>) -> tensor<8x16xf16> {
    %y = "onnx.Elu"(%input) {alpha = 1.0e5 : f32}
        : (tensor<8x16xf16>) -> tensor<8x16xf16>
    return %y : tensor<8x16xf16>
  }

  // bf16 is left unconverted so another EP can take it.
  // CHECK-LABEL: func.func @test_elu_bf16(%arg0: !hip.context, %arg1: tensor<8x16xbf16>) -> tensor<8x16xbf16> {
  // CHECK-NEXT: %[[Y:.*]] = "onnx.Elu"(%arg1) : (tensor<8x16xbf16>) -> tensor<8x16xbf16>
  // CHECK-NEXT: return %[[Y]] : tensor<8x16xbf16>
  func.func @test_elu_bf16(%input: tensor<8x16xbf16>) -> tensor<8x16xbf16> {
    %y = "onnx.Elu"(%input) : (tensor<8x16xbf16>) -> tensor<8x16xbf16>
    return %y : tensor<8x16xbf16>
  }
}

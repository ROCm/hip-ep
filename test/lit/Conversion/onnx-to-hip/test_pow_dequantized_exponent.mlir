// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s

// An ONNX Pow whose exponent is a DequantizeLinear of scalar constants, as a
// QDQ model stores it, converts like a Pow with that constant exponent
// (PowDequantizedExponentFold in lib/Conversion/OnnxToHip/PowerConversion.cpp).
// The exponent is (q - zero_point) * scale.

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // (4 - 0) * 0.5 = 2: x * x, by the small-integer Pow rewrite in
  // ProjectorOpsRewrites.cpp.
  // CHECK-LABEL: func.func @square
  // CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<4x8xf16>)
  // CHECK-NOT: hip.dequantize_linear
  // CHECK: hip.mul(%[[CTX]]) ins(%[[X]], %[[X]] : tensor<4x8xf16>, tensor<4x8xf16>)
  // CHECK-NOT: hip.pow
  func.func @square(%x: tensor<4x8xf16>) -> tensor<4x8xf16> {
    %q = "onnx.Constant"() {value = dense<4> : tensor<ui8>} : () -> tensor<ui8>
    %s = "onnx.Constant"() {value = dense<0.5> : tensor<f32>} : () -> tensor<f32>
    %z = "onnx.Constant"() {value = dense<0> : tensor<ui8>} : () -> tensor<ui8>
    %e = "onnx.DequantizeLinear"(%q, %s, %z) {axis = 1 : si64, block_size = 0 : si64} : (tensor<ui8>, tensor<f32>, tensor<ui8>) -> tensor<f32>
    %y = "onnx.Pow"(%x, %e) : (tensor<4x8xf16>, tensor<f32>) -> tensor<4x8xf16>
    return %y : tensor<4x8xf16>
  }

  // A zero point and unsigned codes above 127:
  // (200 - 189) * 0.2 = 2.2 in fp32.
  // CHECK-LABEL: func.func @zero_point_and_fraction
  // CHECK-NOT: hip.dequantize_linear
  // CHECK: hip.pow(%{{.*}}) ins(%{{.*}} : tensor<4x8xf32>) outs(%{{.*}} : tensor<4x8xf32>) {exponent = 2.2000000476837158 : f64}
  func.func @zero_point_and_fraction(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %q = "onnx.Constant"() {value = dense<200> : tensor<ui8>} : () -> tensor<ui8>
    %s = "onnx.Constant"() {value = dense<0.2> : tensor<f32>} : () -> tensor<f32>
    %z = "onnx.Constant"() {value = dense<189> : tensor<ui8>} : () -> tensor<ui8>
    %e = "onnx.DequantizeLinear"(%q, %s, %z) {axis = 1 : si64, block_size = 0 : si64} : (tensor<ui8>, tensor<f32>, tensor<ui8>) -> tensor<f32>
    %y = "onnx.Pow"(%x, %e) : (tensor<4x8xf32>, tensor<f32>) -> tensor<4x8xf32>
    return %y : tensor<4x8xf32>
  }

  // A signed code without a zero point, in a one-element tensor:
  // -2 * 0.25 = -0.5.
  // CHECK-LABEL: func.func @signed_code_no_zero_point
  // CHECK-NOT: hip.dequantize_linear
  // CHECK: hip.pow(%{{.*}}) ins(%{{.*}} : tensor<4x8xf32>) outs(%{{.*}} : tensor<4x8xf32>) {exponent = -5.000000e-01 : f64}
  func.func @signed_code_no_zero_point(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %q = "onnx.Constant"() {value = dense<[-2]> : tensor<1xi8>} : () -> tensor<1xi8>
    %s = "onnx.Constant"() {value = dense<0.25> : tensor<f32>} : () -> tensor<f32>
    %none = "onnx.NoValue"() {value} : () -> none
    %e = "onnx.DequantizeLinear"(%q, %s, %none) {axis = 1 : si64, block_size = 0 : si64} : (tensor<1xi8>, tensor<f32>, none) -> tensor<1xf32>
    %y = "onnx.Pow"(%x, %e) : (tensor<4x8xf32>, tensor<1xf32>) -> tensor<4x8xf32>
    return %y : tensor<4x8xf32>
  }
  // KEEP: the quantized exponent is computed at run time.
  // CHECK-LABEL: func.func @runtime_code
  // CHECK: "onnx.Pow"
  func.func @runtime_code(%x: tensor<4x8xf32>, %q: tensor<ui8>) -> tensor<4x8xf32> {
    %s = "onnx.Constant"() {value = dense<0.5> : tensor<f32>} : () -> tensor<f32>
    %z = "onnx.Constant"() {value = dense<0> : tensor<ui8>} : () -> tensor<ui8>
    %e = "onnx.DequantizeLinear"(%q, %s, %z) {axis = 1 : si64, block_size = 0 : si64} : (tensor<ui8>, tensor<f32>, tensor<ui8>) -> tensor<f32>
    %y = "onnx.Pow"(%x, %e) : (tensor<4x8xf32>, tensor<f32>) -> tensor<4x8xf32>
    return %y : tensor<4x8xf32>
  }

  // KEEP: an exponent per column, not one scalar.
  // CHECK-LABEL: func.func @exponent_per_column
  // CHECK: "onnx.Pow"
  func.func @exponent_per_column(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %q = "onnx.Constant"() {value = dense<[1, 2, 3, 4, 5, 6, 7, 8]> : tensor<8xui8>} : () -> tensor<8xui8>
    %s = "onnx.Constant"() {value = dense<0.5> : tensor<f32>} : () -> tensor<f32>
    %z = "onnx.Constant"() {value = dense<0> : tensor<ui8>} : () -> tensor<ui8>
    %e = "onnx.DequantizeLinear"(%q, %s, %z) {axis = 1 : si64, block_size = 0 : si64} : (tensor<8xui8>, tensor<f32>, tensor<ui8>) -> tensor<8xf32>
    %y = "onnx.Pow"(%x, %e) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
    return %y : tensor<4x8xf32>
  }
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip-fold-layer-norm folds x * rsqrt(reduce(x * x) + eps) over the last axis
// into one hip.rms_norm (fp32 accumulation). A ReduceMean is an RMS norm with
// a scale of ones; a ReduceSum is an L2 norm, which becomes an RMS norm with a
// scale of 1/sqrt(D) and epsilon eps/D. Chains over a non-last axis are left
// alone.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip --hip-fold-layer-norm %s | FileCheck %s

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  func.func @l2_sum_reciprocal(%x: tensor<?x?x16x128xf16>) -> tensor<?x?x16x128xf16> {
    %axes = "onnx.Constant"() {value = dense<-1> : tensor<1xi64>} : () -> tensor<1xi64>
    %eps = "onnx.Constant"() {value = dense<1.0E-6> : tensor<f16>} : () -> tensor<f16>
    %sq = "onnx.Mul"(%x, %x) : (tensor<?x?x16x128xf16>, tensor<?x?x16x128xf16>) -> tensor<?x?x16x128xf16>
    %sum = "onnx.ReduceSum"(%sq, %axes) {keepdims = 1 : si64} : (tensor<?x?x16x128xf16>, tensor<1xi64>) -> tensor<?x?x16x1xf16>
    %a = "onnx.Add"(%sum, %eps) : (tensor<?x?x16x1xf16>, tensor<f16>) -> tensor<?x?x16x1xf16>
    %s = "onnx.Sqrt"(%a) : (tensor<?x?x16x1xf16>) -> tensor<?x?x16x1xf16>
    %r = "onnx.Reciprocal"(%s) : (tensor<?x?x16x1xf16>) -> tensor<?x?x16x1xf16>
    %y = "onnx.Mul"(%x, %r) : (tensor<?x?x16x128xf16>, tensor<?x?x16x1xf16>) -> tensor<?x?x16x128xf16>
    return %y : tensor<?x?x16x128xf16>
  }

  // CHECK-LABEL: func.func @l2_sum_reciprocal
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<?x?x16x128xf16>)
  // The scale stays f32: 1/sqrt(128) rounded to f16 would be 8.837890e-02.
  // CHECK: %[[S:.*]] = hip.constant {{.*}}dense<0.0883883461> : tensor<128xf32>
  // CHECK-NOT: hip.reduce_sum
  // CHECK: %[[Y:.*]] = hip.rms_norm(%[[CTX]]) ins(%[[X]], %[[S]] :
  // CHECK-SAME: tensor<?x?x16x128xf16>, tensor<128xf32>
  // CHECK-SAME: outs(%{{.*}} : tensor<?x?x16x128xf16>)
  // CHECK-SAME: axis = -1 : i64, epsilon = 7.{{[0-9]+}}E-9 : f32
  // CHECK-NOT: hip.sqrt
  // CHECK-NOT: hip.reciprocal
  // CHECK: return %[[Y]]

  func.func @rms_mean_div_one(%x: tensor<2x64xf32>) -> tensor<2x64xf32> {
    %eps = "onnx.Constant"() {value = dense<1.0E-5> : tensor<f32>} : () -> tensor<f32>
    %one = "onnx.Constant"() {value = dense<1.0> : tensor<f32>} : () -> tensor<f32>
    %sq = "onnx.Mul"(%x, %x) : (tensor<2x64xf32>, tensor<2x64xf32>) -> tensor<2x64xf32>
    %mean = "onnx.ReduceMean"(%sq) {axes = [1], keepdims = 1 : si64} : (tensor<2x64xf32>) -> tensor<2x1xf32>
    %a = "onnx.Add"(%eps, %mean) : (tensor<f32>, tensor<2x1xf32>) -> tensor<2x1xf32>
    %s = "onnx.Sqrt"(%a) : (tensor<2x1xf32>) -> tensor<2x1xf32>
    %r = "onnx.Div"(%one, %s) : (tensor<f32>, tensor<2x1xf32>) -> tensor<2x1xf32>
    %y = "onnx.Mul"(%r, %x) : (tensor<2x1xf32>, tensor<2x64xf32>) -> tensor<2x64xf32>
    return %y : tensor<2x64xf32>
  }

  // CHECK-LABEL: func.func @rms_mean_div_one
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x64xf32>)
  // CHECK: %[[S:.*]] = hip.constant {{.*}}dense<1.000000e+00> : tensor<64xf32>
  // CHECK-NOT: hip.reduce_mean
  // CHECK: %[[Y:.*]] = hip.rms_norm(%[[CTX]]) ins(%[[X]], %[[S]] :
  // An f32 chain keeps the bits of its separate ops.
  // CHECK-SAME: epsilon = 9.99999974E-6 : f32, round_steps
  // CHECK: return %[[Y]]

  func.func @rms_mean_f32_narrow_kept(%x: tensor<2x8xf32>) -> tensor<2x8xf32> {
    %eps = "onnx.Constant"() {value = dense<1.0E-5> : tensor<f32>} : () -> tensor<f32>
    %one = "onnx.Constant"() {value = dense<1.0> : tensor<f32>} : () -> tensor<f32>
    %sq = "onnx.Mul"(%x, %x) : (tensor<2x8xf32>, tensor<2x8xf32>) -> tensor<2x8xf32>
    %mean = "onnx.ReduceMean"(%sq) {axes = [1], keepdims = 1 : si64} : (tensor<2x8xf32>) -> tensor<2x1xf32>
    %a = "onnx.Add"(%eps, %mean) : (tensor<f32>, tensor<2x1xf32>) -> tensor<2x1xf32>
    %s = "onnx.Sqrt"(%a) : (tensor<2x1xf32>) -> tensor<2x1xf32>
    %r = "onnx.Div"(%one, %s) : (tensor<f32>, tensor<2x1xf32>) -> tensor<2x1xf32>
    %y = "onnx.Mul"(%r, %x) : (tensor<2x1xf32>, tensor<2x8xf32>) -> tensor<2x8xf32>
    return %y : tensor<2x8xf32>
  }

  // round_steps does not cover a width of 32 or less, so the ops stay.
  // CHECK-LABEL: func.func @rms_mean_f32_narrow_kept
  // CHECK-NOT: hip.rms_norm
  // CHECK: hip.reduce_mean
  // CHECK: return

  func.func @not_last_axis(%x: tensor<8x2xf32>) -> tensor<8x2xf32> {
    %axes = "onnx.Constant"() {value = dense<0> : tensor<1xi64>} : () -> tensor<1xi64>
    %eps = "onnx.Constant"() {value = dense<1.0E-5> : tensor<f32>} : () -> tensor<f32>
    %sq = "onnx.Mul"(%x, %x) : (tensor<8x2xf32>, tensor<8x2xf32>) -> tensor<8x2xf32>
    %sum = "onnx.ReduceSum"(%sq, %axes) {keepdims = 1 : si64} : (tensor<8x2xf32>, tensor<1xi64>) -> tensor<1x2xf32>
    %a = "onnx.Add"(%sum, %eps) : (tensor<1x2xf32>, tensor<f32>) -> tensor<1x2xf32>
    %s = "onnx.Sqrt"(%a) : (tensor<1x2xf32>) -> tensor<1x2xf32>
    %r = "onnx.Reciprocal"(%s) : (tensor<1x2xf32>) -> tensor<1x2xf32>
    %y = "onnx.Mul"(%x, %r) : (tensor<8x2xf32>, tensor<1x2xf32>) -> tensor<8x2xf32>
    return %y : tensor<8x2xf32>
  }

  // CHECK-LABEL: func.func @not_last_axis
  // CHECK-NOT: hip.rms_norm
  // CHECK: hip.reduce_sum
  // CHECK: return
}

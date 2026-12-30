// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip-fold-layer-norm folds an f32 x * rsqrt(mean(x * x) + eps) over the last
// axis into one hip.rms_norm {round_steps}, which keeps the bits of the
// separate ops. Chains whose bits it would not keep stay as they are: f16,
// fully static shapes, L2 norms (ReduceSum), widths outside 33 to 8191 and
// other axes.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip --hip-fold-layer-norm %s | FileCheck %s

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  func.func @rms_mean_div_one(%x: tensor<?x64xf32>) -> tensor<?x64xf32> {
    %eps = "onnx.Constant"() {value = dense<1.0E-5> : tensor<f32>} : () -> tensor<f32>
    %one = "onnx.Constant"() {value = dense<1.0> : tensor<f32>} : () -> tensor<f32>
    %sq = "onnx.Mul"(%x, %x) : (tensor<?x64xf32>, tensor<?x64xf32>) -> tensor<?x64xf32>
    %mean = "onnx.ReduceMean"(%sq) {axes = [1], keepdims = 1 : si64} : (tensor<?x64xf32>) -> tensor<?x1xf32>
    %a = "onnx.Add"(%eps, %mean) : (tensor<f32>, tensor<?x1xf32>) -> tensor<?x1xf32>
    %s = "onnx.Sqrt"(%a) : (tensor<?x1xf32>) -> tensor<?x1xf32>
    %r = "onnx.Div"(%one, %s) : (tensor<f32>, tensor<?x1xf32>) -> tensor<?x1xf32>
    %y = "onnx.Mul"(%r, %x) : (tensor<?x1xf32>, tensor<?x64xf32>) -> tensor<?x64xf32>
    return %y : tensor<?x64xf32>
  }

  // CHECK-LABEL: func.func @rms_mean_div_one
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<?x64xf32>)
  // CHECK: %[[S:.*]] = hip.constant {{.*}}dense<1.000000e+00> : tensor<64xf32>
  // CHECK-NOT: hip.reduce_mean
  // CHECK: %[[Y:.*]] = hip.rms_norm(%[[CTX]]) ins(%[[X]], %[[S]] :
  // CHECK-SAME: epsilon = 9.99999974E-6 : f32, round_steps
  // CHECK: return %[[Y]]

  func.func @rms_mean_static_kept(%x: tensor<2x64xf32>) -> tensor<2x64xf32> {
    %eps = "onnx.Constant"() {value = dense<1.0E-5> : tensor<f32>} : () -> tensor<f32>
    %sq = "onnx.Mul"(%x, %x) : (tensor<2x64xf32>, tensor<2x64xf32>) -> tensor<2x64xf32>
    %mean = "onnx.ReduceMean"(%sq) {axes = [1], keepdims = 1 : si64} : (tensor<2x64xf32>) -> tensor<2x1xf32>
    %a = "onnx.Add"(%eps, %mean) : (tensor<f32>, tensor<2x1xf32>) -> tensor<2x1xf32>
    %s = "onnx.Sqrt"(%a) : (tensor<2x1xf32>) -> tensor<2x1xf32>
    %r = "onnx.Reciprocal"(%s) : (tensor<2x1xf32>) -> tensor<2x1xf32>
    %y = "onnx.Mul"(%r, %x) : (tensor<2x1xf32>, tensor<2x64xf32>) -> tensor<2x64xf32>
    return %y : tensor<2x64xf32>
  }

  // hip-fuse-reduce-of-product sums a fully static chain in another order.
  // CHECK-LABEL: func.func @rms_mean_static_kept
  // CHECK-NOT: hip.rms_norm
  // CHECK: hip.reduce_mean
  // CHECK: return

  func.func @rms_mean_f16_kept(%x: tensor<?x128xf16>) -> tensor<?x128xf16> {
    %eps = "onnx.Constant"() {value = dense<1.0E-5> : tensor<f16>} : () -> tensor<f16>
    %sq = "onnx.Mul"(%x, %x) : (tensor<?x128xf16>, tensor<?x128xf16>) -> tensor<?x128xf16>
    %mean = "onnx.ReduceMean"(%sq) {axes = [1], keepdims = 1 : si64} : (tensor<?x128xf16>) -> tensor<?x1xf16>
    %a = "onnx.Add"(%eps, %mean) : (tensor<f16>, tensor<?x1xf16>) -> tensor<?x1xf16>
    %s = "onnx.Sqrt"(%a) : (tensor<?x1xf16>) -> tensor<?x1xf16>
    %r = "onnx.Reciprocal"(%s) : (tensor<?x1xf16>) -> tensor<?x1xf16>
    %y = "onnx.Mul"(%r, %x) : (tensor<?x1xf16>, tensor<?x128xf16>) -> tensor<?x128xf16>
    return %y : tensor<?x128xf16>
  }

  // Every op of an f16 chain rounds to f16.
  // CHECK-LABEL: func.func @rms_mean_f16_kept
  // CHECK-NOT: hip.rms_norm
  // CHECK: hip.reduce_mean
  // CHECK: return

  func.func @l2_sum_kept(%x: tensor<?x128xf32>) -> tensor<?x128xf32> {
    %axes = "onnx.Constant"() {value = dense<-1> : tensor<1xi64>} : () -> tensor<1xi64>
    %eps = "onnx.Constant"() {value = dense<1.0E-6> : tensor<f32>} : () -> tensor<f32>
    %sq = "onnx.Mul"(%x, %x) : (tensor<?x128xf32>, tensor<?x128xf32>) -> tensor<?x128xf32>
    %sum = "onnx.ReduceSum"(%sq, %axes) {keepdims = 1 : si64} : (tensor<?x128xf32>, tensor<1xi64>) -> tensor<?x1xf32>
    %a = "onnx.Add"(%sum, %eps) : (tensor<?x1xf32>, tensor<f32>) -> tensor<?x1xf32>
    %s = "onnx.Sqrt"(%a) : (tensor<?x1xf32>) -> tensor<?x1xf32>
    %r = "onnx.Reciprocal"(%s) : (tensor<?x1xf32>) -> tensor<?x1xf32>
    %y = "onnx.Mul"(%x, %r) : (tensor<?x128xf32>, tensor<?x1xf32>) -> tensor<?x128xf32>
    return %y : tensor<?x128xf32>
  }

  // CHECK-LABEL: func.func @l2_sum_kept
  // CHECK-NOT: hip.rms_norm
  // CHECK: hip.reduce_sum
  // CHECK: return

  func.func @rms_mean_f32_narrow_kept(%x: tensor<?x8xf32>) -> tensor<?x8xf32> {
    %eps = "onnx.Constant"() {value = dense<1.0E-5> : tensor<f32>} : () -> tensor<f32>
    %one = "onnx.Constant"() {value = dense<1.0> : tensor<f32>} : () -> tensor<f32>
    %sq = "onnx.Mul"(%x, %x) : (tensor<?x8xf32>, tensor<?x8xf32>) -> tensor<?x8xf32>
    %mean = "onnx.ReduceMean"(%sq) {axes = [1], keepdims = 1 : si64} : (tensor<?x8xf32>) -> tensor<?x1xf32>
    %a = "onnx.Add"(%eps, %mean) : (tensor<f32>, tensor<?x1xf32>) -> tensor<?x1xf32>
    %s = "onnx.Sqrt"(%a) : (tensor<?x1xf32>) -> tensor<?x1xf32>
    %r = "onnx.Div"(%one, %s) : (tensor<f32>, tensor<?x1xf32>) -> tensor<?x1xf32>
    %y = "onnx.Mul"(%r, %x) : (tensor<?x1xf32>, tensor<?x8xf32>) -> tensor<?x8xf32>
    return %y : tensor<?x8xf32>
  }

  // round_steps does not cover a width of 32 or less, so the ops stay.
  // CHECK-LABEL: func.func @rms_mean_f32_narrow_kept
  // CHECK-NOT: hip.rms_norm
  // CHECK: hip.reduce_mean
  // CHECK: return

  func.func @not_last_axis(%x: tensor<64x?x64xf32>) -> tensor<64x?x64xf32> {
    %eps = "onnx.Constant"() {value = dense<1.0E-5> : tensor<f32>} : () -> tensor<f32>
    %sq = "onnx.Mul"(%x, %x) : (tensor<64x?x64xf32>, tensor<64x?x64xf32>) -> tensor<64x?x64xf32>
    %mean = "onnx.ReduceMean"(%sq) {axes = [0], keepdims = 1 : si64} : (tensor<64x?x64xf32>) -> tensor<1x?x64xf32>
    %a = "onnx.Add"(%mean, %eps) : (tensor<1x?x64xf32>, tensor<f32>) -> tensor<1x?x64xf32>
    %s = "onnx.Sqrt"(%a) : (tensor<1x?x64xf32>) -> tensor<1x?x64xf32>
    %r = "onnx.Reciprocal"(%s) : (tensor<1x?x64xf32>) -> tensor<1x?x64xf32>
    %y = "onnx.Mul"(%x, %r) : (tensor<64x?x64xf32>, tensor<1x?x64xf32>) -> tensor<64x?x64xf32>
    return %y : tensor<64x?x64xf32>
  }

  // CHECK-LABEL: func.func @not_last_axis
  // CHECK-NOT: hip.rms_norm
  // CHECK: hip.reduce_mean
  // CHECK: return
}

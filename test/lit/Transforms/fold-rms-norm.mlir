// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip-fold-layer-norm folds an f32 x * rsqrt(mean(x * x) + eps) over the last
// axis into one hip.rms_norm {round_steps}, which keeps the bits of the
// separate ops. Chains whose bits it would not keep stay as they are: f16,
// fully static shapes, L2 norms (ReduceSum), widths outside 33 to 8191 and
// other axes. A fully static f32 norm of an f16 tensor that is rounded to f16
// and then scaled is a written-out RMSNormalization and becomes the
// hip.rms_norm that node lowers to.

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

  func.func @rounded_scaled_f16(%x: tensor<2x4x8x64xf16>, %g: tensor<1x1x1x64xf16>) -> tensor<2x4x8x64xf16> {
    %eps = "onnx.Constant"() {value = dense<1.0E-6> : tensor<f32>} : () -> tensor<f32>
    %w = "onnx.Cast"(%x) {to = f32} : (tensor<2x4x8x64xf16>) -> tensor<2x4x8x64xf32>
    %sq = "onnx.Mul"(%w, %w) : (tensor<2x4x8x64xf32>, tensor<2x4x8x64xf32>) -> tensor<2x4x8x64xf32>
    %mean = "onnx.ReduceMean"(%sq) {axes = [-1], keepdims = 1 : si64} : (tensor<2x4x8x64xf32>) -> tensor<2x4x8x1xf32>
    %a = "onnx.Add"(%mean, %eps) : (tensor<2x4x8x1xf32>, tensor<f32>) -> tensor<2x4x8x1xf32>
    %s = "onnx.Sqrt"(%a) : (tensor<2x4x8x1xf32>) -> tensor<2x4x8x1xf32>
    %d = "onnx.Div"(%w, %s) : (tensor<2x4x8x64xf32>, tensor<2x4x8x1xf32>) -> tensor<2x4x8x64xf32>
    %n = "onnx.Cast"(%d) {to = f16} : (tensor<2x4x8x64xf32>) -> tensor<2x4x8x64xf16>
    %y = "onnx.Mul"(%n, %g) : (tensor<2x4x8x64xf16>, tensor<1x1x1x64xf16>) -> tensor<2x4x8x64xf16>
    return %y : tensor<2x4x8x64xf16>
  }

  // CHECK-LABEL: func.func @rounded_scaled_f16
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x4x8x64xf16>, %[[G:.*]]: tensor<1x1x1x64xf16>)
  // CHECK-NOT: hip.cast
  // CHECK: %[[GV:.*]] = tensor.collapse_shape %[[G]] {{\[}}[0, 1, 2, 3]] : tensor<1x1x1x64xf16> into tensor<64xf16>
  // CHECK: %[[Y:.*]] = hip.rms_norm(%[[CTX]]) ins(%[[X]], %[[GV]] : tensor<2x4x8x64xf16>, tensor<64xf16>)
  // CHECK-SAME: {axis = -1 : i64, epsilon = 9.99999997E-7 : f32, stash_type = 1 : i64}
  // CHECK-NOT: hip.reduce_mean
  // CHECK: return %[[Y]]

  func.func @rounded_scaled_f32(%x: tensor<2x4x128xf16>, %g: tensor<128xf32>) -> tensor<2x4x128xf16> {
    %eps = "onnx.Constant"() {value = dense<1.0E-6> : tensor<f32>} : () -> tensor<f32>
    %two = "onnx.Constant"() {value = dense<2.0> : tensor<f32>} : () -> tensor<f32>
    %w = "onnx.Cast"(%x) {to = f32} : (tensor<2x4x128xf16>) -> tensor<2x4x128xf32>
    %sq = "onnx.Pow"(%w, %two) : (tensor<2x4x128xf32>, tensor<f32>) -> tensor<2x4x128xf32>
    %mean = "onnx.ReduceMean"(%sq) {axes = [-1], keepdims = 1 : si64} : (tensor<2x4x128xf32>) -> tensor<2x4x1xf32>
    %a = "onnx.Add"(%mean, %eps) : (tensor<2x4x1xf32>, tensor<f32>) -> tensor<2x4x1xf32>
    %s = "onnx.Sqrt"(%a) : (tensor<2x4x1xf32>) -> tensor<2x4x1xf32>
    %d = "onnx.Div"(%w, %s) : (tensor<2x4x128xf32>, tensor<2x4x1xf32>) -> tensor<2x4x128xf32>
    %n = "onnx.Cast"(%d) {to = f16} : (tensor<2x4x128xf32>) -> tensor<2x4x128xf16>
    %nw = "onnx.Cast"(%n) {to = f32} : (tensor<2x4x128xf16>) -> tensor<2x4x128xf32>
    %yw = "onnx.Mul"(%g, %nw) : (tensor<128xf32>, tensor<2x4x128xf32>) -> tensor<2x4x128xf32>
    %y = "onnx.Cast"(%yw) {to = f16} : (tensor<2x4x128xf32>) -> tensor<2x4x128xf16>
    return %y : tensor<2x4x128xf16>
  }

  // The scale stays f32; the four casts go.
  // CHECK-LABEL: func.func @rounded_scaled_f32
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x4x128xf16>, %[[G:.*]]: tensor<128xf32>)
  // CHECK-NOT: hip.cast
  // CHECK: %[[Y:.*]] = hip.rms_norm(%[[CTX]]) ins(%[[X]], %[[G]] : tensor<2x4x128xf16>, tensor<128xf32>) outs(%{{.*}} : tensor<2x4x128xf16>)
  // CHECK-NOT: hip.cast
  // CHECK: return %[[Y]]

  func.func @rounded_second_reader_kept(%x: tensor<2x128xf16>, %g: tensor<128xf16>) -> (tensor<2x128xf16>, tensor<2x128xf16>) {
    %eps = "onnx.Constant"() {value = dense<1.0E-6> : tensor<f32>} : () -> tensor<f32>
    %w = "onnx.Cast"(%x) {to = f32} : (tensor<2x128xf16>) -> tensor<2x128xf32>
    %sq = "onnx.Mul"(%w, %w) : (tensor<2x128xf32>, tensor<2x128xf32>) -> tensor<2x128xf32>
    %mean = "onnx.ReduceMean"(%sq) {axes = [-1], keepdims = 1 : si64} : (tensor<2x128xf32>) -> tensor<2x1xf32>
    %a = "onnx.Add"(%mean, %eps) : (tensor<2x1xf32>, tensor<f32>) -> tensor<2x1xf32>
    %s = "onnx.Sqrt"(%a) : (tensor<2x1xf32>) -> tensor<2x1xf32>
    %d = "onnx.Div"(%w, %s) : (tensor<2x128xf32>, tensor<2x1xf32>) -> tensor<2x128xf32>
    %n = "onnx.Cast"(%d) {to = f16} : (tensor<2x128xf32>) -> tensor<2x128xf16>
    %y = "onnx.Mul"(%n, %g) : (tensor<2x128xf16>, tensor<128xf16>) -> tensor<2x128xf16>
    return %y, %n : tensor<2x128xf16>, tensor<2x128xf16>
  }

  // The unscaled norm is read as well.
  // CHECK-LABEL: func.func @rounded_second_reader_kept
  // CHECK-NOT: hip.rms_norm
  // CHECK: hip.reduce_mean
  // CHECK: return

  func.func @rounded_row_scale_kept(%x: tensor<128x128xf16>, %g: tensor<128x1xf16>) -> tensor<128x128xf16> {
    %eps = "onnx.Constant"() {value = dense<1.0E-6> : tensor<f32>} : () -> tensor<f32>
    %w = "onnx.Cast"(%x) {to = f32} : (tensor<128x128xf16>) -> tensor<128x128xf32>
    %sq = "onnx.Mul"(%w, %w) : (tensor<128x128xf32>, tensor<128x128xf32>) -> tensor<128x128xf32>
    %mean = "onnx.ReduceMean"(%sq) {axes = [-1], keepdims = 1 : si64} : (tensor<128x128xf32>) -> tensor<128x1xf32>
    %a = "onnx.Add"(%mean, %eps) : (tensor<128x1xf32>, tensor<f32>) -> tensor<128x1xf32>
    %s = "onnx.Sqrt"(%a) : (tensor<128x1xf32>) -> tensor<128x1xf32>
    %d = "onnx.Div"(%w, %s) : (tensor<128x128xf32>, tensor<128x1xf32>) -> tensor<128x128xf32>
    %n = "onnx.Cast"(%d) {to = f16} : (tensor<128x128xf32>) -> tensor<128x128xf16>
    %y = "onnx.Mul"(%n, %g) : (tensor<128x128xf16>, tensor<128x1xf16>) -> tensor<128x128xf16>
    return %y : tensor<128x128xf16>
  }

  // The scale has one value per row, not per channel.
  // CHECK-LABEL: func.func @rounded_row_scale_kept
  // CHECK-NOT: hip.rms_norm
  // CHECK: hip.reduce_mean
  // CHECK: return

  func.func @rounded_unscaled_kept(%x: tensor<2x128xf16>) -> tensor<2x128xf16> {
    %eps = "onnx.Constant"() {value = dense<1.0E-6> : tensor<f32>} : () -> tensor<f32>
    %w = "onnx.Cast"(%x) {to = f32} : (tensor<2x128xf16>) -> tensor<2x128xf32>
    %sq = "onnx.Mul"(%w, %w) : (tensor<2x128xf32>, tensor<2x128xf32>) -> tensor<2x128xf32>
    %mean = "onnx.ReduceMean"(%sq) {axes = [-1], keepdims = 1 : si64} : (tensor<2x128xf32>) -> tensor<2x1xf32>
    %a = "onnx.Add"(%mean, %eps) : (tensor<2x1xf32>, tensor<f32>) -> tensor<2x1xf32>
    %s = "onnx.Sqrt"(%a) : (tensor<2x1xf32>) -> tensor<2x1xf32>
    %d = "onnx.Div"(%w, %s) : (tensor<2x128xf32>, tensor<2x1xf32>) -> tensor<2x128xf32>
    %n = "onnx.Cast"(%d) {to = f16} : (tensor<2x128xf32>) -> tensor<2x128xf16>
    return %n : tensor<2x128xf16>
  }

  // CHECK-LABEL: func.func @rounded_unscaled_kept
  // CHECK-NOT: hip.rms_norm
  // CHECK: hip.reduce_mean
  // CHECK: return

  func.func @rounded_scaled_dynamic(%x: tensor<?x128xf16>, %g: tensor<128xf16>) -> tensor<?x128xf16> {
    %eps = "onnx.Constant"() {value = dense<1.0E-6> : tensor<f32>} : () -> tensor<f32>
    %w = "onnx.Cast"(%x) {to = f32} : (tensor<?x128xf16>) -> tensor<?x128xf32>
    %sq = "onnx.Mul"(%w, %w) : (tensor<?x128xf32>, tensor<?x128xf32>) -> tensor<?x128xf32>
    %mean = "onnx.ReduceMean"(%sq) {axes = [-1], keepdims = 1 : si64} : (tensor<?x128xf32>) -> tensor<?x1xf32>
    %a = "onnx.Add"(%mean, %eps) : (tensor<?x1xf32>, tensor<f32>) -> tensor<?x1xf32>
    %s = "onnx.Sqrt"(%a) : (tensor<?x1xf32>) -> tensor<?x1xf32>
    %d = "onnx.Div"(%w, %s) : (tensor<?x128xf32>, tensor<?x1xf32>) -> tensor<?x128xf32>
    %n = "onnx.Cast"(%d) {to = f16} : (tensor<?x128xf32>) -> tensor<?x128xf16>
    %y = "onnx.Mul"(%n, %g) : (tensor<?x128xf16>, tensor<128xf16>) -> tensor<?x128xf16>
    return %y : tensor<?x128xf16>
  }

  // A dynamic shape keeps the bits: round_steps, and the scale on its own.
  // CHECK-LABEL: func.func @rounded_scaled_dynamic
  // CHECK: %[[N:.*]] = hip.rms_norm({{.*}}round_steps
  // CHECK: hip.mul({{.*}}) ins(%[[N]],
  // CHECK: return
}

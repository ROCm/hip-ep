// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify hip-winograd-conv takes the residual tail
//   conv -> [act] -> [mul by a splat] -> add(r) -> [act]
// into hip.winograd_conv (`residual`, `post_scale`, `post_activation`) when
// the conv has a bias and its shape is in the residual instances' class, and
// leaves every other tail as separate ops.
//
// Test cases:
// 1. add             - conv + bias + add(r)
// 1a. add_odd_c      - also with an odd input channel count
// 2. relu_add        - the activation before the add
// 3. add_leaky       - the activation after the add (post_activation)
// 4. scale_add       - leaky -> mul(0.2) -> add (RRDB): post_scale
// 5. no_bias         - no bias: the add stays
// 6. non_class       - K = 24: only the activation is taken
// 7. broadcast       - a [1, K, 1, 1] operand is not a residual
// 8. two_readers     - an intermediate value with two readers stops the chain
// 9. two_convs       - add(conv, conv): exactly one takes the add
// 10. view_residual  - a transposed residual stays an add
// 11. scale_not_splat - a per-channel scale stops the chain
// 12. sliced_group   - a conv read only through channel slices of one image,
//                      which are read in place: Winograd
// 12a. sliced_group_batch - batch 2, the slices are not contiguous: hip.conv
// 12b. sliced_group_rows - one slice is along H: hip.conv
// 12c. sliced_group_no_winograd_reader - no slice feeds a Winograd conv: hip.conv
// 13. sliced_group_relu - the kernel takes the shared Relu: Winograd
// 13a. sliced_group_chain - it does not take the scale behind the Relu: hip.conv
// 13b. sliced_after_view - a transpose before the slices is not a pointwise
//                      op: not a sliced group, the conv runs as Winograd
// 13c. sliced_and_read - one slice reader and one other reader: Winograd
// 14. steep_leaky    - a LeakyRelu slope above 1 is not max(s, s * alpha): it
//                      stays its own op, before or after the add
// The second RUN line turns the residual fusion off.
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv | FileCheck %s
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv=fuse-residual=false | FileCheck %s --check-prefix=OFF

// OFF-NOT: ) residual(

// CHECK-LABEL: func.func @add
// CHECK-NOT: hip.add
// CHECK: %[[Y:.*]] = hip.winograd_conv(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<1x64x32x32xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) residual(%{{.*}} : tensor<1x64x32x32xf16>) outs(%{{.*}} : tensor<1x64x32x32xf16>) : tensor<1x64x32x32xf16>
// CHECK: return %[[Y]]
func.func @add(%ctx: !hip.context, %x: tensor<1x64x32x32xf16>, %r: tensor<1x64x32x32xf16>)
    -> tensor<1x64x32x32xf16> {
  %wc = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %bc = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<1x64x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %wc, %bc : tensor<1x64x32x32xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x32x32xf16>
  %ey = tensor.empty() : tensor<1x64x32x32xf16>
  %y = hip.add(%ctx) ins(%c, %r : tensor<1x64x32x32xf16>, tensor<1x64x32x32xf16>) outs(%ey : tensor<1x64x32x32xf16>) -> tensor<1x64x32x32xf16>
  return %y : tensor<1x64x32x32xf16>
}

// -----

// CHECK-LABEL: func.func @add_odd_c
// CHECK-NOT: hip.add
// CHECK: %[[Y:.*]] = hip.winograd_conv(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<1x49x32x32xf16>, tensor<64x49x3x3xf16>, tensor<64xf16>) residual(%{{.*}} : tensor<1x64x32x32xf16>) outs(%{{.*}} : tensor<1x64x32x32xf16>) : tensor<1x64x32x32xf16>
// CHECK: return %[[Y]]
func.func @add_odd_c(%ctx: !hip.context, %x: tensor<1x49x32x32xf16>, %r: tensor<1x64x32x32xf16>)
    -> tensor<1x64x32x32xf16> {
  %wc = hip.constant {value = dense<0.5> : tensor<64x49x3x3xf16>} : tensor<64x49x3x3xf16>
  %bc = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<1x64x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %wc, %bc : tensor<1x49x32x32xf16>, tensor<64x49x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x32x32xf16>
  %ey = tensor.empty() : tensor<1x64x32x32xf16>
  %y = hip.add(%ctx) ins(%c, %r : tensor<1x64x32x32xf16>, tensor<1x64x32x32xf16>) outs(%ey : tensor<1x64x32x32xf16>) -> tensor<1x64x32x32xf16>
  return %y : tensor<1x64x32x32xf16>
}

// -----

// CHECK-LABEL: func.func @relu_add
// CHECK-NOT: hip.max
// CHECK-NOT: hip.add
// CHECK: hip.winograd_conv({{.*}}) residual(%arg2 : {{.*}}) outs({{.*}}) {activation = "relu"
func.func @relu_add(%ctx: !hip.context, %x: tensor<1x64x32x32xf16>, %r: tensor<1x64x32x32xf16>)
    -> tensor<1x64x32x32xf16> {
  %wc = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %bc = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<1x64x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %wc, %bc : tensor<1x64x32x32xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x32x32xf16>
  %za = hip.constant {value = dense<0.0> : tensor<1xf16>} : tensor<1xf16>
  %ea = tensor.empty() : tensor<1x64x32x32xf16>
  %a = hip.max(%ctx) ins(%c, %za : tensor<1x64x32x32xf16>, tensor<1xf16>) outs(%ea : tensor<1x64x32x32xf16>) : tensor<1x64x32x32xf16>
  %ey = tensor.empty() : tensor<1x64x32x32xf16>
  %y = hip.add(%ctx) ins(%r, %a : tensor<1x64x32x32xf16>, tensor<1x64x32x32xf16>) outs(%ey : tensor<1x64x32x32xf16>) -> tensor<1x64x32x32xf16>
  return %y : tensor<1x64x32x32xf16>
}

// -----

// CHECK-LABEL: func.func @add_leaky
// CHECK-NOT: hip.add
// CHECK-NOT: hip.leaky_relu
// CHECK: hip.winograd_conv({{.*}}) residual({{.*}}) outs({{.*}}) {post_activation = "leaky_relu", post_alpha = 1.{{0*}}e-01 : f64}
func.func @add_leaky(%ctx: !hip.context, %x: tensor<1x64x32x32xf16>, %r: tensor<1x64x32x32xf16>)
    -> tensor<1x64x32x32xf16> {
  %wc = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %bc = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<1x64x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %wc, %bc : tensor<1x64x32x32xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x32x32xf16>
  %ea = tensor.empty() : tensor<1x64x32x32xf16>
  %a = hip.add(%ctx) ins(%c, %r : tensor<1x64x32x32xf16>, tensor<1x64x32x32xf16>) outs(%ea : tensor<1x64x32x32xf16>) -> tensor<1x64x32x32xf16>
  %ey = tensor.empty() : tensor<1x64x32x32xf16>
  %y = hip.leaky_relu(%ctx) ins(%a : tensor<1x64x32x32xf16>) outs(%ey : tensor<1x64x32x32xf16>) {alpha = 0.1 : f64} : tensor<1x64x32x32xf16>
  return %y : tensor<1x64x32x32xf16>
}

// -----

// The RRDB tail: 0.2 * leaky(conv) + r. The scale is the f16 value of 0.2.
// CHECK-LABEL: func.func @scale_add
// CHECK-NOT: hip.mul
// CHECK-NOT: hip.add
// CHECK: hip.winograd_conv({{.*}}) residual({{.*}}) outs({{.*}}) {activation = "leaky_relu", alpha = 2.{{0*}}e-01 : f64, post_scale = 0.199951171875 : f64}
func.func @scale_add(%ctx: !hip.context, %x: tensor<1x64x32x32xf16>, %r: tensor<1x64x32x32xf16>)
    -> tensor<1x64x32x32xf16> {
  %wc = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %bc = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<1x64x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %wc, %bc : tensor<1x64x32x32xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x32x32xf16>
  %ea = tensor.empty() : tensor<1x64x32x32xf16>
  %a = hip.leaky_relu(%ctx) ins(%c : tensor<1x64x32x32xf16>) outs(%ea : tensor<1x64x32x32xf16>) {alpha = 0.2 : f64} : tensor<1x64x32x32xf16>
  %sm = hip.constant {value = dense<0.2> : tensor<1xf16>} : tensor<1xf16>
  %em = tensor.empty() : tensor<1x64x32x32xf16>
  %m = hip.mul(%ctx) ins(%a, %sm : tensor<1x64x32x32xf16>, tensor<1xf16>) outs(%em : tensor<1x64x32x32xf16>) -> tensor<1x64x32x32xf16>
  %ey = tensor.empty() : tensor<1x64x32x32xf16>
  %y = hip.add(%ctx) ins(%m, %r : tensor<1x64x32x32xf16>, tensor<1x64x32x32xf16>) outs(%ey : tensor<1x64x32x32xf16>) -> tensor<1x64x32x32xf16>
  return %y : tensor<1x64x32x32xf16>
}

// -----

// A conv without a bias keeps the add (the residual instances are shape-class
// kernels, which need one).
// CHECK-LABEL: func.func @no_bias
// CHECK: hip.winograd_conv
// CHECK-NOT: residual
// CHECK: hip.add
func.func @no_bias(%ctx: !hip.context, %x: tensor<1x64x32x32xf16>, %r: tensor<1x64x32x32xf16>)
    -> tensor<1x64x32x32xf16> {
  %wc = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %i0 = tensor.empty() : tensor<1x64x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %wc : tensor<1x64x32x32xf16>, tensor<64x64x3x3xf16>) outs(%i0 : tensor<1x64x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x32x32xf16>
  %ey = tensor.empty() : tensor<1x64x32x32xf16>
  %y = hip.add(%ctx) ins(%c, %r : tensor<1x64x32x32xf16>, tensor<1x64x32x32xf16>) outs(%ey : tensor<1x64x32x32xf16>) -> tensor<1x64x32x32xf16>
  return %y : tensor<1x64x32x32xf16>
}

// -----

// K = 20 (not a multiple of 8) is outside the class: only the activation moves in.
// CHECK-LABEL: func.func @non_class
// CHECK: hip.winograd_conv({{.*}}) outs({{.*}}) {activation = "leaky_relu"
// CHECK-NOT: residual
// CHECK: hip.add
func.func @non_class(%ctx: !hip.context, %x: tensor<1x64x32x32xf16>, %r: tensor<1x20x32x32xf16>)
    -> tensor<1x20x32x32xf16> {
  %wc = hip.constant {value = dense<0.5> : tensor<20x64x3x3xf16>} : tensor<20x64x3x3xf16>
  %bc = hip.constant {value = dense<1.0> : tensor<20xf16>} : tensor<20xf16>
  %i0 = tensor.empty() : tensor<1x20x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %wc, %bc : tensor<1x64x32x32xf16>, tensor<20x64x3x3xf16>, tensor<20xf16>) outs(%i0 : tensor<1x20x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x20x32x32xf16>
  %ea = tensor.empty() : tensor<1x20x32x32xf16>
  %a = hip.leaky_relu(%ctx) ins(%c : tensor<1x20x32x32xf16>) outs(%ea : tensor<1x20x32x32xf16>) {alpha = 0.2 : f64} : tensor<1x20x32x32xf16>
  %ey = tensor.empty() : tensor<1x20x32x32xf16>
  %y = hip.add(%ctx) ins(%a, %r : tensor<1x20x32x32xf16>, tensor<1x20x32x32xf16>) outs(%ey : tensor<1x20x32x32xf16>) -> tensor<1x20x32x32xf16>
  return %y : tensor<1x20x32x32xf16>
}

// -----

// K = 24 (a multiple of 8, a half last K block) is in the class.
// CHECK-LABEL: func.func @k_multiple_of_8
// CHECK: hip.winograd_conv({{.*}}) residual({{.*}}) outs(
// CHECK-NOT: hip.add
func.func @k_multiple_of_8(%ctx: !hip.context, %x: tensor<1x64x32x32xf16>, %r: tensor<1x24x32x32xf16>)
    -> tensor<1x24x32x32xf16> {
  %wc = hip.constant {value = dense<0.5> : tensor<24x64x3x3xf16>} : tensor<24x64x3x3xf16>
  %bc = hip.constant {value = dense<1.0> : tensor<24xf16>} : tensor<24xf16>
  %i0 = tensor.empty() : tensor<1x24x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %wc, %bc : tensor<1x64x32x32xf16>, tensor<24x64x3x3xf16>, tensor<24xf16>) outs(%i0 : tensor<1x24x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x24x32x32xf16>
  %ea = tensor.empty() : tensor<1x24x32x32xf16>
  %a = hip.leaky_relu(%ctx) ins(%c : tensor<1x24x32x32xf16>) outs(%ea : tensor<1x24x32x32xf16>) {alpha = 0.2 : f64} : tensor<1x24x32x32xf16>
  %ey = tensor.empty() : tensor<1x24x32x32xf16>
  %y = hip.add(%ctx) ins(%a, %r : tensor<1x24x32x32xf16>, tensor<1x24x32x32xf16>) outs(%ey : tensor<1x24x32x32xf16>) -> tensor<1x24x32x32xf16>
  return %y : tensor<1x24x32x32xf16>
}

// -----

// A broadcast operand (a time embedding [N, K, 1, 1]) is not a residual.
// CHECK-LABEL: func.func @broadcast
// CHECK: hip.winograd_conv
// CHECK-NOT: residual
// CHECK: hip.add
func.func @broadcast(%ctx: !hip.context, %x: tensor<1x64x32x32xf16>, %r: tensor<1x64x1x1xf16>)
    -> tensor<1x64x32x32xf16> {
  %wc = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %bc = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<1x64x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %wc, %bc : tensor<1x64x32x32xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x32x32xf16>
  %e = tensor.empty() : tensor<1x64x32x32xf16>
  %y = hip.add(%ctx) ins(%c, %r : tensor<1x64x32x32xf16>, tensor<1x64x1x1xf16>) outs(%e : tensor<1x64x32x32xf16>) -> tensor<1x64x32x32xf16>
  return %y : tensor<1x64x32x32xf16>
}

// -----

// The add has a second reader of the activation: nothing after it moves in.
// CHECK-LABEL: func.func @two_readers
// CHECK: hip.winograd_conv({{.*}}) outs({{.*}}) {activation = "leaky_relu"
// CHECK-NOT: residual
// CHECK: hip.add
// CHECK: hip.add
func.func @two_readers(%ctx: !hip.context, %x: tensor<1x64x32x32xf16>, %r: tensor<1x64x32x32xf16>)
    -> tensor<1x64x32x32xf16> {
  %wc = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %bc = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<1x64x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %wc, %bc : tensor<1x64x32x32xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x32x32xf16>
  %ea = tensor.empty() : tensor<1x64x32x32xf16>
  %a = hip.leaky_relu(%ctx) ins(%c : tensor<1x64x32x32xf16>) outs(%ea : tensor<1x64x32x32xf16>) {alpha = 0.2 : f64} : tensor<1x64x32x32xf16>
  %ey0 = tensor.empty() : tensor<1x64x32x32xf16>
  %y0 = hip.add(%ctx) ins(%a, %r : tensor<1x64x32x32xf16>, tensor<1x64x32x32xf16>) outs(%ey0 : tensor<1x64x32x32xf16>) -> tensor<1x64x32x32xf16>
  %ey = tensor.empty() : tensor<1x64x32x32xf16>
  %y = hip.add(%ctx) ins(%y0, %a : tensor<1x64x32x32xf16>, tensor<1x64x32x32xf16>) outs(%ey : tensor<1x64x32x32xf16>) -> tensor<1x64x32x32xf16>
  return %y : tensor<1x64x32x32xf16>
}

// -----

// Add of two Winograd convs: the first takes the add with the second's result
// as its residual; the second stays a plain op.
// CHECK-LABEL: func.func @two_convs
// CHECK: %[[B:.*]] = hip.winograd_conv(%{{.*}}) ins(%arg2, {{.*}}) outs
// CHECK-NOT: residual
// CHECK: %[[Y:.*]] = hip.winograd_conv(%{{.*}}) ins(%arg1, {{.*}}) residual(%[[B]] : {{.*}})
// CHECK-NOT: hip.add
// CHECK: return %[[Y]]
func.func @two_convs(%ctx: !hip.context, %x: tensor<1x64x32x32xf16>, %r: tensor<1x64x32x32xf16>)
    -> tensor<1x64x32x32xf16> {
  %wc = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %bc = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<1x64x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %wc, %bc : tensor<1x64x32x32xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x32x32xf16>
  %wd = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %bd = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i1 = tensor.empty() : tensor<1x64x32x32xf16>
  %d = hip.conv(%ctx) ins(%r, %wd, %bd : tensor<1x64x32x32xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i1 : tensor<1x64x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x32x32xf16>
  %ey = tensor.empty() : tensor<1x64x32x32xf16>
  %y = hip.add(%ctx) ins(%c, %d : tensor<1x64x32x32xf16>, tensor<1x64x32x32xf16>) outs(%ey : tensor<1x64x32x32xf16>) -> tensor<1x64x32x32xf16>
  return %y : tensor<1x64x32x32xf16>
}

// -----

// A residual that is a transpose (a view the rocMLIR kernel reads in place)
// stays an add.
// CHECK-LABEL: func.func @view_residual
// CHECK: hip.winograd_conv
// CHECK-NOT: residual
// CHECK: hip.add
func.func @view_residual(%ctx: !hip.context, %x: tensor<1x64x32x32xf16>, %r: tensor<1x64x32x32xf16>)
    -> tensor<1x64x32x32xf16> {
  %wc = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %bc = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<1x64x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %wc, %bc : tensor<1x64x32x32xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x32x32xf16>
  %et = tensor.empty() : tensor<1x64x32x32xf16>
  %t = hip.transpose(%ctx) ins(%r : tensor<1x64x32x32xf16>) outs(%et : tensor<1x64x32x32xf16>) {perm = [0, 1, 3, 2]} : tensor<1x64x32x32xf16>
  %ey = tensor.empty() : tensor<1x64x32x32xf16>
  %y = hip.add(%ctx) ins(%c, %t : tensor<1x64x32x32xf16>, tensor<1x64x32x32xf16>) outs(%ey : tensor<1x64x32x32xf16>) -> tensor<1x64x32x32xf16>
  return %y : tensor<1x64x32x32xf16>
}

// -----

// A scale that is not a splat: the mul and the add stay.
// CHECK-LABEL: func.func @scale_not_splat
// CHECK: hip.winograd_conv({{.*}}) outs({{.*}}) {activation = "leaky_relu"
// CHECK-NOT: residual
// CHECK: hip.mul
// CHECK: hip.add
func.func @scale_not_splat(%ctx: !hip.context, %x: tensor<1x64x32x32xf16>, %r: tensor<1x64x32x32xf16>)
    -> tensor<1x64x32x32xf16> {
  %wc = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %bc = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<1x64x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %wc, %bc : tensor<1x64x32x32xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x32x32xf16>
  %ea = tensor.empty() : tensor<1x64x32x32xf16>
  %a = hip.leaky_relu(%ctx) ins(%c : tensor<1x64x32x32xf16>) outs(%ea : tensor<1x64x32x32xf16>) {alpha = 0.2 : f64} : tensor<1x64x32x32xf16>
  %sm = hip.constant {value = dense<[[[[0.5]], [[0.25]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]], [[0.5]]]]> : tensor<1x64x1x1xf16>} : tensor<1x64x1x1xf16>
  %em = tensor.empty() : tensor<1x64x32x32xf16>
  %m = hip.mul(%ctx) ins(%a, %sm : tensor<1x64x32x32xf16>, tensor<1x64x1x1xf16>) outs(%em : tensor<1x64x32x32xf16>) -> tensor<1x64x32x32xf16>
  %ey = tensor.empty() : tensor<1x64x32x32xf16>
  %y = hip.add(%ctx) ins(%m, %r : tensor<1x64x32x32xf16>, tensor<1x64x32x32xf16>) outs(%ey : tensor<1x64x32x32xf16>) -> tensor<1x64x32x32xf16>
  return %y : tensor<1x64x32x32xf16>
}

// -----

// A conv whose every reader slices it is a merged sibling group. Channel slices
// of one image are contiguous, so a Winograd conv reads its slice in place, and
// the merged conv is one too.
// CHECK-LABEL: func.func @sliced_group(
// CHECK-NOT: hip.conv(
// CHECK: %[[C:.*]] = hip.winograd_conv
// CHECK: %[[S:.*]] = tensor.extract_slice %[[C]][0, 0, 0, 0]
// CHECK: hip.winograd_conv(%{{.*}}) ins(%[[S]],
func.func @sliced_group(%ctx: !hip.context, %x: tensor<1x64x32x32xf16>, %r: tensor<1x64x32x32xf16>)
    -> tensor<1x32x32x32xf16> {
  %wc = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %bc = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<1x64x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %wc, %bc : tensor<1x64x32x32xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x32x32xf16>
  %y = tensor.extract_slice %c[0, 0, 0, 0] [1, 32, 32, 32] [1, 1, 1, 1] : tensor<1x64x32x32xf16> to tensor<1x32x32x32xf16>
  %wy = hip.constant {value = dense<0.5> : tensor<32x32x3x3xf16>} : tensor<32x32x3x3xf16>
  %iy = tensor.empty() : tensor<1x32x32x32xf16>
  %q = hip.conv(%ctx) ins(%y, %wy : tensor<1x32x32x32xf16>, tensor<32x32x3x3xf16>) outs(%iy : tensor<1x32x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x32x32x32xf16>
  return %q : tensor<1x32x32x32xf16>
}

// -----

// No slice feeds a Winograd conv: the readers slice the tensor themselves and
// the group stays on rocMLIR.
// CHECK-LABEL: func.func @sliced_group_no_winograd_reader
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
func.func @sliced_group_no_winograd_reader(%ctx: !hip.context, %x: tensor<1x64x32x32xf16>, %r: tensor<1x64x32x32xf16>)
    -> tensor<1x32x32x32xf16> {
  %wc = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %bc = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<1x64x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %wc, %bc : tensor<1x64x32x32xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x32x32xf16>
  %y = tensor.extract_slice %c[0, 0, 0, 0] [1, 32, 32, 32] [1, 1, 1, 1] : tensor<1x64x32x32xf16> to tensor<1x32x32x32xf16>
  return %y : tensor<1x32x32x32xf16>
}

// -----

// With two images a channel slice has a gap between them: rocMLIR.
// CHECK-LABEL: func.func @sliced_group_batch
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
func.func @sliced_group_batch(%ctx: !hip.context, %x: tensor<2x64x32x32xf16>)
    -> tensor<2x32x32x32xf16> {
  %wc = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %bc = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<2x64x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %wc, %bc : tensor<2x64x32x32xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<2x64x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<2x64x32x32xf16>
  %y = tensor.extract_slice %c[0, 0, 0, 0] [2, 32, 32, 32] [1, 1, 1, 1] : tensor<2x64x32x32xf16> to tensor<2x32x32x32xf16>
  %wy = hip.constant {value = dense<0.5> : tensor<32x32x3x3xf16>} : tensor<32x32x3x3xf16>
  %iy = tensor.empty() : tensor<2x32x32x32xf16>
  %q = hip.conv(%ctx) ins(%y, %wy : tensor<2x32x32x32xf16>, tensor<32x32x3x3xf16>) outs(%iy : tensor<2x32x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<2x32x32x32xf16>
  return %q : tensor<2x32x32x32xf16>
}

// -----

// A slice of the rows is not contiguous: rocMLIR, whatever the other slices are.
// CHECK-LABEL: func.func @sliced_group_rows
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
func.func @sliced_group_rows(%ctx: !hip.context, %x: tensor<1x64x32x32xf16>)
    -> (tensor<1x32x32x32xf16>, tensor<1x64x16x32xf16>) {
  %wc = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %bc = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<1x64x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %wc, %bc : tensor<1x64x32x32xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x32x32xf16>
  %y = tensor.extract_slice %c[0, 32, 0, 0] [1, 32, 32, 32] [1, 1, 1, 1] : tensor<1x64x32x32xf16> to tensor<1x32x32x32xf16>
  %z = tensor.extract_slice %c[0, 0, 16, 0] [1, 64, 16, 32] [1, 1, 1, 1] : tensor<1x64x32x32xf16> to tensor<1x64x16x32xf16>
  %wy = hip.constant {value = dense<0.5> : tensor<32x32x3x3xf16>} : tensor<32x32x3x3xf16>
  %iy = tensor.empty() : tensor<1x32x32x32xf16>
  %q = hip.conv(%ctx) ins(%y, %wy : tensor<1x32x32x32xf16>, tensor<32x32x3x3xf16>) outs(%iy : tensor<1x32x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x32x32x32xf16>
  return %q, %z : tensor<1x32x32x32xf16>, tensor<1x64x16x32xf16>
}

// -----

// The merge applies the members' shared Relu to the merged result before the
// slices: still a merged group, and the kernel takes the Relu.
// CHECK-LABEL: func.func @sliced_group_relu
// CHECK-NOT: hip.conv(
// CHECK: %[[C:.*]] = hip.winograd_conv
// CHECK-SAME: activation = "relu"
// CHECK-NOT: hip.max
// CHECK: %[[S:.*]] = tensor.extract_slice %[[C]][0, 0, 0, 0]
// CHECK: hip.winograd_conv(%{{.*}}) ins(%[[S]],
func.func @sliced_group_relu(%ctx: !hip.context, %x: tensor<1x64x32x32xf16>)
    -> tensor<1x32x32x32xf16> {
  %wc = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %bc = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<1x64x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %wc, %bc : tensor<1x64x32x32xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x32x32xf16>
  %z = hip.constant {value = dense<0.0> : tensor<1xf16>} : tensor<1xf16>
  %e = tensor.empty() : tensor<1x64x32x32xf16>
  %a = hip.max(%ctx) ins(%c, %z : tensor<1x64x32x32xf16>, tensor<1xf16>) outs(%e : tensor<1x64x32x32xf16>) : tensor<1x64x32x32xf16>
  %y = tensor.extract_slice %a[0, 0, 0, 0] [1, 32, 32, 32] [1, 1, 1, 1] : tensor<1x64x32x32xf16> to tensor<1x32x32x32xf16>
  %wy = hip.constant {value = dense<0.5> : tensor<32x32x3x3xf16>} : tensor<32x32x3x3xf16>
  %iy = tensor.empty() : tensor<1x32x32x32xf16>
  %q = hip.conv(%ctx) ins(%y, %wy : tensor<1x32x32x32xf16>, tensor<32x32x3x3xf16>) outs(%iy : tensor<1x32x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x32x32x32xf16>
  return %q : tensor<1x32x32x32xf16>
}

// -----

// Relu then a scale before the slices: both are pointwise, still a group. The
// Winograd kernel has no scale without a residual, so the scale would become a
// kernel of its own: rocMLIR.
// CHECK-LABEL: func.func @sliced_group_chain
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
func.func @sliced_group_chain(%ctx: !hip.context, %x: tensor<1x64x32x32xf16>)
    -> tensor<1x32x32x32xf16> {
  %wc = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %bc = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<1x64x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %wc, %bc : tensor<1x64x32x32xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x32x32xf16>
  %z = hip.constant {value = dense<0.0> : tensor<1xf16>} : tensor<1xf16>
  %e = tensor.empty() : tensor<1x64x32x32xf16>
  %a = hip.max(%ctx) ins(%c, %z : tensor<1x64x32x32xf16>, tensor<1xf16>) outs(%e : tensor<1x64x32x32xf16>) : tensor<1x64x32x32xf16>
  %s = hip.constant {value = dense<0.5> : tensor<1xf16>} : tensor<1xf16>
  %em = tensor.empty() : tensor<1x64x32x32xf16>
  %m = hip.mul(%ctx) ins(%a, %s : tensor<1x64x32x32xf16>, tensor<1xf16>) outs(%em : tensor<1x64x32x32xf16>) -> tensor<1x64x32x32xf16>
  %y = tensor.extract_slice %m[0, 0, 0, 0] [1, 32, 32, 32] [1, 1, 1, 1] : tensor<1x64x32x32xf16> to tensor<1x32x32x32xf16>
  %wy = hip.constant {value = dense<0.5> : tensor<32x32x3x3xf16>} : tensor<32x32x3x3xf16>
  %iy = tensor.empty() : tensor<1x32x32x32xf16>
  %q = hip.conv(%ctx) ins(%y, %wy : tensor<1x32x32x32xf16>, tensor<32x32x3x3xf16>) outs(%iy : tensor<1x32x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x32x32x32xf16>
  return %q : tensor<1x32x32x32xf16>
}

// -----

// A transpose (same type) before the slices is not pointwise: the walk stops
// at it, so the conv is not a sliced group.
// CHECK-LABEL: func.func @sliced_after_view
// CHECK: hip.winograd_conv
// CHECK-NOT: hip.conv(
// CHECK: hip.transpose
func.func @sliced_after_view(%ctx: !hip.context, %x: tensor<1x64x32x32xf16>)
    -> tensor<1x32x32x32xf16> {
  %wc = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %bc = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<1x64x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %wc, %bc : tensor<1x64x32x32xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x32x32xf16>
  %et = tensor.empty() : tensor<1x64x32x32xf16>
  %t = hip.transpose(%ctx) ins(%c : tensor<1x64x32x32xf16>) outs(%et : tensor<1x64x32x32xf16>) {perm = [0, 1, 3, 2]} : tensor<1x64x32x32xf16>
  %y = tensor.extract_slice %t[0, 0, 0, 0] [1, 32, 32, 32] [1, 1, 1, 1] : tensor<1x64x32x32xf16> to tensor<1x32x32x32xf16>
  return %y : tensor<1x32x32x32xf16>
}

// -----

// One reader slices the conv and one does not: not a sliced group.
// CHECK-LABEL: func.func @sliced_and_read
// CHECK: hip.winograd_conv
// CHECK-NOT: hip.conv(
func.func @sliced_and_read(%ctx: !hip.context, %x: tensor<1x64x32x32xf16>)
    -> (tensor<1x32x32x32xf16>, tensor<1x64x32x32xf16>) {
  %wc = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %bc = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<1x64x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %wc, %bc : tensor<1x64x32x32xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x32x32xf16>
  %y = tensor.extract_slice %c[0, 0, 0, 0] [1, 32, 32, 32] [1, 1, 1, 1] : tensor<1x64x32x32xf16> to tensor<1x32x32x32xf16>
  %e = tensor.empty() : tensor<1x64x32x32xf16>
  %s = hip.sigmoid(%ctx) ins(%c : tensor<1x64x32x32xf16>) outs(%e : tensor<1x64x32x32xf16>) : tensor<1x64x32x32xf16>
  return %y, %s : tensor<1x32x32x32xf16>, tensor<1x64x32x32xf16>
}

// -----

// CHECK-LABEL: func.func @steep_leaky
// CHECK: %[[C:.*]] = hip.winograd_conv
// CHECK-NOT: activation
// CHECK-SAME: : tensor<1x64x32x32xf16>
// CHECK: hip.leaky_relu(%{{.*}}) ins(%[[C]] :
// CHECK-SAME: alpha = 2.
func.func @steep_leaky(%ctx: !hip.context, %x: tensor<1x64x32x32xf16>)
    -> tensor<1x64x32x32xf16> {
  %wc = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %bc = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<1x64x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %wc, %bc : tensor<1x64x32x32xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x32x32xf16>
  %ey = tensor.empty() : tensor<1x64x32x32xf16>
  %y = hip.leaky_relu(%ctx) ins(%c : tensor<1x64x32x32xf16>) outs(%ey : tensor<1x64x32x32xf16>) {alpha = 2.0 : f64} : tensor<1x64x32x32xf16>
  return %y : tensor<1x64x32x32xf16>
}

// -----

// CHECK-LABEL: func.func @steep_post_leaky
// CHECK-NOT: hip.add
// CHECK: %[[C:.*]] = hip.winograd_conv({{.*}}) residual({{.*}}) outs({{.*}}) : tensor<1x64x32x32xf16>
// CHECK: hip.leaky_relu(%{{.*}}) ins(%[[C]] :
// CHECK-SAME: alpha = 2.
func.func @steep_post_leaky(%ctx: !hip.context, %x: tensor<1x64x32x32xf16>, %r: tensor<1x64x32x32xf16>)
    -> tensor<1x64x32x32xf16> {
  %wc = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %bc = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<1x64x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %wc, %bc : tensor<1x64x32x32xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x32x32xf16>
  %ea = tensor.empty() : tensor<1x64x32x32xf16>
  %a = hip.add(%ctx) ins(%c, %r : tensor<1x64x32x32xf16>, tensor<1x64x32x32xf16>) outs(%ea : tensor<1x64x32x32xf16>) -> tensor<1x64x32x32xf16>
  %ey = tensor.empty() : tensor<1x64x32x32xf16>
  %y = hip.leaky_relu(%ctx) ins(%a : tensor<1x64x32x32xf16>) outs(%ey : tensor<1x64x32x32xf16>) {alpha = 2.0 : f64} : tensor<1x64x32x32xf16>
  return %y : tensor<1x64x32x32xf16>
}

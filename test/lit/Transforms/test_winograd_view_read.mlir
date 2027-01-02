// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify hip-winograd-conv's view-read option: a conv behind a DepthToSpace
// (blocksize 2, DCR) or a nearest 2x upsample becomes a hip.winograd_conv
// with input_view that reads the view's source, and without the option (or
// for a view the kernel has no instance for) the conv stays a hip.conv. A
// DepthToSpace is read in place only when its source is the result of a conv
// (which the channels-last pass then stores channels-last).
//
// Test cases:
// 1. d2s            - the source is a function argument: no view read
// 2. d2s_leaky      - the same behind a LeakyRelu: a plain Winograd conv
// 3. up2            - a nearest 2x hip.resize goes away, the op reads S
// 4. d2s_crd        - the CRD permutation is not the view the kernel reads
// 5. k_not_class    - K % 8 != 0: no view instance, the conv is left alone
// 6. view_two_users - the view stays for its other reader
// 7. linear         - a linear resize is a producer only with "linear"
// 8. conv_d2s       - the source is the result of a conv that becomes a
//                     Winograd conv itself (with its LeakyRelu)
// 9. conv_d2s_leaky - conv -> DepthToSpace -> LeakyRelu -> conv: the
//                     LeakyRelu moves onto the source and becomes the
//                     activation of the source's Winograd conv
// 10. up2_eight_wave - a view read must not change the conv's instance: with
//                     N * C * K >= 1.5M (8 waves) and C % 16 != 0 there is
//                     no view instance for the conv's configuration, so the
//                     conv is left alone; with C % 16 == 0 it reads S
// 11. up2_sliced_residual - a view read takes no residual, so the add in front
//                     of the slices would stay a kernel over the whole result:
//                     the conv is left alone
// 12. up2_sliced    - the same conv without the add reads S
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="view-read=d2s,up2" | FileCheck %s --check-prefixes=CHECK,VIEW
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="view-read=all" | FileCheck %s --check-prefixes=CHECK,ALL
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv | FileCheck %s --check-prefix=OFF

// Without the option no conv reads a view's source (a conv behind a LeakyRelu
// of a view is a plain Winograd conv on the LeakyRelu's result, as before).
// OFF-NOT: input_view

// CHECK-LABEL: func.func @d2s(
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.transpose
// CHECK: hip.conv
func.func @d2s(%ctx: !hip.context, %s: tensor<1x256x36x42xf16>)
    -> tensor<1x64x72x84xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %e = tensor.expand_shape %s [[0], [1, 2, 3], [4], [5]] output_shape [1, 2, 2, 64, 36, 42]
      : tensor<1x256x36x42xf16> into tensor<1x2x2x64x36x42xf16>
  %i = tensor.empty() : tensor<1x64x36x2x42x2xf16>
  %t = hip.transpose(%ctx) ins(%e : tensor<1x2x2x64x36x42xf16>)
      outs(%i : tensor<1x64x36x2x42x2xf16>) {perm = [0, 3, 4, 1, 5, 2]} : tensor<1x64x36x2x42x2xf16>
  %v = tensor.collapse_shape %t [[0], [1], [2, 3], [4, 5]]
      : tensor<1x64x36x2x42x2xf16> into tensor<1x64x72x84xf16>
  %i0 = tensor.empty() : tensor<1x64x72x84xf16>
  %c = hip.conv(%ctx) ins(%v, %w, %b : tensor<1x64x72x84xf16>,
      tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf16>
  %i1 = tensor.empty() : tensor<1x64x72x84xf16>
  %y = hip.leaky_relu(%ctx) ins(%c : tensor<1x64x72x84xf16>)
      outs(%i1 : tensor<1x64x72x84xf16>) {alpha = 0.1 : f64} : tensor<1x64x72x84xf16>
  return %y : tensor<1x64x72x84xf16>
}

// -----

// CHECK-LABEL: func.func @d2s_leaky(
// CHECK: hip.transpose
// CHECK: %[[L:.*]] = hip.leaky_relu(%{{.*}}) ins(%{{.*}} : tensor<1x80x72x84xf16>)
// CHECK: hip.winograd_conv(%{{.*}}) ins(%[[L]], %{{.*}}, %{{.*}} : tensor<1x80x72x84xf16>, tensor<80x80x3x3xf16>, tensor<80xf16>) outs(%{{.*}} : tensor<1x80x72x84xf16>)
// CHECK-NOT: input_view
func.func @d2s_leaky(%ctx: !hip.context, %s: tensor<1x320x36x42xf16>)
    -> tensor<1x80x72x84xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<80x80x3x3xf16>} : tensor<80x80x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<80xf16>} : tensor<80xf16>
  %e = tensor.expand_shape %s [[0], [1, 2, 3], [4], [5]] output_shape [1, 2, 2, 80, 36, 42]
      : tensor<1x320x36x42xf16> into tensor<1x2x2x80x36x42xf16>
  %i = tensor.empty() : tensor<1x80x36x2x42x2xf16>
  %t = hip.transpose(%ctx) ins(%e : tensor<1x2x2x80x36x42xf16>)
      outs(%i : tensor<1x80x36x2x42x2xf16>) {perm = [0, 3, 4, 1, 5, 2]} : tensor<1x80x36x2x42x2xf16>
  %v = tensor.collapse_shape %t [[0], [1], [2, 3], [4, 5]]
      : tensor<1x80x36x2x42x2xf16> into tensor<1x80x72x84xf16>
  %i1 = tensor.empty() : tensor<1x80x72x84xf16>
  %a = hip.leaky_relu(%ctx) ins(%v : tensor<1x80x72x84xf16>)
      outs(%i1 : tensor<1x80x72x84xf16>) {alpha = 0.2 : f64} : tensor<1x80x72x84xf16>
  %i0 = tensor.empty() : tensor<1x80x72x84xf16>
  %c = hip.conv(%ctx) ins(%a, %w, %b : tensor<1x80x72x84xf16>,
      tensor<80x80x3x3xf16>, tensor<80xf16>) outs(%i0 : tensor<1x80x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x80x72x84xf16>
  return %c : tensor<1x80x72x84xf16>
}

// -----

// CHECK-LABEL: func.func @up2
// CHECK-SAME: %[[S:[a-z0-9]+]]: tensor<1x64x36x42xf16>
// CHECK-NOT: hip.resize
// CHECK-NOT: hip.conv
// CHECK: hip.winograd_conv(%{{.*}}) ins(%[[S]], %{{.*}}, %{{.*}} : tensor<1x64x36x42xf16>, tensor<32x64x3x3xf16>, tensor<32xf16>) outs(%{{.*}} : tensor<1x32x72x84xf16>) {input_view = "up2"}
func.func @up2(%ctx: !hip.context, %s: tensor<1x64x36x42xf16>)
    -> tensor<1x32x72x84xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<32x64x3x3xf16>} : tensor<32x64x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<32xf16>} : tensor<32xf16>
  %i1 = tensor.empty() : tensor<1x64x72x84xf16>
  %u = hip.resize(%ctx) ins(%s : tensor<1x64x36x42xf16>)
      outs(%i1 : tensor<1x64x72x84xf16>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 2 : i64} : tensor<1x64x72x84xf16>
  %i0 = tensor.empty() : tensor<1x32x72x84xf16>
  %c = hip.conv(%ctx) ins(%u, %w, %b : tensor<1x64x72x84xf16>,
      tensor<32x64x3x3xf16>, tensor<32xf16>) outs(%i0 : tensor<1x32x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x32x72x84xf16>
  return %c : tensor<1x32x72x84xf16>
}

// -----

// CHECK-LABEL: func.func @d2s_crd
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
func.func @d2s_crd(%ctx: !hip.context, %s: tensor<1x256x36x42xf16>)
    -> tensor<1x64x72x84xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %e = tensor.expand_shape %s [[0], [1, 2, 3], [4], [5]] output_shape [1, 64, 2, 2, 36, 42]
      : tensor<1x256x36x42xf16> into tensor<1x64x2x2x36x42xf16>
  %i = tensor.empty() : tensor<1x64x36x2x42x2xf16>
  %t = hip.transpose(%ctx) ins(%e : tensor<1x64x2x2x36x42xf16>)
      outs(%i : tensor<1x64x36x2x42x2xf16>) {perm = [0, 1, 4, 2, 5, 3]} : tensor<1x64x36x2x42x2xf16>
  %v = tensor.collapse_shape %t [[0], [1], [2, 3], [4, 5]]
      : tensor<1x64x36x2x42x2xf16> into tensor<1x64x72x84xf16>
  %i0 = tensor.empty() : tensor<1x64x72x84xf16>
  %c = hip.conv(%ctx) ins(%v, %w, %b : tensor<1x64x72x84xf16>,
      tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf16>
  return %c : tensor<1x64x72x84xf16>
}

// -----

// CHECK-LABEL: func.func @k_not_class
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.resize
// CHECK: hip.conv
func.func @k_not_class(%ctx: !hip.context, %s: tensor<1x64x36x42xf16>)
    -> tensor<1x20x72x84xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<20x64x3x3xf16>} : tensor<20x64x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<20xf16>} : tensor<20xf16>
  %i1 = tensor.empty() : tensor<1x64x72x84xf16>
  %u = hip.resize(%ctx) ins(%s : tensor<1x64x36x42xf16>)
      outs(%i1 : tensor<1x64x72x84xf16>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 2 : i64} : tensor<1x64x72x84xf16>
  %i0 = tensor.empty() : tensor<1x20x72x84xf16>
  %c = hip.conv(%ctx) ins(%u, %w, %b : tensor<1x64x72x84xf16>,
      tensor<20x64x3x3xf16>, tensor<20xf16>) outs(%i0 : tensor<1x20x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x20x72x84xf16>
  return %c : tensor<1x20x72x84xf16>
}

// -----

// CHECK-LABEL: func.func @view_two_users
// CHECK-SAME: %[[S:[a-z0-9]+]]: tensor<1x64x36x42xf16>
// CHECK: %[[U:.*]] = hip.resize(%{{.*}}) ins(%[[S]]
// CHECK: %[[Y:.*]] = hip.winograd_conv(%{{.*}}) ins(%[[S]], %{{.*}}, %{{.*}} : tensor<1x64x36x42xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%{{.*}} : tensor<1x64x72x84xf16>) {input_view = "up2"}
// CHECK: return %[[Y]], %[[U]]
func.func @view_two_users(%ctx: !hip.context, %s: tensor<1x64x36x42xf16>)
    -> (tensor<1x64x72x84xf16>, tensor<1x64x72x84xf16>) {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i1 = tensor.empty() : tensor<1x64x72x84xf16>
  %u = hip.resize(%ctx) ins(%s : tensor<1x64x36x42xf16>)
      outs(%i1 : tensor<1x64x72x84xf16>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 2 : i64} : tensor<1x64x72x84xf16>
  %i0 = tensor.empty() : tensor<1x64x72x84xf16>
  %c = hip.conv(%ctx) ins(%u, %w, %b : tensor<1x64x72x84xf16>,
      tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf16>
  return %c, %u : tensor<1x64x72x84xf16>, tensor<1x64x72x84xf16>
}

// -----

// CHECK-LABEL: func.func @linear
// VIEW-NOT: hip.winograd_conv
// VIEW: hip.conv
// ALL: %[[U:.*]] = hip.resize(
// ALL: hip.winograd_conv(%{{.*}}) ins(%[[U]], %{{.*}}, %{{.*}} : tensor<1x64x72x84xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%{{.*}} : tensor<1x64x72x84xf16>)
// ALL-NOT: input_view
func.func @linear(%ctx: !hip.context, %s: tensor<1x64x36x42xf16>)
    -> tensor<1x64x72x84xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i1 = tensor.empty() : tensor<1x64x72x84xf16>
  %u = hip.resize(%ctx) ins(%s : tensor<1x64x36x42xf16>)
      outs(%i1 : tensor<1x64x72x84xf16>)
      {coord_transform = 0 : i64, mode = 1 : i64, nearest_mode = 0 : i64} : tensor<1x64x72x84xf16>
  %i0 = tensor.empty() : tensor<1x64x72x84xf16>
  %c = hip.conv(%ctx) ins(%u, %w, %b : tensor<1x64x72x84xf16>,
      tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf16>
  return %c : tensor<1x64x72x84xf16>
}

// -----

// CHECK-LABEL: func.func @conv_d2s(
// CHECK-NOT: hip.conv
// CHECK-NOT: hip.transpose
// CHECK: %[[S:.*]] = hip.winograd_conv(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<1x64x36x42xf16>, tensor<256x64x3x3xf16>, tensor<256xf16>) outs(%{{.*}} : tensor<1x256x36x42xf16>) {activation = "leaky_relu", alpha = 2.{{0*}}e-01 : f64}
// CHECK: hip.winograd_conv(%{{.*}}) ins(%[[S]], %{{.*}}, %{{.*}} : tensor<1x256x36x42xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%{{.*}} : tensor<1x64x72x84xf16>) {input_view = "d2s"}
func.func @conv_d2s(%ctx: !hip.context, %x: tensor<1x64x36x42xf16>)
    -> tensor<1x64x72x84xf16> {
  %w0 = hip.constant {value = dense<0.5> : tensor<256x64x3x3xf16>} : tensor<256x64x3x3xf16>
  %b0 = hip.constant {value = dense<1.0> : tensor<256xf16>} : tensor<256xf16>
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %ip = tensor.empty() : tensor<1x256x36x42xf16>
  %p = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<1x64x36x42xf16>,
      tensor<256x64x3x3xf16>, tensor<256xf16>) outs(%ip : tensor<1x256x36x42xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x256x36x42xf16>
  %il = tensor.empty() : tensor<1x256x36x42xf16>
  %s = hip.leaky_relu(%ctx) ins(%p : tensor<1x256x36x42xf16>)
      outs(%il : tensor<1x256x36x42xf16>) {alpha = 0.2 : f64} : tensor<1x256x36x42xf16>
  %e = tensor.expand_shape %s [[0], [1, 2, 3], [4], [5]] output_shape [1, 2, 2, 64, 36, 42]
      : tensor<1x256x36x42xf16> into tensor<1x2x2x64x36x42xf16>
  %i = tensor.empty() : tensor<1x64x36x2x42x2xf16>
  %t = hip.transpose(%ctx) ins(%e : tensor<1x2x2x64x36x42xf16>)
      outs(%i : tensor<1x64x36x2x42x2xf16>) {perm = [0, 3, 4, 1, 5, 2]} : tensor<1x64x36x2x42x2xf16>
  %v = tensor.collapse_shape %t [[0], [1], [2, 3], [4, 5]]
      : tensor<1x64x36x2x42x2xf16> into tensor<1x64x72x84xf16>
  %i0 = tensor.empty() : tensor<1x64x72x84xf16>
  %c = hip.conv(%ctx) ins(%v, %w, %b : tensor<1x64x72x84xf16>,
      tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf16>
  return %c : tensor<1x64x72x84xf16>
}

// -----

// CHECK-LABEL: func.func @conv_d2s_leaky
// CHECK-NOT: hip.conv
// CHECK-NOT: hip.transpose
// CHECK-NOT: hip.leaky_relu
// CHECK: %[[S:.*]] = hip.winograd_conv(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<1x64x36x42xf16>, tensor<256x64x3x3xf16>, tensor<256xf16>) outs(%{{.*}} : tensor<1x256x36x42xf16>) {activation = "leaky_relu", alpha = 2.{{0*}}e-01 : f64}
// CHECK: hip.winograd_conv(%{{.*}}) ins(%[[S]], %{{.*}}, %{{.*}} : tensor<1x256x36x42xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%{{.*}} : tensor<1x64x72x84xf16>) {input_view = "d2s"}
func.func @conv_d2s_leaky(%ctx: !hip.context, %x: tensor<1x64x36x42xf16>)
    -> tensor<1x64x72x84xf16> {
  %w0 = hip.constant {value = dense<0.5> : tensor<256x64x3x3xf16>} : tensor<256x64x3x3xf16>
  %b0 = hip.constant {value = dense<1.0> : tensor<256xf16>} : tensor<256xf16>
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %ip = tensor.empty() : tensor<1x256x36x42xf16>
  %p = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<1x64x36x42xf16>,
      tensor<256x64x3x3xf16>, tensor<256xf16>) outs(%ip : tensor<1x256x36x42xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x256x36x42xf16>
  %e = tensor.expand_shape %p [[0], [1, 2, 3], [4], [5]] output_shape [1, 2, 2, 64, 36, 42]
      : tensor<1x256x36x42xf16> into tensor<1x2x2x64x36x42xf16>
  %i = tensor.empty() : tensor<1x64x36x2x42x2xf16>
  %t = hip.transpose(%ctx) ins(%e : tensor<1x2x2x64x36x42xf16>)
      outs(%i : tensor<1x64x36x2x42x2xf16>) {perm = [0, 3, 4, 1, 5, 2]} : tensor<1x64x36x2x42x2xf16>
  %v = tensor.collapse_shape %t [[0], [1], [2, 3], [4, 5]]
      : tensor<1x64x36x2x42x2xf16> into tensor<1x64x72x84xf16>
  %il = tensor.empty() : tensor<1x64x72x84xf16>
  %a = hip.leaky_relu(%ctx) ins(%v : tensor<1x64x72x84xf16>)
      outs(%il : tensor<1x64x72x84xf16>) {alpha = 0.2 : f64} : tensor<1x64x72x84xf16>
  %i0 = tensor.empty() : tensor<1x64x72x84xf16>
  %c = hip.conv(%ctx) ins(%a, %w, %b : tensor<1x64x72x84xf16>,
      tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf16>
  return %c : tensor<1x64x72x84xf16>
}

// -----

// CHECK-LABEL: func.func @up2_eight_wave_any_c
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.resize
// CHECK: hip.conv
func.func @up2_eight_wave_any_c(%ctx: !hip.context, %s: tensor<12x1000x6x6xf16>)
    -> tensor<12x128x12x12xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<128x1000x3x3xf16>} : tensor<128x1000x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<128xf16>} : tensor<128xf16>
  %i1 = tensor.empty() : tensor<12x1000x12x12xf16>
  %u = hip.resize(%ctx) ins(%s : tensor<12x1000x6x6xf16>)
      outs(%i1 : tensor<12x1000x12x12xf16>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 2 : i64} : tensor<12x1000x12x12xf16>
  %i0 = tensor.empty() : tensor<12x128x12x12xf16>
  %c = hip.conv(%ctx) ins(%u, %w, %b : tensor<12x1000x12x12xf16>,
      tensor<128x1000x3x3xf16>, tensor<128xf16>) outs(%i0 : tensor<12x128x12x12xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<12x128x12x12xf16>
  return %c : tensor<12x128x12x12xf16>
}

// -----

// CHECK-LABEL: func.func @up2_eight_wave_c16
// CHECK-SAME: %[[S:[a-z0-9]+]]: tensor<12x1008x6x6xf16>
// VIEW-NOT: hip.resize
// VIEW: hip.winograd_conv(%{{.*}}) ins(%[[S]], %{{.*}}, %{{.*}} : tensor<12x1008x6x6xf16>, tensor<128x1008x3x3xf16>, tensor<128xf16>) outs(%{{.*}} : tensor<12x128x12x12xf16>) {input_view = "up2"}
func.func @up2_eight_wave_c16(%ctx: !hip.context, %s: tensor<12x1008x6x6xf16>)
    -> tensor<12x128x12x12xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<128x1008x3x3xf16>} : tensor<128x1008x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<128xf16>} : tensor<128xf16>
  %i1 = tensor.empty() : tensor<12x1008x12x12xf16>
  %u = hip.resize(%ctx) ins(%s : tensor<12x1008x6x6xf16>)
      outs(%i1 : tensor<12x1008x12x12xf16>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 2 : i64} : tensor<12x1008x12x12xf16>
  %i0 = tensor.empty() : tensor<12x128x12x12xf16>
  %c = hip.conv(%ctx) ins(%u, %w, %b : tensor<12x1008x12x12xf16>,
      tensor<128x1008x3x3xf16>, tensor<128xf16>) outs(%i0 : tensor<12x128x12x12xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<12x128x12x12xf16>
  return %c : tensor<12x128x12x12xf16>
}

// -----

// The add keeps the group on rocMLIR; only the conv that reads the slice changes.
// CHECK-LABEL: func.func @up2_sliced_residual(
// CHECK-SAME: %[[S:[a-z0-9]+]]: tensor<1x64x36x42xf16>
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.resize(
// CHECK: %[[C:.*]] = hip.conv(
// CHECK: %[[A:.*]] = hip.add(%{{.*}}) ins(%[[C]],
// CHECK: tensor.extract_slice %[[A]][0, 0, 0, 0]
func.func @up2_sliced_residual(%ctx: !hip.context, %s: tensor<1x64x36x42xf16>,
    %r: tensor<1x64x72x84xf16>) -> tensor<1x32x72x84xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i1 = tensor.empty() : tensor<1x64x72x84xf16>
  %u = hip.resize(%ctx) ins(%s : tensor<1x64x36x42xf16>)
      outs(%i1 : tensor<1x64x72x84xf16>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 2 : i64} : tensor<1x64x72x84xf16>
  %i0 = tensor.empty() : tensor<1x64x72x84xf16>
  %c = hip.conv(%ctx) ins(%u, %w, %b : tensor<1x64x72x84xf16>,
      tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf16>
  %i2 = tensor.empty() : tensor<1x64x72x84xf16>
  %a = hip.add(%ctx) ins(%c, %r : tensor<1x64x72x84xf16>, tensor<1x64x72x84xf16>)
      outs(%i2 : tensor<1x64x72x84xf16>) -> tensor<1x64x72x84xf16>
  %v = tensor.extract_slice %a[0, 0, 0, 0] [1, 32, 72, 84] [1, 1, 1, 1]
      : tensor<1x64x72x84xf16> to tensor<1x32x72x84xf16>
  %w1 = hip.constant {value = dense<0.5> : tensor<32x32x3x3xf16>} : tensor<32x32x3x3xf16>
  %i3 = tensor.empty() : tensor<1x32x72x84xf16>
  %y = hip.conv(%ctx) ins(%v, %w1 : tensor<1x32x72x84xf16>,
      tensor<32x32x3x3xf16>) outs(%i3 : tensor<1x32x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x32x72x84xf16>
  return %y : tensor<1x32x72x84xf16>
}

// -----

// Without the add the group reads S, and its slice is read in place.
// CHECK-LABEL: func.func @up2_sliced(
// CHECK-SAME: %[[S:[a-z0-9]+]]: tensor<1x64x36x42xf16>
// CHECK-NOT: hip.resize
// CHECK-NOT: hip.conv(
// CHECK: %[[C:.*]] = hip.winograd_conv(%{{.*}}) ins(%[[S]], {{.*}} {input_view = "up2"}
// CHECK: %[[V:.*]] = tensor.extract_slice %[[C]][0, 0, 0, 0]
// CHECK: hip.winograd_conv(%{{.*}}) ins(%[[V]],
func.func @up2_sliced(%ctx: !hip.context, %s: tensor<1x64x36x42xf16>,
    %r: tensor<1x64x72x84xf16>) -> tensor<1x32x72x84xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i1 = tensor.empty() : tensor<1x64x72x84xf16>
  %u = hip.resize(%ctx) ins(%s : tensor<1x64x36x42xf16>)
      outs(%i1 : tensor<1x64x72x84xf16>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 2 : i64} : tensor<1x64x72x84xf16>
  %i0 = tensor.empty() : tensor<1x64x72x84xf16>
  %c = hip.conv(%ctx) ins(%u, %w, %b : tensor<1x64x72x84xf16>,
      tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf16>
  %v = tensor.extract_slice %c[0, 0, 0, 0] [1, 32, 72, 84] [1, 1, 1, 1]
      : tensor<1x64x72x84xf16> to tensor<1x32x72x84xf16>
  %w1 = hip.constant {value = dense<0.5> : tensor<32x32x3x3xf16>} : tensor<32x32x3x3xf16>
  %i3 = tensor.empty() : tensor<1x32x72x84xf16>
  %y = hip.conv(%ctx) ins(%v, %w1 : tensor<1x32x72x84xf16>,
      tensor<32x32x3x3xf16>) outs(%i3 : tensor<1x32x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x32x72x84xf16>
  return %y : tensor<1x32x72x84xf16>
}

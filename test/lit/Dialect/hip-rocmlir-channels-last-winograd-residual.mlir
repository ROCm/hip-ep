// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// hip-rocmlir-channels-last with a hip.winograd_conv that has a fused
// residual: the conv reads its residual in the layout it stores, so its
// result is channels-last only together with the residual (output_nhwc; the
// residual operand is the channels-last tensor), and it loads its input
// channels-last under the load rule (input_nhwc). Graph of every case:
// a = conv0(x); b = conv1(a); r = conv2(b) + a (the residual conv);
// y = 1x1 conv kernel(r).
//
// Test cases:
// 1. chain      - 64 channels everywhere: a, b and r channels-last
// 2. store_only - b has 96 channels, above the load limit: conv2 loads
//                 channels-first and stores (and reads a) channels-last
// 3. load_only  - a and r have 96 channels: conv1 refuses a, so a and r stay
//                 channels-first; conv2 still loads b channels-last
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv \
// RUN:   --hip-rocmlir-fusion="channels-last-min-spatial=16 channels-last-accel-types=f16 channels-last-winograd-store=true channels-last-winograd-load=64:all" \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv \
// RUN:   --hip-rocmlir-fusion="channels-last-min-spatial=16 channels-last-accel-types=f16" \
// RUN:   | FileCheck %s --check-prefix=OFF

// OFF-NOT: output_nhwc
// OFF-NOT: input_nhwc

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[A:.*]] = hip.winograd_conv(%{{.*}}) ins(%{{.*}} : tensor<1x16x72x84xf16>, tensor<64x16x3x3xf16>, tensor<64xf16>) outs(%{{.*}} : tensor<1x72x84x64xf16>) {output_nhwc = true}
// CHECK: %[[B:.*]] = hip.winograd_conv(%{{.*}}) ins(%[[A]], %{{.*}} : tensor<1x72x84x64xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%{{.*}} : tensor<1x72x84x64xf16>) {input_nhwc = true, output_nhwc = true}
// CHECK: %[[R:.*]] = hip.winograd_conv(%{{.*}}) ins(%[[B]], %{{.*}} : tensor<1x72x84x64xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) residual(%[[A]] : tensor<1x72x84x64xf16>) outs(%{{.*}} : tensor<1x72x84x64xf16>) {input_nhwc = true, output_nhwc = true}
// CHECK: hip.rocmlir(%{{.*}}) @mlir_conv_0 ins(%[[R]],
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x16x72x84xf16>)
    -> tensor<1x32x72x84xf16> {
  %w0 = hip.constant {value = dense<0.5> : tensor<64x16x3x3xf16>} : tensor<64x16x3x3xf16>
  %b0 = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<1x64x72x84xf16>
  %a = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<1x16x72x84xf16>,
      tensor<64x16x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf16>
  %w1 = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %b1 = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i1 = tensor.empty() : tensor<1x64x72x84xf16>
  %b = hip.conv(%ctx) ins(%a, %w1, %b1 : tensor<1x64x72x84xf16>,
      tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i1 : tensor<1x64x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf16>
  %w2 = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %b2 = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i2 = tensor.empty() : tensor<1x64x72x84xf16>
  %c = hip.conv(%ctx) ins(%b, %w2, %b2 : tensor<1x64x72x84xf16>,
      tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i2 : tensor<1x64x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf16>
  %er = tensor.empty() : tensor<1x64x72x84xf16>
  %r = hip.add(%ctx) ins(%c, %a : tensor<1x64x72x84xf16>, tensor<1x64x72x84xf16>) outs(%er : tensor<1x64x72x84xf16>) -> tensor<1x64x72x84xf16>
  %w3 = hip.constant {value = dense<0.5> : tensor<32x64x1x1xf16>} : tensor<32x64x1x1xf16>
  %b3 = hip.constant {value = dense<1.0> : tensor<32xf16>} : tensor<32xf16>
  %i3 = tensor.empty() : tensor<1x32x72x84xf16>
  %y = hip.conv(%ctx) ins(%r, %w3, %b3 : tensor<1x64x72x84xf16>,
      tensor<32x64x1x1xf16>, tensor<32xf16>) outs(%i3 : tensor<1x32x72x84xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x32x72x84xf16>
  return %y : tensor<1x32x72x84xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[A:.*]] = hip.winograd_conv(%{{.*}}) ins(%{{.*}} : tensor<1x16x72x84xf16>, tensor<64x16x3x3xf16>, tensor<64xf16>) outs(%{{.*}} : tensor<1x72x84x64xf16>) {output_nhwc = true}
// CHECK: %[[B:.*]] = hip.winograd_conv(%{{.*}}) ins(%[[A]], %{{.*}} : tensor<1x72x84x64xf16>, tensor<96x64x3x3xf16>, tensor<96xf16>) outs(%{{.*}} : tensor<1x96x72x84xf16>) {input_nhwc = true}
// CHECK: %[[R:.*]] = hip.winograd_conv(%{{.*}}) ins(%[[B]], %{{.*}} : tensor<1x96x72x84xf16>, tensor<64x96x3x3xf16>, tensor<64xf16>) residual(%[[A]] : tensor<1x72x84x64xf16>) outs(%{{.*}} : tensor<1x72x84x64xf16>) {output_nhwc = true}
// CHECK: hip.rocmlir(%{{.*}}) @mlir_conv_0 ins(%[[R]],
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x16x72x84xf16>)
    -> tensor<1x32x72x84xf16> {
  %w0 = hip.constant {value = dense<0.5> : tensor<64x16x3x3xf16>} : tensor<64x16x3x3xf16>
  %b0 = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<1x64x72x84xf16>
  %a = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<1x16x72x84xf16>,
      tensor<64x16x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf16>
  %w1 = hip.constant {value = dense<0.5> : tensor<96x64x3x3xf16>} : tensor<96x64x3x3xf16>
  %b1 = hip.constant {value = dense<1.0> : tensor<96xf16>} : tensor<96xf16>
  %i1 = tensor.empty() : tensor<1x96x72x84xf16>
  %b = hip.conv(%ctx) ins(%a, %w1, %b1 : tensor<1x64x72x84xf16>,
      tensor<96x64x3x3xf16>, tensor<96xf16>) outs(%i1 : tensor<1x96x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x96x72x84xf16>
  %w2 = hip.constant {value = dense<0.5> : tensor<64x96x3x3xf16>} : tensor<64x96x3x3xf16>
  %b2 = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i2 = tensor.empty() : tensor<1x64x72x84xf16>
  %c = hip.conv(%ctx) ins(%b, %w2, %b2 : tensor<1x96x72x84xf16>,
      tensor<64x96x3x3xf16>, tensor<64xf16>) outs(%i2 : tensor<1x64x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf16>
  %er = tensor.empty() : tensor<1x64x72x84xf16>
  %r = hip.add(%ctx) ins(%c, %a : tensor<1x64x72x84xf16>, tensor<1x64x72x84xf16>) outs(%er : tensor<1x64x72x84xf16>) -> tensor<1x64x72x84xf16>
  %w3 = hip.constant {value = dense<0.5> : tensor<32x64x1x1xf16>} : tensor<32x64x1x1xf16>
  %b3 = hip.constant {value = dense<1.0> : tensor<32xf16>} : tensor<32xf16>
  %i3 = tensor.empty() : tensor<1x32x72x84xf16>
  %y = hip.conv(%ctx) ins(%r, %w3, %b3 : tensor<1x64x72x84xf16>,
      tensor<32x64x1x1xf16>, tensor<32xf16>) outs(%i3 : tensor<1x32x72x84xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x32x72x84xf16>
  return %y : tensor<1x32x72x84xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[A:.*]] = hip.winograd_conv(%{{.*}}) ins(%{{.*}} : tensor<1x16x72x84xf16>, tensor<96x16x3x3xf16>, tensor<96xf16>) outs(%{{.*}} : tensor<1x96x72x84xf16>) : tensor<1x96x72x84xf16>
// CHECK: %[[B:.*]] = hip.winograd_conv(%{{.*}}) ins(%[[A]], %{{.*}} : tensor<1x96x72x84xf16>, tensor<64x96x3x3xf16>, tensor<64xf16>) outs(%{{.*}} : tensor<1x72x84x64xf16>) {output_nhwc = true}
// CHECK: %[[R:.*]] = hip.winograd_conv(%{{.*}}) ins(%[[B]], %{{.*}} : tensor<1x72x84x64xf16>, tensor<96x64x3x3xf16>, tensor<96xf16>) residual(%[[A]] : tensor<1x96x72x84xf16>) outs(%{{.*}} : tensor<1x96x72x84xf16>) {input_nhwc = true} : tensor<1x96x72x84xf16>
// CHECK: hip.rocmlir(%{{.*}}) @mlir_conv_0 ins(%[[R]],
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x16x72x84xf16>)
    -> tensor<1x32x72x84xf16> {
  %w0 = hip.constant {value = dense<0.5> : tensor<96x16x3x3xf16>} : tensor<96x16x3x3xf16>
  %b0 = hip.constant {value = dense<1.0> : tensor<96xf16>} : tensor<96xf16>
  %i0 = tensor.empty() : tensor<1x96x72x84xf16>
  %a = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<1x16x72x84xf16>,
      tensor<96x16x3x3xf16>, tensor<96xf16>) outs(%i0 : tensor<1x96x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x96x72x84xf16>
  %w1 = hip.constant {value = dense<0.5> : tensor<64x96x3x3xf16>} : tensor<64x96x3x3xf16>
  %b1 = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i1 = tensor.empty() : tensor<1x64x72x84xf16>
  %b = hip.conv(%ctx) ins(%a, %w1, %b1 : tensor<1x96x72x84xf16>,
      tensor<64x96x3x3xf16>, tensor<64xf16>) outs(%i1 : tensor<1x64x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf16>
  %w2 = hip.constant {value = dense<0.5> : tensor<96x64x3x3xf16>} : tensor<96x64x3x3xf16>
  %b2 = hip.constant {value = dense<1.0> : tensor<96xf16>} : tensor<96xf16>
  %i2 = tensor.empty() : tensor<1x96x72x84xf16>
  %c = hip.conv(%ctx) ins(%b, %w2, %b2 : tensor<1x64x72x84xf16>,
      tensor<96x64x3x3xf16>, tensor<96xf16>) outs(%i2 : tensor<1x96x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x96x72x84xf16>
  %er = tensor.empty() : tensor<1x96x72x84xf16>
  %r = hip.add(%ctx) ins(%c, %a : tensor<1x96x72x84xf16>, tensor<1x96x72x84xf16>) outs(%er : tensor<1x96x72x84xf16>) -> tensor<1x96x72x84xf16>
  %w3 = hip.constant {value = dense<0.5> : tensor<32x96x1x1xf16>} : tensor<32x96x1x1xf16>
  %b3 = hip.constant {value = dense<1.0> : tensor<32xf16>} : tensor<32xf16>
  %i3 = tensor.empty() : tensor<1x32x72x84xf16>
  %y = hip.conv(%ctx) ins(%r, %w3, %b3 : tensor<1x96x72x84xf16>,
      tensor<32x96x1x1xf16>, tensor<32xf16>) outs(%i3 : tensor<1x32x72x84xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x32x72x84xf16>
  return %y : tensor<1x32x72x84xf16>
}

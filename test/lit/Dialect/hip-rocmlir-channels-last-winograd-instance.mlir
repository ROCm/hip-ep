// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// hip-rocmlir-channels-last never changes the instance of a Winograd conv: a
// conv takes the channels-last store or load only when a residual-class
// instance exists for the configuration its channels-first form runs
// (winogradFormKeepsInstance). The 8-wave instance (N * C * K from the
// parameter set's eightWaveWork, 1.5M, up) has a residual-class twin only for
// C a multiple of 16, so an 8-wave conv with another C stays channels-first
// and so do the tensors it reads and writes. Graph of every case, as in
// hip-rocmlir-channels-last-winograd-residual.mlir:
// a = conv0(x); b = conv1(a); r = conv2(b) + a (the residual conv);
// y = 1x1 conv kernel(r). The load rule admits every shape (4096:all).
//
// Test cases:
// 1. eight_wave_any_c - conv1 reads 1000 channels with N * C * K = 1.536M:
//                       it refuses a and does not store b, so a, b and r
//                       (which needs the residual a) stay channels-first
// 2. eight_wave_c16   - the same with 1008 channels: every tensor
//                       channels-last
// 3. four_wave_any_c  - 1000 channels with a batch of 1 (4 waves): every
//                       tensor channels-last
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv \
// RUN:   --hip-rocmlir-fusion="channels-last-min-spatial=16 channels-last-accel-types=f16 channels-last-winograd-store=true channels-last-winograd-load=4096:all" \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: input_nhwc
// CHECK-NOT: output_nhwc
// CHECK: hip.winograd_conv(%{{.*}}) ins(%{{.*}} : tensor<12x1000x12x12xf16>, tensor<128x1000x3x3xf16>, tensor<128xf16>) outs(%{{.*}} : tensor<12x128x12x12xf16>)
// CHECK-NOT: input_nhwc
// CHECK-NOT: output_nhwc
// CHECK: hip.winograd_conv(%{{.*}}) ins(%{{.*}} : tensor<12x128x12x12xf16>, tensor<1000x128x3x3xf16>, tensor<1000xf16>) residual(%{{.*}} : tensor<12x1000x12x12xf16>) outs(%{{.*}} : tensor<12x1000x12x12xf16>)
// CHECK-NOT: input_nhwc
// CHECK-NOT: output_nhwc
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<12x16x12x12xf16>)
    -> tensor<12x16x12x12xf16> {
  %w0 = hip.constant {value = dense<0.5> : tensor<1000x16x3x3xf16>} : tensor<1000x16x3x3xf16>
  %b0 = hip.constant {value = dense<1.0> : tensor<1000xf16>} : tensor<1000xf16>
  %i0 = tensor.empty() : tensor<12x1000x12x12xf16>
  %a = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<12x16x12x12xf16>,
      tensor<1000x16x3x3xf16>, tensor<1000xf16>) outs(%i0 : tensor<12x1000x12x12xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<12x1000x12x12xf16>
  %w1 = hip.constant {value = dense<0.5> : tensor<128x1000x3x3xf16>} : tensor<128x1000x3x3xf16>
  %b1 = hip.constant {value = dense<1.0> : tensor<128xf16>} : tensor<128xf16>
  %i1 = tensor.empty() : tensor<12x128x12x12xf16>
  %b = hip.conv(%ctx) ins(%a, %w1, %b1 : tensor<12x1000x12x12xf16>,
      tensor<128x1000x3x3xf16>, tensor<128xf16>) outs(%i1 : tensor<12x128x12x12xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<12x128x12x12xf16>
  %w2 = hip.constant {value = dense<0.5> : tensor<1000x128x3x3xf16>} : tensor<1000x128x3x3xf16>
  %b2 = hip.constant {value = dense<1.0> : tensor<1000xf16>} : tensor<1000xf16>
  %i2 = tensor.empty() : tensor<12x1000x12x12xf16>
  %c = hip.conv(%ctx) ins(%b, %w2, %b2 : tensor<12x128x12x12xf16>,
      tensor<1000x128x3x3xf16>, tensor<1000xf16>) outs(%i2 : tensor<12x1000x12x12xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<12x1000x12x12xf16>
  %er = tensor.empty() : tensor<12x1000x12x12xf16>
  %r = hip.add(%ctx) ins(%c, %a : tensor<12x1000x12x12xf16>, tensor<12x1000x12x12xf16>) outs(%er : tensor<12x1000x12x12xf16>) -> tensor<12x1000x12x12xf16>
  %w3 = hip.constant {value = dense<0.5> : tensor<16x1000x1x1xf16>} : tensor<16x1000x1x1xf16>
  %b3 = hip.constant {value = dense<1.0> : tensor<16xf16>} : tensor<16xf16>
  %i3 = tensor.empty() : tensor<12x16x12x12xf16>
  %y = hip.conv(%ctx) ins(%r, %w3, %b3 : tensor<12x1000x12x12xf16>,
      tensor<16x1000x1x1xf16>, tensor<16xf16>) outs(%i3 : tensor<12x16x12x12xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<12x16x12x12xf16>
  return %y : tensor<12x16x12x12xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[A:.*]] = hip.winograd_conv(%{{.*}}) ins(%{{.*}} : tensor<12x16x12x12xf16>, tensor<1008x16x3x3xf16>, tensor<1008xf16>) outs(%{{.*}} : tensor<12x12x12x1008xf16>) {output_nhwc = true}
// CHECK: %[[B:.*]] = hip.winograd_conv(%{{.*}}) ins(%[[A]], %{{.*}} : tensor<12x12x12x1008xf16>, tensor<128x1008x3x3xf16>, tensor<128xf16>) outs(%{{.*}} : tensor<12x12x12x128xf16>) {input_nhwc = true, output_nhwc = true}
// CHECK: %[[R:.*]] = hip.winograd_conv(%{{.*}}) ins(%[[B]], %{{.*}} : tensor<12x12x12x128xf16>, tensor<1008x128x3x3xf16>, tensor<1008xf16>) residual(%[[A]] : tensor<12x12x12x1008xf16>) outs(%{{.*}} : tensor<12x12x12x1008xf16>) {input_nhwc = true, output_nhwc = true}
// CHECK: hip.rocmlir(%{{.*}}) @mlir_conv_0 ins(%[[R]],
func.func @main_graph(%ctx: !hip.context, %x: tensor<12x16x12x12xf16>)
    -> tensor<12x16x12x12xf16> {
  %w0 = hip.constant {value = dense<0.5> : tensor<1008x16x3x3xf16>} : tensor<1008x16x3x3xf16>
  %b0 = hip.constant {value = dense<1.0> : tensor<1008xf16>} : tensor<1008xf16>
  %i0 = tensor.empty() : tensor<12x1008x12x12xf16>
  %a = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<12x16x12x12xf16>,
      tensor<1008x16x3x3xf16>, tensor<1008xf16>) outs(%i0 : tensor<12x1008x12x12xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<12x1008x12x12xf16>
  %w1 = hip.constant {value = dense<0.5> : tensor<128x1008x3x3xf16>} : tensor<128x1008x3x3xf16>
  %b1 = hip.constant {value = dense<1.0> : tensor<128xf16>} : tensor<128xf16>
  %i1 = tensor.empty() : tensor<12x128x12x12xf16>
  %b = hip.conv(%ctx) ins(%a, %w1, %b1 : tensor<12x1008x12x12xf16>,
      tensor<128x1008x3x3xf16>, tensor<128xf16>) outs(%i1 : tensor<12x128x12x12xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<12x128x12x12xf16>
  %w2 = hip.constant {value = dense<0.5> : tensor<1008x128x3x3xf16>} : tensor<1008x128x3x3xf16>
  %b2 = hip.constant {value = dense<1.0> : tensor<1008xf16>} : tensor<1008xf16>
  %i2 = tensor.empty() : tensor<12x1008x12x12xf16>
  %c = hip.conv(%ctx) ins(%b, %w2, %b2 : tensor<12x128x12x12xf16>,
      tensor<1008x128x3x3xf16>, tensor<1008xf16>) outs(%i2 : tensor<12x1008x12x12xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<12x1008x12x12xf16>
  %er = tensor.empty() : tensor<12x1008x12x12xf16>
  %r = hip.add(%ctx) ins(%c, %a : tensor<12x1008x12x12xf16>, tensor<12x1008x12x12xf16>) outs(%er : tensor<12x1008x12x12xf16>) -> tensor<12x1008x12x12xf16>
  %w3 = hip.constant {value = dense<0.5> : tensor<16x1008x1x1xf16>} : tensor<16x1008x1x1xf16>
  %b3 = hip.constant {value = dense<1.0> : tensor<16xf16>} : tensor<16xf16>
  %i3 = tensor.empty() : tensor<12x16x12x12xf16>
  %y = hip.conv(%ctx) ins(%r, %w3, %b3 : tensor<12x1008x12x12xf16>,
      tensor<16x1008x1x1xf16>, tensor<16xf16>) outs(%i3 : tensor<12x16x12x12xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<12x16x12x12xf16>
  return %y : tensor<12x16x12x12xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[A:.*]] = hip.winograd_conv(%{{.*}}) ins(%{{.*}} : tensor<1x16x12x12xf16>, tensor<1000x16x3x3xf16>, tensor<1000xf16>) outs(%{{.*}} : tensor<1x12x12x1000xf16>) {output_nhwc = true}
// CHECK: %[[B:.*]] = hip.winograd_conv(%{{.*}}) ins(%[[A]], %{{.*}} : tensor<1x12x12x1000xf16>, tensor<128x1000x3x3xf16>, tensor<128xf16>) outs(%{{.*}} : tensor<1x12x12x128xf16>) {input_nhwc = true, output_nhwc = true}
// CHECK: %[[R:.*]] = hip.winograd_conv(%{{.*}}) ins(%[[B]], %{{.*}} : tensor<1x12x12x128xf16>, tensor<1000x128x3x3xf16>, tensor<1000xf16>) residual(%[[A]] : tensor<1x12x12x1000xf16>) outs(%{{.*}} : tensor<1x12x12x1000xf16>) {input_nhwc = true, output_nhwc = true}
// CHECK: hip.rocmlir(%{{.*}}) @mlir_conv_0 ins(%[[R]],
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x16x12x12xf16>)
    -> tensor<1x16x12x12xf16> {
  %w0 = hip.constant {value = dense<0.5> : tensor<1000x16x3x3xf16>} : tensor<1000x16x3x3xf16>
  %b0 = hip.constant {value = dense<1.0> : tensor<1000xf16>} : tensor<1000xf16>
  %i0 = tensor.empty() : tensor<1x1000x12x12xf16>
  %a = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<1x16x12x12xf16>,
      tensor<1000x16x3x3xf16>, tensor<1000xf16>) outs(%i0 : tensor<1x1000x12x12xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x1000x12x12xf16>
  %w1 = hip.constant {value = dense<0.5> : tensor<128x1000x3x3xf16>} : tensor<128x1000x3x3xf16>
  %b1 = hip.constant {value = dense<1.0> : tensor<128xf16>} : tensor<128xf16>
  %i1 = tensor.empty() : tensor<1x128x12x12xf16>
  %b = hip.conv(%ctx) ins(%a, %w1, %b1 : tensor<1x1000x12x12xf16>,
      tensor<128x1000x3x3xf16>, tensor<128xf16>) outs(%i1 : tensor<1x128x12x12xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x128x12x12xf16>
  %w2 = hip.constant {value = dense<0.5> : tensor<1000x128x3x3xf16>} : tensor<1000x128x3x3xf16>
  %b2 = hip.constant {value = dense<1.0> : tensor<1000xf16>} : tensor<1000xf16>
  %i2 = tensor.empty() : tensor<1x1000x12x12xf16>
  %c = hip.conv(%ctx) ins(%b, %w2, %b2 : tensor<1x128x12x12xf16>,
      tensor<1000x128x3x3xf16>, tensor<1000xf16>) outs(%i2 : tensor<1x1000x12x12xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x1000x12x12xf16>
  %er = tensor.empty() : tensor<1x1000x12x12xf16>
  %r = hip.add(%ctx) ins(%c, %a : tensor<1x1000x12x12xf16>, tensor<1x1000x12x12xf16>) outs(%er : tensor<1x1000x12x12xf16>) -> tensor<1x1000x12x12xf16>
  %w3 = hip.constant {value = dense<0.5> : tensor<16x1000x1x1xf16>} : tensor<16x1000x1x1xf16>
  %b3 = hip.constant {value = dense<1.0> : tensor<16xf16>} : tensor<16xf16>
  %i3 = tensor.empty() : tensor<1x16x12x12xf16>
  %y = hip.conv(%ctx) ins(%r, %w3, %b3 : tensor<1x1000x12x12xf16>,
      tensor<16x1000x1x1xf16>, tensor<16xf16>) outs(%i3 : tensor<1x16x12x12xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x12x12xf16>
  return %y : tensor<1x16x12x12xf16>
}

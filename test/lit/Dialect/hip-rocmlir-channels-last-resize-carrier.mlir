// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// hip-rocmlir-channels-last with resize-carrier: a static hip.resize of H and
// W between two convolution kernels (not absorbed into the reader: a pad sits
// between, or the resize is linear) reads and writes the tensor
// channels-last. The op is only retyped; its `scales` follow the axes.
// Without the option the resize ends the chain: nothing changes.
//
// Test cases:
// 1. linear   - conv -> linear 2x resize with scales -> conv: both NHWC
// 2. pad      - conv -> nearest 2x resize -> reflect pad -> conv: three NHWC
//               tensors (with the pad carrier)
// 3. w_only   - a resize that keeps H is no carrier: nothing changes
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file \
// RUN:   --hip-rocmlir-fusion="channels-last-min-spatial=16 channels-last-accel-types=f16 channels-last-pad-carrier=true channels-last-resize-carrier=true" \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s
// RUN: hip-mlir-opt %s --split-input-file \
// RUN:   --hip-rocmlir-fusion="channels-last-min-spatial=16 channels-last-accel-types=f16 channels-last-pad-carrier=true" \
// RUN:   | FileCheck %s --check-prefix=OFF

// OFF-NOT: hip.transpose

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[A:.*]] = hip.rocmlir(%{{.*}}) @mlir_conv_{{[0-9]+}} ins({{.*}}) outs(%{{.*}} : tensor<1x8x12x16xf16>) : tensor<1x8x12x16xf16>
// CHECK: %[[U:.*]] = hip.resize(%{{.*}}) ins(%[[A]] : tensor<1x8x12x16xf16>) outs(%{{.*}} : tensor<1x16x24x16xf16>) {coord_transform = 0 : i64, mode = 1 : i64, nearest_mode = 0 : i64, scales = [1.000000e+00, 2.000000e+00, 2.000000e+00, 1.000000e+00]} : tensor<1x16x24x16xf16>
// CHECK: hip.rocmlir(%{{.*}}) @mlir_conv_{{[0-9]+}} ins(%[[U]],
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x8x12xf16>,
                      %w0: tensor<16x8x3x3xf16>, %b0: tensor<16xf16>,
                      %w1: tensor<16x16x3x3xf16>, %b1: tensor<16xf16>)
    -> tensor<1x16x16x24xf16> {
  %i0 = tensor.empty() : tensor<1x16x8x12xf16>
  %a = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<1x8x8x12xf16>,
      tensor<16x8x3x3xf16>, tensor<16xf16>) outs(%i0 : tensor<1x16x8x12xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x8x12xf16>
  %i1 = tensor.empty() : tensor<1x16x16x24xf16>
  %u = hip.resize(%ctx) ins(%a : tensor<1x16x8x12xf16>)
      outs(%i1 : tensor<1x16x16x24xf16>)
      {coord_transform = 0 : i64, mode = 1 : i64, nearest_mode = 0 : i64,
       scales = [1.0, 1.0, 2.0, 2.0]} : tensor<1x16x16x24xf16>
  %i2 = tensor.empty() : tensor<1x16x16x24xf16>
  %y = hip.conv(%ctx) ins(%u, %w1, %b1 : tensor<1x16x16x24xf16>,
      tensor<16x16x3x3xf16>, tensor<16xf16>) outs(%i2 : tensor<1x16x16x24xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x16x24xf16>
  return %y : tensor<1x16x16x24xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[A:.*]] = hip.rocmlir(%{{.*}}) @mlir_conv_{{[0-9]+}} ins({{.*}}) outs(%{{.*}} : tensor<1x8x12x16xf16>) : tensor<1x8x12x16xf16>
// CHECK: %[[U:.*]] = hip.resize(%{{.*}}) ins(%[[A]] : tensor<1x8x12x16xf16>) outs(%{{.*}} : tensor<1x16x24x16xf16>) {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 2 : i64} : tensor<1x16x24x16xf16>
// CHECK: %[[P:.*]] = hip.pad(%{{.*}}) ins(%[[U]], %{{.*}} : tensor<1x16x24x16xf16>, tensor<8xi64>) outs(%{{.*}} : tensor<1x18x26x16xf16>)
// CHECK: hip.rocmlir(%{{.*}}) @mlir_conv_{{[0-9]+}} ins(%[[P]],
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x8x12xf16>,
                      %w0: tensor<16x8x3x3xf16>, %b0: tensor<16xf16>,
                      %w1: tensor<16x16x3x3xf16>, %b1: tensor<16xf16>)
    -> tensor<1x16x16x24xf16> {
  %i0 = tensor.empty() : tensor<1x16x8x12xf16>
  %a = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<1x8x8x12xf16>,
      tensor<16x8x3x3xf16>, tensor<16xf16>) outs(%i0 : tensor<1x16x8x12xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x8x12xf16>
  %i1 = tensor.empty() : tensor<1x16x16x24xf16>
  %u = hip.resize(%ctx) ins(%a : tensor<1x16x8x12xf16>)
      outs(%i1 : tensor<1x16x16x24xf16>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 2 : i64} : tensor<1x16x16x24xf16>
  %pads = hip.constant {value = dense<[0, 0, 1, 1, 0, 0, 1, 1]> : tensor<8xi64>} : tensor<8xi64>
  %i2 = tensor.empty() : tensor<1x16x18x26xf16>
  %p = hip.pad(%ctx) ins(%u, %pads : tensor<1x16x16x24xf16>, tensor<8xi64>)
      outs(%i2 : tensor<1x16x18x26xf16>)
      {mode = "reflect", static_lower_pads = array<i64: 0, 0, 1, 1>} : tensor<1x16x18x26xf16>
  %i3 = tensor.empty() : tensor<1x16x16x24xf16>
  %y = hip.conv(%ctx) ins(%p, %w1, %b1 : tensor<1x16x18x26xf16>,
      tensor<16x16x3x3xf16>, tensor<16xf16>) outs(%i3 : tensor<1x16x16x24xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x16x24xf16>
  return %y : tensor<1x16x16x24xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.transpose
// CHECK: hip.resize(%{{.*}}) ins(%{{.*}} : tensor<1x16x8x12xf16>) outs(%{{.*}} : tensor<1x16x8x24xf16>)
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x8x12xf16>,
                      %w0: tensor<16x8x3x3xf16>, %b0: tensor<16xf16>,
                      %w1: tensor<16x16x3x3xf16>, %b1: tensor<16xf16>)
    -> tensor<1x16x8x24xf16> {
  %i0 = tensor.empty() : tensor<1x16x8x12xf16>
  %a = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<1x8x8x12xf16>,
      tensor<16x8x3x3xf16>, tensor<16xf16>) outs(%i0 : tensor<1x16x8x12xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x8x12xf16>
  %i1 = tensor.empty() : tensor<1x16x8x24xf16>
  %u = hip.resize(%ctx) ins(%a : tensor<1x16x8x12xf16>)
      outs(%i1 : tensor<1x16x8x24xf16>)
      {coord_transform = 0 : i64, mode = 1 : i64, nearest_mode = 0 : i64} : tensor<1x16x8x24xf16>
  %i2 = tensor.empty() : tensor<1x16x8x24xf16>
  %y = hip.conv(%ctx) ins(%u, %w1, %b1 : tensor<1x16x8x24xf16>,
      tensor<16x16x3x3xf16>, tensor<16xf16>) outs(%i2 : tensor<1x16x8x24xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x8x24xf16>
  return %y : tensor<1x16x8x24xf16>
}

// -----

// A resize with a saved launch (prefix_count / spatial_rank) is no carrier:
// the launch names the channels-first axes. The tensors around it stay
// channels-first.
// CHECK-LABEL: func.func @main_graph
// CHECK: hip.resize(%{{.*}}) ins(%{{.*}} : tensor<1x16x8x12xf16>)
// CHECK-SAME: outs(%{{.*}} : tensor<1x16x16x24xf16>)
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x8x12xf16>,
                      %w0: tensor<16x8x3x3xf16>, %b0: tensor<16xf16>,
                      %w1: tensor<16x16x3x3xf16>, %b1: tensor<16xf16>)
    -> tensor<1x16x16x24xf16> {
  %i0 = tensor.empty() : tensor<1x16x8x12xf16>
  %a = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<1x8x8x12xf16>,
      tensor<16x8x3x3xf16>, tensor<16xf16>) outs(%i0 : tensor<1x16x8x12xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x8x12xf16>
  %i1 = tensor.empty() : tensor<1x16x16x24xf16>
  %u = hip.resize(%ctx) ins(%a : tensor<1x16x8x12xf16>)
      outs(%i1 : tensor<1x16x16x24xf16>)
      {coord_transform = 0 : i64, mode = 1 : i64, nearest_mode = 0 : i64,
       scales = [1.0, 1.0, 2.0, 2.0],
       prefix_count = 2 : i64, spatial_rank = 2 : i64} : tensor<1x16x16x24xf16>
  %i2 = tensor.empty() : tensor<1x16x16x24xf16>
  %y = hip.conv(%ctx) ins(%u, %w1, %b1 : tensor<1x16x16x24xf16>,
      tensor<16x16x3x3xf16>, tensor<16xf16>) outs(%i2 : tensor<1x16x16x24xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x16x24xf16>
  return %y : tensor<1x16x16x24xf16>
}

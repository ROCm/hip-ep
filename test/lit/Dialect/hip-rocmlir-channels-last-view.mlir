// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// hip-rocmlir-channels-last with commute-views: a convolution kernel that
// absorbed a nearest 2x upsample of a channels-last tensor reads it through
// the repeat view. The view is rebuilt on the NHWC argument and the NCHW
// transpose follows it, so the convolution reads a transposed channels-last
// tensor and takes its filter KYXC. Without the option the transpose stays
// in front of the view and the filter stays OIHW.
//
// Test cases:
// 1. up2   - conv -> nearest 2x (H and W) -> conv
// 2. up_w  - conv -> nearest 2x (W only) -> conv: H keeps a single index
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file \
// RUN:   --hip-rocmlir-fusion="channels-last-min-spatial=16 channels-last-accel-types=f16 channels-last-kyxc=true channels-last-commute-views=true" \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s
// RUN: hip-mlir-opt %s --split-input-file \
// RUN:   --hip-rocmlir-fusion="channels-last-min-spatial=16 channels-last-accel-types=f16 channels-last-kyxc=true" \
// RUN:   | FileCheck %s --check-prefix=OFF

// The reader: view on NHWC dims, then the transpose, KYXC filter.
// CHECK-LABEL: func.func @mlir_conv_0(
// CHECK-SAME: %[[A:[a-z0-9]+]]: tensor<1x8x12x16xf16>, %[[W:[a-z0-9]+]]: tensor<16x3x3x16xf16>
// CHECK-DAG: %[[WB:.*]] = hip.transpose({{.*}}) ins(%[[W]] : tensor<16x3x3x16xf16>) {{.*}}{perm = [0, 3, 1, 2]}
// CHECK-DAG: %[[S:.*]] = tensor.expand_shape %[[A]] {{\[\[}}0], [1, 2], [3, 4], [5]] output_shape [1, 8, 1, 12, 1, 16] : tensor<1x8x12x16xf16> into tensor<1x8x1x12x1x16xf16>
// CHECK-DAG: %[[SHAPE:.*]] = arith.constant dense<[1, 8, 2, 12, 2, 16]> : tensor<6xi64>
// CHECK: %[[E:.*]] = hip.expand({{.*}}) ins(%[[S]], %[[SHAPE]] :
// CHECK: %[[C:.*]] = tensor.collapse_shape %[[E]] {{\[\[}}0], [1, 2], [3, 4], [5]] : tensor<1x8x2x12x2x16xf16> into tensor<1x16x24x16xf16>
// CHECK: %[[V:.*]] = hip.transpose({{.*}}) ins(%[[C]] : tensor<1x16x24x16xf16>) {{.*}}{perm = [0, 3, 1, 2]}
// CHECK-NOT: tensor.expand_shape
// CHECK: hip.conv({{.*}}) ins(%[[V]], %[[WB]],
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.resize
// CHECK: hip.rocmlir(%{{.*}}) @mlir_conv_{{[0-9]+}} ins({{.*}}) outs(%{{.*}} : tensor<1x8x12x16xf16>) : tensor<1x8x12x16xf16>

// OFF-LABEL: func.func @mlir_conv_0(
// OFF-SAME: %[[A:[a-z0-9]+]]: tensor<1x8x12x16xf16>, %{{[a-z0-9]+}}: tensor<16x16x3x3xf16>
// OFF: %[[B:.*]] = hip.transpose({{.*}}) ins(%[[A]] : tensor<1x8x12x16xf16>) {{.*}}{perm = [0, 3, 1, 2]}
// OFF: tensor.expand_shape %[[B]] {{\[\[}}0], [1], [2, 3], [4, 5]]
// OFF-LABEL: func.func @main_graph
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x8x12xf16>,
                      %b0: tensor<16xf16>, %b1: tensor<16xf16>)
    -> tensor<1x16x16x24xf16> {
  %w0 = hip.constant {source_name = "w0", value = dense<0.25> : tensor<16x8x3x3xf16>}
      : tensor<16x8x3x3xf16>
  %w1 = hip.constant {source_name = "w1", value = dense<0.5> : tensor<16x16x3x3xf16>}
      : tensor<16x16x3x3xf16>
  %i0 = tensor.empty() : tensor<1x16x8x12xf16>
  %a = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<1x8x8x12xf16>,
      tensor<16x8x3x3xf16>, tensor<16xf16>) outs(%i0 : tensor<1x16x8x12xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x8x12xf16>
  %i1 = tensor.empty() : tensor<1x16x16x24xf16>
  %u = hip.resize(%ctx) ins(%a : tensor<1x16x8x12xf16>)
      outs(%i1 : tensor<1x16x16x24xf16>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 2 : i64} : tensor<1x16x16x24xf16>
  %i2 = tensor.empty() : tensor<1x16x16x24xf16>
  %y = hip.conv(%ctx) ins(%u, %w1, %b1 : tensor<1x16x16x24xf16>,
      tensor<16x16x3x3xf16>, tensor<16xf16>) outs(%i2 : tensor<1x16x16x24xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x16x24xf16>
  return %y : tensor<1x16x16x24xf16>
}

// -----

// W only: the H group keeps one index on both sides.
// CHECK-LABEL: func.func @mlir_conv_0(
// CHECK-SAME: %[[A:[a-z0-9]+]]: tensor<1x8x12x16xf16>, %[[W:[a-z0-9]+]]: tensor<16x3x3x16xf16>
// CHECK: %[[S:.*]] = tensor.expand_shape %[[A]] {{\[\[}}0], [1], [2, 3], [4]] output_shape [1, 8, 12, 1, 16] : tensor<1x8x12x16xf16> into tensor<1x8x12x1x16xf16>
// CHECK: %[[E:.*]] = hip.expand({{.*}}) ins(%[[S]],
// CHECK: %[[C:.*]] = tensor.collapse_shape %[[E]] {{\[\[}}0], [1], [2, 3], [4]] : tensor<1x8x12x2x16xf16> into tensor<1x8x24x16xf16>
// CHECK: %[[V:.*]] = hip.transpose({{.*}}) ins(%[[C]] : tensor<1x8x24x16xf16>) {{.*}}{perm = [0, 3, 1, 2]}
// CHECK: hip.conv({{.*}}) ins(%[[V]],
// CHECK-LABEL: func.func @main_graph
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x8x12xf16>,
                      %b0: tensor<16xf16>, %b1: tensor<16xf16>)
    -> tensor<1x16x8x24xf16> {
  %w0 = hip.constant {source_name = "w0", value = dense<0.25> : tensor<16x8x3x3xf16>}
      : tensor<16x8x3x3xf16>
  %w1 = hip.constant {source_name = "w1", value = dense<0.5> : tensor<16x16x3x3xf16>}
      : tensor<16x16x3x3xf16>
  %i0 = tensor.empty() : tensor<1x16x8x12xf16>
  %a = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<1x8x8x12xf16>,
      tensor<16x8x3x3xf16>, tensor<16xf16>) outs(%i0 : tensor<1x16x8x12xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x8x12xf16>
  %i1 = tensor.empty() : tensor<1x16x8x24xf16>
  %u = hip.resize(%ctx) ins(%a : tensor<1x16x8x12xf16>)
      outs(%i1 : tensor<1x16x8x24xf16>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 2 : i64} : tensor<1x16x8x24xf16>
  %i2 = tensor.empty() : tensor<1x16x8x24xf16>
  %y = hip.conv(%ctx) ins(%u, %w1, %b1 : tensor<1x16x8x24xf16>,
      tensor<16x16x3x3xf16>, tensor<16xf16>) outs(%i2 : tensor<1x16x8x24xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x8x24xf16>
  return %y : tensor<1x16x8x24xf16>
}

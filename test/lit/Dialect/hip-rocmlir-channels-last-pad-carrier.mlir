// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// hip-rocmlir-channels-last with pad-carrier: a hip.pad with compile-time
// pads between two convolution kernels reads and writes the tensor
// channels-last, with its pads reordered, so the chain continues through it.
// Without the option the pad ends the chain: nothing changes.
//
// Test cases:
// 1. chain    - conv -> pad -> conv: both tensors NHWC, pads [N, H, W, C]
// 2. pad_out  - the pad's result is also returned: the pad is no carrier, and
//               the conv before it keeps its NCHW store
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file \
// RUN:   --hip-rocmlir-fusion="channels-last-min-spatial=16 channels-last-accel-types=f16 channels-last-pad-carrier=true" \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s
// RUN: hip-mlir-opt %s --split-input-file \
// RUN:   --hip-rocmlir-fusion="channels-last-min-spatial=16 channels-last-accel-types=f16" \
// RUN:   | FileCheck %s --check-prefix=OFF

// OFF-NOT: hip.transpose

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[A:.*]] = hip.rocmlir(%{{.*}}) @mlir_conv_{{[0-9]+}} ins({{.*}}) outs(%{{.*}} : tensor<1x8x12x16xf16>) : tensor<1x8x12x16xf16>
// CHECK: %[[PADS:.*]] = hip.constant {value = dense<[0, 1, 1, 0, 0, 1, 1, 0]> : tensor<8xi64>}
// CHECK-NOT: dense<[0, 0, 1, 1, 0, 0, 1, 1]>
// CHECK: %[[P:.*]] = hip.pad(%{{.*}}) ins(%[[A]], %[[PADS]] : tensor<1x8x12x16xf16>, tensor<8xi64>) outs(%{{.*}} : tensor<1x10x14x16xf16>) {mode = "reflect", static_lower_pads = array<i64: 0, 1, 1, 0>} : tensor<1x10x14x16xf16>
// CHECK: hip.rocmlir(%{{.*}}) @mlir_conv_{{[0-9]+}} ins(%[[P]],
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x8x12xf16>,
                      %w0: tensor<16x8x3x3xf16>, %b0: tensor<16xf16>,
                      %w1: tensor<16x16x3x3xf16>, %b1: tensor<16xf16>)
    -> tensor<1x16x8x12xf16> {
  %i0 = tensor.empty() : tensor<1x16x8x12xf16>
  %a = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<1x8x8x12xf16>,
      tensor<16x8x3x3xf16>, tensor<16xf16>) outs(%i0 : tensor<1x16x8x12xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x8x12xf16>
  %pads = hip.constant {value = dense<[0, 0, 1, 1, 0, 0, 1, 1]> : tensor<8xi64>} : tensor<8xi64>
  %i1 = tensor.empty() : tensor<1x16x10x14xf16>
  %p = hip.pad(%ctx) ins(%a, %pads : tensor<1x16x8x12xf16>, tensor<8xi64>)
      outs(%i1 : tensor<1x16x10x14xf16>)
      {mode = "reflect", static_lower_pads = array<i64: 0, 0, 1, 1>} : tensor<1x16x10x14xf16>
  %i2 = tensor.empty() : tensor<1x16x8x12xf16>
  %y = hip.conv(%ctx) ins(%p, %w1, %b1 : tensor<1x16x10x14xf16>,
      tensor<16x16x3x3xf16>, tensor<16xf16>) outs(%i2 : tensor<1x16x8x12xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x8x12xf16>
  return %y : tensor<1x16x8x12xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.transpose
// CHECK: hip.pad(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x16x8x12xf16>, tensor<8xi64>)
// CHECK-SAME: static_lower_pads = array<i64: 0, 0, 1, 1>
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x8x12xf16>,
                      %w0: tensor<16x8x3x3xf16>, %b0: tensor<16xf16>,
                      %w1: tensor<16x16x3x3xf16>, %b1: tensor<16xf16>)
    -> (tensor<1x16x8x12xf16>, tensor<1x16x10x14xf16>) {
  %i0 = tensor.empty() : tensor<1x16x8x12xf16>
  %a = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<1x8x8x12xf16>,
      tensor<16x8x3x3xf16>, tensor<16xf16>) outs(%i0 : tensor<1x16x8x12xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x8x12xf16>
  %pads = hip.constant {value = dense<[0, 0, 1, 1, 0, 0, 1, 1]> : tensor<8xi64>} : tensor<8xi64>
  %i1 = tensor.empty() : tensor<1x16x10x14xf16>
  %p = hip.pad(%ctx) ins(%a, %pads : tensor<1x16x8x12xf16>, tensor<8xi64>)
      outs(%i1 : tensor<1x16x10x14xf16>)
      {mode = "reflect", static_lower_pads = array<i64: 0, 0, 1, 1>} : tensor<1x16x10x14xf16>
  %i2 = tensor.empty() : tensor<1x16x8x12xf16>
  %y = hip.conv(%ctx) ins(%p, %w1, %b1 : tensor<1x16x10x14xf16>,
      tensor<16x16x3x3xf16>, tensor<16xf16>) outs(%i2 : tensor<1x16x8x12xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x8x12xf16>
  return %y, %p : tensor<1x16x8x12xf16>, tensor<1x16x10x14xf16>
}

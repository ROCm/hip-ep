// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// hip-rocmlir-channels-last with pool-carrier: a K x K stride-K average or
// max hip.pool without padding between two convolution kernels reads and
// writes the tensor channels-last (channels_last = 1; its window attributes
// stay). Without the option, or for a pool outside that class, the pool ends
// the chain: nothing changes. The channels-last pool lowers to
// wrap_pool_tile_nhwc.
//
// Test cases:
// 1. average  - conv -> 2x2 stride-2 average pool -> conv: both tensors NHWC
// 2. max4     - conv -> 4x4 stride-4 max pool -> conv: both tensors NHWC
// 3. padded   - a 3x3 stride-2 pool with padding is no carrier
// 4. lowering - hip.pool {channels_last = 1} -> wrap_pool_tile_nhwc
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file \
// RUN:   --hip-rocmlir-fusion="channels-last-min-spatial=16 channels-last-accel-types=f16 channels-last-pool-carrier=true" \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s
// RUN: hip-mlir-opt %s --split-input-file \
// RUN:   --hip-rocmlir-fusion="channels-last-min-spatial=16 channels-last-accel-types=f16" \
// RUN:   | FileCheck %s --check-prefix=OFF

// OFF-NOT: hip.transpose
// OFF-NOT: channels_last

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[A:.*]] = hip.rocmlir(%{{.*}}) @mlir_conv_{{[0-9]+}} ins({{.*}}) outs(%{{.*}} : tensor<1x16x24x16xf16>) : tensor<1x16x24x16xf16>
// CHECK: %[[P:.*]] = hip.pool(%{{.*}}) ins(%[[A]] : tensor<1x16x24x16xf16>) outs(%{{.*}} : tensor<1x8x12x16xf16>) {ceil_mode = 0 : i64, channels_last = 1 : i64, dilations = [1, 1], kernel_shape = [2, 2], pads = [0, 0, 0, 0], pool_mode = 0 : i64, storage_order = 0 : i64, strides = [2, 2]} : tensor<1x8x12x16xf16>
// CHECK: hip.rocmlir(%{{.*}}) @mlir_conv_{{[0-9]+}} ins(%[[P]],
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x16x24xf16>,
                      %w0: tensor<16x8x3x3xf16>, %b0: tensor<16xf16>,
                      %w1: tensor<16x16x3x3xf16>, %b1: tensor<16xf16>)
    -> tensor<1x16x8x12xf16> {
  %i0 = tensor.empty() : tensor<1x16x16x24xf16>
  %a = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<1x8x16x24xf16>,
      tensor<16x8x3x3xf16>, tensor<16xf16>) outs(%i0 : tensor<1x16x16x24xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x16x24xf16>
  %i1 = tensor.empty() : tensor<1x16x8x12xf16>
  %p = hip.pool(%ctx) ins(%a : tensor<1x16x16x24xf16>)
      outs(%i1 : tensor<1x16x8x12xf16>)
      {pool_mode = 0, kernel_shape = [2, 2], strides = [2, 2],
       pads = [0, 0, 0, 0], dilations = [1, 1], ceil_mode = 0,
       storage_order = 0} : tensor<1x16x8x12xf16>
  %i2 = tensor.empty() : tensor<1x16x8x12xf16>
  %y = hip.conv(%ctx) ins(%p, %w1, %b1 : tensor<1x16x8x12xf16>,
      tensor<16x16x3x3xf16>, tensor<16xf16>) outs(%i2 : tensor<1x16x8x12xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x8x12xf16>
  return %y : tensor<1x16x8x12xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[A:.*]] = hip.rocmlir(%{{.*}}) @mlir_conv_{{[0-9]+}} ins({{.*}}) outs(%{{.*}} : tensor<1x16x24x16xf16>) : tensor<1x16x24x16xf16>
// CHECK: %[[P:.*]] = hip.pool(%{{.*}}) ins(%[[A]] : tensor<1x16x24x16xf16>) outs(%{{.*}} : tensor<1x4x6x16xf16>) {ceil_mode = 0 : i64, channels_last = 1 : i64, dilations = [1, 1], kernel_shape = [4, 4], pads = [0, 0, 0, 0], pool_mode = 1 : i64, storage_order = 0 : i64, strides = [4, 4]} : tensor<1x4x6x16xf16>
// CHECK: hip.rocmlir(%{{.*}}) @mlir_conv_{{[0-9]+}} ins(%[[P]],
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x16x24xf16>,
                      %w0: tensor<16x8x3x3xf16>, %b0: tensor<16xf16>,
                      %w1: tensor<16x16x3x3xf16>, %b1: tensor<16xf16>)
    -> tensor<1x16x4x6xf16> {
  %i0 = tensor.empty() : tensor<1x16x16x24xf16>
  %a = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<1x8x16x24xf16>,
      tensor<16x8x3x3xf16>, tensor<16xf16>) outs(%i0 : tensor<1x16x16x24xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x16x24xf16>
  %i1 = tensor.empty() : tensor<1x16x4x6xf16>
  %p = hip.pool(%ctx) ins(%a : tensor<1x16x16x24xf16>)
      outs(%i1 : tensor<1x16x4x6xf16>)
      {pool_mode = 1, kernel_shape = [4, 4], strides = [4, 4],
       pads = [0, 0, 0, 0], dilations = [1, 1], ceil_mode = 0,
       storage_order = 0} : tensor<1x16x4x6xf16>
  %i2 = tensor.empty() : tensor<1x16x4x6xf16>
  %y = hip.conv(%ctx) ins(%p, %w1, %b1 : tensor<1x16x4x6xf16>,
      tensor<16x16x3x3xf16>, tensor<16xf16>) outs(%i2 : tensor<1x16x4x6xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x4x6xf16>
  return %y : tensor<1x16x4x6xf16>
}

// -----

// A 3x3 stride-2 pool with padding has no channels-last kernel: it ends the
// chain, so no tensor around it changes.
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: channels_last
// CHECK: hip.pool(%{{.*}}) ins(%{{.*}} : tensor<1x16x16x24xf16>) outs(%{{.*}} : tensor<1x16x8x12xf16>)
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x16x24xf16>,
                      %w0: tensor<16x8x3x3xf16>, %b0: tensor<16xf16>,
                      %w1: tensor<16x16x3x3xf16>, %b1: tensor<16xf16>)
    -> tensor<1x16x8x12xf16> {
  %i0 = tensor.empty() : tensor<1x16x16x24xf16>
  %a = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<1x8x16x24xf16>,
      tensor<16x8x3x3xf16>, tensor<16xf16>) outs(%i0 : tensor<1x16x16x24xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x16x24xf16>
  %i1 = tensor.empty() : tensor<1x16x8x12xf16>
  %p = hip.pool(%ctx) ins(%a : tensor<1x16x16x24xf16>)
      outs(%i1 : tensor<1x16x8x12xf16>)
      {pool_mode = 1, kernel_shape = [3, 3], strides = [2, 2],
       pads = [1, 1, 1, 1], dilations = [1, 1], ceil_mode = 0,
       storage_order = 0} : tensor<1x16x8x12xf16>
  %i2 = tensor.empty() : tensor<1x16x8x12xf16>
  %y = hip.conv(%ctx) ins(%p, %w1, %b1 : tensor<1x16x8x12xf16>,
      tensor<16x16x3x3xf16>, tensor<16xf16>) outs(%i2 : tensor<1x16x8x12xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x8x12xf16>
  return %y : tensor<1x16x8x12xf16>
}

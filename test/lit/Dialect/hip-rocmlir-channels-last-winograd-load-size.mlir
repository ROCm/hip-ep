// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// The size part of hip-rocmlir-channels-last's Winograd load rule: above
// winograd-load-max-channels a hip.winograd_conv still loads a channels-last
// input (input_nhwc) when its image has at most winograd-load-max-pixels
// (H * W) and its filter fewer than winograd-load-max-filter (C * K)
// elements; behind a Winograd conv too with winograd-load-any-producer.
//
// Test cases:
// 1. small_image  - 64 channels at 24x28 (672 pixels): loaded channels-last
// 2. large_image  - 64 channels at 72x84 (6048 pixels): stays channels-first
// 3. few_channels - 48 channels at 72x84: loaded (the channel limit)
// 4. big_filter   - 64 -> 128 channels at 24x28 with max-filter 8192: stays
// 5. wino_wino    - Winograd -> Winograd, 64 channels at 24x28: the first
//                   stores channels-last, the second loads it
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv \
// RUN:   --hip-rocmlir-fusion="channels-last-min-spatial=16 channels-last-accel-types=f16 channels-last-winograd-store=true channels-last-winograd-load-max-channels=48 channels-last-winograd-load-max-pixels=2704 channels-last-winograd-load-max-filter=8192 channels-last-winograd-load-any-producer=true" \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[A:.*]] = hip.rocmlir(%{{.*}}) @mlir_conv_0 ins({{.*}}) outs(%{{.*}} : tensor<1x24x28x64xf16>) : tensor<1x24x28x64xf16>
// CHECK: hip.winograd_conv(%{{.*}}) ins(%[[A]], %{{.*}}, %{{.*}} : tensor<1x24x28x64xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%{{.*}} : tensor<1x64x24x28xf16>) {input_nhwc = true}
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x24x28xf16>)
    -> tensor<1x64x24x28xf16> {
  %w0 = hip.constant {value = dense<0.5> : tensor<64x8x1x1xf16>} : tensor<64x8x1x1xf16>
  %b0 = hip.constant {value = dense<0.5> : tensor<64xf16>} : tensor<64xf16>
  %w1 = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %b1 = hip.constant {value = dense<0.5> : tensor<64xf16>} : tensor<64xf16>
  %ia = tensor.empty() : tensor<1x64x24x28xf16>
  %a = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<1x8x24x28xf16>,
      tensor<64x8x1x1xf16>, tensor<64xf16>) outs(%ia : tensor<1x64x24x28xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x24x28xf16>
  %iy = tensor.empty() : tensor<1x64x24x28xf16>
  %y = hip.conv(%ctx) ins(%a, %w1, %b1 : tensor<1x64x24x28xf16>,
      tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%iy : tensor<1x64x24x28xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x24x28xf16>
  return %y : tensor<1x64x24x28xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: input_nhwc
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x72x84xf16>)
    -> tensor<1x64x72x84xf16> {
  %w0 = hip.constant {value = dense<0.5> : tensor<64x8x1x1xf16>} : tensor<64x8x1x1xf16>
  %b0 = hip.constant {value = dense<0.5> : tensor<64xf16>} : tensor<64xf16>
  %w1 = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %b1 = hip.constant {value = dense<0.5> : tensor<64xf16>} : tensor<64xf16>
  %ia = tensor.empty() : tensor<1x64x72x84xf16>
  %a = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<1x8x72x84xf16>,
      tensor<64x8x1x1xf16>, tensor<64xf16>) outs(%ia : tensor<1x64x72x84xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf16>
  %iy = tensor.empty() : tensor<1x64x72x84xf16>
  %y = hip.conv(%ctx) ins(%a, %w1, %b1 : tensor<1x64x72x84xf16>,
      tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%iy : tensor<1x64x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf16>
  return %y : tensor<1x64x72x84xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.winograd_conv(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<1x72x84x48xf16>, tensor<48x48x3x3xf16>, tensor<48xf16>) outs(%{{.*}} : tensor<1x48x72x84xf16>) {input_nhwc = true}
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x72x84xf16>)
    -> tensor<1x48x72x84xf16> {
  %w0 = hip.constant {value = dense<0.5> : tensor<48x8x1x1xf16>} : tensor<48x8x1x1xf16>
  %b0 = hip.constant {value = dense<0.5> : tensor<48xf16>} : tensor<48xf16>
  %w1 = hip.constant {value = dense<0.5> : tensor<48x48x3x3xf16>} : tensor<48x48x3x3xf16>
  %b1 = hip.constant {value = dense<0.5> : tensor<48xf16>} : tensor<48xf16>
  %ia = tensor.empty() : tensor<1x48x72x84xf16>
  %a = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<1x8x72x84xf16>,
      tensor<48x8x1x1xf16>, tensor<48xf16>) outs(%ia : tensor<1x48x72x84xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x48x72x84xf16>
  %iy = tensor.empty() : tensor<1x48x72x84xf16>
  %y = hip.conv(%ctx) ins(%a, %w1, %b1 : tensor<1x48x72x84xf16>,
      tensor<48x48x3x3xf16>, tensor<48xf16>) outs(%iy : tensor<1x48x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x48x72x84xf16>
  return %y : tensor<1x48x72x84xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: input_nhwc
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x24x28xf16>)
    -> tensor<1x128x24x28xf16> {
  %w0 = hip.constant {value = dense<0.5> : tensor<64x8x1x1xf16>} : tensor<64x8x1x1xf16>
  %b0 = hip.constant {value = dense<0.5> : tensor<64xf16>} : tensor<64xf16>
  %w1 = hip.constant {value = dense<0.5> : tensor<128x64x3x3xf16>} : tensor<128x64x3x3xf16>
  %b1 = hip.constant {value = dense<0.5> : tensor<128xf16>} : tensor<128xf16>
  %ia = tensor.empty() : tensor<1x64x24x28xf16>
  %a = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<1x8x24x28xf16>,
      tensor<64x8x1x1xf16>, tensor<64xf16>) outs(%ia : tensor<1x64x24x28xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x24x28xf16>
  %iy = tensor.empty() : tensor<1x128x24x28xf16>
  %y = hip.conv(%ctx) ins(%a, %w1, %b1 : tensor<1x64x24x28xf16>,
      tensor<128x64x3x3xf16>, tensor<128xf16>) outs(%iy : tensor<1x128x24x28xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x128x24x28xf16>
  return %y : tensor<1x128x24x28xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[A:.*]] = hip.winograd_conv(%{{.*}}) ins(%{{.*}} : tensor<1x64x24x28xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%{{.*}} : tensor<1x24x28x64xf16>) {output_nhwc = true}
// CHECK: hip.winograd_conv(%{{.*}}) ins(%[[A]], %{{.*}}, %{{.*}} : tensor<1x24x28x64xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%{{.*}} : tensor<1x64x24x28xf16>) {input_nhwc = true}
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x24x28xf16>)
    -> tensor<1x64x24x28xf16> {
  %w0 = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %b0 = hip.constant {value = dense<0.5> : tensor<64xf16>} : tensor<64xf16>
  %w1 = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %b1 = hip.constant {value = dense<0.5> : tensor<64xf16>} : tensor<64xf16>
  %ia = tensor.empty() : tensor<1x64x24x28xf16>
  %a = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<1x64x24x28xf16>,
      tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%ia : tensor<1x64x24x28xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x24x28xf16>
  %iy = tensor.empty() : tensor<1x64x24x28xf16>
  %y = hip.conv(%ctx) ins(%a, %w1, %b1 : tensor<1x64x24x28xf16>,
      tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%iy : tensor<1x64x24x28xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x24x28xf16>
  return %y : tensor<1x64x24x28xf16>
}

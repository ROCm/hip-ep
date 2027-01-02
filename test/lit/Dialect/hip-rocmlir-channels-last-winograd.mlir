// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// hip-rocmlir-channels-last with winograd-store: a hip.winograd_conv in the
// class of the channels-last store instances (a bias, K % 8 == 0) whose result only
// convolution kernels read stores it [N, H, W, K] (output_nhwc), so it starts
// a chain. Without the option, or when something else reads the result, the
// Winograd conv stays channels-first.
//
// Test cases:
// 1. chain        - Winograd conv -> 1x1 conv kernel: output_nhwc, reader view
// 2. graph_output - the result is also returned: unchanged
// 3. odd_height   - the odd-class instances store channels-last too
// 4. k_not_8      - K % 8 != 0, not in the class: unchanged
// 5. fp32         - the fp32 kernel is channels-first only: unchanged, in and
//                   out. Apart from its type the conv meets every condition
//                   of the store and of the load rule (winograd-load).
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv \
// RUN:   --hip-rocmlir-fusion="channels-last-min-spatial=16 channels-last-accel-types=f16 channels-last-winograd-store=true" \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv \
// RUN:   --hip-rocmlir-fusion="channels-last-min-spatial=16 channels-last-accel-types=f16" \
// RUN:   | FileCheck %s --check-prefix=OFF
// RUN: hip-mlir-opt %s --split-input-file \
// RUN:   --hip-rocmlir-fusion="channels-last-min-spatial=16 channels-last-accel-types=f16,f32 channels-last-winograd-store=true channels-last-winograd-load=64" \
// RUN:   | FileCheck %s --check-prefix=F32

// OFF-NOT: output_nhwc

// CHECK-LABEL: func.func @mlir_conv_0
// CHECK-SAME: (%[[ARG:.*]]: tensor<1x72x84x64xf16>
// CHECK: %[[X:.*]] = hip.transpose(%{{.*}}) ins(%[[ARG]] : tensor<1x72x84x64xf16>) outs(%{{.*}} : tensor<1x64x72x84xf16>) {perm = [0, 3, 1, 2]}
// CHECK: hip.conv(%{{.*}}) ins(%[[X]],
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[W:.*]] = hip.winograd_conv(%{{.*}}) ins(%{{.*}} : tensor<1x64x72x84xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%{{.*}} : tensor<1x72x84x64xf16>) {activation = "leaky_relu", alpha = 1.{{0*}}e-01 : f64, output_nhwc = true}
// CHECK: hip.rocmlir(%{{.*}}) @mlir_conv_0 ins(%[[W]],
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x72x84xf16>)
    -> tensor<1x32x72x84xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<1x64x72x84xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x64x72x84xf16>,
      tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf16>
  %i1 = tensor.empty() : tensor<1x64x72x84xf16>
  %a = hip.leaky_relu(%ctx) ins(%c : tensor<1x64x72x84xf16>)
      outs(%i1 : tensor<1x64x72x84xf16>) {alpha = 0.1 : f64} : tensor<1x64x72x84xf16>
  %w1 = hip.constant {value = dense<0.5> : tensor<32x64x1x1xf16>} : tensor<32x64x1x1xf16>
  %b1 = hip.constant {value = dense<1.0> : tensor<32xf16>} : tensor<32xf16>
  %i2 = tensor.empty() : tensor<1x32x72x84xf16>
  %y = hip.conv(%ctx) ins(%a, %w1, %b1 : tensor<1x64x72x84xf16>,
      tensor<32x64x1x1xf16>, tensor<32xf16>) outs(%i2 : tensor<1x32x72x84xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x32x72x84xf16>
  return %y : tensor<1x32x72x84xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.winograd_conv
// CHECK-NOT: output_nhwc
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x72x84xf16>)
    -> (tensor<1x32x72x84xf16>, tensor<1x64x72x84xf16>) {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<1x64x72x84xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x64x72x84xf16>,
      tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf16>
  %w1 = hip.constant {value = dense<0.5> : tensor<32x64x1x1xf16>} : tensor<32x64x1x1xf16>
  %b1 = hip.constant {value = dense<1.0> : tensor<32xf16>} : tensor<32xf16>
  %i2 = tensor.empty() : tensor<1x32x72x84xf16>
  %y = hip.conv(%ctx) ins(%c, %w1, %b1 : tensor<1x64x72x84xf16>,
      tensor<32x64x1x1xf16>, tensor<32xf16>) outs(%i2 : tensor<1x32x72x84xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x32x72x84xf16>
  return %y, %c : tensor<1x32x72x84xf16>, tensor<1x64x72x84xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[W:.*]] = hip.winograd_conv(%{{.*}}) ins(%{{.*}} : tensor<1x64x71x84xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%{{.*}} : tensor<1x71x84x64xf16>) {output_nhwc = true}
// CHECK: hip.rocmlir(%{{.*}}) @mlir_conv_0 ins(%[[W]],
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x71x84xf16>)
    -> tensor<1x32x71x84xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<1x64x71x84xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x64x71x84xf16>,
      tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x71x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x71x84xf16>
  %w1 = hip.constant {value = dense<0.5> : tensor<32x64x1x1xf16>} : tensor<32x64x1x1xf16>
  %b1 = hip.constant {value = dense<1.0> : tensor<32xf16>} : tensor<32xf16>
  %i2 = tensor.empty() : tensor<1x32x71x84xf16>
  %y = hip.conv(%ctx) ins(%c, %w1, %b1 : tensor<1x64x71x84xf16>,
      tensor<32x64x1x1xf16>, tensor<32xf16>) outs(%i2 : tensor<1x32x71x84xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x32x71x84xf16>
  return %y : tensor<1x32x71x84xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.winograd_conv
// CHECK-NOT: output_nhwc
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x72x84xf16>)
    -> tensor<1x32x72x84xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<60x64x3x3xf16>} : tensor<60x64x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<60xf16>} : tensor<60xf16>
  %i0 = tensor.empty() : tensor<1x60x72x84xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x64x72x84xf16>,
      tensor<60x64x3x3xf16>, tensor<60xf16>) outs(%i0 : tensor<1x60x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x60x72x84xf16>
  %w1 = hip.constant {value = dense<0.5> : tensor<32x60x1x1xf16>} : tensor<32x60x1x1xf16>
  %b1 = hip.constant {value = dense<1.0> : tensor<32xf16>} : tensor<32xf16>
  %i2 = tensor.empty() : tensor<1x32x72x84xf16>
  %y = hip.conv(%ctx) ins(%c, %w1, %b1 : tensor<1x60x72x84xf16>,
      tensor<32x60x1x1xf16>, tensor<32xf16>) outs(%i2 : tensor<1x32x72x84xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x32x72x84xf16>
  return %y : tensor<1x32x72x84xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// F32-LABEL: func.func @main_graph(%{{.*}}: !hip.context, %{{.*}}: tensor<1x64x72x84xf32>)
// F32-NOT: put_nhwc
// F32: hip.winograd_conv(%{{.*}}) ins(%{{.*}} : tensor<1x64x72x84xf32>, tensor<64x64x3x3xf32>, tensor<64xf32>) outs(%{{.*}} : tensor<1x64x72x84xf32>) {activation = "relu"} : tensor<1x64x72x84xf32>
// F32-NOT: put_nhwc
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x72x84xf32>)
    -> tensor<1x64x72x84xf32> {
  %w0 = hip.constant {value = dense<0.5> : tensor<64x64x1x1xf32>} : tensor<64x64x1x1xf32>
  %i0 = tensor.empty() : tensor<1x64x72x84xf32>
  %c = hip.conv(%ctx) ins(%x, %w0 : tensor<1x64x72x84xf32>,
      tensor<64x64x1x1xf32>) outs(%i0 : tensor<1x64x72x84xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf32>
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %b = hip.constant {value = dense<1.0> : tensor<64xf32>} : tensor<64xf32>
  %i1 = tensor.empty() : tensor<1x64x72x84xf32>
  %a = hip.winograd_conv(%ctx) ins(%c, %w, %b : tensor<1x64x72x84xf32>,
      tensor<64x64x3x3xf32>, tensor<64xf32>) outs(%i1 : tensor<1x64x72x84xf32>)
      {activation = "relu"} : tensor<1x64x72x84xf32>
  %i2 = tensor.empty() : tensor<1x64x72x84xf32>
  %y = hip.conv(%ctx) ins(%a, %w0 : tensor<1x64x72x84xf32>,
      tensor<64x64x1x1xf32>) outs(%i2 : tensor<1x64x72x84xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf32>
  return %y : tensor<1x64x72x84xf32>
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// hip-rocmlir-channels-last with winograd-load=<channels>: a
// hip.winograd_conv in the shape class of the channels-last load instances
// that reads a channels-last tensor of at most that many channels loads it
// [N, H, W, C] (input_nhwc), so it continues a chain. Above the limit, or
// with the option off, the tensor stays channels-first. The load is offered
// behind a producer that is not a Winograd conv; behind a Winograd conv only
// with winograd-load=<channels>:all.
//
// Test cases:
// 1. direct_wino - 1x1 conv kernel -> Winograd conv: the kernel stores NHWC,
//                  the Winograd conv has input_nhwc
// 2. wino_wino   - Winograd conv -> Winograd conv (with winograd-store):
//                  channels-first by default; with :all output_nhwc
//                  on the first and input_nhwc on the second
// 3. odd_height  - the reader runs an odd-class instance: input_nhwc, as
//                  case 1
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv \
// RUN:   --hip-rocmlir-fusion="channels-last-min-spatial=16 channels-last-accel-types=f16 channels-last-winograd-store=true channels-last-winograd-load=64" \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s --check-prefixes=CHECK,DIRECT
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv \
// RUN:   --hip-rocmlir-fusion="channels-last-min-spatial=16 channels-last-accel-types=f16 channels-last-winograd-store=true channels-last-winograd-load=64:all" \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s --check-prefixes=CHECK,ANY
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv \
// RUN:   --hip-rocmlir-fusion="channels-last-min-spatial=16 channels-last-accel-types=f16 channels-last-winograd-store=true channels-last-winograd-load=56" \
// RUN:   | FileCheck %s --check-prefix=OFF
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv \
// RUN:   --hip-rocmlir-fusion="channels-last-min-spatial=16 channels-last-accel-types=f16 channels-last-winograd-store=true" \
// RUN:   | FileCheck %s --check-prefix=OFF

// OFF-NOT: input_nhwc
// OFF-NOT: hip.transpose

// CHECK-LABEL: func.func @mlir_conv_0
// CHECK: %[[T:.*]] = hip.transpose(%{{.*}}) ins(%{{.*}} : tensor<1x64x72x84xf16>) outs(%{{.*}} : tensor<1x72x84x64xf16>) {perm = [0, 2, 3, 1]}
// CHECK: return %[[T]]
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[A:.*]] = hip.rocmlir(%{{.*}}) @mlir_conv_0 ins({{.*}}) outs(%{{.*}} : tensor<1x72x84x64xf16>) : tensor<1x72x84x64xf16>
// CHECK: hip.winograd_conv(%{{.*}}) ins(%[[A]], %{{.*}}, %{{.*}} : tensor<1x72x84x64xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%{{.*}} : tensor<1x64x72x84xf16>) {input_nhwc = true}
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
// DIRECT-NOT: output_nhwc
// DIRECT-NOT: input_nhwc
// DIRECT: return
// ANY: %[[A:.*]] = hip.winograd_conv(%{{.*}}) ins(%{{.*}} : tensor<1x64x72x84xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%{{.*}} : tensor<1x72x84x64xf16>) {output_nhwc = true}
// ANY: hip.winograd_conv(%{{.*}}) ins(%[[A]], %{{.*}}, %{{.*}} : tensor<1x72x84x64xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%{{.*}} : tensor<1x64x72x84xf16>) {input_nhwc = true}
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x64x72x84xf16>)
    -> tensor<1x64x72x84xf16> {
  %w0 = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %b0 = hip.constant {value = dense<0.5> : tensor<64xf16>} : tensor<64xf16>
  %w1 = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %b1 = hip.constant {value = dense<0.5> : tensor<64xf16>} : tensor<64xf16>
  %ia = tensor.empty() : tensor<1x64x72x84xf16>
  %a = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<1x64x72x84xf16>,
      tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%ia : tensor<1x64x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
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
// CHECK: %[[A:.*]] = hip.rocmlir(%{{.*}}) @mlir_conv_0 ins({{.*}}) outs(%{{.*}} : tensor<1x71x84x64xf16>) : tensor<1x71x84x64xf16>
// CHECK: hip.winograd_conv(%{{.*}}) ins(%[[A]], %{{.*}}, %{{.*}} : tensor<1x71x84x64xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%{{.*}} : tensor<1x64x71x84xf16>) {input_nhwc = true}
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x71x84xf16>)
    -> tensor<1x64x71x84xf16> {
  %w0 = hip.constant {value = dense<0.5> : tensor<64x8x1x1xf16>} : tensor<64x8x1x1xf16>
  %b0 = hip.constant {value = dense<0.5> : tensor<64xf16>} : tensor<64xf16>
  %w1 = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %b1 = hip.constant {value = dense<0.5> : tensor<64xf16>} : tensor<64xf16>
  %ia = tensor.empty() : tensor<1x64x71x84xf16>
  %a = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<1x8x71x84xf16>,
      tensor<64x8x1x1xf16>, tensor<64xf16>) outs(%ia : tensor<1x64x71x84xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x71x84xf16>
  %iy = tensor.empty() : tensor<1x64x71x84xf16>
  %y = hip.conv(%ctx) ins(%a, %w1, %b1 : tensor<1x64x71x84xf16>,
      tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%iy : tensor<1x64x71x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x71x84xf16>
  return %y : tensor<1x64x71x84xf16>
}

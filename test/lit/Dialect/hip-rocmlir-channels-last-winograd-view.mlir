// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// hip-rocmlir-channels-last with winograd-view-load: a hip.winograd_conv
// that reads a DepthToSpace source in place (input_view = "d2s", set by
// hip-winograd-conv's view-read) takes that source channels-last
// (input_nhwc), so the producer kernel stores [N, H, W, 4 C] and the conv
// loads the channels of a tile position with one vector load. Without the
// option the conv reads the packed source and ends the chain.
//
// Test cases:
// 1. d2s      - 1x1 conv kernel -> DepthToSpace -> Winograd conv: the kernel
//               stores NHWC, the conv has input_nhwc and input_view
// 2. up2      - a nearest-upsample view read has no channels-last source
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="view-read=d2s,up2" \
// RUN:   --hip-rocmlir-fusion="channels-last-min-spatial=16 channels-last-accel-types=f16 channels-last-winograd-view-load=true" \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="view-read=d2s,up2" \
// RUN:   --hip-rocmlir-fusion="channels-last-min-spatial=16 channels-last-accel-types=f16" \
// RUN:   | FileCheck %s --check-prefix=OFF

// OFF-NOT: input_nhwc
// OFF-NOT: hip.transpose

// CHECK-LABEL: func.func @mlir_conv_0
// CHECK: %[[T:.*]] = hip.transpose(%{{.*}}) ins(%{{.*}} : tensor<1x256x36x42xf16>) outs(%{{.*}} : tensor<1x36x42x256xf16>) {perm = [0, 2, 3, 1]}
// CHECK: return %[[T]]
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[A:.*]] = hip.rocmlir(%{{.*}}) @mlir_conv_0 ins({{.*}}) outs(%{{.*}} : tensor<1x36x42x256xf16>) : tensor<1x36x42x256xf16>
// CHECK: hip.winograd_conv(%{{.*}}) ins(%[[A]], %{{.*}}, %{{.*}} : tensor<1x36x42x256xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%{{.*}} : tensor<1x64x72x84xf16>) {input_nhwc = true, input_view = "d2s"}
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x36x42xf16>)
    -> tensor<1x64x72x84xf16> {
  %w0 = hip.constant {value = dense<0.5> : tensor<256x8x1x1xf16>} : tensor<256x8x1x1xf16>
  %b0 = hip.constant {value = dense<0.5> : tensor<256xf16>} : tensor<256xf16>
  %w1 = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %b1 = hip.constant {value = dense<0.5> : tensor<64xf16>} : tensor<64xf16>
  %ia = tensor.empty() : tensor<1x256x36x42xf16>
  %a = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<1x8x36x42xf16>,
      tensor<256x8x1x1xf16>, tensor<256xf16>) outs(%ia : tensor<1x256x36x42xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x256x36x42xf16>
  %e = tensor.expand_shape %a [[0], [1, 2, 3], [4], [5]] output_shape [1, 2, 2, 64, 36, 42]
      : tensor<1x256x36x42xf16> into tensor<1x2x2x64x36x42xf16>
  %i = tensor.empty() : tensor<1x64x36x2x42x2xf16>
  %t = hip.transpose(%ctx) ins(%e : tensor<1x2x2x64x36x42xf16>)
      outs(%i : tensor<1x64x36x2x42x2xf16>) {perm = [0, 3, 4, 1, 5, 2]} : tensor<1x64x36x2x42x2xf16>
  %v = tensor.collapse_shape %t [[0], [1], [2, 3], [4, 5]]
      : tensor<1x64x36x2x42x2xf16> into tensor<1x64x72x84xf16>
  %iy = tensor.empty() : tensor<1x64x72x84xf16>
  %y = hip.conv(%ctx) ins(%v, %w1, %b1 : tensor<1x64x72x84xf16>,
      tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%iy : tensor<1x64x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf16>
  return %y : tensor<1x64x72x84xf16>
}

// -----

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: input_nhwc
// CHECK: hip.winograd_conv(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<1x64x36x42xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%{{.*}} : tensor<1x64x72x84xf16>) {input_view = "up2"}
func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x36x42xf16>)
    -> tensor<1x64x72x84xf16> {
  %w0 = hip.constant {value = dense<0.5> : tensor<64x8x1x1xf16>} : tensor<64x8x1x1xf16>
  %b0 = hip.constant {value = dense<0.5> : tensor<64xf16>} : tensor<64xf16>
  %w1 = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %b1 = hip.constant {value = dense<0.5> : tensor<64xf16>} : tensor<64xf16>
  %ia = tensor.empty() : tensor<1x64x36x42xf16>
  %a = hip.conv(%ctx) ins(%x, %w0, %b0 : tensor<1x8x36x42xf16>,
      tensor<64x8x1x1xf16>, tensor<64xf16>) outs(%ia : tensor<1x64x36x42xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x36x42xf16>
  %iu = tensor.empty() : tensor<1x64x72x84xf16>
  %u = hip.resize(%ctx) ins(%a : tensor<1x64x36x42xf16>)
      outs(%iu : tensor<1x64x72x84xf16>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 2 : i64} : tensor<1x64x72x84xf16>
  %iy = tensor.empty() : tensor<1x64x72x84xf16>
  %y = hip.conv(%ctx) ins(%u, %w1, %b1 : tensor<1x64x72x84xf16>,
      tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%iy : tensor<1x64x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf16>
  return %y : tensor<1x64x72x84xf16>
}

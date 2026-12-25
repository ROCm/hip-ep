// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip-rocmlir-channels-last on a 1x8x8x8 edge (C == H == W), whose NHWC and
// NCHW types are the same: the reader must still transpose its argument back
// to NCHW, or it reads the NHWC data the producer stores as NCHW.

// RUN: hip-mlir-opt --hip-rocmlir-prepare-quant \
// RUN:   --hip-fuse-rocmlir-elementwise --hip-fuse-rocmlir-anchor \
// RUN:   --hip-rocmlir-channels-last="min-spatial=16 accel-types=f16" %s \
// RUN:   | hip-mlir-opt | FileCheck %s

// CHECK-LABEL: func.func @mlir_conv_{{[0-9]+}}(
// CHECK-SAME: tensor<1x4x8x8xf16>
// CHECK-SAME: -> tensor<1x8x8x8xf16>
// CHECK: %[[C:.*]] = hip.conv
// CHECK: %[[T:.*]] = hip.transpose({{.*}}) ins(%[[C]] : tensor<1x8x8x8xf16>)
// CHECK-SAME: {perm = [0, 2, 3, 1]}
// CHECK: return %[[T]] : tensor<1x8x8x8xf16>
// CHECK-LABEL: func.func @mlir_conv_{{[0-9]+}}(
// CHECK-SAME: %[[A:[a-z0-9]+]]: tensor<1x8x8x8xf16>
// CHECK: %[[B:.*]] = hip.transpose({{.*}}) ins(%[[A]] : tensor<1x8x8x8xf16>)
// CHECK-SAME: {perm = [0, 3, 1, 2]}
// CHECK: hip.conv({{.*}}) ins(%[[B]],
// CHECK-LABEL: func.func @main_graph

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x4x8x8xf16>,
                      %w0: tensor<8x4x3x3xf16>, %b0: tensor<8xf16>,
                      %w1: tensor<16x8x3x3xf16>, %b1: tensor<16xf16>)
    -> tensor<1x16x8x8xf16> {
  %e0 = tensor.empty() : tensor<1x8x8x8xf16>
  %c0 = hip.conv(%ctx) ins(%in, %w0, %b0 : tensor<1x4x8x8xf16>,
                                          tensor<8x4x3x3xf16>, tensor<8xf16>)
      outs(%e0 : tensor<1x8x8x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x8x8xf16>
  %e1 = tensor.empty() : tensor<1x16x8x8xf16>
  %c1 = hip.conv(%ctx) ins(%c0, %w1, %b1 : tensor<1x8x8x8xf16>,
                                          tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e1 : tensor<1x16x8x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x8x8xf16>
  return %c1 : tensor<1x16x8x8xf16>
}

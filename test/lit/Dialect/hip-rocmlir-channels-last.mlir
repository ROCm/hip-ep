// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip-rocmlir-channels-last stores the tensor passed between two convolution
// kernels NHWC: the producer returns a transpose to NHWC, the reader transposes
// its argument back. The second hip-mlir-opt re-verifies the kernels.

// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant \
// RUN:   --hip-fuse-rocmlir-elementwise --hip-fuse-rocmlir-anchor \
// RUN:   --hip-rocmlir-channels-last="min-spatial=16 accel-types=f16" %s \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s
// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant \
// RUN:   --hip-fuse-rocmlir-elementwise --hip-fuse-rocmlir-anchor \
// RUN:   --hip-rocmlir-channels-last="min-spatial=64 accel-types=f16" %s \
// RUN:   | FileCheck %s --check-prefix=SMALL

// Conv -> conv: the 1x16x4x8 tensor between them is stored as 1x4x8x16.

// CHECK-LABEL: func.func @mlir_conv_{{[0-9]+}}(
// CHECK-SAME: tensor<1x8x4x8xf16>
// CHECK-SAME: -> tensor<1x4x8x16xf16>
// CHECK: %[[C:.*]] = hip.conv
// CHECK: %[[T:.*]] = hip.transpose({{.*}}) ins(%[[C]] : tensor<1x16x4x8xf16>)
// CHECK-SAME: {perm = [0, 2, 3, 1]}
// CHECK: return %[[T]] : tensor<1x4x8x16xf16>
// CHECK-LABEL: func.func @mlir_conv_{{[0-9]+}}(
// CHECK-SAME: %[[A:[a-z0-9]+]]: tensor<1x4x8x16xf16>
// CHECK: %[[B:.*]] = hip.transpose({{.*}}) ins(%[[A]] : tensor<1x4x8x16xf16>)
// CHECK-SAME: {perm = [0, 3, 1, 2]}
// CHECK: hip.conv({{.*}}) ins(%[[B]],
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[K0:.*]] = hip.rocmlir({{.*}}) {{.*}} : tensor<1x4x8x16xf16>
// CHECK: %[[K1:.*]] = hip.rocmlir({{.*}}) {{.*}} ins(%[[K0]],
// CHECK: return %[[K1]]

// SMALL-NOT: hip.transpose

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x8xf16>,
                      %w0: tensor<16x8x3x3xf16>, %b0: tensor<16xf16>,
                      %w1: tensor<16x16x3x3xf16>, %b1: tensor<16xf16>)
    -> tensor<1x16x4x8xf16> {
  %e0 = tensor.empty() : tensor<1x16x4x8xf16>
  %c0 = hip.conv(%ctx) ins(%in, %w0, %b0 : tensor<1x8x4x8xf16>,
                                          tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e0 : tensor<1x16x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xf16>
  %e1 = tensor.empty() : tensor<1x16x4x8xf16>
  %c1 = hip.conv(%ctx) ins(%c0, %w1, %b1 : tensor<1x16x4x8xf16>,
                                          tensor<16x16x3x3xf16>, tensor<16xf16>)
      outs(%e1 : tensor<1x16x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xf16>
  return %c1 : tensor<1x16x4x8xf16>
}

// -----

// The tensor between the convs is also a graph output: it stays NCHW.

// CHECK-LABEL: func.func @mlir_conv_{{[0-9]+}}(
// CHECK-NOT: hip.transpose
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: tensor<1x4x8x16xf16>

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x8xf16>,
                      %w0: tensor<16x8x3x3xf16>, %b0: tensor<16xf16>,
                      %w1: tensor<16x16x3x3xf16>, %b1: tensor<16xf16>)
    -> (tensor<1x16x4x8xf16>, tensor<1x16x4x8xf16>) {
  %e0 = tensor.empty() : tensor<1x16x4x8xf16>
  %c0 = hip.conv(%ctx) ins(%in, %w0, %b0 : tensor<1x8x4x8xf16>,
                                          tensor<16x8x3x3xf16>, tensor<16xf16>)
      outs(%e0 : tensor<1x16x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xf16>
  %e1 = tensor.empty() : tensor<1x16x4x8xf16>
  %c1 = hip.conv(%ctx) ins(%c0, %w1, %b1 : tensor<1x16x4x8xf16>,
                                          tensor<16x16x3x3xf16>, tensor<16xf16>)
      outs(%e1 : tensor<1x16x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xf16>
  return %c0, %c1 : tensor<1x16x4x8xf16>, tensor<1x16x4x8xf16>
}

// -----

// 12 channels do not fill 16-byte vectors: the tensor stays NCHW.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: tensor<1x4x8x12xf16>

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x4x8xf16>,
                      %w0: tensor<12x8x3x3xf16>, %b0: tensor<12xf16>,
                      %w1: tensor<16x12x3x3xf16>, %b1: tensor<16xf16>)
    -> tensor<1x16x4x8xf16> {
  %e0 = tensor.empty() : tensor<1x12x4x8xf16>
  %c0 = hip.conv(%ctx) ins(%in, %w0, %b0 : tensor<1x8x4x8xf16>,
                                          tensor<12x8x3x3xf16>, tensor<12xf16>)
      outs(%e0 : tensor<1x12x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x12x4x8xf16>
  %e1 = tensor.empty() : tensor<1x16x4x8xf16>
  %c1 = hip.conv(%ctx) ins(%c0, %w1, %b1 : tensor<1x12x4x8xf16>,
                                          tensor<16x12x3x3xf16>, tensor<16xf16>)
      outs(%e1 : tensor<1x16x4x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xf16>
  return %c1 : tensor<1x16x4x8xf16>
}

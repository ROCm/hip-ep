// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip-rocmlir-channels-last covers 8-bit convolution kernels (hip.quant_conv)
// on a target that runs i8 on matrix cores: the i8 tensor between two of them
// is stored NHWC by its producer and read NHWC by its reader.

// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant \
// RUN:   --hip-fuse-rocmlir-elementwise --hip-fuse-rocmlir-anchor \
// RUN:   --hip-rocmlir-channels-last="min-spatial=16 accel-types=f16,i8" %s \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s
// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant \
// RUN:   --hip-fuse-rocmlir-elementwise --hip-fuse-rocmlir-anchor \
// RUN:   --hip-rocmlir-channels-last="min-spatial=16 accel-types=f16" %s \
// RUN:   | FileCheck %s --check-prefix=NOI8

// NOI8-NOT: hip.transpose

// CHECK-LABEL: func.func @mlir_quant_conv
// CHECK-SAME: tensor<1x16x4x8xi8>
// CHECK-SAME: -> tensor<1x4x8x16xi8>
// CHECK: hip.quant_conv
// CHECK: %[[Q:.*]] = hip.quantize_linear
// CHECK: %[[T:.*]] = hip.transpose({{.*}}) ins(%[[Q]] : tensor<1x16x4x8xi8>)
// CHECK-SAME: {perm = [0, 2, 3, 1]}
// CHECK: return %[[T]] : tensor<1x4x8x16xi8>
// CHECK-LABEL: func.func @mlir_quant_conv
// CHECK-SAME: %[[A:[a-z0-9]+]]: tensor<1x4x8x16xi8>
// CHECK: %[[B:.*]] = hip.transpose({{.*}}) ins(%[[A]] : tensor<1x4x8x16xi8>)
// CHECK-SAME: {perm = [0, 3, 1, 2]}
// CHECK: hip.quant_conv({{.*}}) ins(%[[B]],
// CHECK: hip.transpose({{.*}}) outs({{.*}} : tensor<1x4x8x16xi8>)
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[K0:.*]] = hip.rocmlir({{.*}}) {{.*}} : tensor<1x4x8x16xi8>
// CHECK: %[[K1:.*]] = hip.rocmlir({{.*}}) {{.*}} ins(%[[K0]], {{.*}} : tensor<1x4x8x16xi8>
// CHECK: hip.rocmlir({{.*}}) {{.*}} ins(%[[K1]], {{.*}} : tensor<1x16x4x8xi8>

func.func @main_graph(%ctx: !hip.context, %x: tensor<1x16x4x8xi8>)
    -> tensor<1x16x4x8xi8> {
  %s = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %z = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
  %w = hip.constant {value = dense<1> : tensor<16x16x3x3xi8>} : tensor<16x16x3x3xi8>
  %b = hip.constant {value = dense<3> : tensor<16xi32>} : tensor<16xi32>
  %e0 = tensor.empty() : tensor<1x16x4x8xi8>
  %y0 = hip.qlinear_conv(%ctx) ins(%x, %s, %z, %w, %s, %z, %s, %z, %b :
      tensor<1x16x4x8xi8>, tensor<f32>, tensor<i8>, tensor<16x16x3x3xi8>,
      tensor<f32>, tensor<i8>, tensor<f32>, tensor<i8>, tensor<16xi32>)
      outs(%e0 : tensor<1x16x4x8xi8>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xi8>
  %e1 = tensor.empty() : tensor<1x16x4x8xi8>
  %y1 = hip.qlinear_conv(%ctx) ins(%y0, %s, %z, %w, %s, %z, %s, %z, %b :
      tensor<1x16x4x8xi8>, tensor<f32>, tensor<i8>, tensor<16x16x3x3xi8>,
      tensor<f32>, tensor<i8>, tensor<f32>, tensor<i8>, tensor<16xi32>)
      outs(%e1 : tensor<1x16x4x8xi8>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xi8>
  %e2 = tensor.empty() : tensor<1x16x4x8xi8>
  %y2 = hip.qlinear_conv(%ctx) ins(%y1, %s, %z, %w, %s, %z, %s, %z, %b :
      tensor<1x16x4x8xi8>, tensor<f32>, tensor<i8>, tensor<16x16x3x3xi8>,
      tensor<f32>, tensor<i8>, tensor<f32>, tensor<i8>, tensor<16xi32>)
      outs(%e2 : tensor<1x16x4x8xi8>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x16x4x8xi8>
  return %y2 : tensor<1x16x4x8xi8>
}

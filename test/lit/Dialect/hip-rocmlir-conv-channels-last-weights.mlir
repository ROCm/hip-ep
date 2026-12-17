// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --split-input-file \
// RUN:   --hip-rocmlir-conv-channels-last="min-reduction=18" %s | FileCheck %s
// RUN: hip-mlir-opt --split-input-file \
// RUN:   --hip-rocmlir-conv-channels-last="min-reduction=18" \
// RUN:   --hip-fuse-rocmlir-elementwise %s | FileCheck %s --check-prefix=FUSE

// Constant weights that only the convolution reads are stored K x kh x kw x
// C, element (o, c, y, x) at (o, y, x, c), and read back through a transpose
// to K x C x kh x kw. The original constant is gone.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: tensor<2x2x3x3xf16>}
// CHECK: %[[R:.*]] = hip.max
// CHECK: %[[T:.*]] = hip.transpose(%{{.*}}) ins(%[[R]] : tensor<1x2x3x3xf16>) {{.*}} {perm = [0, 2, 3, 1]}
// CHECK: %[[V:.*]] = hip.transpose(%{{.*}}) ins(%[[T]] : tensor<1x3x3x2xf16>) {{.*}} {perm = [0, 3, 1, 2]}
// CHECK: %[[K:.*]] = hip.constant {{.*}}dense<{{\[\[\[\[}}0.000000e+00, 9.000000e+00], [1.000000e+00, 1.000000e+01], [2.000000e+00, 1.100000e+01]]
// CHECK-SAME: tensor<2x3x3x2xf16>
// CHECK: %[[W:.*]] = hip.transpose(%{{.*}}) ins(%[[K]] : tensor<2x3x3x2xf16>) {{.*}} {perm = [0, 3, 1, 2]}
// CHECK: hip.conv(%{{.*}}) ins(%[[V]], %[[W]] :

// The weight transpose stays outside any module, for the convolution to read
// as a view.
// FUSE-LABEL: func.func @main_graph
// FUSE: %[[K:.*]] = hip.constant {{.*}}tensor<2x3x3x2xf16>
// FUSE: %[[W:.*]] = hip.transpose(%{{.*}}) ins(%[[K]] :
// FUSE: hip.conv(%{{.*}}) ins(%{{.*}}, %[[W]] :
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x2x3x3xf16>)
    -> tensor<1x2x3x3xf16> {
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<f16>} : tensor<f16>
  %w = hip.constant {value = dense<[[[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]],
                                     [[9.0, 10.0, 11.0], [12.0, 13.0, 14.0], [15.0, 16.0, 17.0]]],
                                    [[[18.0, 19.0, 20.0], [21.0, 22.0, 23.0], [24.0, 25.0, 26.0]],
                                     [[27.0, 28.0, 29.0], [30.0, 31.0, 32.0], [33.0, 34.0, 35.0]]]]>
                     : tensor<2x2x3x3xf16>} : tensor<2x2x3x3xf16>
  %re = tensor.empty() : tensor<1x2x3x3xf16>
  %r = hip.max(%ctx) ins(%in, %zero : tensor<1x2x3x3xf16>, tensor<f16>)
      outs(%re : tensor<1x2x3x3xf16>) : tensor<1x2x3x3xf16>
  %e = tensor.empty() : tensor<1x2x3x3xf16>
  %c = hip.conv(%ctx) ins(%r, %w : tensor<1x2x3x3xf16>, tensor<2x2x3x3xf16>)
      outs(%e : tensor<1x2x3x3xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x2x3x3xf16>
  return %c : tensor<1x2x3x3xf16>
}

// -----

// Weights that are not a constant keep their layout; the input still turns.

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.transpose{{.*}}{perm = [0, 2, 3, 1]}
// CHECK: %[[V:.*]] = hip.transpose{{.*}}{perm = [0, 3, 1, 2]}
// CHECK-NOT: hip.transpose
// CHECK: hip.conv(%{{.*}}) ins(%[[V]], %arg2 :
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x2x3x3xf16>,
                      %w: tensor<2x2x3x3xf16>)
    -> (tensor<1x2x3x3xf16>, tensor<2x2x3x3xf16>) {
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<f16>} : tensor<f16>
  %re = tensor.empty() : tensor<1x2x3x3xf16>
  %r = hip.max(%ctx) ins(%in, %zero : tensor<1x2x3x3xf16>, tensor<f16>)
      outs(%re : tensor<1x2x3x3xf16>) : tensor<1x2x3x3xf16>
  %e = tensor.empty() : tensor<1x2x3x3xf16>
  %c = hip.conv(%ctx) ins(%r, %w : tensor<1x2x3x3xf16>, tensor<2x2x3x3xf16>)
      outs(%e : tensor<1x2x3x3xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x2x3x3xf16>
  return %c, %w : tensor<1x2x3x3xf16>, tensor<2x2x3x3xf16>
}

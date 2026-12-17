// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-conv-channels-last %s \
// RUN:   | FileCheck %s
// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-conv-channels-last \
// RUN:   --hip-fuse-rocmlir-elementwise %s | FileCheck %s --check-prefix=FUSE

// A 3x3 convolution over 512 channels of a 7x7 image reads its input through
// a transpose to NHWC and back. After the elementwise grouping, the module
// of the producer's activation stores the NHWC transpose, and the transpose
// back stays outside for the convolution to read as its input view.

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[R:.*]] = hip.max
// CHECK: %[[T:.*]] = hip.transpose(%{{.*}}) ins(%[[R]] : tensor<1x512x7x7xf16>) outs(%{{.*}} : tensor<1x7x7x512xf16>) {perm = [0, 2, 3, 1]}
// CHECK: %[[V:.*]] = hip.transpose(%{{.*}}) ins(%[[T]] : tensor<1x7x7x512xf16>) outs(%{{.*}} : tensor<1x512x7x7xf16>) {perm = [0, 3, 1, 2]}
// CHECK: hip.conv(%{{.*}}) ins(%[[V]], %{{.*}} :

// FUSE-LABEL: func.func @main_graph
// FUSE: %[[M:.*]] = hip.rocmlir_elementwise
// FUSE-SAME: -> tensor<1x7x7x512xf16>
// FUSE: hip.max
// FUSE: hip.transpose
// FUSE-SAME: {perm = [0, 2, 3, 1]}
// FUSE: hip.yield
// FUSE: %[[V:.*]] = hip.transpose(%{{.*}}) ins(%[[M]] : tensor<1x7x7x512xf16>)
// FUSE-SAME: {perm = [0, 3, 1, 2]}
// FUSE: hip.conv(%{{.*}}) ins(%[[V]], %{{.*}} :
func.func @main_graph(%ctx: !hip.context, %in: tensor<1x512x7x7xf16>,
                      %w: tensor<512x512x3x3xf16>) -> tensor<1x512x7x7xf16> {
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<f16>} : tensor<f16>
  %re = tensor.empty() : tensor<1x512x7x7xf16>
  %r = hip.max(%ctx) ins(%in, %zero : tensor<1x512x7x7xf16>, tensor<f16>)
      outs(%re : tensor<1x512x7x7xf16>) : tensor<1x512x7x7xf16>
  %e = tensor.empty() : tensor<1x512x7x7xf16>
  %c = hip.conv(%ctx) ins(%r, %w : tensor<1x512x7x7xf16>,
                                   tensor<512x512x3x3xf16>)
      outs(%e : tensor<1x512x7x7xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x512x7x7xf16>
  return %c : tensor<1x512x7x7xf16>
}

// -----

// Left alone: a 1x1 convolution, a reduction under 4608 (256 channels), an
// image of more than 196 output pixels, and an input with a second reader.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.transpose
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %a: tensor<1x512x7x7xf16>,
                      %w1: tensor<512x512x1x1xf16>,
                      %b: tensor<1x256x7x7xf16>,
                      %w2: tensor<256x256x3x3xf16>,
                      %c: tensor<1x512x28x28xf16>,
                      %w3: tensor<512x512x3x3xf16>,
                      %w4: tensor<512x512x3x3xf16>)
    -> (tensor<1x512x7x7xf16>, tensor<1x256x7x7xf16>, tensor<1x512x28x28xf16>,
        tensor<1x512x7x7xf16>, tensor<1x512x7x7xf16>) {
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<f16>} : tensor<f16>
  %ae = tensor.empty() : tensor<1x512x7x7xf16>
  %ra = hip.max(%ctx) ins(%a, %zero : tensor<1x512x7x7xf16>, tensor<f16>)
      outs(%ae : tensor<1x512x7x7xf16>) : tensor<1x512x7x7xf16>
  %e1 = tensor.empty() : tensor<1x512x7x7xf16>
  %c1 = hip.conv(%ctx) ins(%ra, %w1 : tensor<1x512x7x7xf16>,
                                     tensor<512x512x1x1xf16>)
      outs(%e1 : tensor<1x512x7x7xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1],
       pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x512x7x7xf16>
  %be = tensor.empty() : tensor<1x256x7x7xf16>
  %rb = hip.max(%ctx) ins(%b, %zero : tensor<1x256x7x7xf16>, tensor<f16>)
      outs(%be : tensor<1x256x7x7xf16>) : tensor<1x256x7x7xf16>
  %e2 = tensor.empty() : tensor<1x256x7x7xf16>
  %c2 = hip.conv(%ctx) ins(%rb, %w2 : tensor<1x256x7x7xf16>,
                                     tensor<256x256x3x3xf16>)
      outs(%e2 : tensor<1x256x7x7xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x256x7x7xf16>
  %ce = tensor.empty() : tensor<1x512x28x28xf16>
  %rc = hip.max(%ctx) ins(%c, %zero : tensor<1x512x28x28xf16>, tensor<f16>)
      outs(%ce : tensor<1x512x28x28xf16>) : tensor<1x512x28x28xf16>
  %e3 = tensor.empty() : tensor<1x512x28x28xf16>
  %c3 = hip.conv(%ctx) ins(%rc, %w3 : tensor<1x512x28x28xf16>,
                                     tensor<512x512x3x3xf16>)
      outs(%e3 : tensor<1x512x28x28xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x512x28x28xf16>
  %e4 = tensor.empty() : tensor<1x512x7x7xf16>
  %c4 = hip.conv(%ctx) ins(%ra, %w4 : tensor<1x512x7x7xf16>,
                                     tensor<512x512x3x3xf16>)
      outs(%e4 : tensor<1x512x7x7xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x512x7x7xf16>
  return %c1, %c2, %c3, %c4, %ra : tensor<1x512x7x7xf16>, tensor<1x256x7x7xf16>,
      tensor<1x512x28x28xf16>, tensor<1x512x7x7xf16>, tensor<1x512x7x7xf16>
}

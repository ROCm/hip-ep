// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip-merge-parallel-convs replaces convolutions that read one input with one
// geometry by one convolution with the filters stacked on the output-channel
// axis and a channel slice for each, when the result of each goes to one
// anchor. The FUSE run checks that the rocMLIR fusion reads the slices
// inside the kernels of their readers.

// RUN: hip-mlir-opt --split-input-file --hip-merge-parallel-convs %s | FileCheck %s
// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-fusion %s \
// RUN:   | FileCheck %s --check-prefix=FUSE

// Two 1x1 convolutions with the same Relu, read by a 3x3 and a 5x5
// convolution. The second has no bias and gets zeros. The filters and the
// biases are stacked in program order.

// CHECK-LABEL: func.func @main_graph
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x2x8x8xf32>, %[[WC:.*]]: tensor<4x2x3x3xf32>, %[[WD:.*]]: tensor<4x1x5x5xf32>)
// CHECK: %[[W:.*]] = hip.constant {value = dense<{{\[\[\[\[}}1.000000e+00]], {{\[\[}}2.000000e+00]]], {{\[\[\[}}3.000000e+00]], {{\[\[}}4.000000e+00]]], {{\[\[\[}}5.000000e+00]], {{\[\[}}6.000000e+00]]]]> : tensor<3x2x1x1xf32>}
// CHECK: %[[B:.*]] = hip.constant {value = dense<[1.000000e-01, 2.000000e-01, 0.000000e+00]> : tensor<3xf32>}
// CHECK: %[[M:.*]] = hip.conv(%[[CTX]]) ins(%[[X]], %[[W]], %[[B]] : tensor<1x2x8x8xf32>, tensor<3x2x1x1xf32>, tensor<3xf32>) outs(%{{.*}} : tensor<1x3x8x8xf32>)
// CHECK-SAME: kernel_shape = [1, 1]
// CHECK: %[[R:.*]] = hip.max(%[[CTX]]) ins(%[[M]], %{{.*}} : tensor<1x3x8x8xf32>, tensor<f32>) outs(%{{.*}} : tensor<1x3x8x8xf32>)
// CHECK: %[[RA:.*]] = tensor.extract_slice %[[R]][0, 0, 0, 0] [1, 2, 8, 8] [1, 1, 1, 1] : tensor<1x3x8x8xf32> to tensor<1x2x8x8xf32>
// CHECK: %[[RB:.*]] = tensor.extract_slice %[[R]][0, 2, 0, 0] [1, 1, 8, 8] [1, 1, 1, 1] : tensor<1x3x8x8xf32> to tensor<1x1x8x8xf32>
// CHECK-NOT: kernel_shape = [1, 1]
// CHECK: hip.conv(%[[CTX]]) ins(%[[RA]], %[[WC]] :
// CHECK: hip.conv(%[[CTX]]) ins(%[[RB]], %[[WD]] :

// FUSE-LABEL: func.func @main_graph
// FUSE-NOT: tensor.extract_slice
// FUSE: hip.rocmlir({{.*}}) @mlir_conv_max_{{[0-9]+}}
// FUSE-NOT: @mlir_conv_max_
// FUSE-DAG: hip.rocmlir({{.*}}) @mlir_extract_slice_conv_{{[0-9]+}}
// FUSE-DAG: hip.rocmlir({{.*}}) @mlir_extract_slice_conv_{{[0-9]+}}
// FUSE: return

func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x8x8xf32>,
                      %wc: tensor<4x2x3x3xf32>, %wd: tensor<4x1x5x5xf32>)
    -> (tensor<1x4x8x8xf32>, tensor<1x4x8x8xf32>) {
  %wa = hip.constant {value = dense<[[[[1.0]], [[2.0]]], [[[3.0]], [[4.0]]]]> : tensor<2x2x1x1xf32>} : tensor<2x2x1x1xf32>
  %ba = hip.constant {value = dense<[0.1, 0.2]> : tensor<2xf32>} : tensor<2xf32>
  %wb = hip.constant {value = dense<[[[[5.0]], [[6.0]]]]> : tensor<1x2x1x1xf32>} : tensor<1x2x1x1xf32>
  %zero = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %ea = tensor.empty() : tensor<1x2x8x8xf32>
  %a = hip.conv(%ctx) ins(%x, %wa, %ba : tensor<1x2x8x8xf32>, tensor<2x2x1x1xf32>, tensor<2xf32>)
      outs(%ea : tensor<1x2x8x8xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x8x8xf32>
  %era = tensor.empty() : tensor<1x2x8x8xf32>
  %ra = hip.max(%ctx) ins(%a, %zero : tensor<1x2x8x8xf32>, tensor<f32>) outs(%era : tensor<1x2x8x8xf32>) : tensor<1x2x8x8xf32>
  %eb = tensor.empty() : tensor<1x1x8x8xf32>
  %b = hip.conv(%ctx) ins(%x, %wb : tensor<1x2x8x8xf32>, tensor<1x2x1x1xf32>)
      outs(%eb : tensor<1x1x8x8xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x8x8xf32>
  %zero2 = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %erb = tensor.empty() : tensor<1x1x8x8xf32>
  %rb = hip.max(%ctx) ins(%b, %zero2 : tensor<1x1x8x8xf32>, tensor<f32>) outs(%erb : tensor<1x1x8x8xf32>) : tensor<1x1x8x8xf32>
  %ec = tensor.empty() : tensor<1x4x8x8xf32>
  %c = hip.conv(%ctx) ins(%ra, %wc : tensor<1x2x8x8xf32>, tensor<4x2x3x3xf32>)
      outs(%ec : tensor<1x4x8x8xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x4x8x8xf32>
  %ed = tensor.empty() : tensor<1x4x8x8xf32>
  %d = hip.conv(%ctx) ins(%rb, %wd : tensor<1x1x8x8xf32>, tensor<4x1x5x5xf32>)
      outs(%ed : tensor<1x4x8x8xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [5, 5], pads = [2, 2, 2, 2], strides = [1, 1]} : tensor<1x4x8x8xf32>
  return %c, %d : tensor<1x4x8x8xf32>, tensor<1x4x8x8xf32>
}

// -----

// Three convolutions on one input. The result of the third is a graph
// output: a slice of it would be a copy, so it keeps its own convolution and
// the other two are merged. f16 filters are stacked as well, a splat filter
// written out, and the first convolution, which has no bias, gets zeros.

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[W:.*]] = hip.constant {value = dense<{{\[\[\[\[}}1.000000e+00]], {{\[\[}}1.000000e+00]]], {{\[\[\[}}1.000000e+00]], {{\[\[}}1.000000e+00]]], {{\[\[\[}}5.000000e+00]], {{\[\[}}6.000000e+00]]]]> : tensor<3x2x1x1xf16>}
// CHECK: %[[B:.*]] = hip.constant {value = dense<[0.000000e+00, 0.000000e+00, 2.500000e+00]> : tensor<3xf16>}
// CHECK: %[[M:.*]] = hip.conv(%{{.*}}) ins(%{{.*}}, %[[W]], %[[B]] : tensor<1x2x8x8xf16>, tensor<3x2x1x1xf16>, tensor<3xf16>) outs(%{{.*}} : tensor<1x3x8x8xf16>)
// CHECK-DAG: tensor.extract_slice %[[M]][0, 0, 0, 0] [1, 2, 8, 8] [1, 1, 1, 1]
// CHECK-DAG: tensor.extract_slice %[[M]][0, 2, 0, 0] [1, 1, 8, 8] [1, 1, 1, 1]
// CHECK: %[[P:.*]] = hip.conv(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x2x8x8xf16>, tensor<5x2x1x1xf16>) outs(%{{.*}} : tensor<1x5x8x8xf16>)
// CHECK: return %{{.*}}, %{{.*}}, %[[P]]

func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x8x8xf16>,
                      %wc: tensor<4x2x3x3xf16>, %wd: tensor<4x1x3x3xf16>)
    -> (tensor<1x4x8x8xf16>, tensor<1x4x8x8xf16>, tensor<1x5x8x8xf16>) {
  %wa = hip.constant {value = dense<1.0> : tensor<2x2x1x1xf16>} : tensor<2x2x1x1xf16>
  %wb = hip.constant {value = dense<[[[[5.0]], [[6.0]]]]> : tensor<1x2x1x1xf16>} : tensor<1x2x1x1xf16>
  %wp = hip.constant {value = dense<2.0> : tensor<5x2x1x1xf16>} : tensor<5x2x1x1xf16>
  %ea = tensor.empty() : tensor<1x2x8x8xf16>
  %a = hip.conv(%ctx) ins(%x, %wa : tensor<1x2x8x8xf16>, tensor<2x2x1x1xf16>)
      outs(%ea : tensor<1x2x8x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x8x8xf16>
  %bb = hip.constant {value = dense<[2.5]> : tensor<1xf16>} : tensor<1xf16>
  %eb = tensor.empty() : tensor<1x1x8x8xf16>
  %b = hip.conv(%ctx) ins(%x, %wb, %bb : tensor<1x2x8x8xf16>, tensor<1x2x1x1xf16>, tensor<1xf16>)
      outs(%eb : tensor<1x1x8x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x8x8xf16>
  %ep = tensor.empty() : tensor<1x5x8x8xf16>
  %p = hip.conv(%ctx) ins(%x, %wp : tensor<1x2x8x8xf16>, tensor<5x2x1x1xf16>)
      outs(%ep : tensor<1x5x8x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x5x8x8xf16>
  %ec = tensor.empty() : tensor<1x4x8x8xf16>
  %c = hip.conv(%ctx) ins(%a, %wc : tensor<1x2x8x8xf16>, tensor<4x2x3x3xf16>)
      outs(%ec : tensor<1x4x8x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x4x8x8xf16>
  %ed = tensor.empty() : tensor<1x4x8x8xf16>
  %d = hip.conv(%ctx) ins(%b, %wd : tensor<1x1x8x8xf16>, tensor<4x1x3x3xf16>)
      outs(%ed : tensor<1x4x8x8xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x4x8x8xf16>
  return %c, %d, %p : tensor<1x4x8x8xf16>, tensor<1x4x8x8xf16>, tensor<1x5x8x8xf16>
}

// -----

// Different strides: not the same geometry.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: tensor.extract_slice
// CHECK: kernel_shape = [1, 1]{{.*}}strides = [1, 1]
// CHECK: kernel_shape = [1, 1]{{.*}}strides = [2, 2]

func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x8x8xf32>,
                      %wc: tensor<4x2x3x3xf32>, %wd: tensor<4x1x3x3xf32>)
    -> (tensor<1x4x8x8xf32>, tensor<1x4x4x4xf32>) {
  %wa = hip.constant {value = dense<1.0> : tensor<2x2x1x1xf32>} : tensor<2x2x1x1xf32>
  %wb = hip.constant {value = dense<2.0> : tensor<1x2x1x1xf32>} : tensor<1x2x1x1xf32>
  %ea = tensor.empty() : tensor<1x2x8x8xf32>
  %a = hip.conv(%ctx) ins(%x, %wa : tensor<1x2x8x8xf32>, tensor<2x2x1x1xf32>)
      outs(%ea : tensor<1x2x8x8xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x8x8xf32>
  %eb = tensor.empty() : tensor<1x1x4x4xf32>
  %b = hip.conv(%ctx) ins(%x, %wb : tensor<1x2x8x8xf32>, tensor<1x2x1x1xf32>)
      outs(%eb : tensor<1x1x4x4xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [2, 2]} : tensor<1x1x4x4xf32>
  %ec = tensor.empty() : tensor<1x4x8x8xf32>
  %c = hip.conv(%ctx) ins(%a, %wc : tensor<1x2x8x8xf32>, tensor<4x2x3x3xf32>)
      outs(%ec : tensor<1x4x8x8xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x4x8x8xf32>
  %ed = tensor.empty() : tensor<1x4x4x4xf32>
  %d = hip.conv(%ctx) ins(%b, %wd : tensor<1x1x4x4xf32>, tensor<4x1x3x3xf32>)
      outs(%ed : tensor<1x4x4x4xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x4x4x4xf32>
  return %c, %d : tensor<1x4x8x8xf32>, tensor<1x4x4x4xf32>
}

// -----

// Different epilogues: a LeakyRelu with another slope is not the same op, and
// one merged convolution could carry only one of them.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: tensor.extract_slice
// CHECK: hip.leaky_relu
// CHECK: hip.leaky_relu

func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x8x8xf32>,
                      %wc: tensor<4x2x3x3xf32>, %wd: tensor<4x1x3x3xf32>)
    -> (tensor<1x4x8x8xf32>, tensor<1x4x8x8xf32>) {
  %wa = hip.constant {value = dense<1.0> : tensor<2x2x1x1xf32>} : tensor<2x2x1x1xf32>
  %wb = hip.constant {value = dense<2.0> : tensor<1x2x1x1xf32>} : tensor<1x2x1x1xf32>
  %ea = tensor.empty() : tensor<1x2x8x8xf32>
  %a = hip.conv(%ctx) ins(%x, %wa : tensor<1x2x8x8xf32>, tensor<2x2x1x1xf32>)
      outs(%ea : tensor<1x2x8x8xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x8x8xf32>
  %era = tensor.empty() : tensor<1x2x8x8xf32>
  %ra = hip.leaky_relu(%ctx) ins(%a : tensor<1x2x8x8xf32>) outs(%era : tensor<1x2x8x8xf32>) {alpha = 1.000000e-01 : f64} : tensor<1x2x8x8xf32>
  %eb = tensor.empty() : tensor<1x1x8x8xf32>
  %b = hip.conv(%ctx) ins(%x, %wb : tensor<1x2x8x8xf32>, tensor<1x2x1x1xf32>)
      outs(%eb : tensor<1x1x8x8xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x8x8xf32>
  %erb = tensor.empty() : tensor<1x1x8x8xf32>
  %rb = hip.leaky_relu(%ctx) ins(%b : tensor<1x1x8x8xf32>) outs(%erb : tensor<1x1x8x8xf32>) {alpha = 2.000000e-01 : f64} : tensor<1x1x8x8xf32>
  %ec = tensor.empty() : tensor<1x4x8x8xf32>
  %c = hip.conv(%ctx) ins(%ra, %wc : tensor<1x2x8x8xf32>, tensor<4x2x3x3xf32>)
      outs(%ec : tensor<1x4x8x8xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x4x8x8xf32>
  %ed = tensor.empty() : tensor<1x4x8x8xf32>
  %d = hip.conv(%ctx) ins(%rb, %wd : tensor<1x1x8x8xf32>, tensor<4x1x3x3xf32>)
      outs(%ed : tensor<1x4x8x8xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x4x8x8xf32>
  return %c, %d : tensor<1x4x8x8xf32>, tensor<1x4x8x8xf32>
}

// -----

// The same LeakyRelu on both, and one result reaches its reader through a
// reshape, a view the reading matmul absorbs: merged.

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[M:.*]] = hip.conv(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x2x8x8xf32>, tensor<3x2x1x1xf32>) outs(%{{.*}} : tensor<1x3x8x8xf32>)
// CHECK: %[[R:.*]] = hip.leaky_relu(%{{.*}}) ins(%[[M]] : tensor<1x3x8x8xf32>) outs(%{{.*}} : tensor<1x3x8x8xf32>) {alpha = 1.000000e-01 : f64}
// CHECK-NOT: hip.leaky_relu
// CHECK-DAG: %[[RA:.*]] = tensor.extract_slice %[[R]][0, 0, 0, 0] [1, 2, 8, 8] [1, 1, 1, 1]
// CHECK-DAG: %[[RB:.*]] = tensor.extract_slice %[[R]][0, 2, 0, 0] [1, 1, 8, 8] [1, 1, 1, 1]
// CHECK-DAG: hip.conv(%{{.*}}) ins(%[[RA]],
// CHECK-DAG: tensor.collapse_shape %[[RB]]

func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x8x8xf32>,
                      %wc: tensor<4x2x3x3xf32>, %wm: tensor<8x4xf32>)
    -> (tensor<1x4x8x8xf32>, tensor<1x8x4xf32>) {
  %wa = hip.constant {value = dense<1.0> : tensor<2x2x1x1xf32>} : tensor<2x2x1x1xf32>
  %wb = hip.constant {value = dense<2.0> : tensor<1x2x1x1xf32>} : tensor<1x2x1x1xf32>
  %ea = tensor.empty() : tensor<1x2x8x8xf32>
  %a = hip.conv(%ctx) ins(%x, %wa : tensor<1x2x8x8xf32>, tensor<2x2x1x1xf32>)
      outs(%ea : tensor<1x2x8x8xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x8x8xf32>
  %era = tensor.empty() : tensor<1x2x8x8xf32>
  %ra = hip.leaky_relu(%ctx) ins(%a : tensor<1x2x8x8xf32>) outs(%era : tensor<1x2x8x8xf32>) {alpha = 1.000000e-01 : f64} : tensor<1x2x8x8xf32>
  %eb = tensor.empty() : tensor<1x1x8x8xf32>
  %b = hip.conv(%ctx) ins(%x, %wb : tensor<1x2x8x8xf32>, tensor<1x2x1x1xf32>)
      outs(%eb : tensor<1x1x8x8xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x8x8xf32>
  %erb = tensor.empty() : tensor<1x1x8x8xf32>
  %rb = hip.leaky_relu(%ctx) ins(%b : tensor<1x1x8x8xf32>) outs(%erb : tensor<1x1x8x8xf32>) {alpha = 1.000000e-01 : f64} : tensor<1x1x8x8xf32>
  %ec = tensor.empty() : tensor<1x4x8x8xf32>
  %c = hip.conv(%ctx) ins(%ra, %wc : tensor<1x2x8x8xf32>, tensor<4x2x3x3xf32>)
      outs(%ec : tensor<1x4x8x8xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x4x8x8xf32>
  %v = tensor.collapse_shape %rb [[0], [1, 2], [3]] : tensor<1x1x8x8xf32> into tensor<1x8x8xf32>
  %em = tensor.empty() : tensor<1x8x4xf32>
  %m = hip.matmul(%ctx) ins(%v, %wm : tensor<1x8x8xf32>, tensor<8x4xf32>)
      outs(%em : tensor<1x8x4xf32>) : tensor<1x8x4xf32>
  return %c, %m : tensor<1x4x8x8xf32>, tensor<1x8x4xf32>
}

// -----

// Both results go to an Add, which is not an anchor: the slices would be
// copies, so nothing is merged.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: tensor.extract_slice
// CHECK: hip.conv
// CHECK: hip.conv
// CHECK: hip.add

func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x8x8xf32>)
    -> tensor<1x2x8x8xf32> {
  %wa = hip.constant {value = dense<1.0> : tensor<2x2x1x1xf32>} : tensor<2x2x1x1xf32>
  %wb = hip.constant {value = dense<2.0> : tensor<2x2x1x1xf32>} : tensor<2x2x1x1xf32>
  %ea = tensor.empty() : tensor<1x2x8x8xf32>
  %a = hip.conv(%ctx) ins(%x, %wa : tensor<1x2x8x8xf32>, tensor<2x2x1x1xf32>)
      outs(%ea : tensor<1x2x8x8xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x8x8xf32>
  %eb = tensor.empty() : tensor<1x2x8x8xf32>
  %b = hip.conv(%ctx) ins(%x, %wb : tensor<1x2x8x8xf32>, tensor<2x2x1x1xf32>)
      outs(%eb : tensor<1x2x8x8xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x8x8xf32>
  %es = tensor.empty() : tensor<1x2x8x8xf32>
  %s = hip.add(%ctx) ins(%a, %b : tensor<1x2x8x8xf32>, tensor<1x2x8x8xf32>) outs(%es : tensor<1x2x8x8xf32>) -> tensor<1x2x8x8xf32>
  return %s : tensor<1x2x8x8xf32>
}

// -----

// A filter that is not a constant cannot be stacked.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: tensor.extract_slice
// CHECK: hip.conv
// CHECK: hip.conv

func.func @main_graph(%ctx: !hip.context, %x: tensor<1x2x8x8xf32>,
                      %wa: tensor<2x2x1x1xf32>,
                      %wc: tensor<4x2x3x3xf32>, %wd: tensor<4x1x3x3xf32>)
    -> (tensor<1x4x8x8xf32>, tensor<1x4x8x8xf32>) {
  %wb = hip.constant {value = dense<2.0> : tensor<1x2x1x1xf32>} : tensor<1x2x1x1xf32>
  %ea = tensor.empty() : tensor<1x2x8x8xf32>
  %a = hip.conv(%ctx) ins(%x, %wa : tensor<1x2x8x8xf32>, tensor<2x2x1x1xf32>)
      outs(%ea : tensor<1x2x8x8xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x8x8xf32>
  %eb = tensor.empty() : tensor<1x1x8x8xf32>
  %b = hip.conv(%ctx) ins(%x, %wb : tensor<1x2x8x8xf32>, tensor<1x2x1x1xf32>)
      outs(%eb : tensor<1x1x8x8xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x8x8xf32>
  %ec = tensor.empty() : tensor<1x4x8x8xf32>
  %c = hip.conv(%ctx) ins(%a, %wc : tensor<1x2x8x8xf32>, tensor<4x2x3x3xf32>)
      outs(%ec : tensor<1x4x8x8xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x4x8x8xf32>
  %ed = tensor.empty() : tensor<1x4x8x8xf32>
  %d = hip.conv(%ctx) ins(%b, %wd : tensor<1x1x8x8xf32>, tensor<4x1x3x3xf32>)
      outs(%ed : tensor<1x4x8x8xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x4x8x8xf32>
  return %c, %d : tensor<1x4x8x8xf32>, tensor<1x4x8x8xf32>
}

// -----

// Outside main_graph nothing is merged: no kernel would read the slices.

// CHECK-LABEL: func.func @helper
// CHECK-NOT: tensor.extract_slice
// CHECK: hip.conv
// CHECK: hip.conv

func.func @helper(%ctx: !hip.context, %x: tensor<1x2x8x8xf32>,
                  %wc: tensor<4x2x3x3xf32>, %wd: tensor<4x1x3x3xf32>)
    -> (tensor<1x4x8x8xf32>, tensor<1x4x8x8xf32>) {
  %wa = hip.constant {value = dense<1.0> : tensor<2x2x1x1xf32>} : tensor<2x2x1x1xf32>
  %wb = hip.constant {value = dense<2.0> : tensor<1x2x1x1xf32>} : tensor<1x2x1x1xf32>
  %ea = tensor.empty() : tensor<1x2x8x8xf32>
  %a = hip.conv(%ctx) ins(%x, %wa : tensor<1x2x8x8xf32>, tensor<2x2x1x1xf32>)
      outs(%ea : tensor<1x2x8x8xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x2x8x8xf32>
  %eb = tensor.empty() : tensor<1x1x8x8xf32>
  %b = hip.conv(%ctx) ins(%x, %wb : tensor<1x2x8x8xf32>, tensor<1x2x1x1xf32>)
      outs(%eb : tensor<1x1x8x8xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x1x8x8xf32>
  %ec = tensor.empty() : tensor<1x4x8x8xf32>
  %c = hip.conv(%ctx) ins(%a, %wc : tensor<1x2x8x8xf32>, tensor<4x2x3x3xf32>)
      outs(%ec : tensor<1x4x8x8xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x4x8x8xf32>
  %ed = tensor.empty() : tensor<1x4x8x8xf32>
  %d = hip.conv(%ctx) ins(%b, %wd : tensor<1x1x8x8xf32>, tensor<4x1x3x3xf32>)
      outs(%ed : tensor<1x4x8x8xf32>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x4x8x8xf32>
  return %c, %d : tensor<1x4x8x8xf32>, tensor<1x4x8x8xf32>
}

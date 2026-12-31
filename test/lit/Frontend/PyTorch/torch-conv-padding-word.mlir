// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A convolution whose padding is "valid" or "same" is one hip.conv. "same" pads
// dilation * (kernel - 1) in total, with the odd element at the end.

// EfficientNet-B0 stem: "valid" with stride 2, after a separate pad.
// CHECK-LABEL: func.func @efficientnet_valid_stride2(
// CHECK: hip.conv({{.*}} : tensor<1x3x225x225xf32>, tensor<32x3x3x3xf32>) outs({{.*}} : tensor<1x32x112x112xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], pads = [0, 0, 0, 0], strides = [2, 2]}
// CHECK-NOT: torch.
func.func @efficientnet_valid_stride2(%arg0: !torch.vtensor<[1,3,224,224],f32>) -> !torch.vtensor<[1,32,112,112],f32> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int0_0 = torch.constant.int 0
  %int1_1 = torch.constant.int 1
  %0 = torch.prim.ListConstruct %int0, %int1, %int0_0, %int1_1 : (!torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %str = torch.constant.str "constant"
  %float0.000000e00 = torch.constant.float 0.000000e+00
  %1 = torch.aten.pad %arg0, %0, %str, %float0.000000e00 : !torch.vtensor<[1,3,224,224],f32>, !torch.list<int>, !torch.str, !torch.float -> !torch.vtensor<[1,3,225,225],f32>
  %2 = torch.vtensor.literal(dense<5.000000e-01> : tensor<32x3x3x3xf32>) : !torch.vtensor<[32,3,3,3],f32>
  %none = torch.constant.none
  %int2 = torch.constant.int 2
  %int2_2 = torch.constant.int 2
  %3 = torch.prim.ListConstruct %int2, %int2_2 : (!torch.int, !torch.int) -> !torch.list<int>
  %str_3 = torch.constant.str "valid"
  %int1_4 = torch.constant.int 1
  %int1_5 = torch.constant.int 1
  %4 = torch.prim.ListConstruct %int1_4, %int1_5 : (!torch.int, !torch.int) -> !torch.list<int>
  %int1_6 = torch.constant.int 1
  %5 = torch.aten.conv2d.padding %1, %2, %none, %3, %str_3, %4, %int1_6 : !torch.vtensor<[1,3,225,225],f32>, !torch.vtensor<[32,3,3,3],f32>, !torch.none, !torch.list<int>, !torch.str, !torch.list<int>, !torch.int -> !torch.vtensor<[1,32,112,112],f32>
  return %5 : !torch.vtensor<[1,32,112,112],f32>
}

// -----

// CHECK-LABEL: func.func @efficientnet_same_depthwise_3x3(
// CHECK-NOT: hip.pad
// CHECK: hip.conv({{.*}}) {dilations = [1, 1], group = 32 : i64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x32x112x112xf32>
// CHECK-NOT: torch.
func.func @efficientnet_same_depthwise_3x3(%11: !torch.vtensor<[1,32,112,112],f32>) -> !torch.vtensor<[1,32,112,112],f32> {
  %12 = torch.vtensor.literal(dense<5.000000e-01> : tensor<32x1x3x3xf32>) : !torch.vtensor<[32,1,3,3],f32>
  %none_7 = torch.constant.none
  %int1_8 = torch.constant.int 1
  %int1_9 = torch.constant.int 1
  %13 = torch.prim.ListConstruct %int1_8, %int1_9 : (!torch.int, !torch.int) -> !torch.list<int>
  %str_10 = torch.constant.str "same"
  %int1_11 = torch.constant.int 1
  %int1_12 = torch.constant.int 1
  %14 = torch.prim.ListConstruct %int1_11, %int1_12 : (!torch.int, !torch.int) -> !torch.list<int>
  %int32 = torch.constant.int 32
  %15 = torch.aten.conv2d.padding %11, %12, %none_7, %13, %str_10, %14, %int32 : !torch.vtensor<[1,32,112,112],f32>, !torch.vtensor<[32,1,3,3],f32>, !torch.none, !torch.list<int>, !torch.str, !torch.list<int>, !torch.int -> !torch.vtensor<[1,32,112,112],f32>
  return %15 : !torch.vtensor<[1,32,112,112],f32>
}

// -----

// CHECK-LABEL: func.func @efficientnet_same_1x1_bias(
// CHECK: hip.conv({{.*}} : tensor<1x32x1x1xf32>, tensor<8x32x1x1xf32>, tensor<8xf32>) outs({{.*}}) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x8x1x1xf32>
// CHECK-NOT: torch.
func.func @efficientnet_same_1x1_bias(%23: !torch.vtensor<[1,32,1,1],f32>) -> !torch.vtensor<[1,8,1,1],f32> {
  %24 = torch.vtensor.literal(dense<5.000000e-01> : tensor<8x32x1x1xf32>) : !torch.vtensor<[8,32,1,1],f32>
  %25 = torch.vtensor.literal(dense<5.000000e-01> : tensor<8xf32>) : !torch.vtensor<[8],f32>
  %int1_17 = torch.constant.int 1
  %int1_18 = torch.constant.int 1
  %26 = torch.prim.ListConstruct %int1_17, %int1_18 : (!torch.int, !torch.int) -> !torch.list<int>
  %str_19 = torch.constant.str "same"
  %int1_20 = torch.constant.int 1
  %int1_21 = torch.constant.int 1
  %27 = torch.prim.ListConstruct %int1_20, %int1_21 : (!torch.int, !torch.int) -> !torch.list<int>
  %int1_22 = torch.constant.int 1
  %28 = torch.aten.conv2d.padding %23, %24, %25, %26, %str_19, %27, %int1_22 : !torch.vtensor<[1,32,1,1],f32>, !torch.vtensor<[8,32,1,1],f32>, !torch.vtensor<[8],f32>, !torch.list<int>, !torch.str, !torch.list<int>, !torch.int -> !torch.vtensor<[1,8,1,1],f32>
  return %28 : !torch.vtensor<[1,8,1,1],f32>
}

// -----

// CHECK-LABEL: func.func @efficientnet_same_depthwise_5x5(
// CHECK: hip.conv({{.*}}) {dilations = [1, 1], group = 240 : i64, kernel_shape = [5, 5], pads = [2, 2, 2, 2], strides = [1, 1]} : tensor<1x240x28x28xf32>
// CHECK-NOT: torch.
func.func @efficientnet_same_depthwise_5x5(%193: !torch.vtensor<[1,240,28,28],f32>) -> !torch.vtensor<[1,240,28,28],f32> {
  %194 = torch.vtensor.literal(dense<5.000000e-01> : tensor<240x1x5x5xf32>) : !torch.vtensor<[240,1,5,5],f32>
  %none_181 = torch.constant.none
  %int1_182 = torch.constant.int 1
  %int1_183 = torch.constant.int 1
  %195 = torch.prim.ListConstruct %int1_182, %int1_183 : (!torch.int, !torch.int) -> !torch.list<int>
  %str_184 = torch.constant.str "same"
  %int1_185 = torch.constant.int 1
  %int1_186 = torch.constant.int 1
  %196 = torch.prim.ListConstruct %int1_185, %int1_186 : (!torch.int, !torch.int) -> !torch.list<int>
  %int240 = torch.constant.int 240
  %197 = torch.aten.conv2d.padding %193, %194, %none_181, %195, %str_184, %196, %int240 : !torch.vtensor<[1,240,28,28],f32>, !torch.vtensor<[240,1,5,5],f32>, !torch.none, !torch.list<int>, !torch.str, !torch.list<int>, !torch.int -> !torch.vtensor<[1,240,28,28],f32>
  return %197 : !torch.vtensor<[1,240,28,28],f32>
}

// -----

// ConvMixer-768/32.
// CHECK-LABEL: func.func @convmixer_same_depthwise_7x7(
// CHECK: hip.conv({{.*}}) {dilations = [1, 1], group = 768 : i64, kernel_shape = [7, 7], pads = [3, 3, 3, 3], strides = [1, 1]} : tensor<1x768x32x32xf32>
// CHECK-NOT: torch.
func.func @convmixer_same_depthwise_7x7(%11: !torch.vtensor<[1,768,32,32],f32>) -> !torch.vtensor<[1,768,32,32],f32> {
  %12 = torch.vtensor.literal(dense<5.000000e-01> : tensor<768x1x7x7xf32>) : !torch.vtensor<[768,1,7,7],f32>
  %13 = torch.vtensor.literal(dense<5.000000e-01> : tensor<768xf32>) : !torch.vtensor<[768],f32>
  %int1_4 = torch.constant.int 1
  %int1_5 = torch.constant.int 1
  %14 = torch.prim.ListConstruct %int1_4, %int1_5 : (!torch.int, !torch.int) -> !torch.list<int>
  %str = torch.constant.str "same"
  %int1_6 = torch.constant.int 1
  %int1_7 = torch.constant.int 1
  %15 = torch.prim.ListConstruct %int1_6, %int1_7 : (!torch.int, !torch.int) -> !torch.list<int>
  %int768 = torch.constant.int 768
  %16 = torch.aten.conv2d.padding %11, %12, %13, %14, %str, %15, %int768 : !torch.vtensor<[1,768,32,32],f32>, !torch.vtensor<[768,1,7,7],f32>, !torch.vtensor<[768],f32>, !torch.list<int>, !torch.str, !torch.list<int>, !torch.int -> !torch.vtensor<[1,768,32,32],f32>
  return %16 : !torch.vtensor<[1,768,32,32],f32>
}

// -----

// Idefics3 patch embedding.
// CHECK-LABEL: func.func @idefics3_valid_patch_embedding(
// CHECK: hip.conv({{.*}}) {dilations = [1, 1], group = 1 : i64, kernel_shape = [32, 32], pads = [0, 0, 0, 0], strides = [32, 32]} : tensor<1x1152x7x7xf32>
// CHECK-NOT: torch.
func.func @idefics3_valid_patch_embedding(%arg0: !torch.vtensor<[1,3,224,224],f32>) -> !torch.vtensor<[1,1152,7,7],f32> {
  %0 = torch.vtensor.literal(dense<5.000000e-01> : tensor<1152x3x32x32xf32>) : !torch.vtensor<[1152,3,32,32],f32>
  %1 = torch.vtensor.literal(dense<5.000000e-01> : tensor<1152xf32>) : !torch.vtensor<[1152],f32>
  %int32 = torch.constant.int 32
  %int32_0 = torch.constant.int 32
  %2 = torch.prim.ListConstruct %int32, %int32_0 : (!torch.int, !torch.int) -> !torch.list<int>
  %str = torch.constant.str "valid"
  %int1 = torch.constant.int 1
  %int1_1 = torch.constant.int 1
  %3 = torch.prim.ListConstruct %int1, %int1_1 : (!torch.int, !torch.int) -> !torch.list<int>
  %int1_2 = torch.constant.int 1
  %4 = torch.aten.conv2d.padding %arg0, %0, %1, %2, %str, %3, %int1_2 : !torch.vtensor<[1,3,224,224],f32>, !torch.vtensor<[1152,3,32,32],f32>, !torch.vtensor<[1152],f32>, !torch.list<int>, !torch.str, !torch.list<int>, !torch.int -> !torch.vtensor<[1,1152,7,7],f32>
  return %4 : !torch.vtensor<[1,1152,7,7],f32>
}

// -----

// LASR: a 1D convolution with an even kernel, so the padding is uneven.
// CHECK-LABEL: func.func @lasr_same_1d_even_kernel(
// CHECK-NOT: hip.pad
// CHECK: hip.conv({{.*}}) {dilations = [1, 1], group = 512 : i64, kernel_shape = [1, 32], pads = [0, 15, 0, 16], strides = [1, 1]} : tensor<1x512x1x100xf32>
// CHECK: tensor.collapse_shape {{.*}} into tensor<1x512x100xf32>
// CHECK-NOT: torch.
func.func @lasr_same_1d_even_kernel(%6: !torch.vtensor<[1,512,100],f32>) -> !torch.vtensor<[1,512,100],f32> {
  %7 = torch.vtensor.literal(dense<5.000000e-01> : tensor<512x1x32xf32>) : !torch.vtensor<[512,1,32],f32>
  %none_4 = torch.constant.none
  %int1_5 = torch.constant.int 1
  %8 = torch.prim.ListConstruct %int1_5 : (!torch.int) -> !torch.list<int>
  %str = torch.constant.str "same"
  %int1_6 = torch.constant.int 1
  %9 = torch.prim.ListConstruct %int1_6 : (!torch.int) -> !torch.list<int>
  %int512 = torch.constant.int 512
  %10 = torch.aten.conv1d.padding %6, %7, %none_4, %8, %str, %9, %int512 : !torch.vtensor<[1,512,100],f32>, !torch.vtensor<[512,1,32],f32>, !torch.none, !torch.list<int>, !torch.str, !torch.list<int>, !torch.int -> !torch.vtensor<[1,512,100],f32>
  return %10 : !torch.vtensor<[1,512,100],f32>
}

// -----

// Written by hand: each axis has its own kernel, dilation and total padding (1, 6
// and 2), and the batch is dynamic.
// CHECK-LABEL: func.func @same_3d_mixed_axes(
// CHECK: hip.conv({{.*}}) {dilations = [1, 2, 1], group = 1 : i64, kernel_shape = [2, 4, 3], pads = [0, 3, 1, 1, 3, 1], strides = [1, 1, 1]} : tensor<?x4x6x9x9xf32>
// CHECK-NOT: torch.
func.func @same_3d_mixed_axes(%x: !torch.vtensor<[?,4,6,9,9],f32>, %w: !torch.vtensor<[4,4,2,4,3],f32>) -> !torch.vtensor<[?,4,6,9,9],f32> {
  %none = torch.constant.none
  %one = torch.constant.int 1
  %two = torch.constant.int 2
  %stride = torch.prim.ListConstruct %one, %one, %one : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %same = torch.constant.str "same"
  %dilation = torch.prim.ListConstruct %one, %two, %one : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
  %r = torch.aten.conv3d.padding %x, %w, %none, %stride, %same, %dilation, %one : !torch.vtensor<[?,4,6,9,9],f32>, !torch.vtensor<[4,4,2,4,3],f32>, !torch.none, !torch.list<int>, !torch.str, !torch.list<int>, !torch.int -> !torch.vtensor<[?,4,6,9,9],f32>
  return %r : !torch.vtensor<[?,4,6,9,9],f32>
}

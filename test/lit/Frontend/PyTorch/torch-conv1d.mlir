// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A 1D convolution is the 2D one over a unit height: input and weight gain that
// axis, the window attributes gain a neutral leading entry and the result
// collapses back to the 1D shape.

// CHECK-LABEL: func.func @conv1d_strided(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: [[X:%.+]] = tensor.expand_shape %{{.*}} {{\[\[0\], \[1\], \[2, 3\]\]}} {{.*}} tensor<1x1x16000xf32> into tensor<1x1x1x16000xf32>
// CHECK: [[W:%.+]] = tensor.expand_shape %{{.*}} {{\[\[0\], \[1\], \[2, 3\]\]}} {{.*}} tensor<8x1x10xf32> into tensor<8x1x1x10xf32>
// CHECK: [[R:%.+]] = hip.conv([[CTX]]) ins([[X]], [[W]] : tensor<1x1x1x16000xf32>, tensor<8x1x1x10xf32>) outs({{.*}} : tensor<1x8x1x3199xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 10], pads = [0, 0, 0, 0], strides = [1, 5]} : tensor<1x8x1x3199xf32>
// CHECK: tensor.collapse_shape [[R]] {{\[\[0\], \[1\], \[2, 3\]\]}} : tensor<1x8x1x3199xf32> into tensor<1x8x3199xf32>
// CHECK-NOT: torch.
module {
  func.func @conv1d_strided(%x: !torch.vtensor<[1,1,16000],f32>, %w: !torch.vtensor<[8,1,10],f32>) -> !torch.vtensor<[1,8,3199],f32> {
    %false = torch.constant.bool false
    %zero = torch.constant.int 0
    %one = torch.constant.int 1
    %five = torch.constant.int 5
    %none = torch.constant.none
    %stride = torch.prim.ListConstruct %five : (!torch.int) -> !torch.list<int>
    %zeros = torch.prim.ListConstruct %zero : (!torch.int) -> !torch.list<int>
    %ones = torch.prim.ListConstruct %one : (!torch.int) -> !torch.list<int>
    %r = torch.aten.convolution %x, %w, %none, %stride, %zeros, %ones, %false, %zeros, %one : !torch.vtensor<[1,1,16000],f32>, !torch.vtensor<[8,1,10],f32>, !torch.none, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.list<int>, !torch.int -> !torch.vtensor<[1,8,3199],f32>
    return %r : !torch.vtensor<[1,8,3199],f32>
  }
}

// -----

// Padding and dilation act on the length axis only, and a bias is kept.

// CHECK-LABEL: func.func @conv1d_padded_dilated_bias(
// CHECK: hip.conv({{.*}}) ins({{.*}}, {{.*}}, {{.*}} : tensor<2x4x1x20xf16>, tensor<6x4x1x3xf16>, tensor<6xf16>) outs({{.*}} : tensor<2x6x1x20xf16>) {dilations = [1, 2], group = 1 : i64, kernel_shape = [1, 3], pads = [0, 2, 0, 2], strides = [1, 1]} : tensor<2x6x1x20xf16>
// CHECK: tensor.collapse_shape {{.*}} into tensor<2x6x20xf16>
// CHECK-NOT: torch.
module {
  func.func @conv1d_padded_dilated_bias(%x: !torch.vtensor<[2,4,20],f16>, %w: !torch.vtensor<[6,4,3],f16>, %b: !torch.vtensor<[6],f16>) -> !torch.vtensor<[2,6,20],f16> {
    %false = torch.constant.bool false
    %zero = torch.constant.int 0
    %one = torch.constant.int 1
    %two = torch.constant.int 2
    %stride = torch.prim.ListConstruct %one : (!torch.int) -> !torch.list<int>
    %pad = torch.prim.ListConstruct %two : (!torch.int) -> !torch.list<int>
    %dilation = torch.prim.ListConstruct %two : (!torch.int) -> !torch.list<int>
    %zeros = torch.prim.ListConstruct %zero : (!torch.int) -> !torch.list<int>
    %r = torch.aten.convolution %x, %w, %b, %stride, %pad, %dilation, %false, %zeros, %one : !torch.vtensor<[2,4,20],f16>, !torch.vtensor<[6,4,3],f16>, !torch.vtensor<[6],f16>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.list<int>, !torch.int -> !torch.vtensor<[2,6,20],f16>
    return %r : !torch.vtensor<[2,6,20],f16>
  }
}

// -----

// Groups pass through, and the batch may stay dynamic.

// CHECK-LABEL: func.func @conv1d_grouped_dynamic_batch(
// CHECK: tensor.expand_shape {{.*}} into tensor<?x4x1x32xf32>
// CHECK: hip.conv({{.*}}) ins({{.*}} : tensor<?x4x1x32xf32>, tensor<4x1x1x3xf32>) outs({{.*}} : tensor<?x4x1x30xf32>) {dilations = [1, 1], group = 4 : i64, kernel_shape = [1, 3], pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<?x4x1x30xf32>
// CHECK: tensor.collapse_shape {{.*}} into tensor<?x4x30xf32>
// CHECK-NOT: torch.
module {
  func.func @conv1d_grouped_dynamic_batch(%x: !torch.vtensor<[?,4,32],f32>, %w: !torch.vtensor<[4,1,3],f32>) -> !torch.vtensor<[?,4,30],f32> {
    %false = torch.constant.bool false
    %zero = torch.constant.int 0
    %one = torch.constant.int 1
    %four = torch.constant.int 4
    %none = torch.constant.none
    %ones = torch.prim.ListConstruct %one : (!torch.int) -> !torch.list<int>
    %zeros = torch.prim.ListConstruct %zero : (!torch.int) -> !torch.list<int>
    %r = torch.aten.convolution %x, %w, %none, %ones, %zeros, %ones, %false, %zeros, %four : !torch.vtensor<[?,4,32],f32>, !torch.vtensor<[4,1,3],f32>, !torch.none, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.list<int>, !torch.int -> !torch.vtensor<[?,4,30],f32>
    return %r : !torch.vtensor<[?,4,30],f32>
  }
}

// -----

// A transposed 1D convolution takes the same route.

// CHECK-LABEL: func.func @conv_transpose1d(
// CHECK: hip.conv_transpose({{.*}}) ins({{.*}} : tensor<1x8x1x8xf32>, tensor<8x16x1x2xf32>) outs({{.*}} : tensor<1x16x1x16xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [1, 2], output_padding = [0, 0], pads = [0, 0, 0, 0], strides = [1, 2]} : tensor<1x16x1x16xf32>
// CHECK: tensor.collapse_shape {{.*}} into tensor<1x16x16xf32>
// CHECK-NOT: torch.
module {
  func.func @conv_transpose1d(%x: !torch.vtensor<[1,8,8],f32>, %w: !torch.vtensor<[8,16,2],f32>) -> !torch.vtensor<[1,16,16],f32> {
    %true = torch.constant.bool true
    %zero = torch.constant.int 0
    %one = torch.constant.int 1
    %two = torch.constant.int 2
    %none = torch.constant.none
    %stride = torch.prim.ListConstruct %two : (!torch.int) -> !torch.list<int>
    %zeros = torch.prim.ListConstruct %zero : (!torch.int) -> !torch.list<int>
    %ones = torch.prim.ListConstruct %one : (!torch.int) -> !torch.list<int>
    %r = torch.aten.convolution %x, %w, %none, %stride, %zeros, %ones, %true, %zeros, %one : !torch.vtensor<[1,8,8],f32>, !torch.vtensor<[8,16,2],f32>, !torch.none, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.list<int>, !torch.int -> !torch.vtensor<[1,16,16],f32>
    return %r : !torch.vtensor<[1,16,16],f32>
  }
}

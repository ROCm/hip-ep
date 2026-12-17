// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: conv2d bf16.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.conv([[CTX]]) ins({{.*}} : tensor<1x4x9x11xbf16>, tensor<4x1x3x3xbf16>, tensor<4xbf16>) outs({{.*}} : tensor<1x4x9x11xbf16>) {dilations = [2, 2], group = 4 : i64, kernel_shape = [3, 3], pads = [2, 2, 2, 2], strides = [1, 1]} : tensor<1x4x9x11xbf16>
// CHECK: return {{.*}} : tensor<1x4x9x11xbf16>
// CHECK-NOT: torch.

module {
  func.func @main(%input: !torch.vtensor<[1,4,9,11],bf16>, %weight: !torch.vtensor<[4,1,3,3],bf16>, %bias: !torch.vtensor<[4],bf16>) -> !torch.vtensor<[1,4,9,11],bf16> {
    %false = torch.constant.bool false
    %zero = torch.constant.int 0
    %one = torch.constant.int 1
    %two = torch.constant.int 2
    %four = torch.constant.int 4
    %stride = torch.prim.ListConstruct %one, %one : (!torch.int, !torch.int) -> !torch.list<int>
    %padding = torch.prim.ListConstruct %two, %two : (!torch.int, !torch.int) -> !torch.list<int>
    %dilation = torch.prim.ListConstruct %two, %two : (!torch.int, !torch.int) -> !torch.list<int>
    %outpad = torch.prim.ListConstruct %zero, %zero : (!torch.int, !torch.int) -> !torch.list<int>
    %out = torch.aten.convolution %input, %weight, %bias, %stride, %padding, %dilation, %false, %outpad, %four : !torch.vtensor<[1,4,9,11],bf16>, !torch.vtensor<[4,1,3,3],bf16>, !torch.vtensor<[4],bf16>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.list<int>, !torch.int -> !torch.vtensor<[1,4,9,11],bf16>
    return %out : !torch.vtensor<[1,4,9,11],bf16>
  }
}

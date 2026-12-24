// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// HuggingFace's EfficientNet pools its 7x7 map with AvgPool2d(1280,
// ceil_mode=True): a window far wider than the input. Without padding,
// PyTorch's divisor is the number of elements inside the input, which is what
// not counting padding gives, so counting it is lowered the same way.

// CHECK-LABEL: func.func @main(
// CHECK: hip.pool({{.*}}) ins({{.*}} : tensor<1x8x7x7xf32>) outs({{.*}} : tensor<1x8x1x1xf32>) {ceil_mode = 1 : i64, dilations = [1, 1], kernel_shape = [1280, 1280], pads = [0, 0, 0, 0], pool_mode = 0 : i64, storage_order = 0 : i64, strides = [1280, 1280]} : tensor<1x8x1x1xf32>
// CHECK-NOT: count_include_pad
// CHECK-NOT: torch.
module {
  func.func @main(%x: !torch.vtensor<[1,8,7,7],f32>) -> !torch.vtensor<[1,8,1,1],f32> {
    %int0 = torch.constant.int 0
    %int1280 = torch.constant.int 1280
    %true = torch.constant.bool true
    %none = torch.constant.none
    %kernel = torch.prim.ListConstruct %int1280, %int1280 : (!torch.int, !torch.int) -> !torch.list<int>
    %stride = torch.prim.ListConstruct %int1280, %int1280 : (!torch.int, !torch.int) -> !torch.list<int>
    %pad = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
    %r = torch.aten.avg_pool2d %x, %kernel, %stride, %pad, %true, %true, %none : !torch.vtensor<[1,8,7,7],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,8,1,1],f32>
    return %r : !torch.vtensor<[1,8,1,1],f32>
  }
}

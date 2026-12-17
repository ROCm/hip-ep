// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: other pooling.
// CHECK-LABEL: func.func @avg2d(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.pool([[CTX]]) ins({{.*}} : tensor<1x1x4x4xf32>) outs({{.*}} : tensor<1x1x2x2xf32>) {ceil_mode = 0 : i64, dilations = [1, 1], kernel_shape = [2, 2], pads = [0, 0, 0, 0], pool_mode = 0 : i64, storage_order = 0 : i64, strides = [2, 2]} : tensor<1x1x2x2xf32>
// CHECK: return {{.*}} : tensor<1x1x2x2xf32>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @avg1d(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.pool([[CTX]]) ins({{.*}} : tensor<1x1x4xf16>) outs({{.*}} : tensor<1x1x2xf16>) {ceil_mode = 0 : i64, dilations = [1], kernel_shape = [2], pads = [0, 0], pool_mode = 0 : i64, storage_order = 0 : i64, strides = [2]} : tensor<1x1x2xf16>
// CHECK: return {{.*}} : tensor<1x1x2xf16>
// CHECK-NOT: torch.
// CHECK-LABEL: func.func @max1d(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.pool([[CTX]]) ins({{.*}} : tensor<1x1x4xf16>) outs({{.*}} : tensor<1x1x2xf16>) {ceil_mode = 0 : i64, dilations = [1], kernel_shape = [2], pads = [0, 0], pool_mode = 1 : i64, storage_order = 0 : i64, strides = [2]} : tensor<1x1x2xf16>
// CHECK: hip.isnan([[CTX]]) ins({{.*}} : tensor<1x1x4xf16>) outs({{.*}} : tensor<1x1x4xi1>) : tensor<1x1x4xi1>
// CHECK: hip.constant {value = dense<0.000000e+00> : tensor<f16>} : tensor<f16>
// CHECK: hip.constant {value = dense<1.000000e+00> : tensor<f16>} : tensor<f16>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<1x1x4xi1>, tensor<f16>, tensor<f16>) outs({{.*}} : tensor<1x1x4xf16>) : tensor<1x1x4xf16>
// CHECK: hip.pool([[CTX]]) ins({{.*}} : tensor<1x1x4xf16>) outs({{.*}} : tensor<1x1x2xf16>) {ceil_mode = 0 : i64, dilations = [1], kernel_shape = [2], pads = [0, 0], pool_mode = 1 : i64, storage_order = 0 : i64, strides = [2]} : tensor<1x1x2xf16>
// CHECK: hip.less([[CTX]]) ins({{.*}}, {{.*}} : tensor<f16>, tensor<1x1x2xf16>) outs({{.*}} : tensor<1x1x2xi1>) : tensor<1x1x2xi1>
// CHECK: hip.constant {value = dense<0x7E00> : tensor<f16>} : tensor<f16>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<1x1x2xi1>, tensor<f16>, tensor<1x1x2xf16>) outs({{.*}} : tensor<1x1x2xf16>) : tensor<1x1x2xf16>
// CHECK: return {{.*}} : tensor<1x1x2xf16>
// CHECK-NOT: torch.

module {
  func.func @avg2d(%x: !torch.vtensor<[1,1,4,4],f32>) -> !torch.vtensor<[1,1,2,2],f32> {
    %zero = torch.constant.int 0
    %two = torch.constant.int 2
    %false = torch.constant.bool false
    %none = torch.constant.none
    %kernel = torch.prim.ListConstruct %two, %two : (!torch.int, !torch.int) -> !torch.list<int>
    %pad = torch.prim.ListConstruct %zero, %zero : (!torch.int, !torch.int) -> !torch.list<int>
    %y = torch.aten.avg_pool2d %x, %kernel, %kernel, %pad, %false, %false, %none : !torch.vtensor<[1,1,4,4],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,1,2,2],f32>
    return %y : !torch.vtensor<[1,1,2,2],f32>
  }
  func.func @avg1d(%x: !torch.vtensor<[1,1,4],f16>) -> !torch.vtensor<[1,1,2],f16> {
    %zero = torch.constant.int 0
    %two = torch.constant.int 2
    %false = torch.constant.bool false
    %kernel = torch.prim.ListConstruct %two : (!torch.int) -> !torch.list<int>
    %pad = torch.prim.ListConstruct %zero : (!torch.int) -> !torch.list<int>
    %y = torch.aten.avg_pool1d %x, %kernel, %kernel, %pad, %false, %false : !torch.vtensor<[1,1,4],f16>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.bool -> !torch.vtensor<[1,1,2],f16>
    return %y : !torch.vtensor<[1,1,2],f16>
  }
  func.func @max1d(%x: !torch.vtensor<[1,1,4],f16>) -> !torch.vtensor<[1,1,2],f16> {
    %zero = torch.constant.int 0
    %one = torch.constant.int 1
    %two = torch.constant.int 2
    %false = torch.constant.bool false
    %kernel = torch.prim.ListConstruct %two : (!torch.int) -> !torch.list<int>
    %pad = torch.prim.ListConstruct %zero : (!torch.int) -> !torch.list<int>
    %dilation = torch.prim.ListConstruct %one : (!torch.int) -> !torch.list<int>
    %y = torch.aten.max_pool1d %x, %kernel, %kernel, %pad, %dilation, %false : !torch.vtensor<[1,1,4],f16>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,1,2],f16>
    return %y : !torch.vtensor<[1,1,2],f16>
  }
}

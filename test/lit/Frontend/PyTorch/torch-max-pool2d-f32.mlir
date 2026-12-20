// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// An FP32 max pool pools the FP32 tensor. Its NaN marker stays FP16, the type
// the comparison kernel has, and only the NaN written back is FP32.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.pool([[CTX]]) ins({{.*}} : tensor<1x2x6x6xf32>) outs({{.*}} : tensor<1x2x3x3xf32>) {ceil_mode = 0 : i64, dilations = [1, 1], kernel_shape = [2, 2], pads = [0, 0, 0, 0], pool_mode = 1 : i64, storage_order = 0 : i64, strides = [2, 2]} : tensor<1x2x3x3xf32>
// CHECK: hip.isnan([[CTX]]) ins({{.*}} : tensor<1x2x6x6xf32>) outs({{.*}} : tensor<1x2x6x6xi1>) : tensor<1x2x6x6xi1>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<1x2x6x6xi1>, tensor<f16>, tensor<f16>) outs({{.*}} : tensor<1x2x6x6xf16>) : tensor<1x2x6x6xf16>
// CHECK: hip.pool([[CTX]]) ins({{.*}} : tensor<1x2x6x6xf16>) outs({{.*}} : tensor<1x2x3x3xf16>)
// CHECK: hip.less([[CTX]]) ins({{.*}}, {{.*}} : tensor<f16>, tensor<1x2x3x3xf16>) outs({{.*}} : tensor<1x2x3x3xi1>) : tensor<1x2x3x3xi1>
// CHECK: hip.constant {value = dense<0x7FC00000> : tensor<f32>} : tensor<f32>
// CHECK: hip.where([[CTX]]) ins({{.*}}, {{.*}}, {{.*}} : tensor<1x2x3x3xi1>, tensor<f32>, tensor<1x2x3x3xf32>) outs({{.*}} : tensor<1x2x3x3xf32>) : tensor<1x2x3x3xf32>
// CHECK: return {{.*}} : tensor<1x2x3x3xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%input: !torch.vtensor<[1,2,6,6],f32>) -> !torch.vtensor<[1,2,3,3],f32> {
    %zero = torch.constant.int 0
    %one = torch.constant.int 1
    %two = torch.constant.int 2
    %false = torch.constant.bool false
    %kernel = torch.prim.ListConstruct %two, %two : (!torch.int, !torch.int) -> !torch.list<int>
    %stride = torch.prim.ListConstruct : () -> !torch.list<int>
    %pad = torch.prim.ListConstruct %zero, %zero : (!torch.int, !torch.int) -> !torch.list<int>
    %dilation = torch.prim.ListConstruct %one, %one : (!torch.int, !torch.int) -> !torch.list<int>
    %result = torch.aten.max_pool2d %input, %kernel, %stride, %pad, %dilation, %false : !torch.vtensor<[1,2,6,6],f32>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool -> !torch.vtensor<[1,2,3,3],f32>
    return %result : !torch.vtensor<[1,2,3,3],f32>
  }
}

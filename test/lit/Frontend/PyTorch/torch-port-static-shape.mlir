// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: port static shape.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.reverse([[CTX]]) ins({{.*}} : tensor<1x2x4xf32>) outs({{.*}} : tensor<1x2x4xf32>) {axes = [2]} : tensor<1x2x4xf32>
// CHECK: hip.concat([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x2x1xf32>, tensor<1x2x3xf32>) outs({{.*}} : tensor<1x2x4xf32>) {axis = 2 : i64} : tensor<1x2x4xf32>
// CHECK: hip.constant {value = dense<[{{\[}}0, 1, 2], [1, 2, 3]]> : tensor<2x3xi64>} : tensor<2x3xi64>
// CHECK: hip.gather([[CTX]]) ins({{.*}}, {{.*}} : tensor<1x2x4xf32>, tensor<2x3xi64>) outs({{.*}} : tensor<1x2x2x3xf32>) {axis = 2 : i64} : tensor<1x2x2x3xf32>
// CHECK: hip.cast([[CTX]]) ins({{.*}} : tensor<2x2xf32>) outs({{.*}} : tensor<2x2xf16>) {to = 10 : i64} : tensor<2x2xf16>
// CHECK: return {{.*}}, {{.*}} : tensor<1x2x2x3xf32>, tensor<2x2xf16>
// CHECK-NOT: torch.

module {
  func.func @main(%a: !torch.vtensor<[1,2,4],f32>) -> (!torch.vtensor<[1,2,2,3],f32>, !torch.vtensor<[2,2],f16>) {
    %one = torch.constant.int 1
    %two = torch.constant.int 2
    %three = torch.constant.int 3
    %half = torch.constant.int 5
    %dims = torch.prim.ListConstruct %two : (!torch.int) -> !torch.list<int>
    %squeeze = torch.prim.ListConstruct %one : (!torch.int) -> !torch.list<int>
    %shifts = torch.prim.ListConstruct %one : (!torch.int) -> !torch.list<int>
    %sizes = torch.prim.ListConstruct %two, %two : (!torch.int, !torch.int) -> !torch.list<int>
    %flip = torch.aten.flip %a, %dims : !torch.vtensor<[1,2,4],f32>, !torch.list<int> -> !torch.vtensor<[1,2,4],f32>
    %roll = torch.aten.roll %flip, %shifts, %dims : !torch.vtensor<[1,2,4],f32>, !torch.list<int>, !torch.list<int> -> !torch.vtensor<[1,2,4],f32>
    %unfold = torch.aten.unfold %roll, %two, %three, %one : !torch.vtensor<[1,2,4],f32>, !torch.int, !torch.int, !torch.int -> !torch.vtensor<[1,2,2,3],f32>
    %parts = torch.aten.split_with_sizes %roll, %sizes, %two : !torch.vtensor<[1,2,4],f32>, !torch.list<int>, !torch.int -> !torch.list<vtensor>
    %head, %tail = "torch.prim.ListUnpack"(%parts) : (!torch.list<vtensor>) -> (!torch.vtensor<[1,2,2],f32>, !torch.vtensor<[1,2,2],f32>)
    %collapsed = torch.prims.collapse %head, %one, %one : !torch.vtensor<[1,2,2],f32>, !torch.int, !torch.int -> !torch.vtensor<[1,2,2],f32>
    %zero = torch.constant.int 0
    %first = torch.prim.ListConstruct %zero : (!torch.int) -> !torch.list<int>
    %squeezed = torch.prims.squeeze %collapsed, %first : !torch.vtensor<[1,2,2],f32>, !torch.list<int> -> !torch.vtensor<[2,2],f32>
    %cast = torch.prims.convert_element_type %squeezed, %half : !torch.vtensor<[2,2],f32>, !torch.int -> !torch.vtensor<[2,2],f16>
    return %unfold, %cast : !torch.vtensor<[1,2,2,3],f32>, !torch.vtensor<[2,2],f16>
  }
}

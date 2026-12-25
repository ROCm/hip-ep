// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A Boolean tile broadcasts through an expanded view and concat keeps the
// Boolean element type.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<2xi1>) -> tensor<2x12xi1>
// CHECK: [[VIEW:%.*]] = tensor.expand_shape [[IN]] {{\[\[}}0, 1, 2, 3{{\]\]}} output_shape [1, 1, 1, 2] : tensor<2xi1> into tensor<1x1x1x2xi1>
// CHECK: [[EXP:%.*]] = hip.expand([[CTX]]) ins([[VIEW]], {{.*}} : tensor<1x1x1x2xi1>, tensor<4xi64>) outs({{.*}} : tensor<2x1x3x2xi1>) : tensor<2x1x3x2xi1>
// CHECK: [[TILE:%.*]] = tensor.collapse_shape [[EXP]] {{\[\[}}0, 1], [2, 3{{\]\]}} : tensor<2x1x3x2xi1> into tensor<2x6xi1>
// CHECK: [[CAT:%.*]] = hip.concat([[CTX]]) ins([[TILE]], [[TILE]] : tensor<2x6xi1>, tensor<2x6xi1>) outs({{.*}} : tensor<2x12xi1>) {axis = 1 : i64} : tensor<2x12xi1>
// CHECK: return [[CAT]] : tensor<2x12xi1>
// CHECK-NOT: torch.

module {
  func.func @main(%mask: !torch.vtensor<[2],i1>) -> !torch.vtensor<[2,12],i1> {
    %one = torch.constant.int 1
    %two = torch.constant.int 2
    %three = torch.constant.int 3
    %repeats = torch.prim.ListConstruct %two, %three : (!torch.int, !torch.int) -> !torch.list<int>
    %repeat = torch.aten.tile %mask, %repeats : !torch.vtensor<[2],i1>, !torch.list<int> -> !torch.vtensor<[2,6],i1>
    %list = torch.prim.ListConstruct %repeat, %repeat : (!torch.vtensor<[2,6],i1>, !torch.vtensor<[2,6],i1>) -> !torch.list<vtensor>
    %out = torch.aten.cat %list, %one : !torch.list<vtensor>, !torch.int -> !torch.vtensor<[2,12],i1>
    return %out : !torch.vtensor<[2,12],i1>
  }
}

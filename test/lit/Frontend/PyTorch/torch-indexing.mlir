// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A single tensor index becomes one hip.gather. A nearest resize becomes one
// gather per resized axis with FP32-rounded source coordinates: output rows 0
// to 41 read input row 0 and rows 42 to 81 read row 1.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[TABLE:%[a-z0-9_]+]]: tensor<3x2xf32>, [[IDX:%[a-z0-9_]+]]: tensor<4xi64>, [[IMG:%[a-z0-9_]+]]: tensor<1x1x2x3xf32>)
// CHECK: [[LOOKUP:%.*]] = hip.gather([[CTX]]) ins([[TABLE]], [[IDX]] : tensor<3x2xf32>, tensor<4xi64>) outs({{.*}} : tensor<4x2xf32>) : tensor<4x2xf32>
// CHECK: [[ROWS:%.*]] = hip.constant {value = dense<[0, {{.*}}0, 1, {{.*}}1]> : tensor<82xi64>} : tensor<82xi64>
// CHECK: [[H:%.*]] = hip.gather([[CTX]]) ins([[IMG]], [[ROWS]] : tensor<1x1x2x3xf32>, tensor<82xi64>) outs({{.*}} : tensor<1x1x82x3xf32>) {axis = 2 : i64} : tensor<1x1x82x3xf32>
// CHECK: [[COLS:%.*]] = hip.constant {value = dense<[0, 1]> : tensor<2xi64>} : tensor<2xi64>
// CHECK: [[W:%.*]] = hip.gather([[CTX]]) ins([[H]], [[COLS]] : tensor<1x1x82x3xf32>, tensor<2xi64>) outs({{.*}} : tensor<1x1x82x2xf32>) {axis = 3 : i64} : tensor<1x1x82x2xf32>
// CHECK: return [[LOOKUP]], [[W]] : tensor<4x2xf32>, tensor<1x1x82x2xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%table: !torch.vtensor<[3,2],f32>, %indices: !torch.vtensor<[4],si64>, %image: !torch.vtensor<[1,1,2,3],f32>) -> (!torch.vtensor<[4,2],f32>, !torch.vtensor<[1,1,82,2],f32>) {
    %rows = torch.prim.ListConstruct %indices : (!torch.vtensor<[4],si64>) -> !torch.list<vtensor>
    %lookup = torch.aten.index.Tensor_hacked_twin %table, %rows : !torch.vtensor<[3,2],f32>, !torch.list<vtensor> -> !torch.vtensor<[4,2],f32>
    %height = torch.constant.int 82
    %width = torch.constant.int 2
    %size = torch.prim.ListConstruct %height, %width : (!torch.int, !torch.int) -> !torch.list<int>
    %none = torch.constant.none
    %mode = torch.constant.str "nearest"
    %false = torch.constant.bool false
    %resized = torch.aten.__interpolate.size_list_scale_list %image, %size, %none, %mode, %none, %none, %false : !torch.vtensor<[1,1,2,3],f32>, !torch.list<int>, !torch.none, !torch.str, !torch.none, !torch.none, !torch.bool -> !torch.vtensor<[1,1,82,2],f32>
    return %lookup, %resized : !torch.vtensor<[4,2],f32>, !torch.vtensor<[1,1,82,2],f32>
  }
}

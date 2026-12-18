// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

module {
  // One step subtracts the lower neighbour from the upper one along dim:
  // x[..., 1:] - x[..., :-1].
  // CHECK-LABEL: func.func @last(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[X:%[a-z0-9_]+]]: tensor<4x5xf32>) -> tensor<4x4xf32>
  // CHECK: [[UPPER:%.*]] = tensor.extract_slice [[X]][0, 1] [4, 4] [1, 1] : tensor<4x5xf32> to tensor<4x4xf32>
  // CHECK: [[LOWER:%.*]] = tensor.extract_slice [[X]][0, 0] [4, 4] [1, 1] : tensor<4x5xf32> to tensor<4x4xf32>
  // CHECK: [[OUT:%.*]] = hip.sub([[CTX]]) ins([[UPPER]], [[LOWER]] : tensor<4x4xf32>, tensor<4x4xf32>) outs({{.*}} : tensor<4x4xf32>) : tensor<4x4xf32>
  // CHECK-NEXT: return [[OUT]] : tensor<4x4xf32>
  // CHECK-NOT: torch.
  func.func @last(%x: !torch.vtensor<[4,5],f32>) -> !torch.vtensor<[4,4],f32> {
    %none = torch.constant.none
    %n = torch.constant.int 1
    %dim = torch.constant.int -1
    %out = torch.operator "torch.aten.diff"(%x, %n, %dim, %none, %none) : (!torch.vtensor<[4,5],f32>, !torch.int, !torch.int, !torch.none, !torch.none) -> !torch.vtensor<[4,4],f32>
    return %out : !torch.vtensor<[4,4],f32>
  }

  // prepend and append join self as [prepend, self, append], and each of the
  // n steps slices the result of the previous one.
  // CHECK-LABEL: func.func @padded(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[X:%[a-z0-9_]+]]: tensor<6xf32>, [[PRE:%[a-z0-9_]+]]: tensor<1xf32>, [[POST:%[a-z0-9_]+]]: tensor<2xf32>) -> tensor<7xf32>
  // CHECK: [[CAT:%.*]] = hip.concat([[CTX]]) ins([[PRE]], [[X]], [[POST]] : tensor<1xf32>, tensor<6xf32>, tensor<2xf32>) outs({{.*}} : tensor<9xf32>) {axis = 0 : i64} : tensor<9xf32>
  // CHECK: tensor.extract_slice [[CAT]][1] [8] [1] : tensor<9xf32> to tensor<8xf32>
  // CHECK: [[STEP:%.*]] = hip.sub([[CTX]]) ins({{.*}}, {{.*}} : tensor<8xf32>, tensor<8xf32>) outs({{.*}} : tensor<8xf32>) : tensor<8xf32>
  // CHECK: tensor.extract_slice [[STEP]][1] [7] [1] : tensor<8xf32> to tensor<7xf32>
  // CHECK: [[OUT:%.*]] = hip.sub([[CTX]]) ins({{.*}}, {{.*}} : tensor<7xf32>, tensor<7xf32>) outs({{.*}} : tensor<7xf32>) : tensor<7xf32>
  // CHECK-NEXT: return [[OUT]] : tensor<7xf32>
  // CHECK-NOT: torch.
  func.func @padded(%x: !torch.vtensor<[6],f32>, %pre: !torch.vtensor<[1],f32>, %post: !torch.vtensor<[2],f32>) -> !torch.vtensor<[7],f32> {
    %n = torch.constant.int 2
    %dim = torch.constant.int 0
    %out = torch.operator "torch.aten.diff"(%x, %n, %dim, %pre, %post) : (!torch.vtensor<[6],f32>, !torch.int, !torch.int, !torch.vtensor<[1],f32>, !torch.vtensor<[2],f32>) -> !torch.vtensor<[7],f32>
    return %out : !torch.vtensor<[7],f32>
  }
}

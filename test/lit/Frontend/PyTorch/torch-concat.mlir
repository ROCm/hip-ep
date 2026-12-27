// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// aten.concat is aten.cat: the tensors keep their list order and a negative
// dim counts from the back.
// CHECK-LABEL: func.func @neg_dim(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[A:%[a-z0-9_]+]]: tensor<2x3xf32>, [[B:%[a-z0-9_]+]]: tensor<2x3xf32>
// CHECK: [[OUT:%.*]] = hip.concat([[CTX]]) ins([[A]], [[B]] : tensor<2x3xf32>, tensor<2x3xf32>) outs({{.*}} : tensor<2x6xf32>) {axis = 1 : i64} : tensor<2x6xf32>
// CHECK-NEXT: return [[OUT]] : tensor<2x6xf32>
// CHECK-NOT: torch.

module {
  func.func @neg_dim(%a: !torch.vtensor<[2,3],f32>, %b: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,6],f32> {
    %dim = torch.constant.int -1
    %list = torch.prim.ListConstruct %a, %b : (!torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>) -> !torch.list<vtensor>
    %out = torch.operator "torch.aten.concat"(%list, %dim) : (!torch.list<vtensor>, !torch.int) -> !torch.vtensor<[2,6],f32>
    return %out : !torch.vtensor<[2,6],f32>
  }
}

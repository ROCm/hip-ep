// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// stack adds a unit axis to every operand and concatenates along it.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[X:%[a-z0-9_]+]]: tensor<2x2xf32>, [[Y:%[a-z0-9_]+]]: tensor<4xf32>) -> tensor<4x2xf32>
// CHECK: [[FLAT:%.*]] = tensor.collapse_shape [[X]] {{\[\[}}0, 1{{\]\]}} : tensor<2x2xf32> into tensor<4xf32>
// CHECK-NEXT: [[A:%.*]] = tensor.expand_shape [[FLAT]] {{\[\[}}0, 1{{\]\]}} output_shape [4, 1] : tensor<4xf32> into tensor<4x1xf32>
// CHECK-NEXT: [[B:%.*]] = tensor.expand_shape [[Y]] {{\[\[}}0, 1{{\]\]}} output_shape [4, 1] : tensor<4xf32> into tensor<4x1xf32>
// CHECK-NEXT: [[EMPTY:%.*]] = tensor.empty() : tensor<4x2xf32>
// CHECK-NEXT: [[OUT:%.*]] = hip.concat([[CTX]]) ins([[A]], [[B]] : tensor<4x1xf32>, tensor<4x1xf32>) outs([[EMPTY]] : tensor<4x2xf32>) {axis = 1 : i64} : tensor<4x2xf32>
// CHECK-NEXT: return [[OUT]] : tensor<4x2xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%x: !torch.vtensor<[2,2],f32>, %y: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4,2],f32> {
    %one = torch.constant.int 1
    %four = torch.constant.int 4
    %shape = torch.prim.ListConstruct %four : (!torch.int) -> !torch.list<int>
    %flat = torch.aten.reshape %x, %shape : !torch.vtensor<[2,2],f32>, !torch.list<int> -> !torch.vtensor<[4],f32>
    %list = torch.prim.ListConstruct %flat, %y : (!torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>) -> !torch.list<vtensor>
    %out = torch.aten.stack %list, %one : !torch.list<vtensor>, !torch.int -> !torch.vtensor<[4,2],f32>
    return %out : !torch.vtensor<[4,2],f32>
  }
}

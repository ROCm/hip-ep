// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

module {
  func.func @identity_cast(%x: !torch.vtensor<[0,3],f32>) -> !torch.vtensor<[0,3],f32> {
    %dtype = torch.constant.int 6
    %false = torch.constant.bool false
    %none = torch.constant.none
    %y = torch.aten.to.dtype %x, %dtype, %false, %false, %none : !torch.vtensor<[0,3],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[0,3],f32>
    return %y : !torch.vtensor<[0,3],f32>
  }

  func.func @infer_view(%x: !torch.vtensor<[0,3],f32>) -> !torch.vtensor<[3,0],f32> {
    %three = torch.constant.int 3
    %minus_one = torch.constant.int -1
    %sizes = torch.prim.ListConstruct %three, %minus_one : (!torch.int, !torch.int) -> !torch.list<int>
    %y = torch.aten.view %x, %sizes : !torch.vtensor<[0,3],f32>, !torch.list<int> -> !torch.vtensor<[3,0],f32>
    return %y : !torch.vtensor<[3,0],f32>
  }
}

// CHECK-LABEL: func.func @identity_cast(
// CHECK-SAME: %{{.*}}: !hip.context, %[[X:.*]]: tensor<0x3xf32>) -> tensor<0x3xf32>
// CHECK-NOT: hip.cast
// CHECK: return %[[X]]

// The explicit extent 3 is non-zero, so -1 is 0 / 3, as in PyTorch.
// CHECK-LABEL: func.func @infer_view(
// CHECK: tensor.collapse_shape %{{.*}} {{\[\[0, 1\]\]}} : tensor<0x3xf32> into tensor<0xf32>
// CHECK: tensor.expand_shape %{{.*}} {{\[\[0, 1\]\]}} output_shape [3, 0] : tensor<0xf32> into tensor<3x0xf32>
// CHECK-NOT: torch.

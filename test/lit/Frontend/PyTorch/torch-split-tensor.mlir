// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// split.Tensor cuts equal pieces with a smaller last one; each is a slice
// view, so nothing is launched or copied.
// CHECK-LABEL: func.func @split
// CHECK-DAG: tensor.extract_slice {{.*}} to tensor<2x3xf32>
// CHECK-DAG: tensor.extract_slice {{.*}} to tensor<2x3xf32>
// CHECK-DAG: tensor.extract_slice {{.*}} to tensor<2x1xf32>
// CHECK-NOT: torch.aten
func.func @split(%x: !torch.vtensor<[2,7],f32>) -> (!torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,1],f32>) {
  %piece = torch.constant.int 3
  %dim = torch.constant.int 1
  %l = torch.aten.split.Tensor %x, %piece, %dim : !torch.vtensor<[2,7],f32>, !torch.int, !torch.int -> !torch.list<vtensor<[2,?],f32>>
  %a, %b, %c = torch.prim.ListUnpack %l : !torch.list<vtensor<[2,?],f32>> -> !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,1],f32>
  return %a, %b, %c : !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,1],f32>
}

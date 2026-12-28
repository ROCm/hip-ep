// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// In-range literal indices, including the negative index that PyTorch wraps
// for index.Tensor, still lower. The counterpart of
// torch-literal-index-bounds.mlir.

module {
  // CHECK-LABEL: func.func @index_tensor_negative(
  // CHECK: hip.gather(
  // CHECK-SAME: tensor<3x2xf32>, tensor<1xi64>) outs({{.*}} : tensor<1x2xf32>)
  // CHECK-NOT: torch.
  func.func @index_tensor_negative(%table: !torch.vtensor<[3,2],f32>) -> !torch.vtensor<[1,2],f32> {
    %idx = torch.vtensor.literal(dense<[-3]> : tensor<1xsi64>) : !torch.vtensor<[1],si64>
    %list = torch.prim.ListConstruct %idx : (!torch.vtensor<[1],si64>) -> !torch.list<vtensor>
    %r = torch.aten.index.Tensor_hacked_twin %table, %list : !torch.vtensor<[3,2],f32>, !torch.list<vtensor> -> !torch.vtensor<[1,2],f32>
    return %r : !torch.vtensor<[1,2],f32>
  }
}

// -----

module {
  // CHECK-LABEL: func.func @gather_in_range(
  // CHECK: hip.gather_elements(
  // CHECK-SAME: tensor<3xf32>, tensor<1xi64>) outs({{.*}} : tensor<1xf32>)
  // CHECK-NOT: torch.
  func.func @gather_in_range(%data: !torch.vtensor<[3],f32>) -> !torch.vtensor<[1],f32> {
    %dim = torch.constant.int 0
    %idx = torch.vtensor.literal(dense<[2]> : tensor<1xsi64>) : !torch.vtensor<[1],si64>
    %false = torch.constant.bool false
    %r = torch.aten.gather %data, %dim, %idx, %false : !torch.vtensor<[3],f32>, !torch.int, !torch.vtensor<[1],si64>, !torch.bool -> !torch.vtensor<[1],f32>
    return %r : !torch.vtensor<[1],f32>
  }
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Gather, tensor indexing and nearest resizing keep a dynamic batch dimension.

// CHECK-LABEL: func.func @gather_elements(
// CHECK: tensor.dim
// CHECK: hip.gather_elements
// CHECK-SAME: tensor<?x8xf32>
// CHECK-NOT: torch.
module {
  func.func @gather_elements(%arg0: !torch.vtensor<[?,8],f32>) -> !torch.vtensor<[?,3],f32> {
    %int0 = torch.constant.int 0
    %int1 = torch.constant.int 1
    %int3 = torch.constant.int 3
    %false = torch.constant.bool false
    %lit = torch.vtensor.literal(dense<0> : tensor<1x3xsi64>) : !torch.vtensor<[1,3],si64>
    %batch = torch.aten.size.int %arg0, %int0 : !torch.vtensor<[?,8],f32>, !torch.int -> !torch.int
    %sizes = torch.prim.ListConstruct %batch, %int3 : (!torch.int, !torch.int) -> !torch.list<int>
    %idx = torch.aten.expand %lit, %sizes, %false : !torch.vtensor<[1,3],si64>, !torch.list<int>, !torch.bool -> !torch.vtensor<[?,3],si64>
    %0 = torch.aten.gather %arg0, %int1, %idx, %false : !torch.vtensor<[?,8],f32>, !torch.int, !torch.vtensor<[?,3],si64>, !torch.bool -> !torch.vtensor<[?,3],f32>
    return %0 : !torch.vtensor<[?,3],f32>
  }
}

// -----

// CHECK-LABEL: func.func @nearest_scale_two(
// CHECK: tensor.dim
// CHECK: hip.resize
// CHECK-NOT: torch.
module {
  func.func @nearest_scale_two(%arg0: !torch.vtensor<[?,4,8,8],f32>) -> !torch.vtensor<[?,4,16,16],f32> {
    %none = torch.constant.none
    %false = torch.constant.bool false
    %str = torch.constant.str "nearest"
    %float2 = torch.constant.float 2.000000e+00
    %0 = torch.prim.ListConstruct %float2, %float2 : (!torch.float, !torch.float) -> !torch.list<float>
    %1 = torch.aten.__interpolate.size_list_scale_list %arg0, %none, %0, %str, %none, %none, %false : !torch.vtensor<[?,4,8,8],f32>, !torch.none, !torch.list<float>, !torch.str, !torch.none, !torch.none, !torch.bool -> !torch.vtensor<[?,4,16,16],f32>
    return %1 : !torch.vtensor<[?,4,16,16],f32>
  }
}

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

// -----

// index_select over a static table with a run-time index length: the result
// takes its selected extent from the index tensor.

// CHECK-LABEL: func.func @index_select_dim0(
// CHECK: [[LEN:%.+]] = tensor.dim %arg2, %c0
// CHECK: [[EMPTY:%.+]] = tensor.empty([[LEN]]) : tensor<?x8xbf16>
// CHECK: hip.gather({{.*}}) ins({{.*}}, %arg2 : tensor<16x8xbf16>, tensor<?xi64>) outs([[EMPTY]] : tensor<?x8xbf16>) {axis = 0 : i64} : tensor<?x8xbf16>
// CHECK-NOT: torch.
module {
  func.func @index_select_dim0(%table: !torch.vtensor<[16,8],bf16>, %index: !torch.vtensor<[?],si64>) -> !torch.vtensor<[?,8],bf16> {
    %dim = torch.constant.int 0
    %r = torch.aten.index_select %table, %dim, %index : !torch.vtensor<[16,8],bf16>, !torch.int, !torch.vtensor<[?],si64> -> !torch.vtensor<[?,8],bf16>
    return %r : !torch.vtensor<[?,8],bf16>
  }
}

// -----

// A non-zero dim keeps the static extents around the dynamic one; i32 indices
// are accepted.

// CHECK-LABEL: func.func @index_select_dim1(
// CHECK: [[LEN:%.+]] = tensor.dim %arg2, %c0
// CHECK: [[EMPTY:%.+]] = tensor.empty([[LEN]]) : tensor<4x?x2xf16>
// CHECK: hip.gather({{.*}}) ins({{.*}}, %arg2 : tensor<4x6x2xf16>, tensor<?xi32>) outs([[EMPTY]] : tensor<4x?x2xf16>) {axis = 1 : i64} : tensor<4x?x2xf16>
// CHECK-NOT: torch.
module {
  func.func @index_select_dim1(%data: !torch.vtensor<[4,6,2],f16>, %index: !torch.vtensor<[?],si32>) -> !torch.vtensor<[4,?,2],f16> {
    %dim = torch.constant.int 1
    %r = torch.aten.index_select %data, %dim, %index : !torch.vtensor<[4,6,2],f16>, !torch.int, !torch.vtensor<[?],si32> -> !torch.vtensor<[4,?,2],f16>
    return %r : !torch.vtensor<[4,?,2],f16>
  }
}

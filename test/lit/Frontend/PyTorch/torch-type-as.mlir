// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// aten.type_as is one hip.cast to the dtype of its second operand, or nothing
// when the first operand already has it. The graphs are cut from exported
// models.

// RoBERTa, MPNet and M2M100 position ids: cumsum returns i64, the mask is i32.
// CHECK-LABEL: func.func @roberta_position_ids(
// CHECK: %[[MASK:.*]] = hip.cast({{.*}}) ins({{.*}} : tensor<1x128xi1>) outs({{.*}} : tensor<1x128xi32>) {to = 6 : i64} : tensor<1x128xi32>
// CHECK: %[[SUM:.*]] = hip.cumsum({{.*}} : tensor<1x128xi64>
// CHECK: %[[IDS:.*]] = hip.cast({{.*}}) ins(%[[SUM]] : tensor<1x128xi64>) outs({{.*}} : tensor<1x128xi32>) {to = 6 : i64} : tensor<1x128xi32>
// CHECK: hip.mul({{.*}}) ins(%[[IDS]], %[[MASK]] :
// CHECK-NOT: torch.
func.func @roberta_position_ids(%input_ids: !torch.vtensor<[1,128],si64>) -> !torch.vtensor<[1,128],si32> {
  %int1 = torch.constant.int 1
  %int3 = torch.constant.int 3
  %false = torch.constant.bool false
  %none = torch.constant.none
  %ne = torch.aten.ne.Scalar %input_ids, %int1 : !torch.vtensor<[1,128],si64>, !torch.int -> !torch.vtensor<[1,128],i1>
  %mask = torch.aten.to.dtype %ne, %int3, %false, %false, %none : !torch.vtensor<[1,128],i1>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,128],si32>
  %sum = torch.aten.cumsum %mask, %int1, %none : !torch.vtensor<[1,128],si32>, !torch.int, !torch.none -> !torch.vtensor<[1,128],si64>
  %ids = torch.aten.type_as %sum, %mask : !torch.vtensor<[1,128],si64>, !torch.vtensor<[1,128],si32> -> !torch.vtensor<[1,128],si32>
  %r = torch.aten.mul.Tensor %ids, %mask : !torch.vtensor<[1,128],si32>, !torch.vtensor<[1,128],si32> -> !torch.vtensor<[1,128],si32>
  return %r : !torch.vtensor<[1,128],si32>
}

// -----

// DeBERTa relative positions: the scalar keeps its own shape, not that of the
// [128,128] operand it takes the dtype from.
// CHECK-LABEL: func.func @deberta_scalar_same_dtype(
// CHECK-SAME: %[[ZERO:[a-z0-9]+]]: tensor<i64>
// CHECK-NOT: hip.cast
// CHECK: hip.where({{.*}}) ins(%{{[a-z0-9]+}}, %[[ZERO]],
// CHECK-NOT: torch.
func.func @deberta_scalar_same_dtype(%zero: !torch.vtensor<[],si64>, %relative: !torch.vtensor<[128,128],si64>, %cond: !torch.vtensor<[128,128],i1>, %bucket: !torch.vtensor<[128,128],si64>) -> !torch.vtensor<[128,128],si64> {
  %same = torch.aten.type_as %zero, %relative : !torch.vtensor<[],si64>, !torch.vtensor<[128,128],si64> -> !torch.vtensor<[],si64>
  %r = torch.aten.where.self %cond, %same, %bucket : !torch.vtensor<[128,128],i1>, !torch.vtensor<[],si64>, !torch.vtensor<[128,128],si64> -> !torch.vtensor<[128,128],si64>
  return %r : !torch.vtensor<[128,128],si64>
}

// -----

// CHECK-LABEL: func.func @deberta_int_to_float(
// CHECK-SAME: %[[REL:[a-z0-9]+]]: tensor<128x128xi64>
// CHECK: %[[F:.*]] = hip.cast({{.*}}) ins(%[[REL]] : tensor<128x128xi64>) outs({{.*}} : tensor<128x128xf32>) {to = 1 : i64} : tensor<128x128xf32>
// CHECK: hip.where({{.*}}) ins(%{{[a-z0-9]+}}, %[[F]],
// CHECK-NOT: torch.
func.func @deberta_int_to_float(%relative: !torch.vtensor<[128,128],si64>, %bucket: !torch.vtensor<[128,128],f32>, %cond: !torch.vtensor<[128,128],i1>, %other: !torch.vtensor<[128,128],f32>) -> !torch.vtensor<[128,128],f32> {
  %float = torch.aten.type_as %relative, %bucket : !torch.vtensor<[128,128],si64>, !torch.vtensor<[128,128],f32> -> !torch.vtensor<[128,128],f32>
  %r = torch.aten.where.self %cond, %float, %other : !torch.vtensor<[128,128],i1>, !torch.vtensor<[128,128],f32>, !torch.vtensor<[128,128],f32> -> !torch.vtensor<[128,128],f32>
  return %r : !torch.vtensor<[128,128],f32>
}

// -----

// timm EVA attention (vit_small_patch16_lingbot): q takes the dtype of v after
// the rotary embedding, which it already has.
// CHECK-LABEL: func.func @eva_query_same_dtype(
// CHECK-NOT: hip.cast
// CHECK: %[[Q:.*]] = hip.concat(
// CHECK-NOT: hip.cast
// CHECK: return %[[Q]] : tensor<1x6x1029x64xf32>
func.func @eva_query_same_dtype(%prefix: !torch.vtensor<[1,6,5,64],f32>, %rotated: !torch.vtensor<[1,6,1024,64],f32>, %v: !torch.vtensor<[1,6,1029,64],f32>) -> !torch.vtensor<[1,6,1029,64],f32> {
  %int2 = torch.constant.int 2
  %list = torch.prim.ListConstruct %prefix, %rotated : (!torch.vtensor<[1,6,5,64],f32>, !torch.vtensor<[1,6,1024,64],f32>) -> !torch.list<vtensor>
  %q = torch.aten.cat %list, %int2 : !torch.list<vtensor>, !torch.int -> !torch.vtensor<[1,6,1029,64],f32>
  %r = torch.aten.type_as %q, %v : !torch.vtensor<[1,6,1029,64],f32>, !torch.vtensor<[1,6,1029,64],f32> -> !torch.vtensor<[1,6,1029,64],f32>
  return %r : !torch.vtensor<[1,6,1029,64],f32>
}

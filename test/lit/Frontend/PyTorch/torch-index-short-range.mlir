// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Positions from arange(end) and arange(start, end) are constants, as those
// from arange(start, end, step) are. Transformers builds its attention mask
// with this lookup.

// CHECK-LABEL: func.func @range_end
// CHECK-NOT: hip.range
// CHECK: hip.gather({{.*}}) ins({{.*}} : tensor<8xi1>, tensor<1x1x1x8xi64>) outs({{.*}} : tensor<1x1x1x8xi1>)
// CHECK-NOT: hip.gather
// CHECK-NOT: torch.
func.func @range_end(%mask: !torch.vtensor<[1,8],i1>) -> !torch.vtensor<[1,1,1,8],i1> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %int3 = torch.constant.int 3
  %int8 = torch.constant.int 8
  %none = torch.constant.none
  %false = torch.constant.bool false
  %device = torch.constant.device "cuda"
  %rows = torch.aten.arange %int1, %none, %none, %device, %false : !torch.int, !torch.none, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[1],si64>
  %columns = torch.aten.arange %int8, %none, %none, %device, %false : !torch.int, !torch.none, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[8],si64>
  %shifted = torch.aten.add.Scalar %columns, %int0, %int1 : !torch.vtensor<[8],si64>, !torch.int, !torch.int -> !torch.vtensor<[8],si64>
  %r1 = torch.aten.unsqueeze %rows, %int1 : !torch.vtensor<[1],si64>, !torch.int -> !torch.vtensor<[1,1],si64>
  %r2 = torch.aten.unsqueeze %r1, %int2 : !torch.vtensor<[1,1],si64>, !torch.int -> !torch.vtensor<[1,1,1],si64>
  %r3 = torch.aten.unsqueeze %r2, %int3 : !torch.vtensor<[1,1,1],si64>, !torch.int -> !torch.vtensor<[1,1,1,1],si64>
  %c1 = torch.aten.unsqueeze %shifted, %int0 : !torch.vtensor<[8],si64>, !torch.int -> !torch.vtensor<[1,8],si64>
  %c2 = torch.aten.unsqueeze %c1, %int1 : !torch.vtensor<[1,8],si64>, !torch.int -> !torch.vtensor<[1,1,8],si64>
  %c3 = torch.aten.unsqueeze %c2, %int2 : !torch.vtensor<[1,1,8],si64>, !torch.int -> !torch.vtensor<[1,1,1,8],si64>
  %list = torch.prim.ListConstruct %r3, %c3 : (!torch.vtensor<[1,1,1,1],si64>, !torch.vtensor<[1,1,1,8],si64>) -> !torch.list<optional<vtensor>>
  %result = torch.aten.index.Tensor %mask, %list : !torch.vtensor<[1,8],i1>, !torch.list<optional<vtensor>> -> !torch.vtensor<[1,1,1,8],i1>
  return %result : !torch.vtensor<[1,1,1,8],i1>
}

// -----

// CHECK-LABEL: func.func @range_start_end
// CHECK-NOT: hip.range
// CHECK: hip.constant {value = dense<[0, 1]> : tensor<2xi64>}
// CHECK: hip.gather({{.*}}) ins({{.*}} : tensor<2x4xf32>, tensor<2xi64>) outs({{.*}} : tensor<2x2xf32>) {axis = 1 : i64}
// CHECK-NOT: torch.
func.func @range_start_end(%input: !torch.vtensor<[2,4],f32>) -> !torch.vtensor<[2,2],f32> {
  %int0 = torch.constant.int 0
  %int1 = torch.constant.int 1
  %int2 = torch.constant.int 2
  %none = torch.constant.none
  %false = torch.constant.bool false
  %device = torch.constant.device "cuda"
  %range = torch.aten.arange.start %int0, %int2, %none, %none, %device, %false : !torch.int, !torch.int, !torch.none, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[2],si64>
  %rows = torch.aten.unsqueeze %range, %int1 : !torch.vtensor<[2],si64>, !torch.int -> !torch.vtensor<[2,1],si64>
  %list = torch.prim.ListConstruct %rows, %range : (!torch.vtensor<[2,1],si64>, !torch.vtensor<[2],si64>) -> !torch.list<optional<vtensor>>
  %result = torch.aten.index.Tensor %input, %list : !torch.vtensor<[2,4],f32>, !torch.list<optional<vtensor>> -> !torch.vtensor<[2,2],f32>
  return %result : !torch.vtensor<[2,2],f32>
}

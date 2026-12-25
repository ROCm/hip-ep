// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A bicubic resize gathers with one index per axis: arange for the batch and
// the channels, and source rows and columns computed as
// floor(scale * index) clamped to the input. Every one is a function of
// compile-time constants, so they fold to literals. The batch and channel
// indices select everything, so the lookup is one gather per resized axis.

// CHECK-LABEL: func.func @resize_gather(
// CHECK-NOT: hip.range
// CHECK: hip.constant {value = dense<[0, 2]> : tensor<2xi64>} : tensor<2xi64>
// CHECK: [[H:%.+]] = hip.gather({{.*}}) ins({{.*}}, {{.*}} : tensor<1x2x4x4xf32>, tensor<2xi64>) outs({{.*}} : tensor<1x2x2x4xf32>) {axis = 2 : i64} : tensor<1x2x2x4xf32>
// CHECK: hip.gather({{.*}}) ins([[H]], {{.*}} : tensor<1x2x2x4xf32>, tensor<2xi64>) outs({{.*}} : tensor<1x2x2x2xf32>) {axis = 3 : i64} : tensor<1x2x2x2xf32>
// CHECK-NOT: hip.range
// CHECK-NOT: torch.
module {
  func.func @resize_gather(%x: !torch.vtensor<[1,2,4,4],f32>) -> !torch.vtensor<[1,2,2,2],f32> {
    %int0 = torch.constant.int 0
    %int1 = torch.constant.int 1
    %int2 = torch.constant.int 2
    %int3 = torch.constant.int 3
    %int4 = torch.constant.int 4
    %int6 = torch.constant.int 6
    %minus_one = torch.constant.int -1
    %none = torch.constant.none
    %false = torch.constant.bool false
    %scale = torch.constant.float 2.500000e+00
    %device = torch.constant.device "cuda:0"
    %batch = torch.aten.arange.start_step %int0, %int1, %int1, %int4, %none, %none, %none : !torch.int, !torch.int, !torch.int, !torch.int, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[1],si64>
    %batch1 = torch.aten.unsqueeze %batch, %minus_one : !torch.vtensor<[1],si64>, !torch.int -> !torch.vtensor<[1,1],si64>
    %batch2 = torch.aten.unsqueeze %batch1, %minus_one : !torch.vtensor<[1,1],si64>, !torch.int -> !torch.vtensor<[1,1,1],si64>
    %batch3 = torch.aten.unsqueeze %batch2, %minus_one : !torch.vtensor<[1,1,1],si64>, !torch.int -> !torch.vtensor<[1,1,1,1],si64>
    %channel = torch.aten.arange.start_step %int0, %int2, %int1, %int4, %none, %none, %none : !torch.int, !torch.int, !torch.int, !torch.int, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[2],si64>
    %channel1 = torch.aten.unsqueeze %channel, %minus_one : !torch.vtensor<[2],si64>, !torch.int -> !torch.vtensor<[2,1],si64>
    %channel2 = torch.aten.unsqueeze %channel1, %minus_one : !torch.vtensor<[2,1],si64>, !torch.int -> !torch.vtensor<[2,1,1],si64>
    %rows = torch.aten.arange.start_step %int0, %int2, %int1, %none, %int0, %device, %false : !torch.int, !torch.int, !torch.int, !torch.none, !torch.int, !torch.Device, !torch.bool -> !torch.vtensor<[2],si64>
    %rows_f = torch.aten.to.dtype %rows, %int6, %false, %false, %none : !torch.vtensor<[2],si64>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[2],f32>
    %rows_scaled = torch.aten.mul.Scalar %rows_f, %scale : !torch.vtensor<[2],f32>, !torch.float -> !torch.vtensor<[2],f32>
    %rows_col = torch.aten.unsqueeze %rows_scaled, %minus_one : !torch.vtensor<[2],f32>, !torch.int -> !torch.vtensor<[2,1],f32>
    %rows_floor = torch.aten.floor %rows_col : !torch.vtensor<[2,1],f32> -> !torch.vtensor<[2,1],f32>
    %rows_int = torch.aten.to.dtype %rows_floor, %int4, %false, %false, %none : !torch.vtensor<[2,1],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[2,1],si64>
    %rows_clamped = torch.aten.clamp %rows_int, %int0, %int3 : !torch.vtensor<[2,1],si64>, !torch.int, !torch.int -> !torch.vtensor<[2,1],si64>
    %cols = torch.aten.arange.start_step %int0, %int2, %int1, %none, %int0, %device, %false : !torch.int, !torch.int, !torch.int, !torch.none, !torch.int, !torch.Device, !torch.bool -> !torch.vtensor<[2],si64>
    %cols_f = torch.aten.to.dtype %cols, %int6, %false, %false, %none : !torch.vtensor<[2],si64>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[2],f32>
    %cols_scaled = torch.aten.mul.Scalar %cols_f, %scale : !torch.vtensor<[2],f32>, !torch.float -> !torch.vtensor<[2],f32>
    %cols_floor = torch.aten.floor %cols_scaled : !torch.vtensor<[2],f32> -> !torch.vtensor<[2],f32>
    %cols_int = torch.aten.to.dtype %cols_floor, %int4, %false, %false, %none : !torch.vtensor<[2],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[2],si64>
    %cols_clamped = torch.aten.clamp %cols_int, %int0, %int3 : !torch.vtensor<[2],si64>, !torch.int, !torch.int -> !torch.vtensor<[2],si64>
    %indices = torch.prim.ListConstruct %batch3, %channel2, %rows_clamped, %cols_clamped : (!torch.vtensor<[1,1,1,1],si64>, !torch.vtensor<[2,1,1],si64>, !torch.vtensor<[2,1],si64>, !torch.vtensor<[2],si64>) -> !torch.list<vtensor>
    %r = torch.aten.index.Tensor_hacked_twin %x, %indices : !torch.vtensor<[1,2,4,4],f32>, !torch.list<vtensor> -> !torch.vtensor<[1,2,2,2],f32>
    return %r : !torch.vtensor<[1,2,2,2],f32>
  }
}

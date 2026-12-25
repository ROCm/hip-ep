// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A reflection pad indexes with extent - |extent - |i||, where i counts the
// padded positions. Every step is arithmetic on constants, so the rows and
// columns fold to literals and the pad is one gather per axis. Padding a 6x6
// map to 8x8 reflects positions 6 and 7 back to 4 and 3.

// CHECK-LABEL: func.func @reflect_pad(
// CHECK-NOT: hip.range
// CHECK: hip.constant {value = dense<[0, 1, 2, 3, 4, 5, 4, 3]> : tensor<8xi64>} : tensor<8xi64>
// CHECK: hip.gather({{.*}}) ins({{.*}}, {{.*}} : tensor<1x1x6x6xf32>, tensor<8xi64>) outs({{.*}} : tensor<1x1x8x6xf32>) {axis = 2 : i64} : tensor<1x1x8x6xf32>
// CHECK: hip.gather({{.*}}) ins({{.*}}, {{.*}} : tensor<1x1x8x6xf32>, tensor<8xi64>) outs({{.*}} : tensor<1x1x8x8xf32>) {axis = 3 : i64} : tensor<1x1x8x8xf32>
// CHECK-NOT: hip.range
// CHECK-NOT: torch.
module {
  func.func @reflect_pad(%x: !torch.vtensor<[1,1,6,6],f32>) -> !torch.vtensor<[1,1,8,8],f32> {
    %int0 = torch.constant.int 0
    %int1 = torch.constant.int 1
    %int4 = torch.constant.int 4
    %int8 = torch.constant.int 8
    %minus_one = torch.constant.int -1
    %none = torch.constant.none
    %false = torch.constant.bool false
    %device = torch.constant.device "cuda:0"
    %extent = torch.vtensor.literal(dense<5> : tensor<si64>) : !torch.vtensor<[],si64>
    %batch = torch.aten.arange.start_step %int0, %int1, %int1, %int4, %none, %none, %none : !torch.int, !torch.int, !torch.int, !torch.int, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[1],si64>
    %batch1 = torch.aten.unsqueeze %batch, %minus_one : !torch.vtensor<[1],si64>, !torch.int -> !torch.vtensor<[1,1],si64>
    %batch2 = torch.aten.unsqueeze %batch1, %minus_one : !torch.vtensor<[1,1],si64>, !torch.int -> !torch.vtensor<[1,1,1],si64>
    %batch3 = torch.aten.unsqueeze %batch2, %minus_one : !torch.vtensor<[1,1,1],si64>, !torch.int -> !torch.vtensor<[1,1,1,1],si64>
    %channel = torch.aten.arange.start_step %int0, %int1, %int1, %int4, %none, %none, %none : !torch.int, !torch.int, !torch.int, !torch.int, !torch.none, !torch.none, !torch.none -> !torch.vtensor<[1],si64>
    %channel1 = torch.aten.unsqueeze %channel, %minus_one : !torch.vtensor<[1],si64>, !torch.int -> !torch.vtensor<[1,1],si64>
    %channel2 = torch.aten.unsqueeze %channel1, %minus_one : !torch.vtensor<[1,1],si64>, !torch.int -> !torch.vtensor<[1,1,1],si64>
    %r0 = torch.aten.arange.start_step %int0, %int8, %int1, %none, %int0, %device, %false : !torch.int, !torch.int, !torch.int, !torch.none, !torch.int, !torch.Device, !torch.bool -> !torch.vtensor<[8],si64>
    %r1 = torch.aten.abs %r0 : !torch.vtensor<[8],si64> -> !torch.vtensor<[8],si64>
    %r2 = torch.aten.sub.Tensor %extent, %r1, %int1 : !torch.vtensor<[],si64>, !torch.vtensor<[8],si64>, !torch.int -> !torch.vtensor<[8],si64>
    %r3 = torch.aten.abs %r2 : !torch.vtensor<[8],si64> -> !torch.vtensor<[8],si64>
    %r4 = torch.aten.sub.Tensor %extent, %r3, %int1 : !torch.vtensor<[],si64>, !torch.vtensor<[8],si64>, !torch.int -> !torch.vtensor<[8],si64>
    %rows = torch.aten.unsqueeze %r4, %minus_one : !torch.vtensor<[8],si64>, !torch.int -> !torch.vtensor<[8,1],si64>
    %c0 = torch.aten.arange.start_step %int0, %int8, %int1, %none, %int0, %device, %false : !torch.int, !torch.int, !torch.int, !torch.none, !torch.int, !torch.Device, !torch.bool -> !torch.vtensor<[8],si64>
    %c1 = torch.aten.abs %c0 : !torch.vtensor<[8],si64> -> !torch.vtensor<[8],si64>
    %c2 = torch.aten.sub.Tensor %extent, %c1, %int1 : !torch.vtensor<[],si64>, !torch.vtensor<[8],si64>, !torch.int -> !torch.vtensor<[8],si64>
    %c3 = torch.aten.abs %c2 : !torch.vtensor<[8],si64> -> !torch.vtensor<[8],si64>
    %cols = torch.aten.sub.Tensor %extent, %c3, %int1 : !torch.vtensor<[],si64>, !torch.vtensor<[8],si64>, !torch.int -> !torch.vtensor<[8],si64>
    %indices = torch.prim.ListConstruct %batch3, %channel2, %rows, %cols : (!torch.vtensor<[1,1,1,1],si64>, !torch.vtensor<[1,1,1],si64>, !torch.vtensor<[8,1],si64>, !torch.vtensor<[8],si64>) -> !torch.list<vtensor>
    %r = torch.aten.index.Tensor_hacked_twin %x, %indices : !torch.vtensor<[1,1,6,6],f32>, !torch.list<vtensor> -> !torch.vtensor<[1,1,8,8],f32>
    return %r : !torch.vtensor<[1,1,8,8],f32>
  }
}

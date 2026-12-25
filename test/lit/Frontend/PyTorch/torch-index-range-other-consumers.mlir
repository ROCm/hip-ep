// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A resize computes its interpolation weights from the same coordinates it
// indexes with, so the range also feeds arithmetic that is not coordinate
// arithmetic. The weights read the same values from a literal as from the
// range, so the range still folds and the lookup stays one gather.

// CHECK-LABEL: func.func @index_and_weights(
// CHECK-NOT: hip.range
// CHECK: hip.gather({{.*}}) ins({{.*}}, {{.*}} : tensor<1x4xf32>, tensor<2xi64>) outs({{.*}} : tensor<1x2xf32>) {axis = 1 : i64}
// CHECK-NOT: hip.range
// CHECK-NOT: torch.
module {
  func.func @index_and_weights(%x: !torch.vtensor<[1,4],f32>, %w: !torch.vtensor<[2],f32>) -> (!torch.vtensor<[1,2],f32>, !torch.vtensor<[2],f32>) {
    %int0 = torch.constant.int 0
    %int1 = torch.constant.int 1
    %int2 = torch.constant.int 2
    %int6 = torch.constant.int 6
    %none = torch.constant.none
    %false = torch.constant.bool false
    %device = torch.constant.device "cuda:0"
    %range = torch.aten.arange.start_step %int0, %int2, %int1, %none, %int0, %device, %false : !torch.int, !torch.int, !torch.int, !torch.none, !torch.int, !torch.Device, !torch.bool -> !torch.vtensor<[2],si64>
    %batch = torch.vtensor.literal(dense<0> : tensor<1x1xsi64>) : !torch.vtensor<[1,1],si64>
    %row = torch.aten.unsqueeze %range, %int0 : !torch.vtensor<[2],si64>, !torch.int -> !torch.vtensor<[1,2],si64>
    %indices = torch.prim.ListConstruct %batch, %row : (!torch.vtensor<[1,1],si64>, !torch.vtensor<[1,2],si64>) -> !torch.list<vtensor>
    %lookup = torch.aten.index.Tensor_hacked_twin %x, %indices : !torch.vtensor<[1,4],f32>, !torch.list<vtensor> -> !torch.vtensor<[1,2],f32>
    %as_float = torch.aten.to.dtype %range, %int6, %false, %false, %none : !torch.vtensor<[2],si64>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[2],f32>
    %weights = torch.aten.mul.Tensor %as_float, %w : !torch.vtensor<[2],f32>, !torch.vtensor<[2],f32> -> !torch.vtensor<[2],f32>
    return %lookup, %weights : !torch.vtensor<[1,2],f32>, !torch.vtensor<[2],f32>
  }
}

// -----

// The range may also feed a list that is not an index list, such as the
// concatenation of two interpolation weights.

// CHECK-LABEL: func.func @list_elsewhere(
// CHECK-NOT: hip.range
// CHECK: hip.gather(
// CHECK-NOT: hip.range
// CHECK-NOT: torch.
module {
  func.func @list_elsewhere(%x: !torch.vtensor<[1,4],f32>) -> (!torch.vtensor<[1,2],f32>, !torch.vtensor<[4],si64>) {
    %int0 = torch.constant.int 0
    %int1 = torch.constant.int 1
    %int2 = torch.constant.int 2
    %none = torch.constant.none
    %false = torch.constant.bool false
    %device = torch.constant.device "cuda:0"
    %range = torch.aten.arange.start_step %int0, %int2, %int1, %none, %int0, %device, %false : !torch.int, !torch.int, !torch.int, !torch.none, !torch.int, !torch.Device, !torch.bool -> !torch.vtensor<[2],si64>
    %batch = torch.vtensor.literal(dense<0> : tensor<1x1xsi64>) : !torch.vtensor<[1,1],si64>
    %row = torch.aten.unsqueeze %range, %int0 : !torch.vtensor<[2],si64>, !torch.int -> !torch.vtensor<[1,2],si64>
    %indices = torch.prim.ListConstruct %batch, %row : (!torch.vtensor<[1,1],si64>, !torch.vtensor<[1,2],si64>) -> !torch.list<vtensor>
    %lookup = torch.aten.index.Tensor_hacked_twin %x, %indices : !torch.vtensor<[1,4],f32>, !torch.list<vtensor> -> !torch.vtensor<[1,2],f32>
    %pair = torch.prim.ListConstruct %range, %range : (!torch.vtensor<[2],si64>, !torch.vtensor<[2],si64>) -> !torch.list<vtensor>
    %joined = torch.aten.cat %pair, %int0 : !torch.list<vtensor>, !torch.int -> !torch.vtensor<[4],si64>
    return %lookup, %joined : !torch.vtensor<[1,2],f32>, !torch.vtensor<[4],si64>
  }
}

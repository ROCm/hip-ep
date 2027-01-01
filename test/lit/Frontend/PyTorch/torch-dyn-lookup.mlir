// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Token embedding, positions and a scalar power over a dynamic batch and
// sequence length: the length of arange(seq) is the size of the sequence
// dimension, so the position lookup adds to the token lookup.

// CHECK-LABEL: func.func @main(
// CHECK-SAME: tensor<?x?xi64>) -> tensor<?x?x16xf32>
// CHECK: [[SEQ:%.+]] = tensor.dim %arg1, %c1
// CHECK: [[EMPTY:%.+]] = tensor.empty([[SEQ]]) : tensor<?xi64>
// CHECK: hip.range([[CTX:%[a-z0-9_]+]]) ins({{.*}} : tensor<i64>, tensor<i64>, tensor<i64>) outs([[EMPTY]] : tensor<?xi64>)
// CHECK: hip.gather([[CTX]]) ins({{.*}} : tensor<50x16xf32>, tensor<?xi64>) outs({{.*}} : tensor<?x16xf32>)
// CHECK: hip.gather([[CTX]]) ins({{.*}} : tensor<50x16xf32>, tensor<?x?xi64>) outs({{.*}} : tensor<?x?x16xf32>)
// CHECK: [[SUM:%.+]] = hip.add([[CTX]])
// CHECK: hip.mul([[CTX]]) ins([[SUM]], [[SUM]] : tensor<?x?x16xf32>, tensor<?x?x16xf32>) outs({{.*}} : tensor<?x?x16xf32>)
// CHECK-NOT: torch.
module {
  func.func @main(%arg0: !torch.vtensor<[?,?],si64>) -> !torch.vtensor<[?,?,16],f32> {
    %int0 = torch.constant.int 0
    %int1 = torch.constant.int 1
    %int2 = torch.constant.int 2
    %int-1 = torch.constant.int -1
    %int4 = torch.constant.int 4
    %false = torch.constant.bool false
    %none = torch.constant.none
    %table = torch.vtensor.literal(dense<1.000000e-01> : tensor<50x16xf32>) : !torch.vtensor<[50,16],f32>
    %seq = torch.aten.size.int %arg0, %int1 : !torch.vtensor<[?,?],si64>, !torch.int -> !torch.int
    %dev = torch.constant.device "cuda:0"
    %pos = torch.aten.arange.start_step %int0, %seq, %int1, %int4, %none, %dev, %false : !torch.int, !torch.int, !torch.int, !torch.int, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[?],si64>
    %p = torch.aten.embedding %table, %pos, %int-1, %false, %false : !torch.vtensor<[50,16],f32>, !torch.vtensor<[?],si64>, !torch.int, !torch.bool, !torch.bool -> !torch.vtensor<[?,16],f32>
    %e = torch.aten.embedding %table, %arg0, %int-1, %false, %false : !torch.vtensor<[50,16],f32>, !torch.vtensor<[?,?],si64>, !torch.int, !torch.bool, !torch.bool -> !torch.vtensor<[?,?,16],f32>
    %sum = torch.aten.add.Tensor %e, %p, %int1 : !torch.vtensor<[?,?,16],f32>, !torch.vtensor<[?,16],f32>, !torch.int -> !torch.vtensor<[?,?,16],f32>
    %sq = torch.aten.pow.Tensor_Scalar %sum, %int2 : !torch.vtensor<[?,?,16],f32>, !torch.int -> !torch.vtensor<[?,?,16],f32>
    return %sq : !torch.vtensor<[?,?,16],f32>
  }
}

// -----

// An empty tensor sized from a run-time dim takes that dim as its extent.

// CHECK-LABEL: func.func @empty_dynamic_size(
// CHECK: [[DIM:%.+]] = tensor.dim
// CHECK: tensor.empty([[DIM]]) : tensor<?x4xf32>
// CHECK-NOT: torch.
module {
  func.func @empty_dynamic_size(%arg0: !torch.vtensor<[?,8],f32>) -> !torch.vtensor<[?,4],f32> {
    %int0 = torch.constant.int 0
    %int4 = torch.constant.int 4
    %dtype = torch.constant.int 6
    %none = torch.constant.none
    %device = torch.constant.device "cuda"
    %false = torch.constant.bool false
    %batch = torch.aten.size.int %arg0, %int0 : !torch.vtensor<[?,8],f32>, !torch.int -> !torch.int
    %size = torch.prim.ListConstruct %batch, %int4 : (!torch.int, !torch.int) -> !torch.list<int>
    %r = torch.aten.empty.memory_format %size, %dtype, %none, %device, %false, %none : !torch.list<int>, !torch.int, !torch.none, !torch.Device, !torch.bool, !torch.none -> !torch.vtensor<[?,4],f32>
    return %r : !torch.vtensor<[?,4],f32>
  }
}

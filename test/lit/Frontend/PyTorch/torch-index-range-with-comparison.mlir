// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A causal mask lookup indexes a padding mask with position ranges and compares
// the same ranges to build the triangular mask. The comparison reads the same
// values from a folded range, so the ranges still fold to literals and the
// lookup lowers to one gather with no run-time range kernel.

// CHECK-LABEL: func.func @mask(
// CHECK-NOT: hip.range
// CHECK: hip.gather(
// CHECK-NOT: hip.range
// CHECK-NOT: torch.
module {
  func.func @mask(%padding: !torch.vtensor<[1,4],si64>) -> (!torch.vtensor<[1,1,4,1],si64>, !torch.vtensor<[1,1,4,4],i1>) {
    %int0 = torch.constant.int 0
    %int1 = torch.constant.int 1
    %int2 = torch.constant.int 2
    %int3 = torch.constant.int 3
    %int4 = torch.constant.int 4
    %none = torch.constant.none
    %false = torch.constant.bool false
    %device = torch.constant.device "cuda:0"
    %batch = torch.aten.arange.start_step %int0, %int1, %int1, %none, %int0, %device, %false : !torch.int, !torch.int, !torch.int, !torch.none, !torch.int, !torch.Device, !torch.bool -> !torch.vtensor<[1],si64>
    %positions = torch.aten.arange.start_step %int0, %int4, %int1, %none, %int0, %device, %false : !torch.int, !torch.int, !torch.int, !torch.none, !torch.int, !torch.Device, !torch.bool -> !torch.vtensor<[4],si64>
    %batch1 = torch.aten.unsqueeze %batch, %int1 : !torch.vtensor<[1],si64>, !torch.int -> !torch.vtensor<[1,1],si64>
    %batch2 = torch.aten.unsqueeze %batch1, %int2 : !torch.vtensor<[1,1],si64>, !torch.int -> !torch.vtensor<[1,1,1],si64>
    %batch4 = torch.aten.unsqueeze %batch2, %int3 : !torch.vtensor<[1,1,1],si64>, !torch.int -> !torch.vtensor<[1,1,1,1],si64>
    %rows0 = torch.aten.unsqueeze %positions, %int0 : !torch.vtensor<[4],si64>, !torch.int -> !torch.vtensor<[1,4],si64>
    %rows1 = torch.aten.unsqueeze %rows0, %int1 : !torch.vtensor<[1,4],si64>, !torch.int -> !torch.vtensor<[1,1,4],si64>
    %rows = torch.aten.unsqueeze %rows1, %int3 : !torch.vtensor<[1,1,4],si64>, !torch.int -> !torch.vtensor<[1,1,4,1],si64>
    %cols = torch.aten.unsqueeze %rows1, %int2 : !torch.vtensor<[1,1,4],si64>, !torch.int -> !torch.vtensor<[1,1,1,4],si64>
    %triangle = torch.aten.le.Tensor %cols, %rows : !torch.vtensor<[1,1,1,4],si64>, !torch.vtensor<[1,1,4,1],si64> -> !torch.vtensor<[1,1,4,4],i1>
    %indices = torch.prim.ListConstruct %batch4, %rows : (!torch.vtensor<[1,1,1,1],si64>, !torch.vtensor<[1,1,4,1],si64>) -> !torch.list<vtensor>
    %lookup = torch.aten.index.Tensor_hacked_twin %padding, %indices : !torch.vtensor<[1,4],si64>, !torch.list<vtensor> -> !torch.vtensor<[1,1,4,1],si64>
    return %lookup, %triangle : !torch.vtensor<[1,1,4,1],si64>, !torch.vtensor<[1,1,4,4],i1>
  }
}

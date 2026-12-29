// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// A range that is itself a graph result keeps its device semantics and is not
// folded, so the index it feeds has no literal to lower and must be refused.

module {
  func.func @range_escapes(%x: !torch.vtensor<[1,4],f32>) -> (!torch.vtensor<[1,2],f32>, !torch.vtensor<[2],si64>) {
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
    // expected-error@+1 {{failed to legalize operation 'torch.aten.index.Tensor_hacked_twin'}}
    %lookup = torch.aten.index.Tensor_hacked_twin %x, %indices : !torch.vtensor<[1,4],f32>, !torch.list<vtensor> -> !torch.vtensor<[1,2],f32>
    return %lookup, %range : !torch.vtensor<[1,2],f32>, !torch.vtensor<[2],si64>
  }
}

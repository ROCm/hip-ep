// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// The gather writes zero for an out-of-range index where PyTorch raises, so a
// column index must be provably in range: an argmax over an axis no longer than
// the one it indexes. A graph input has no bound, and an argmax over a longer
// axis can exceed the indexed one.

module {
  func.func @unbounded_columns(%hidden: !torch.vtensor<[1,4,3],f32>, %columns: !torch.vtensor<[1],si64>) -> !torch.vtensor<[1,3],f32> {
    %rows = torch.vtensor.literal(dense<0> : tensor<1xsi64>) : !torch.vtensor<[1],si64>
    %indices = torch.prim.ListConstruct %rows, %columns : (!torch.vtensor<[1],si64>, !torch.vtensor<[1],si64>) -> !torch.list<vtensor>
    // expected-error@+1 {{failed to legalize operation 'torch.aten.index.Tensor_hacked_twin'}}
    %r = torch.aten.index.Tensor_hacked_twin %hidden, %indices : !torch.vtensor<[1,4,3],f32>, !torch.list<vtensor> -> !torch.vtensor<[1,3],f32>
    return %r : !torch.vtensor<[1,3],f32>
  }
}

// -----

module {
  func.func @argmax_axis_too_long(%hidden: !torch.vtensor<[1,4,3],f32>, %ids: !torch.vtensor<[1,9],si64>) -> !torch.vtensor<[1,3],f32> {
    %minus_one = torch.constant.int -1
    %false = torch.constant.bool false
    %rows = torch.vtensor.literal(dense<0> : tensor<1xsi64>) : !torch.vtensor<[1],si64>
    %values, %columns = torch.aten.max.dim %ids, %minus_one, %false : !torch.vtensor<[1,9],si64>, !torch.int, !torch.bool -> !torch.vtensor<[1],si64>, !torch.vtensor<[1],si64>
    %indices = torch.prim.ListConstruct %rows, %columns : (!torch.vtensor<[1],si64>, !torch.vtensor<[1],si64>) -> !torch.list<vtensor>
    // expected-error@+1 {{failed to legalize operation 'torch.aten.index.Tensor_hacked_twin'}}
    %r = torch.aten.index.Tensor_hacked_twin %hidden, %indices : !torch.vtensor<[1,4,3],f32>, !torch.list<vtensor> -> !torch.vtensor<[1,3],f32>
    return %r : !torch.vtensor<[1,3],f32>
  }
}

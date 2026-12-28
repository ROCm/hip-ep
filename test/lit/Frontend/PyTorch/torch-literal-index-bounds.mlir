// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// HIP gather and gather_elements write zero for an out-of-range index where
// PyTorch raises, and gather_elements wraps a negative index that torch.gather
// forbids. Literal indices are checked at compile time and the out-of-range
// ones are rejected. In-range literals and runtime indices still lower; see
// torch-literal-index-bounds-valid.mlir.

module {
  func.func @index_tensor_oob(%table: !torch.vtensor<[3,2],f32>) -> !torch.vtensor<[1,2],f32> {
    %idx = torch.vtensor.literal(dense<[3]> : tensor<1xsi64>) : !torch.vtensor<[1],si64>
    %list = torch.prim.ListConstruct %idx : (!torch.vtensor<[1],si64>) -> !torch.list<vtensor>
    // expected-error@+1 {{failed to legalize operation 'torch.aten.index.Tensor_hacked_twin'}}
    %r = torch.aten.index.Tensor_hacked_twin %table, %list : !torch.vtensor<[3,2],f32>, !torch.list<vtensor> -> !torch.vtensor<[1,2],f32>
    return %r : !torch.vtensor<[1,2],f32>
  }
}

// -----

module {
  func.func @index_tensor_too_negative(%table: !torch.vtensor<[3,2],f32>) -> !torch.vtensor<[1,2],f32> {
    %idx = torch.vtensor.literal(dense<[-4]> : tensor<1xsi64>) : !torch.vtensor<[1],si64>
    %list = torch.prim.ListConstruct %idx : (!torch.vtensor<[1],si64>) -> !torch.list<vtensor>
    // expected-error@+1 {{failed to legalize operation 'torch.aten.index.Tensor_hacked_twin'}}
    %r = torch.aten.index.Tensor_hacked_twin %table, %list : !torch.vtensor<[3,2],f32>, !torch.list<vtensor> -> !torch.vtensor<[1,2],f32>
    return %r : !torch.vtensor<[1,2],f32>
  }
}

// -----

module {
  func.func @gather_negative(%data: !torch.vtensor<[3],f32>) -> !torch.vtensor<[1],f32> {
    %dim = torch.constant.int 0
    %idx = torch.vtensor.literal(dense<[-1]> : tensor<1xsi64>) : !torch.vtensor<[1],si64>
    %false = torch.constant.bool false
    // expected-error@+1 {{failed to legalize operation 'torch.aten.gather'}}
    %r = torch.aten.gather %data, %dim, %idx, %false : !torch.vtensor<[3],f32>, !torch.int, !torch.vtensor<[1],si64>, !torch.bool -> !torch.vtensor<[1],f32>
    return %r : !torch.vtensor<[1],f32>
  }
}

// -----

module {
  func.func @gather_oob(%data: !torch.vtensor<[3],f32>) -> !torch.vtensor<[1],f32> {
    %dim = torch.constant.int 0
    %idx = torch.vtensor.literal(dense<[3]> : tensor<1xsi64>) : !torch.vtensor<[1],si64>
    %false = torch.constant.bool false
    // expected-error@+1 {{failed to legalize operation 'torch.aten.gather'}}
    %r = torch.aten.gather %data, %dim, %idx, %false : !torch.vtensor<[3],f32>, !torch.int, !torch.vtensor<[1],si64>, !torch.bool -> !torch.vtensor<[1],f32>
    return %r : !torch.vtensor<[1],f32>
  }
}

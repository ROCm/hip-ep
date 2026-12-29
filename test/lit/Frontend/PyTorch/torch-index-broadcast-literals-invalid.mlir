// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// The gather writes zero for an out-of-range index where PyTorch raises, so a
// literal index outside its axis must not lower.

module {
  func.func @out_of_range(%data: !torch.vtensor<[1,4],si64>) -> !torch.vtensor<[1,1,2,1],si64> {
    %batch = torch.vtensor.literal(dense<0> : tensor<1x1x1x1xsi64>) : !torch.vtensor<[1,1,1,1],si64>
    %position = torch.vtensor.literal(dense<[[[[0], [4]]]]> : tensor<1x1x2x1xsi64>) : !torch.vtensor<[1,1,2,1],si64>
    %indices = torch.prim.ListConstruct %batch, %position : (!torch.vtensor<[1,1,1,1],si64>, !torch.vtensor<[1,1,2,1],si64>) -> !torch.list<vtensor>
    // expected-error@+1 {{failed to legalize operation 'torch.aten.index.Tensor_hacked_twin'}}
    %r = torch.aten.index.Tensor_hacked_twin %data, %indices : !torch.vtensor<[1,4],si64>, !torch.list<vtensor> -> !torch.vtensor<[1,1,2,1],si64>
    return %r : !torch.vtensor<[1,1,2,1],si64>
  }
}

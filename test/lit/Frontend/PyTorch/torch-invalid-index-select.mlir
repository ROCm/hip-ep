// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// A literal index outside the indexed extent is rejected rather than lowered
// to a gather that would silently read zero.

module {
  func.func @main(%data: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,2],f32> {
    %dim = torch.constant.int 1
    %index = torch.vtensor.literal(dense<[3, 0]> : tensor<2xsi64>) : !torch.vtensor<[2],si64>
    // expected-error@+1 {{failed to legalize operation 'torch.aten.index_select'}}
    %result = torch.aten.index_select %data, %dim, %index : !torch.vtensor<[2,3],f32>, !torch.int, !torch.vtensor<[2],si64> -> !torch.vtensor<[2,2],f32>
    return %result : !torch.vtensor<[2,2],f32>
  }
}

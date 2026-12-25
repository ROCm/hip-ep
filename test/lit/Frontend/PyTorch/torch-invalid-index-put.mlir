// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// A literal coordinate outside the indexed extent is rejected.

module {
  func.func @main(%data: !torch.vtensor<[2,3],f32>, %values: !torch.vtensor<[2],f32>) -> !torch.vtensor<[2,3],f32> {
    %rows = torch.vtensor.literal(dense<[0, -3]> : tensor<2xsi64>) : !torch.vtensor<[2],si64>
    %cols = torch.vtensor.literal(dense<[2, 0]> : tensor<2xsi64>) : !torch.vtensor<[2],si64>
    %indices = torch.prim.ListConstruct %rows, %cols : (!torch.vtensor<[2],si64>, !torch.vtensor<[2],si64>) -> !torch.list<vtensor>
    %false = torch.constant.bool false
    // expected-error@+1 {{failed to legalize operation 'torch.aten.index_put'}}
    %result = torch.aten.index_put %data, %indices, %values, %false : !torch.vtensor<[2,3],f32>, !torch.list<vtensor>, !torch.vtensor<[2],f32>, !torch.bool -> !torch.vtensor<[2,3],f32>
    return %result : !torch.vtensor<[2,3],f32>
  }
}

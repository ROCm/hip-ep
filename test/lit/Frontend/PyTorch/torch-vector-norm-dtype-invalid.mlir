// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// A dtype that differs from the input's converts the result, which the norm
// kernel does not do, so it must not lower.

module {
  func.func @other_dtype(%input: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2],f16> {
    %ord = torch.constant.int 2
    %float16 = torch.constant.int 5
    %axis = torch.constant.int -1
    %dims = torch.prim.ListConstruct %axis : (!torch.int) -> !torch.list<int>
    %keep = torch.constant.bool false
    // expected-error@+1 {{failed to legalize operation 'torch.aten.linalg_vector_norm'}}
    %out = torch.aten.linalg_vector_norm %input, %ord, %dims, %keep, %float16 : !torch.vtensor<[2,3],f32>, !torch.int, !torch.list<int>, !torch.bool, !torch.int -> !torch.vtensor<[2],f16>
    return %out : !torch.vtensor<[2],f16>
  }
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// An assertion that the ranges do not imply is a guard nothing enforces, so the
// graph is rejected rather than run without it.

module {
  func.func @unprovable_bound(%arg0: !torch.vtensor<[?,4],f32>) -> !torch.vtensor<[?,4],f32> {
    %int0 = torch.constant.int 0
    %int3 = torch.constant.int 3
    %s0 = torch.symbolic_int "s0" {min_val = 2, max_val = 64} : !torch.int
    torch.bind_symbolic_shape %arg0, [%s0], affine_map<()[s0] -> (s0, 4)> : !torch.vtensor<[?,4],f32>
    %size = torch.aten.size.int %arg0, %int0 : !torch.vtensor<[?,4],f32>, !torch.int -> !torch.int
    %ge = torch.aten.ge.int %size, %int3 : !torch.int, !torch.int -> !torch.bool
    // expected-error @below {{cannot prove this assertion holds for every size the export admits}}
    torch.runtime.assert %ge, "batch >= 3"
    return %arg0 : !torch.vtensor<[?,4],f32>
  }
}


// -----

// A constant-false assertion is never dropped.

module {
  func.func @constant_false(%arg0: !torch.vtensor<[?,4],f32>) -> !torch.vtensor<[?,4],f32> {
    %false = torch.constant.bool false
    // expected-error @below {{cannot prove this assertion holds for every size the export admits}}
    torch.runtime.assert %false, "never"
    return %arg0 : !torch.vtensor<[?,4],f32>
  }
}

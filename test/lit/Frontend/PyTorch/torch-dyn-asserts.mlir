// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A runtime assertion that holds for every size the export admits restates an
// input constraint, which the runtime checks before each run, so it is erased.

// CHECK-LABEL: func.func @provable_bound(
// CHECK-NOT: torch.
module {
  func.func @provable_bound(%arg0: !torch.vtensor<[?,4],f32>) -> !torch.vtensor<[?,4],f32> {
    %int0 = torch.constant.int 0
    %int2 = torch.constant.int 2
    %int65 = torch.constant.int 65
    %s0 = torch.symbolic_int "s0" {min_val = 2, max_val = 64} : !torch.int
    torch.bind_symbolic_shape %arg0, [%s0], affine_map<()[s0] -> (s0, 4)> : !torch.vtensor<[?,4],f32>
    %size = torch.aten.size.int %arg0, %int0 : !torch.vtensor<[?,4],f32>, !torch.int -> !torch.int
    %ge = torch.aten.ge.int %size, %int2 : !torch.int, !torch.int -> !torch.bool
    torch.runtime.assert %ge, "batch >= 2"
    %lt = torch.aten.lt.int %s0, %int65 : !torch.int, !torch.int -> !torch.bool
    torch.runtime.assert %lt, "batch < 65"
    return %arg0 : !torch.vtensor<[?,4],f32>
  }
}

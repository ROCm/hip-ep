// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics -split-input-file

// A -1 entry cannot be inferred when the tensor has no elements.
func.func @main(%x: !torch.vtensor<[0,3],f32>) -> !torch.vtensor<[3,0],f32> {
  %a = torch.constant.int 3
  %b = torch.constant.int -1
  %sizes = torch.prim.ListConstruct %a, %b : (!torch.int, !torch.int) -> !torch.list<int>
  // expected-error @below {{failed to legalize operation 'torch.aten.view'}}
  %y = torch.aten.view %x, %sizes : !torch.vtensor<[0,3],f32>, !torch.list<int> -> !torch.vtensor<[3,0],f32>
  return %y : !torch.vtensor<[3,0],f32>
}

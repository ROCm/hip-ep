// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: not hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip 2>&1 | FileCheck %s

// Uneven bins overlap and are not lowered.
// CHECK: failed to legalize operation 'torch.aten.adaptive_avg_pool2d'
func.func @uneven(%x: !torch.vtensor<[1,3,7,7],f32>) -> !torch.vtensor<[1,3,3,3],f32> {
  %c3 = torch.constant.int 3
  %s = torch.prim.ListConstruct %c3, %c3 : (!torch.int, !torch.int) -> !torch.list<int>
  %r = torch.aten.adaptive_avg_pool2d %x, %s : !torch.vtensor<[1,3,7,7],f32>, !torch.list<int> -> !torch.vtensor<[1,3,3,3],f32>
  return %r : !torch.vtensor<[1,3,3,3],f32>
}

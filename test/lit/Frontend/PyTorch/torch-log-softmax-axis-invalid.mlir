// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: not hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip 2>&1 | FileCheck %s

// The log softmax kernel reads the last axis only.
// CHECK: failed to legalize operation 'torch.aten.log_softmax.int'
func.func @log_softmax_axis0(%x: !torch.vtensor<[2,5],f32>) -> !torch.vtensor<[2,5],f32> {
  %dim = torch.constant.int 0
  %none = torch.constant.none
  %r = torch.aten.log_softmax.int %x, %dim, %none : !torch.vtensor<[2,5],f32>, !torch.int, !torch.none -> !torch.vtensor<[2,5],f32>
  return %r : !torch.vtensor<[2,5],f32>
}

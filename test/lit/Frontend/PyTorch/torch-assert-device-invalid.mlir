// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: not hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip 2>&1 | FileCheck %s

// An asserted device that is not the compile device is not provable.

// CHECK: failed to legalize operation 'torch.aten._assert_tensor_metadata'
func.func @cast_on_cpu(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %none = torch.constant.none
  %dtype = torch.constant.int 6
  %layout = torch.constant.int 0
  %device = torch.constant.device "cpu"
  "torch.aten._assert_tensor_metadata"(%x, %none, %none, %dtype, %device, %layout) : (!torch.vtensor<[2,3],f32>, !torch.none, !torch.none, !torch.int, !torch.Device, !torch.int) -> ()
  return %x : !torch.vtensor<[2,3],f32>
}

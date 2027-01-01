// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Export asserts the device of a tensor it casts. Every tensor of the graph is
// on the compile device, so an assertion that names it is erased.

// CHECK-LABEL: func.func @cast_on_device(
// CHECK-NOT: torch.
func.func @cast_on_device(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %none = torch.constant.none
  %dtype = torch.constant.int 6
  %layout = torch.constant.int 0
  %device = torch.constant.device "cuda:0"
  "torch.aten._assert_tensor_metadata"(%x, %none, %none, %dtype, %device, %layout) : (!torch.vtensor<[2,3],f32>, !torch.none, !torch.none, !torch.int, !torch.Device, !torch.int) -> ()
  return %x : !torch.vtensor<[2,3],f32>
}

// The strided layout holds for a computed value as well.

// CHECK-LABEL: func.func @cast_result_on_device(
// CHECK-NOT: torch.aten._assert_tensor_metadata
func.func @cast_result_on_device(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
  %none = torch.constant.none
  %dtype = torch.constant.int 6
  %layout = torch.constant.int 0
  %device = torch.constant.device "cuda:0"
  %y = torch.aten.neg %x : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
  "torch.aten._assert_tensor_metadata"(%y, %none, %none, %dtype, %device, %layout) : (!torch.vtensor<[2,3],f32>, !torch.none, !torch.none, !torch.int, !torch.Device, !torch.int) -> ()
  return %y : !torch.vtensor<[2,3],f32>
}

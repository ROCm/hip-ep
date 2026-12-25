// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// The importer passes dim=None, which the type converter erases. A one-to-one
// adaptor cannot represent the erased operand, so this single-element case
// must match through the one-to-N adaptor.

// CHECK-LABEL: func.func @singleton(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<1xf32>) -> tensor<1xf32>
// CHECK: return [[IN]] : tensor<1xf32>
// CHECK-NOT: torch.
module {
  func.func @singleton(%x: !torch.vtensor<[1],f32>) -> !torch.vtensor<[1],f32> {
    %false = torch.constant.bool false
    %none = torch.constant.none
    %values, %inverse, %counts = torch.aten.unique_consecutive %x, %false, %false, %none : !torch.vtensor<[1],f32>, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1],f32>, !torch.vtensor<[0],si64>, !torch.vtensor<[0],si64>
    return %values : !torch.vtensor<[1],f32>
  }
}

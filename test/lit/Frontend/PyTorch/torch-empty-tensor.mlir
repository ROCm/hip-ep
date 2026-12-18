// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

module {
  func.func @identity_cast(%x: !torch.vtensor<[0,3],f32>) -> !torch.vtensor<[0,3],f32> {
    %dtype = torch.constant.int 6
    %false = torch.constant.bool false
    %none = torch.constant.none
    %y = torch.aten.to.dtype %x, %dtype, %false, %false, %none : !torch.vtensor<[0,3],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[0,3],f32>
    return %y : !torch.vtensor<[0,3],f32>
  }
}

// CHECK-LABEL: func.func @identity_cast(
// CHECK-SAME: %{{.*}}: !hip.context, %[[X:.*]]: tensor<0x3xf32>) -> tensor<0x3xf32>
// CHECK-NOT: hip.cast
// CHECK: return %[[X]]

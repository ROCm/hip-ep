// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// ATen returns self unchanged for n == 0 and ignores prepend and append, so a
// padded zero-order diff is the identity.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[X:%[a-z0-9_]+]]: tensor<2x6xf32>, [[PRE:%[a-z0-9_]+]]: tensor<2x1xf32>) -> tensor<2x6xf32>
// CHECK: return [[X]] : tensor<2x6xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%input: !torch.vtensor<[2,6],f32>, %prepend: !torch.vtensor<[2,1],f32>) -> !torch.vtensor<[2,6],f32> {
    %none = torch.constant.none
    %order = torch.constant.int 0
    %dim = torch.constant.int 1
    %out = torch.operator "torch.aten.diff"(%input, %order, %dim, %prepend, %none) : (!torch.vtensor<[2,6],f32>, !torch.int, !torch.int, !torch.vtensor<[2,1],f32>, !torch.none) -> !torch.vtensor<[2,6],f32>
    return %out : !torch.vtensor<[2,6],f32>
  }
}

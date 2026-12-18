// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// An order that consumes the whole dim gives an empty result without emitting
// a subtraction per step, so a huge order cannot blow up the compile.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK-NOT: hip.sub
// CHECK: return {{.*}} : tensor<0xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%x: !torch.vtensor<[1000000],f32>) -> !torch.vtensor<[0],f32> {
    %none = torch.constant.none
    %order = torch.constant.int 1000000
    %dim = torch.constant.int 0
    %out = torch.operator "torch.aten.diff"(%x, %order, %dim, %none, %none) : (!torch.vtensor<[1000000],f32>, !torch.int, !torch.int, !torch.none, !torch.none) -> !torch.vtensor<[0],f32>
    return %out : !torch.vtensor<[0],f32>
  }
}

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

// prepend makes the dim 3 long, so n = 4 leaves it empty: the result is a
// zero-length slice of self, and prepend is never concatenated.
// CHECK-LABEL: func.func @padded(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[X:%[a-z0-9_]+]]: tensor<2x2xf32>, [[PRE:%[a-z0-9_]+]]: tensor<2x1xf32>) -> tensor<2x0xf32>
// CHECK: [[OUT:%.*]] = tensor.extract_slice [[X]][0, 0] [2, 0] [1, 1] : tensor<2x2xf32> to tensor<2x0xf32>
// CHECK-NEXT: return [[OUT]] : tensor<2x0xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%x: !torch.vtensor<[1000000],f32>) -> !torch.vtensor<[0],f32> {
    %none = torch.constant.none
    %order = torch.constant.int 1000000
    %dim = torch.constant.int 0
    %out = torch.operator "torch.aten.diff"(%x, %order, %dim, %none, %none) : (!torch.vtensor<[1000000],f32>, !torch.int, !torch.int, !torch.none, !torch.none) -> !torch.vtensor<[0],f32>
    return %out : !torch.vtensor<[0],f32>
  }
  func.func @padded(%x: !torch.vtensor<[2,2],f32>, %pre: !torch.vtensor<[2,1],f32>) -> !torch.vtensor<[2,0],f32> {
    %none = torch.constant.none
    %order = torch.constant.int 4
    %dim = torch.constant.int 1
    %out = torch.operator "torch.aten.diff"(%x, %order, %dim, %pre, %none) : (!torch.vtensor<[2,2],f32>, !torch.int, !torch.int, !torch.vtensor<[2,1],f32>, !torch.none) -> !torch.vtensor<[2,0],f32>
    return %out : !torch.vtensor<[2,0],f32>
  }
}

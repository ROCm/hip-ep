// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// The dtype check keeps Torch's semantics (the result dtype follows the input)
// and leaves kernel coverage to the runtime, so an FP32 product lowers to
// hip.reduce_prod.
module {
  // CHECK-LABEL: func.func @prod_f32(
  // CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<2x3x4xf32>) -> tensor<2x4xf32>
  // CHECK: [[OUT:%.*]] = hip.reduce_prod([[CTX]]) ins([[IN]], {{.*}} : tensor<2x3x4xf32>, tensor<1xi64>) outs({{.*}} : tensor<2x4xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<2x4xf32>
  // CHECK-NEXT: return [[OUT]] : tensor<2x4xf32>
  // CHECK-NOT: torch.
  func.func @prod_f32(%input: !torch.vtensor<[2,3,4],f32>) -> !torch.vtensor<[2,4],f32> {
    %axis = torch.constant.int 1
    %false = torch.constant.bool false
    %none = torch.constant.none
    %out = torch.aten.prod.dim_int %input, %axis, %false, %none : !torch.vtensor<[2,3,4],f32>, !torch.int, !torch.bool, !torch.none -> !torch.vtensor<[2,4],f32>
    return %out : !torch.vtensor<[2,4],f32>
  }
}

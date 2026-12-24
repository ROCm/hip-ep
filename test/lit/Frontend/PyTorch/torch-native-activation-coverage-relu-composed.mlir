// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

module {
  func.func @main(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
    %relu = torch.aten.relu %x : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
    %neg = torch.aten.neg %relu : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
    return %neg : !torch.vtensor<[2,3],f32>
  }
}

// CHECK-LABEL: func.func @main(
// CHECK-SAME: %{{.*}}: !hip.context, %[[X:.*]]: tensor<2x3xf32>) -> tensor<2x3xf32>
// CHECK: %[[ZERO:.*]] = hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: %[[MASK:.*]] = hip.less({{.*}}) ins(%[[X]], %[[ZERO]] : tensor<2x3xf32>, tensor<f32>) outs({{.*}}) : tensor<2x3xi1>
// CHECK: %[[R:.*]] = hip.where({{.*}}) ins(%[[MASK]], %[[ZERO]], %[[X]] : tensor<2x3xi1>, tensor<f32>, tensor<2x3xf32>) outs({{.*}}) : tensor<2x3xf32>
// The negation consumes the relu result.
// CHECK: %[[N:.*]] = hip.neg({{.*}}) ins(%[[R]] : tensor<2x3xf32>) outs({{.*}}) : tensor<2x3xf32>
// CHECK: return %[[N]] : tensor<2x3xf32>
// CHECK-NOT: torch.

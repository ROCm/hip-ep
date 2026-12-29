// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A scalar base that is not a power of two lowers as b ** x ==
// exp(x * ln(b) / 2) ** 2. exp(x * ln(b)) alone overflows FP32 for exponents
// such as 38.53 where 10 ** x is still finite; the root never does.
// CHECK-LABEL: func.func @pow_scalar_base_ten
// CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[E:.*]]: tensor<4xf32>
// CHECK: %[[HALF_LN:.*]] = hip.constant {value = dense<1.1512925{{[0-9]*}}> : tensor<f32>} : tensor<f32>
// CHECK: %[[PROD:.*]] = hip.mul(%[[CTX]]) ins(%[[E]], %[[HALF_LN]] : tensor<4xf32>, tensor<f32>) outs({{.*}} : tensor<4xf32>) -> tensor<4xf32>
// CHECK: %[[ROOT:.*]] = hip.exp(%[[CTX]]) ins(%[[PROD]] : tensor<4xf32>) outs({{.*}} : tensor<4xf32>) : tensor<4xf32>
// CHECK: hip.mul(%[[CTX]]) ins(%[[ROOT]], %[[ROOT]] : tensor<4xf32>, tensor<4xf32>) outs({{.*}} : tensor<4xf32>) -> tensor<4xf32>
// CHECK-NOT: torch.
module {
  func.func @pow_scalar_base_ten(%e: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
    %ten = torch.constant.float 10.0
    %r = torch.aten.pow.Scalar %ten, %e : !torch.float, !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
    return %r : !torch.vtensor<[4],f32>
  }
}

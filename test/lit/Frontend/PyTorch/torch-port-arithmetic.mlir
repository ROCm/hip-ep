// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// rsub.Scalar computes 3 - x, so the scalar constant is the FIRST hip.sub
// operand. pow.Tensor_Scalar carries the exponent as an attribute, outer is an
// expand_shape pair feeding a broadcasting hip.mul, pow.Tensor_Tensor with a
// splat literal exponent folds to the same attribute form, and
// remainder.Scalar on i64 leaves fmod at its default 0 (Python-style, sign
// follows divisor), so it must not print fmod = 1.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[L:.*]]: tensor<2xf32>, %[[R:.*]]: tensor<3xf32>, %[[C:.*]]: tensor<3xi64>) -> (tensor<2x3xf32>, tensor<3xi64>)
// CHECK: hip.constant {value = dense<3.000000e+00> : tensor<1x3xf32>} : tensor<1x3xf32>
// CHECK: %[[THREE:.*]] = hip.constant {value = dense<3.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: %[[SUB:.*]] = hip.sub(%[[CTX]]) ins(%[[THREE]], %[[L]] : tensor<f32>, tensor<2xf32>) outs({{.*}} : tensor<2xf32>) : tensor<2xf32>
// CHECK: %[[POW:.*]] = hip.pow(%[[CTX]]) ins(%[[R]] : tensor<3xf32>) outs({{.*}} : tensor<3xf32>) {exponent = 2.500000e+00 : f64} : tensor<3xf32>
// CHECK: %[[LCOL:.*]] = tensor.expand_shape %[[SUB]] {{\[\[0, 1\]\]}} output_shape [2, 1] : tensor<2xf32> into tensor<2x1xf32>
// CHECK: %[[RROW:.*]] = tensor.expand_shape %[[POW]] {{\[\[0, 1\]\]}} output_shape [1, 3] : tensor<3xf32> into tensor<1x3xf32>
// CHECK: %[[OUTER:.*]] = hip.mul(%[[CTX]]) ins(%[[LCOL]], %[[RROW]] : tensor<2x1xf32>, tensor<1x3xf32>) outs({{.*}} : tensor<2x3xf32>) -> tensor<2x3xf32>
// CHECK: %[[P3:.*]] = hip.pow(%[[CTX]]) ins(%[[OUTER]] : tensor<2x3xf32>) outs({{.*}} : tensor<2x3xf32>) {exponent = 3.000000e+00 : f64} : tensor<2x3xf32>
// CHECK: %[[DIV3:.*]] = hip.constant {value = dense<3> : tensor<i64>} : tensor<i64>
// CHECK: %[[MOD:.*]] = hip.mod(%[[CTX]]) ins(%[[C]], %[[DIV3]] : tensor<3xi64>, tensor<i64>) outs({{.*}} : tensor<3xi64>) : tensor<3xi64>
// CHECK-NOT: fmod = 1
// CHECK: return %[[P3]], %[[MOD]] : tensor<2x3xf32>, tensor<3xi64>
// CHECK-NOT: torch.

module {
  func.func @main(%left: !torch.vtensor<[2],f32>, %right: !torch.vtensor<[3],f32>, %counts: !torch.vtensor<[3],si64>) -> (!torch.vtensor<[2,3],f32>, !torch.vtensor<[3],si64>) {
    %one = torch.constant.int 1
    %three = torch.constant.int 3
    %twoPointFive = torch.constant.float 2.5
    %power = torch.vtensor.literal(dense<3.0> : tensor<1x3xf32>) : !torch.vtensor<[1,3],f32>
    %shifted = torch.aten.rsub.Scalar %left, %three, %one : !torch.vtensor<[2],f32>, !torch.int, !torch.int -> !torch.vtensor<[2],f32>
    %raised = torch.aten.pow.Tensor_Scalar %right, %twoPointFive : !torch.vtensor<[3],f32>, !torch.float -> !torch.vtensor<[3],f32>
    %product = torch.aten.outer %shifted, %raised : !torch.vtensor<[2],f32>, !torch.vtensor<[3],f32> -> !torch.vtensor<[2,3],f32>
    %powered = torch.aten.pow.Tensor_Tensor %product, %power : !torch.vtensor<[2,3],f32>, !torch.vtensor<[1,3],f32> -> !torch.vtensor<[2,3],f32>
    %remainder = torch.aten.remainder.Scalar %counts, %three : !torch.vtensor<[3],si64>, !torch.int -> !torch.vtensor<[3],si64>
    return %powered, %remainder : !torch.vtensor<[2,3],f32>, !torch.vtensor<[3],si64>
  }
}

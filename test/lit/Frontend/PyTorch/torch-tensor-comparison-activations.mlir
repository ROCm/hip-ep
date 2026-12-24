// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

module {
  func.func @main(%x: !torch.vtensor<[2,3],f32>, %y: !torch.vtensor<[3],f32>) -> (!torch.vtensor<[2,3],i1>, !torch.vtensor<[2,3],i1>, !torch.vtensor<[2,3],i1>, !torch.vtensor<[2,3],f32>) {
    %lo = torch.constant.float -1.000000e+00
    %hi = torch.constant.float 1.000000e+00
    %eq = torch.aten.eq.Tensor %x, %y : !torch.vtensor<[2,3],f32>, !torch.vtensor<[3],f32> -> !torch.vtensor<[2,3],i1>
    %le = torch.aten.le.Tensor %x, %y : !torch.vtensor<[2,3],f32>, !torch.vtensor<[3],f32> -> !torch.vtensor<[2,3],i1>
    %gt = torch.aten.gt.Tensor %x, %y : !torch.vtensor<[2,3],f32>, !torch.vtensor<[3],f32> -> !torch.vtensor<[2,3],i1>
    %clamped = torch.aten.hardtanh %x, %lo, %hi : !torch.vtensor<[2,3],f32>, !torch.float, !torch.float -> !torch.vtensor<[2,3],f32>
    %ceil = torch.aten.ceil %clamped : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
    %inv = torch.aten.reciprocal %ceil : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
    return %eq, %le, %gt, %inv : !torch.vtensor<[2,3],i1>, !torch.vtensor<[2,3],i1>, !torch.vtensor<[2,3],i1>, !torch.vtensor<[2,3],f32>
  }
}

// CHECK-LABEL: func.func @main(
// CHECK-SAME: %{{.*}}: !hip.context, %[[X:.*]]: tensor<2x3xf32>, %[[Y:.*]]: tensor<3xf32>) -> (tensor<2x3xi1>, tensor<2x3xi1>, tensor<2x3xi1>, tensor<2x3xf32>)
// eq.Tensor
// CHECK: %[[EQ:.*]] = hip.equal({{.*}}) ins(%[[X]], %[[Y]] : tensor<2x3xf32>, tensor<3xf32>) outs({{.*}}) : tensor<2x3xi1>
// le.Tensor is less(x, y) or equal(x, y), so NaN operands compare false.
// CHECK: %[[LT:.*]] = hip.less({{.*}}) ins(%[[X]], %[[Y]] : tensor<2x3xf32>, tensor<3xf32>) outs({{.*}}) : tensor<2x3xi1>
// CHECK: %[[EQ2:.*]] = hip.equal({{.*}}) ins(%[[X]], %[[Y]] : tensor<2x3xf32>, tensor<3xf32>) outs({{.*}}) : tensor<2x3xi1>
// CHECK: %[[LE:.*]] = hip.or({{.*}}) ins(%[[LT]], %[[EQ2]] : tensor<2x3xi1>, tensor<2x3xi1>) outs({{.*}}) : tensor<2x3xi1>
// gt.Tensor swaps the operands of less.
// CHECK: %[[GT:.*]] = hip.less({{.*}}) ins(%[[Y]], %[[X]] : tensor<3xf32>, tensor<2x3xf32>) outs({{.*}}) : tensor<2x3xi1>
// hardtanh(-1, 1) is two clamps via less + where, which propagate NaN.
// CHECK: %[[LO:.*]] = hip.constant {value = dense<-1.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: %[[LOM:.*]] = hip.less({{.*}}) ins(%[[X]], %[[LO]] : tensor<2x3xf32>, tensor<f32>) outs({{.*}}) : tensor<2x3xi1>
// CHECK: %[[C1:.*]] = hip.where({{.*}}) ins(%[[LOM]], %[[LO]], %[[X]] : tensor<2x3xi1>, tensor<f32>, tensor<2x3xf32>) outs({{.*}}) : tensor<2x3xf32>
// CHECK: %[[HI:.*]] = hip.constant {value = dense<1.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: %[[HIM:.*]] = hip.less({{.*}}) ins(%[[HI]], %[[C1]] : tensor<f32>, tensor<2x3xf32>) outs({{.*}}) : tensor<2x3xi1>
// CHECK: %[[C2:.*]] = hip.where({{.*}}) ins(%[[HIM]], %[[HI]], %[[C1]] : tensor<2x3xi1>, tensor<f32>, tensor<2x3xf32>) outs({{.*}}) : tensor<2x3xf32>
// CHECK: %[[CEIL:.*]] = hip.ceil({{.*}}) ins(%[[C2]] : tensor<2x3xf32>) outs({{.*}}) : tensor<2x3xf32>
// CHECK: %[[INV:.*]] = hip.reciprocal({{.*}}) ins(%[[CEIL]] : tensor<2x3xf32>) outs({{.*}}) : tensor<2x3xf32>
// CHECK: return %[[EQ]], %[[LE]], %[[GT]], %[[INV]]
// CHECK-NOT: torch.

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A rank-5 broadcast alternates broadcast and non-broadcast axes, which needs
// more than the 4 packed groups the elementwise kernels allow. The lowering
// materializes both operands with hip.expand, flattens to rank 1 for the add
// and restores the rank-5 shape.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[A:.*]]: tensor<2x1x2x1x2xf32>, %[[B:.*]]: tensor<1x2x1x2x1xf32>) -> tensor<2x2x2x2x2xf32>
// CHECK: %[[SHAPE:.*]] = hip.constant {value = dense<2> : tensor<5xi64>} : tensor<5xi64>
// CHECK: %[[EA:.*]] = hip.expand(%[[CTX]]) ins(%[[A]], %[[SHAPE]] : tensor<2x1x2x1x2xf32>, tensor<5xi64>) outs({{.*}} : tensor<2x2x2x2x2xf32>) : tensor<2x2x2x2x2xf32>
// CHECK: %[[EB:.*]] = hip.expand(%[[CTX]]) ins(%[[B]], %[[SHAPE]] : tensor<1x2x1x2x1xf32>, tensor<5xi64>) outs({{.*}} : tensor<2x2x2x2x2xf32>) : tensor<2x2x2x2x2xf32>
// CHECK: %[[FA:.*]] = tensor.collapse_shape %[[EA]] {{\[\[0, 1, 2, 3, 4\]\]}} : tensor<2x2x2x2x2xf32> into tensor<32xf32>
// CHECK: %[[FB:.*]] = tensor.collapse_shape %[[EB]] {{\[\[0, 1, 2, 3, 4\]\]}} : tensor<2x2x2x2x2xf32> into tensor<32xf32>
// CHECK: %[[SUM:.*]] = hip.add(%[[CTX]]) ins(%[[FA]], %[[FB]] : tensor<32xf32>, tensor<32xf32>) outs({{.*}} : tensor<32xf32>) -> tensor<32xf32>
// CHECK: %[[OUT:.*]] = tensor.expand_shape %[[SUM]] {{\[\[0, 1, 2, 3, 4\]\]}} output_shape [2, 2, 2, 2, 2] : tensor<32xf32> into tensor<2x2x2x2x2xf32>
// CHECK: return %[[OUT]] : tensor<2x2x2x2x2xf32>
// CHECK-NOT: torch.


module {
  func.func @main(%a: !torch.vtensor<[2,1,2,1,2],f32>, %b: !torch.vtensor<[1,2,1,2,1],f32>) -> !torch.vtensor<[2,2,2,2,2],f32> {
    %one = torch.constant.int 1
    %out = torch.aten.add.Tensor %a, %b, %one : !torch.vtensor<[2,1,2,1,2],f32>, !torch.vtensor<[1,2,1,2,1],f32>, !torch.int -> !torch.vtensor<[2,2,2,2,2],f32>
    return %out : !torch.vtensor<[2,2,2,2,2],f32>
  }
}

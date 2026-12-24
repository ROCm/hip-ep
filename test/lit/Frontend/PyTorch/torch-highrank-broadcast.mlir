// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A rank-5 broadcast alternates broadcast and non-broadcast axes, which needs
// more than the 4 packed groups the elementwise kernels allow. The add keeps
// its rank-5 operands and broadcasts them in place.
// CHECK-LABEL: func.func @add(
// CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[A:.*]]: tensor<2x1x2x1x2xf32>, %[[B:.*]]: tensor<1x2x1x2x1xf32>) -> tensor<2x2x2x2x2xf32>
// CHECK-NOT: hip.expand
// CHECK: %[[SUM:.*]] = hip.add(%[[CTX]]) ins(%[[A]], %[[B]] : tensor<2x1x2x1x2xf32>, tensor<1x2x1x2x1xf32>) outs({{.*}} : tensor<2x2x2x2x2xf32>) -> tensor<2x2x2x2x2xf32>
// CHECK: return %[[SUM]] : tensor<2x2x2x2x2xf32>
// CHECK-NOT: torch.
module {
  func.func @add(%a: !torch.vtensor<[2,1,2,1,2],f32>, %b: !torch.vtensor<[1,2,1,2,1],f32>) -> !torch.vtensor<[2,2,2,2,2],f32> {
    %one = torch.constant.int 1
    %out = torch.aten.add.Tensor %a, %b, %one : !torch.vtensor<[2,1,2,1,2],f32>, !torch.vtensor<[1,2,1,2,1],f32>, !torch.int -> !torch.vtensor<[2,2,2,2,2],f32>
    return %out : !torch.vtensor<[2,2,2,2,2],f32>
  }
}

// -----

// The rank-generic kernel has no BF16 subtraction, so both operands are
// materialized with hip.expand, flattened to rank 1 and the rank-5 shape is
// restored.
// CHECK-LABEL: func.func @sub_bf16(
// CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[A:.*]]: tensor<2x1x2x1x2xbf16>, %[[B:.*]]: tensor<1x2x1x2x1xbf16>) -> tensor<2x2x2x2x2xbf16>
// CHECK: %[[SHAPE:.*]] = hip.constant {value = dense<2> : tensor<5xi64>} : tensor<5xi64>
// CHECK: %[[EA:.*]] = hip.expand(%[[CTX]]) ins(%[[A]], %[[SHAPE]] : tensor<2x1x2x1x2xbf16>, tensor<5xi64>) outs({{.*}} : tensor<2x2x2x2x2xbf16>) : tensor<2x2x2x2x2xbf16>
// CHECK: %[[EB:.*]] = hip.expand(%[[CTX]]) ins(%[[B]], %[[SHAPE]] : tensor<1x2x1x2x1xbf16>, tensor<5xi64>) outs({{.*}} : tensor<2x2x2x2x2xbf16>) : tensor<2x2x2x2x2xbf16>
// CHECK: %[[FA:.*]] = tensor.collapse_shape %[[EA]] {{\[\[0, 1, 2, 3, 4\]\]}} : tensor<2x2x2x2x2xbf16> into tensor<32xbf16>
// CHECK: %[[FB:.*]] = tensor.collapse_shape %[[EB]] {{\[\[0, 1, 2, 3, 4\]\]}} : tensor<2x2x2x2x2xbf16> into tensor<32xbf16>
// CHECK: %[[DIFF:.*]] = hip.sub(%[[CTX]]) ins(%[[FA]], %[[FB]] : tensor<32xbf16>, tensor<32xbf16>) outs({{.*}} : tensor<32xbf16>) : tensor<32xbf16>
// CHECK: %[[OUT:.*]] = tensor.expand_shape %[[DIFF]] {{\[\[0, 1, 2, 3, 4\]\]}} output_shape [2, 2, 2, 2, 2] : tensor<32xbf16> into tensor<2x2x2x2x2xbf16>
// CHECK: return %[[OUT]] : tensor<2x2x2x2x2xbf16>
// CHECK-NOT: torch.
module {
  func.func @sub_bf16(%a: !torch.vtensor<[2,1,2,1,2],bf16>, %b: !torch.vtensor<[1,2,1,2,1],bf16>) -> !torch.vtensor<[2,2,2,2,2],bf16> {
    %one = torch.constant.int 1
    %out = torch.aten.sub.Tensor %a, %b, %one : !torch.vtensor<[2,1,2,1,2],bf16>, !torch.vtensor<[1,2,1,2,1],bf16>, !torch.int -> !torch.vtensor<[2,2,2,2,2],bf16>
    return %out : !torch.vtensor<[2,2,2,2,2],bf16>
  }
}

// -----

// Rank 9 exceeds the rank-generic kernel, so the operands are materialized
// with hip.expand and the multiplication runs flattened.
// CHECK-LABEL: func.func @mul_rank9(
// CHECK: hip.expand
// CHECK: hip.expand
// CHECK: hip.mul({{.*}}) ins({{.*}} : tensor<512xf32>, tensor<512xf32>) outs({{.*}} : tensor<512xf32>) -> tensor<512xf32>
// CHECK: tensor.expand_shape {{.*}} : tensor<512xf32> into tensor<2x2x2x2x2x2x2x2x2xf32>
// CHECK-NOT: torch.
module {
  func.func @mul_rank9(%a: !torch.vtensor<[2,1,2,1,2,1,2,1,2],f32>, %b: !torch.vtensor<[1,2,1,2,1,2,1,2,1],f32>) -> !torch.vtensor<[2,2,2,2,2,2,2,2,2],f32> {
    %out = torch.aten.mul.Tensor %a, %b : !torch.vtensor<[2,1,2,1,2,1,2,1,2],f32>, !torch.vtensor<[1,2,1,2,1,2,1,2,1],f32> -> !torch.vtensor<[2,2,2,2,2,2,2,2,2],f32>
    return %out : !torch.vtensor<[2,2,2,2,2,2,2,2,2],f32>
  }
}

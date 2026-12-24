// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// bf16 add, mul and div with a rank-1 operand broadcast against rank 2.
// Each op keeps bf16 (no promotion) and gets its own destination tensor.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x3xbf16>, %[[Y:.*]]: tensor<3xbf16>) -> (tensor<2x3xbf16>, tensor<2x3xbf16>, tensor<2x3xbf16>)
// CHECK: tensor.empty() : tensor<2x3xbf16>
// CHECK-NEXT: %[[ADD:.*]] = hip.add(%[[CTX]]) ins(%[[X]], %[[Y]] : tensor<2x3xbf16>, tensor<3xbf16>) outs({{.*}} : tensor<2x3xbf16>) -> tensor<2x3xbf16>
// CHECK: tensor.empty() : tensor<2x3xbf16>
// CHECK-NEXT: %[[MUL:.*]] = hip.mul(%[[CTX]]) ins(%[[X]], %[[Y]] : tensor<2x3xbf16>, tensor<3xbf16>) outs({{.*}} : tensor<2x3xbf16>) -> tensor<2x3xbf16>
// CHECK: tensor.empty() : tensor<2x3xbf16>
// CHECK-NEXT: %[[DIV:.*]] = hip.div(%[[CTX]]) ins(%[[X]], %[[Y]] : tensor<2x3xbf16>, tensor<3xbf16>) outs({{.*}} : tensor<2x3xbf16>) : tensor<2x3xbf16>
// CHECK-NEXT: return %[[ADD]], %[[MUL]], %[[DIV]]
// CHECK-NOT: torch.

module {
  func.func @main(%x: !torch.vtensor<[2,3],bf16>, %y: !torch.vtensor<[3],bf16>) -> (!torch.vtensor<[2,3],bf16>, !torch.vtensor<[2,3],bf16>, !torch.vtensor<[2,3],bf16>) {
    %one = torch.constant.int 1
    %add = torch.aten.add.Tensor %x, %y, %one : !torch.vtensor<[2,3],bf16>, !torch.vtensor<[3],bf16>, !torch.int -> !torch.vtensor<[2,3],bf16>
    %mul = torch.aten.mul.Tensor %x, %y : !torch.vtensor<[2,3],bf16>, !torch.vtensor<[3],bf16> -> !torch.vtensor<[2,3],bf16>
    %div = torch.aten.div.Tensor %x, %y : !torch.vtensor<[2,3],bf16>, !torch.vtensor<[3],bf16> -> !torch.vtensor<[2,3],bf16>
    return %add, %mul, %div : !torch.vtensor<[2,3],bf16>, !torch.vtensor<[2,3],bf16>, !torch.vtensor<[2,3],bf16>
  }
}

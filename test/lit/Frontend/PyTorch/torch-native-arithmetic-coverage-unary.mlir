// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// abs and neg keep their dtype for f16; neg also supports bf16. sqrt keeps its
// dtype for both f16 and bf16.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[H:.*]]: tensor<2x3xf16>, %[[B:.*]]: tensor<2x3xbf16>)
// CHECK: tensor.empty() : tensor<2x3xf16>
// CHECK-NEXT: hip.abs(%[[CTX]]) ins(%[[H]] : tensor<2x3xf16>) outs({{.*}} : tensor<2x3xf16>) : tensor<2x3xf16>
// CHECK: tensor.empty() : tensor<2x3xf16>
// CHECK-NEXT: hip.neg(%[[CTX]]) ins(%[[H]] : tensor<2x3xf16>) outs({{.*}} : tensor<2x3xf16>) : tensor<2x3xf16>
// CHECK: tensor.empty() : tensor<2x3xbf16>
// CHECK-NEXT: hip.neg(%[[CTX]]) ins(%[[B]] : tensor<2x3xbf16>) outs({{.*}} : tensor<2x3xbf16>) : tensor<2x3xbf16>
// CHECK: tensor.empty() : tensor<2x3xf16>
// CHECK-NEXT: hip.sqrt(%[[CTX]]) ins(%[[H]] : tensor<2x3xf16>) outs({{.*}} : tensor<2x3xf16>) : tensor<2x3xf16>
// CHECK: tensor.empty() : tensor<2x3xbf16>
// CHECK-NEXT: hip.sqrt(%[[CTX]]) ins(%[[B]] : tensor<2x3xbf16>) outs({{.*}} : tensor<2x3xbf16>) : tensor<2x3xbf16>
// CHECK-NOT: torch.

module {
  func.func @main(%half: !torch.vtensor<[2,3],f16>, %bfloat: !torch.vtensor<[2,3],bf16>) -> (!torch.vtensor<[2,3],f16>, !torch.vtensor<[2,3],f16>, !torch.vtensor<[2,3],bf16>, !torch.vtensor<[2,3],f16>, !torch.vtensor<[2,3],bf16>) {
    %abs = torch.aten.abs %half : !torch.vtensor<[2,3],f16> -> !torch.vtensor<[2,3],f16>
    %neg = torch.aten.neg %half : !torch.vtensor<[2,3],f16> -> !torch.vtensor<[2,3],f16>
    %bneg = torch.aten.neg %bfloat : !torch.vtensor<[2,3],bf16> -> !torch.vtensor<[2,3],bf16>
    %sqrt = torch.aten.sqrt %half : !torch.vtensor<[2,3],f16> -> !torch.vtensor<[2,3],f16>
    %bsqrt = torch.aten.sqrt %bfloat : !torch.vtensor<[2,3],bf16> -> !torch.vtensor<[2,3],bf16>
    return %abs, %neg, %bneg, %sqrt, %bsqrt : !torch.vtensor<[2,3],f16>, !torch.vtensor<[2,3],f16>, !torch.vtensor<[2,3],bf16>, !torch.vtensor<[2,3],f16>, !torch.vtensor<[2,3],bf16>
  }
}

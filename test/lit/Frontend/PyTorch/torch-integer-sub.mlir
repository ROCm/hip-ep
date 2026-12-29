// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Same-shape i64 subtraction is supported (the broadcast form is rejected, see
// torch-integer-sub-broadcast.mlir) and stays i64 with no float promotion.
// CHECK-LABEL: func.func @same_shape(
// CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[A:.*]]: tensor<2x3xi64>, %[[B:.*]]: tensor<2x3xi64>) -> tensor<2x3xi64>
// CHECK: %[[INIT:.*]] = tensor.empty() : tensor<2x3xi64>
// CHECK-NEXT: %[[D:.*]] = hip.sub(%[[CTX]]) ins(%[[A]], %[[B]] : tensor<2x3xi64>, tensor<2x3xi64>) outs(%[[INIT]] : tensor<2x3xi64>) : tensor<2x3xi64>
// CHECK-NEXT: return %[[D]] : tensor<2x3xi64>
// CHECK-NOT: hip.cast
// CHECK-NOT: torch.

module {
  func.func @same_shape(%a: !torch.vtensor<[2,3],si64>, %b: !torch.vtensor<[2,3],si64>) -> !torch.vtensor<[2,3],si64> {
    %alpha = torch.constant.int 1
    %out = torch.aten.sub.Tensor %a, %b, %alpha : !torch.vtensor<[2,3],si64>, !torch.vtensor<[2,3],si64>, !torch.int -> !torch.vtensor<[2,3],si64>
    return %out : !torch.vtensor<[2,3],si64>
  }
}

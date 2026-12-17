// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// The runtime i64 sub wrapper materializes the broadcast itself, so a
// broadcasting i64 subtraction lowers to a single hip.sub.
// CHECK-LABEL: func.func @broadcast
// CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[A:.*]]: tensor<2x3xi64>, %[[B:.*]]: tensor<1x3xi64>
// CHECK: %[[OUT:.*]] = hip.sub(%[[CTX]]) ins(%[[A]], %[[B]] : tensor<2x3xi64>, tensor<1x3xi64>) outs({{.*}} : tensor<2x3xi64>) : tensor<2x3xi64>
// CHECK-NOT: torch.
module {
  func.func @broadcast(%a: !torch.vtensor<[2,3],si64>, %b: !torch.vtensor<[1,3],si64>) -> !torch.vtensor<[2,3],si64> {
    %alpha = torch.constant.int 1
    %out = torch.aten.sub.Tensor %a, %b, %alpha : !torch.vtensor<[2,3],si64>, !torch.vtensor<[1,3],si64>, !torch.int -> !torch.vtensor<[2,3],si64>
    return %out : !torch.vtensor<[2,3],si64>
  }
}

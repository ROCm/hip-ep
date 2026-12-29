// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A rank-1 bias broadcasts against a rank-3 input. hip.add broadcasts
// natively, so the bias is passed unexpanded and alpha == 1 folds away.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x11x768xf32>, %[[B:.*]]: tensor<768xf32>) -> tensor<1x11x768xf32>
// CHECK: %[[INIT:.*]] = tensor.empty() : tensor<1x11x768xf32>
// CHECK-NEXT: %[[SUM:.*]] = hip.add(%[[CTX]]) ins(%[[X]], %[[B]] : tensor<1x11x768xf32>, tensor<768xf32>) outs(%[[INIT]] : tensor<1x11x768xf32>) -> tensor<1x11x768xf32>
// CHECK-NEXT: return %[[SUM]] : tensor<1x11x768xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%input: !torch.vtensor<[1,11,768],f32>, %bias: !torch.vtensor<[768],f32>) -> !torch.vtensor<[1,11,768],f32> {
    %one = torch.constant.int 1
    %0 = torch.aten.add.Tensor %input, %bias, %one : !torch.vtensor<[1,11,768],f32>, !torch.vtensor<[768],f32>, !torch.int -> !torch.vtensor<[1,11,768],f32>
    return %0 : !torch.vtensor<[1,11,768],f32>
  }
}

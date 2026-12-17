// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

module {
  func.func @main(%half: !torch.vtensor<[1,1,7],f16>, %full: !torch.vtensor<[1,1,7],f32>) -> (!torch.vtensor<[1,1,7],f16>, !torch.vtensor<[1,1,7],f32>) {
    %relu = torch.aten.relu %half : !torch.vtensor<[1,1,7],f16> -> !torch.vtensor<[1,1,7],f16>
    %sigmoid = torch.aten.sigmoid %full : !torch.vtensor<[1,1,7],f32> -> !torch.vtensor<[1,1,7],f32>
    return %relu, %sigmoid : !torch.vtensor<[1,1,7],f16>, !torch.vtensor<[1,1,7],f32>
  }
}

// CHECK-LABEL: func.func @main(
// CHECK-SAME: %{{.*}}: !hip.context, %[[H:.*]]: tensor<1x1x7xf16>, %[[F:.*]]: tensor<1x1x7xf32>) -> (tensor<1x1x7xf16>, tensor<1x1x7xf32>)
// relu is where(x < 0, 0, x): a NaN input fails the comparison and propagates.
// CHECK: %[[ZERO:.*]] = hip.constant {value = dense<0.000000e+00> : tensor<f16>} : tensor<f16>
// CHECK: %[[MASK:.*]] = hip.less({{.*}}) ins(%[[H]], %[[ZERO]] : tensor<1x1x7xf16>, tensor<f16>) outs({{.*}}) : tensor<1x1x7xi1>
// CHECK: %[[RELU:.*]] = hip.where({{.*}}) ins(%[[MASK]], %[[ZERO]], %[[H]] : tensor<1x1x7xi1>, tensor<f16>, tensor<1x1x7xf16>) outs({{.*}}) : tensor<1x1x7xf16>
// CHECK: %[[SIG:.*]] = hip.sigmoid({{.*}}) ins(%[[F]] : tensor<1x1x7xf32>) outs({{.*}}) : tensor<1x1x7xf32>
// CHECK: return %[[RELU]], %[[SIG]] : tensor<1x1x7xf16>, tensor<1x1x7xf32>
// CHECK-NOT: torch.

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

module {
  func.func @main(%x: !torch.vtensor<[1,4],f16>) -> !torch.vtensor<[1,4],f16> {
    %y = torch.aten.silu %x : !torch.vtensor<[1,4],f16> -> !torch.vtensor<[1,4],f16>
    return %y : !torch.vtensor<[1,4],f16>
  }
}

// CHECK-LABEL: func.func @main(
// CHECK-SAME: %{{.*}}: !hip.context, %[[X:.*]]: tensor<1x4xf16>) -> tensor<1x4xf16>
// f16 silu is computed in f32 (to = 1 is f32, to = 10 is f16).
// CHECK: tensor.empty() : tensor<1x4xf32>
// CHECK-NEXT: %[[UP:.*]] = hip.cast({{.*}}) ins(%[[X]] : tensor<1x4xf16>) outs({{.*}}) {to = 1 : i64} : tensor<1x4xf32>
// CHECK: %[[SW:.*]] = hip.swish({{.*}}) ins(%[[UP]] : tensor<1x4xf32>) outs({{.*}}) : tensor<1x4xf32>
// CHECK: %[[DOWN:.*]] = hip.cast({{.*}}) ins(%[[SW]] : tensor<1x4xf32>) outs({{.*}}) {to = 10 : i64} : tensor<1x4xf16>
// CHECK: return %[[DOWN]] : tensor<1x4xf16>
// CHECK-NOT: torch.

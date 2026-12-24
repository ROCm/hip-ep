// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

module {
  func.func @main(%x: !torch.vtensor<[1,4],f32>) -> !torch.vtensor<[1,4],f32> {
    %y = torch.aten.silu %x : !torch.vtensor<[1,4],f32> -> !torch.vtensor<[1,4],f32>
    return %y : !torch.vtensor<[1,4],f32>
  }
}

// CHECK-LABEL: func.func @main(
// CHECK-SAME: %{{.*}}: !hip.context, %[[X:.*]]: tensor<1x4xf32>) -> tensor<1x4xf32>
// f32 silu needs no casts.
// CHECK-NOT: hip.cast
// CHECK: %[[SW:.*]] = hip.swish({{.*}}) ins(%[[X]] : tensor<1x4xf32>) outs({{.*}}) : tensor<1x4xf32>
// CHECK-NEXT: return %[[SW]] : tensor<1x4xf32>
// CHECK-NOT: torch.

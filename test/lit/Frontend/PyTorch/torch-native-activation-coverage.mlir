// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

module {
  func.func @main(%x: !torch.vtensor<[2,3],bf16>) -> !torch.vtensor<[2,3],bf16> {
    %sigmoid = torch.aten.sigmoid %x : !torch.vtensor<[2,3],bf16> -> !torch.vtensor<[2,3],bf16>
    return %sigmoid : !torch.vtensor<[2,3],bf16>
  }
}

// CHECK-LABEL: func.func @main(
// CHECK-SAME: %{{.*}}: !hip.context, %[[X:.*]]: tensor<2x3xbf16>) -> tensor<2x3xbf16>
// bf16 sigmoid is lowered directly without widening to f32.
// CHECK-NEXT: tensor.empty() : tensor<2x3xbf16>
// CHECK-NEXT: %[[SIG:.*]] = hip.sigmoid({{.*}}) ins(%[[X]] : tensor<2x3xbf16>) outs({{.*}}) : tensor<2x3xbf16>
// CHECK-NEXT: return %[[SIG]] : tensor<2x3xbf16>
// CHECK-NOT: torch.

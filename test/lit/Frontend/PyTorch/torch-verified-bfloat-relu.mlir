// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

module {
  func.func @main(%x: !torch.vtensor<[2,8,64],bf16>) -> !torch.vtensor<[2,8,64],bf16> {
    %out = torch.aten.relu %x : !torch.vtensor<[2,8,64],bf16> -> !torch.vtensor<[2,8,64],bf16>
    return %out : !torch.vtensor<[2,8,64],bf16>
  }
}

// CHECK-LABEL: func.func @main(
// CHECK-SAME: %{{.*}}: !hip.context, %[[X:.*]]: tensor<2x8x64xbf16>) -> tensor<2x8x64xbf16>
// The bf16 comparison is done on a widened f32 copy; the select stays in bf16.
// CHECK: %[[WIDE:.*]] = hip.cast({{.*}}) ins(%[[X]] : tensor<2x8x64xbf16>) outs({{.*}}) {to = 1 : i64} : tensor<2x8x64xf32>
// CHECK: %[[FZERO:.*]] = hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: %[[MASK:.*]] = hip.less({{.*}}) ins(%[[WIDE]], %[[FZERO]] : tensor<2x8x64xf32>, tensor<f32>) outs({{.*}}) : tensor<2x8x64xi1>
// CHECK: %[[BZERO:.*]] = hip.constant {value = dense<0.000000e+00> : tensor<bf16>} : tensor<bf16>
// CHECK: %[[R:.*]] = hip.where({{.*}}) ins(%[[MASK]], %[[BZERO]], %[[X]] : tensor<2x8x64xi1>, tensor<bf16>, tensor<2x8x64xbf16>) outs({{.*}}) : tensor<2x8x64xbf16>
// CHECK: return %[[R]] : tensor<2x8x64xbf16>
// CHECK-NOT: torch.

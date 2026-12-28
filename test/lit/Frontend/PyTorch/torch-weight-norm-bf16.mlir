// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A bf16 weight_norm is normalized in FP32 and rounded once at the end, like
// FP16: staged bf16 rounding of v * (g / sqrt(sum(v * v))) loses accuracy.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[V:%[a-z0-9_]+]]: tensor<2x3xbf16>, [[G:%[a-z0-9_]+]]: tensor<2x1xbf16>) -> tensor<2x3xbf16>
// CHECK: hip.cast([[CTX]]) ins([[V]] : tensor<2x3xbf16>) outs({{.*}} : tensor<2x3xf32>) {to = 1 : i64} : tensor<2x3xf32>
// CHECK: hip.cast([[CTX]]) ins([[G]] : tensor<2x1xbf16>) outs({{.*}} : tensor<2x1xf32>) {to = 1 : i64} : tensor<2x1xf32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x3xf32>, tensor<2x3xf32>) outs({{.*}} : tensor<2x3xf32>) -> tensor<2x3xf32>
// CHECK: hip.reduce_sum([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x3xf32>, tensor<1xi64>) outs({{.*}} : tensor<2x1xf32>) {reduced_axes = array<i64: 1>} : tensor<2x1xf32>
// CHECK: hip.sqrt([[CTX]]) ins({{.*}} : tensor<2x1xf32>) outs({{.*}} : tensor<2x1xf32>) : tensor<2x1xf32>
// CHECK: hip.div([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x1xf32>, tensor<2x1xf32>) outs({{.*}} : tensor<2x1xf32>) : tensor<2x1xf32>
// CHECK: hip.mul([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x3xf32>, tensor<2x1xf32>) outs({{.*}} : tensor<2x3xf32>) -> tensor<2x3xf32>
// CHECK: [[OUT:%.*]] = hip.cast([[CTX]]) ins({{.*}} : tensor<2x3xf32>) outs({{.*}} : tensor<2x3xbf16>) {to = 16 : i64} : tensor<2x3xbf16>
// CHECK-NEXT: return [[OUT]] : tensor<2x3xbf16>
// CHECK-NOT: torch.

module {
  func.func @main(%v: !torch.vtensor<[2,3],bf16>, %g: !torch.vtensor<[2,1],bf16>) -> !torch.vtensor<[2,3],bf16> {
    %dim = torch.constant.int 0
    %out = torch.operator "torch.aten._weight_norm"(%v, %g, %dim) : (!torch.vtensor<[2,3],bf16>, !torch.vtensor<[2,1],bf16>, !torch.int) -> !torch.vtensor<[2,3],bf16>
    return %out : !torch.vtensor<[2,3],bf16>
  }
}

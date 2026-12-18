// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A bf16 weight_norm stays in bf16 through every step of
// v * (g / sqrt(sum(v * v))).
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[V:%[a-z0-9_]+]]: tensor<2x3xbf16>, [[G:%[a-z0-9_]+]]: tensor<2x1xbf16>) -> tensor<2x3xbf16>
// CHECK: [[SQUARED:%.*]] = hip.mul([[CTX]]) ins([[V]], [[V]] : tensor<2x3xbf16>, tensor<2x3xbf16>) outs({{.*}} : tensor<2x3xbf16>) -> tensor<2x3xbf16>
// CHECK: [[SUM:%.*]] = hip.reduce_sum([[CTX]]) ins([[SQUARED]], {{.*}} : tensor<2x3xbf16>, tensor<1xi64>) outs({{.*}} : tensor<2x1xbf16>) {reduced_axes = array<i64: 1>} : tensor<2x1xbf16>
// CHECK: [[NORM:%.*]] = hip.sqrt([[CTX]]) ins([[SUM]] : tensor<2x1xbf16>) outs({{.*}} : tensor<2x1xbf16>) : tensor<2x1xbf16>
// CHECK: [[SCALE:%.*]] = hip.div([[CTX]]) ins([[G]], [[NORM]] : tensor<2x1xbf16>, tensor<2x1xbf16>) outs({{.*}} : tensor<2x1xbf16>) : tensor<2x1xbf16>
// CHECK: [[OUT:%.*]] = hip.mul([[CTX]]) ins([[V]], [[SCALE]] : tensor<2x3xbf16>, tensor<2x1xbf16>) outs({{.*}} : tensor<2x3xbf16>) -> tensor<2x3xbf16>
// CHECK-NEXT: return [[OUT]] : tensor<2x3xbf16>
// CHECK-NOT: torch.

module {
  func.func @main(%v: !torch.vtensor<[2,3],bf16>, %g: !torch.vtensor<[2,1],bf16>) -> !torch.vtensor<[2,3],bf16> {
    %dim = torch.constant.int 0
    %out = torch.operator "torch.aten._weight_norm"(%v, %g, %dim) : (!torch.vtensor<[2,3],bf16>, !torch.vtensor<[2,1],bf16>, !torch.int) -> !torch.vtensor<[2,3],bf16>
    return %out : !torch.vtensor<[2,3],bf16>
  }
}

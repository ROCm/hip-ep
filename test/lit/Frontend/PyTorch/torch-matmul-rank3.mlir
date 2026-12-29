// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip 2>&1 | FileCheck %s --implicit-check-not=error:

// A rank-3 aten.matmul first meets the rank-2 pattern. That pattern must report
// a match failure, not a hard error, so the diagnostic stream stays empty.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.matmul([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x3x4xf32>, tensor<2x4x5xf32>) outs({{.*}} : tensor<2x3x5xf32>) : tensor<2x3x5xf32>
// CHECK: return {{.*}} : tensor<2x3x5xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%a: !torch.vtensor<[2,3,4],f32>, %b: !torch.vtensor<[2,4,5],f32>) -> !torch.vtensor<[2,3,5],f32> {
    %out = torch.aten.matmul %a, %b : !torch.vtensor<[2,3,4],f32>, !torch.vtensor<[2,4,5],f32> -> !torch.vtensor<[2,3,5],f32>
    return %out : !torch.vtensor<[2,3,5],f32>
  }
}

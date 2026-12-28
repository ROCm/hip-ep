// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Lowering check: matmul.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK: hip.matmul([[CTX]]) ins({{.*}}, {{.*}} : tensor<11x8xf16>, tensor<8x2xf16>) outs({{.*}} : tensor<11x2xf16>) : tensor<11x2xf16>
// CHECK: hip.matmul([[CTX]]) ins({{.*}}, {{.*}} : tensor<2x3x4xf16>, tensor<2x4x5xf16>) outs({{.*}} : tensor<2x3x5xf16>) : tensor<2x3x5xf16>
// CHECK: return {{.*}}, {{.*}} : tensor<11x2xf16>, tensor<2x3x5xf16>
// CHECK-NOT: torch.

module {
  func.func @main(%lhs: !torch.vtensor<[11,8],f16>, %rhs: !torch.vtensor<[8,2],f16>,
                  %batchLhs: !torch.vtensor<[2,3,4],f16>,
                  %batchRhs: !torch.vtensor<[2,4,5],f16>)
      -> (!torch.vtensor<[11,2],f16>, !torch.vtensor<[2,3,5],f16>) {
    %mm = torch.aten.mm %lhs, %rhs : !torch.vtensor<[11,8],f16>, !torch.vtensor<[8,2],f16> -> !torch.vtensor<[11,2],f16>
    %bmm = torch.aten.bmm %batchLhs, %batchRhs : !torch.vtensor<[2,3,4],f16>, !torch.vtensor<[2,4,5],f16> -> !torch.vtensor<[2,3,5],f16>
    return %mm, %bmm : !torch.vtensor<[11,2],f16>, !torch.vtensor<[2,3,5],f16>
  }
}

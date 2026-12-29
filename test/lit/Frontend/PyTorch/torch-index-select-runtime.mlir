// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Rank-one indices computed at run time, such as position ids derived from a
// token mask, select rows with the gather kernel like an embedding lookup.

// CHECK-LABEL: func.func @positions(
// CHECK: hip.gather({{.*}}) ins({{.*}}, {{.*}} : tensor<16x8xf16>, tensor<4xi64>) outs({{.*}} : tensor<4x8xf16>) : tensor<4x8xf16>
// CHECK-NOT: torch.
module {
  func.func @positions(%table: !torch.vtensor<[16,8],f16>, %index: !torch.vtensor<[4],si64>) -> !torch.vtensor<[4,8],f16> {
    %dim = torch.constant.int 0
    %r = torch.aten.index_select %table, %dim, %index : !torch.vtensor<[16,8],f16>, !torch.int, !torch.vtensor<[4],si64> -> !torch.vtensor<[4,8],f16>
    return %r : !torch.vtensor<[4,8],f16>
  }
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// half_to_float widens with hip.cast (code 1 is FP32) before the FP32 softmax.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<2x3xf16>) -> tensor<2x3xf32>
// CHECK: [[WIDE:%.*]] = hip.cast([[CTX]]) ins([[IN]] : tensor<2x3xf16>) outs({{.*}} : tensor<2x3xf32>) {to = 1 : i64} : tensor<2x3xf32>
// CHECK: [[OUT:%.*]] = hip.miopen.softmax([[CTX]]) ins([[WIDE]] : tensor<2x3xf32>) outs({{.*}} : tensor<2x3xf32>) -> tensor<2x3xf32>
// CHECK: return [[OUT]] : tensor<2x3xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%input: !torch.vtensor<[2,3],f16>) -> !torch.vtensor<[2,3],f32> {
    %dim = torch.constant.int -1
    %true = torch.constant.bool true
    %out = torch.aten._softmax %input, %dim, %true : !torch.vtensor<[2,3],f16>, !torch.int, !torch.bool -> !torch.vtensor<[2,3],f32>
    return %out : !torch.vtensor<[2,3],f32>
  }
}

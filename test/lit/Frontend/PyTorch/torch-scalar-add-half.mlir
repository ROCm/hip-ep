// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Adding a constant to an FP16 tensor runs in FP32 and rounds once, like the
// multiplication and division by a constant do.
// CHECK-LABEL: func.func @add_scalar_half
// CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x4xf16>
// CHECK: %[[F:.*]] = hip.cast(%[[CTX]]) ins(%[[X]] : tensor<2x4xf16>) outs({{.*}} : tensor<2x4xf32>)
// CHECK: %[[S:.*]] = hip.add(%[[CTX]]) ins(%[[F]], {{.*}} : tensor<2x4xf32>, tensor<f32>)
// CHECK: hip.cast(%[[CTX]]) ins(%[[S]] : tensor<2x4xf32>) outs({{.*}} : tensor<2x4xf16>)
// CHECK-NOT: torch.
module {
  func.func @add_scalar_half(%x: !torch.vtensor<[2,4],f16>) -> !torch.vtensor<[2,4],f16> {
    %one = torch.constant.int 1
    %r = torch.aten.add.Scalar %x, %one, %one : !torch.vtensor<[2,4],f16>, !torch.int, !torch.int -> !torch.vtensor<[2,4],f16>
    return %r : !torch.vtensor<[2,4],f16>
  }
}

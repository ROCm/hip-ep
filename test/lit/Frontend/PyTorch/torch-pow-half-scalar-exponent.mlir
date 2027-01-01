// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// The kernel raises an FP16 tensor in FP32 and rounds once, so the cube in the
// tanh approximation of GELU needs no casts.
// CHECK-LABEL: func.func @pow_half_cube
// CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x4xf16>
// CHECK-NOT: hip.cast
// CHECK: hip.pow(%[[CTX]]) ins(%[[X]] : tensor<2x4xf16>) outs({{.*}} : tensor<2x4xf16>) {exponent = 3.000000e+00 : f64}
// CHECK-NOT: hip.cast
// CHECK-NOT: torch.
module {
  func.func @pow_half_cube(%x: !torch.vtensor<[2,4],f16>) -> !torch.vtensor<[2,4],f16> {
    %three = torch.constant.int 3
    %r = torch.aten.pow.Tensor_Scalar %x, %three : !torch.vtensor<[2,4],f16>, !torch.int -> !torch.vtensor<[2,4],f16>
    return %r : !torch.vtensor<[2,4],f16>
  }
}

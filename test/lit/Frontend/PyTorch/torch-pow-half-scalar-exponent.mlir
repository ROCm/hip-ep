// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// An FP16 tensor raised to a constant power runs in FP32 and rounds once, as
// the cube in the tanh approximation of GELU does.
// CHECK-LABEL: func.func @pow_half_cube
// CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x4xf16>
// CHECK: %[[F:.*]] = hip.cast(%[[CTX]]) ins(%[[X]] : tensor<2x4xf16>) outs({{.*}} : tensor<2x4xf32>)
// CHECK: %[[P:.*]] = hip.pow(%[[CTX]]) ins(%[[F]] : tensor<2x4xf32>)
// CHECK: hip.cast(%[[CTX]]) ins(%[[P]] : tensor<2x4xf32>) outs({{.*}} : tensor<2x4xf16>)
// CHECK-NOT: torch.
module {
  func.func @pow_half_cube(%x: !torch.vtensor<[2,4],f16>) -> !torch.vtensor<[2,4],f16> {
    %three = torch.constant.int 3
    %r = torch.aten.pow.Tensor_Scalar %x, %three : !torch.vtensor<[2,4],f16>, !torch.int -> !torch.vtensor<[2,4],f16>
    return %r : !torch.vtensor<[2,4],f16>
  }
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A rank-0 literal base raised to a tensor of integer exponents, as the slopes
// of an ALiBi attention are built, lowers like a scalar base: the exponents are
// converted to FP32 and the power is exp(x * ln(b)).
// CHECK-LABEL: func.func @pow_literal_base
// CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[E:.*]]: tensor<16xi32>
// CHECK: %[[F:.*]] = hip.cast(%[[CTX]]) ins(%[[E]] : tensor<16xi32>) outs({{.*}} : tensor<16xf32>)
// CHECK: hip.mul(%[[CTX]]) ins(%[[F]], {{.*}} : tensor<16xf32>, tensor<f32>)
// CHECK: hip.exp
// CHECK-NOT: torch.
module {
  func.func @pow_literal_base(%e: !torch.vtensor<[16],si32>) -> !torch.vtensor<[16],f32> {
    %base = torch.vtensor.literal(dense<0.707106769> : tensor<f32>) : !torch.vtensor<[],f32>
    %r = torch.aten.pow.Tensor_Tensor %base, %e : !torch.vtensor<[],f32>, !torch.vtensor<[16],si32> -> !torch.vtensor<[16],f32>
    return %r : !torch.vtensor<[16],f32>
  }
}

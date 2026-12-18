// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// Scalar and broadcast arithmetic forms the lowering rejects. Each module is
// rejected as a whole; a rewrite that reports failure rolls back, so the
// Torch op survives only in the diagnostic and never in partial HIP output.

// Dividing by the constant -1 is excluded because INT64_MIN // -1 overflows.
module {
  func.func @floordiv_minus_one(%x: !torch.int) -> !torch.int {
    %m1 = torch.constant.int -1
    // expected-error@+1 {{failed to legalize operation 'torch.aten.floordiv.int'}}
    %r = torch.aten.floordiv.int %x, %m1 : !torch.int, !torch.int -> !torch.int
    return %r : !torch.int
  }
}

// -----

// Only alpha == 1 is lowered for rsub.Scalar.
module {
  func.func @rsub_alpha_two(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
    %two = torch.constant.int 2
    %five = torch.constant.float 5.0
    // expected-error@+1 {{failed to legalize operation 'torch.aten.rsub.Scalar'}}
    %r = torch.aten.rsub.Scalar %x, %five, %two : !torch.vtensor<[2,3],f32>, !torch.float, !torch.int -> !torch.vtensor<[2,3],f32>
    return %r : !torch.vtensor<[2,3],f32>
  }
}

// -----

// exp(x * ln(10)) overflows FP32 for exponents such as 38.53 where 10 ** x is
// still finite, so only power-of-two scalar bases are lowered.
module {
  func.func @pow_scalar_base_ten(%e: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
    %ten = torch.constant.float 10.0
    // expected-error@+1 {{failed to legalize operation 'torch.aten.pow.Scalar'}}
    %r = torch.aten.pow.Scalar %ten, %e : !torch.float, !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
    return %r : !torch.vtensor<[4],f32>
  }
}

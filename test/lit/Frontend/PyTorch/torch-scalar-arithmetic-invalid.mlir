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

// A broadcast of rank 9 exceeds the hip.expand rank limit of 8.
module {
  func.func @rank9(%a: !torch.vtensor<[2,1,2,1,2,1,2,1,2],f32>, %b: !torch.vtensor<[1,2,1,2,1,2,1,2,1],f32>) -> !torch.vtensor<[2,2,2,2,2,2,2,2,2],f32> {
    %one = torch.constant.int 1
    // expected-error@+2 {{broadcast rank exceeds the HIP expand limit}}
    // expected-error@+1 {{failed to legalize operation 'torch.aten.add.Tensor'}}
    %r = torch.aten.add.Tensor %a, %b, %one : !torch.vtensor<[2,1,2,1,2,1,2,1,2],f32>, !torch.vtensor<[1,2,1,2,1,2,1,2,1],f32>, !torch.int -> !torch.vtensor<[2,2,2,2,2,2,2,2,2],f32>
    return %r : !torch.vtensor<[2,2,2,2,2,2,2,2,2],f32>
  }
}

// -----

// FIXME(review): PyTorch accepts zero-extent tensors (the result is an empty
// f32 tensor). The f16 operand needs a promotion cast, and the volume check
// that runs after the cast is built rejects extent <= 0 with a misleading
// "exceeds the HIP kernel limit" message. The failed conversion is rolled
// back, so no partial HIP IR (and no leftover cast) remains.
module {
  func.func @zero_extent_promotion(%a: !torch.vtensor<[0,3],f16>, %b: !torch.vtensor<[0,3],f32>) -> !torch.vtensor<[0,3],f32> {
    %one = torch.constant.int 1
    // expected-error@+2 {{broadcast volume exceeds the HIP kernel limit}}
    // expected-error@+1 {{failed to legalize operation 'torch.aten.add.Tensor'}}
    %r = torch.aten.add.Tensor %a, %b, %one : !torch.vtensor<[0,3],f16>, !torch.vtensor<[0,3],f32>, !torch.int -> !torch.vtensor<[0,3],f32>
    return %r : !torch.vtensor<[0,3],f32>
  }
}

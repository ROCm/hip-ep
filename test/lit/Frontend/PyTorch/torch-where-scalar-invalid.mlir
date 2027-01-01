// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// PyTorch raises an overflow error for these scalars, so they must be refused
// and not be truncated or become infinity.

func.func @int32_too_big(%mask: !torch.vtensor<[2,8],i1>, %x: !torch.vtensor<[2,8],si32>) -> !torch.vtensor<[2,8],si32> {
  %big = torch.constant.int 1099511627783
  // expected-error@+1 {{failed to legalize operation 'torch.aten.where.ScalarOther'}}
  %r = torch.aten.where.ScalarOther %mask, %x, %big : !torch.vtensor<[2,8],i1>, !torch.vtensor<[2,8],si32>, !torch.int -> !torch.vtensor<[2,8],si32>
  return %r : !torch.vtensor<[2,8],si32>
}

// -----

func.func @float32_too_big(%mask: !torch.vtensor<[2,8],i1>, %x: !torch.vtensor<[2,8],f32>) -> !torch.vtensor<[2,8],f32> {
  %big = torch.constant.float 1.000000e+39
  // expected-error@+1 {{failed to legalize operation 'torch.aten.where.ScalarSelf'}}
  %r = torch.aten.where.ScalarSelf %mask, %big, %x : !torch.vtensor<[2,8],i1>, !torch.float, !torch.vtensor<[2,8],f32> -> !torch.vtensor<[2,8],f32>
  return %r : !torch.vtensor<[2,8],f32>
}

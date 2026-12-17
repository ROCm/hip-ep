// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @atan_f32(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
    %r = torch.aten.atan %x : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
    return %r : !torch.vtensor<[2,3],f32>
  }
  func.func @atan_f16(%x: !torch.vtensor<[2,3],f16>) -> !torch.vtensor<[2,3],f16> {
    %r = torch.aten.atan %x : !torch.vtensor<[2,3],f16> -> !torch.vtensor<[2,3],f16>
    return %r : !torch.vtensor<[2,3],f16>
  }
  func.func @exp_f16(%x: !torch.vtensor<[2,3],f16>) -> !torch.vtensor<[2,3],f16> {
    %r = torch.aten.exp %x : !torch.vtensor<[2,3],f16> -> !torch.vtensor<[2,3],f16>
    return %r : !torch.vtensor<[2,3],f16>
  }
  func.func @sin_f16(%x: !torch.vtensor<[2,3],f16>) -> !torch.vtensor<[2,3],f16> {
    %r = torch.aten.sin %x : !torch.vtensor<[2,3],f16> -> !torch.vtensor<[2,3],f16>
    return %r : !torch.vtensor<[2,3],f16>
  }
  func.func @cos_f16(%x: !torch.vtensor<[2,3],f16>) -> !torch.vtensor<[2,3],f16> {
    %r = torch.aten.cos %x : !torch.vtensor<[2,3],f16> -> !torch.vtensor<[2,3],f16>
    return %r : !torch.vtensor<[2,3],f16>
  }
  func.func @tanh_f16(%x: !torch.vtensor<[2,3],f16>) -> !torch.vtensor<[2,3],f16> {
    %r = torch.aten.tanh %x : !torch.vtensor<[2,3],f16> -> !torch.vtensor<[2,3],f16>
    return %r : !torch.vtensor<[2,3],f16>
  }
  func.func @tanh_bf16(%x: !torch.vtensor<[2,3],bf16>) -> !torch.vtensor<[2,3],bf16> {
    %r = torch.aten.tanh %x : !torch.vtensor<[2,3],bf16> -> !torch.vtensor<[2,3],bf16>
    return %r : !torch.vtensor<[2,3],bf16>
  }
  func.func @erf_f16(%x: !torch.vtensor<[2,3],f16>) -> !torch.vtensor<[2,3],f16> {
    %r = torch.aten.erf %x : !torch.vtensor<[2,3],f16> -> !torch.vtensor<[2,3],f16>
    return %r : !torch.vtensor<[2,3],f16>
  }
  func.func @erf_bf16(%x: !torch.vtensor<[2,3],bf16>) -> !torch.vtensor<[2,3],bf16> {
    %r = torch.aten.erf %x : !torch.vtensor<[2,3],bf16> -> !torch.vtensor<[2,3],bf16>
    return %r : !torch.vtensor<[2,3],bf16>
  }
}

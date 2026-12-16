// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

module {
  func.func @main(%lhs: !torch.vtensor<[1,1131,3,49,49],f32>, %rhs: !torch.vtensor<[1,1131,1,49,49],f32>) -> !torch.vtensor<[1,1131,3,49,49],f32> {
    %one = torch.constant.int 1
    %result = torch.aten.add.Tensor %lhs, %rhs, %one : !torch.vtensor<[1,1131,3,49,49],f32>, !torch.vtensor<[1,1131,1,49,49],f32>, !torch.int -> !torch.vtensor<[1,1131,3,49,49],f32>
    return %result : !torch.vtensor<[1,1131,3,49,49],f32>
  }

  func.func @leading_axes(%lhs: !torch.vtensor<[2,3,4,2,2],f32>, %rhs: !torch.vtensor<[4,1,2],f32>) -> !torch.vtensor<[2,3,4,2,2],f32> {
    %result = torch.aten.mul.Tensor %lhs, %rhs : !torch.vtensor<[2,3,4,2,2],f32>, !torch.vtensor<[4,1,2],f32> -> !torch.vtensor<[2,3,4,2,2],f32>
    return %result : !torch.vtensor<[2,3,4,2,2],f32>
  }

  func.func @rank_six(%data: !torch.vtensor<[1,900,8,4,4,2],f32>) -> !torch.vtensor<[1,900,8,4,4,2],f32> {
    %one = torch.constant.int 1
    %result = torch.aten.sub.Scalar %data, %one, %one : !torch.vtensor<[1,900,8,4,4,2],f32>, !torch.int, !torch.int -> !torch.vtensor<[1,900,8,4,4,2],f32>
    return %result : !torch.vtensor<[1,900,8,4,4,2],f32>
  }

  func.func @select_rank_five(%mask: !torch.vtensor<[1,1,3,1,5],i1>, %yes: !torch.vtensor<[1,2,3,4,5],f32>, %no: !torch.vtensor<[2,1,4,1],f32>) -> !torch.vtensor<[1,2,3,4,5],f32> {
    %result = torch.aten.where.self %mask, %yes, %no : !torch.vtensor<[1,1,3,1,5],i1>, !torch.vtensor<[1,2,3,4,5],f32>, !torch.vtensor<[2,1,4,1],f32> -> !torch.vtensor<[1,2,3,4,5],f32>
    return %result : !torch.vtensor<[1,2,3,4,5],f32>
  }

  func.func @integer_arithmetic(%indices: !torch.vtensor<[1,11,1],si64>, %size: !torch.vtensor<[4],si64>, %bias: !torch.vtensor<[],si64>, %data: !torch.vtensor<[1,11,1],f32>) -> (!torch.vtensor<[1,11,1],f32>, !torch.vtensor<[4],si64>, !torch.vtensor<[1,11,1],f32>) {
    %factor = torch.constant.float 6.283185307179586
    %one = torch.constant.int 1
    %periodic = torch.aten.mul.Scalar %indices, %factor : !torch.vtensor<[1,11,1],si64>, !torch.float -> !torch.vtensor<[1,11,1],f32>
    %squared = torch.aten.mul.Tensor %size, %size : !torch.vtensor<[4],si64>, !torch.vtensor<[4],si64> -> !torch.vtensor<[4],si64>
    %centered = torch.aten.sub.Tensor %bias, %data, %one : !torch.vtensor<[],si64>, !torch.vtensor<[1,11,1],f32>, !torch.int -> !torch.vtensor<[1,11,1],f32>
    return %periodic, %squared, %centered : !torch.vtensor<[1,11,1],f32>, !torch.vtensor<[4],si64>, !torch.vtensor<[1,11,1],f32>
  }

  func.func @half_literals(%unused: !torch.vtensor<[],f16>) -> (!torch.vtensor<[],f16>, !torch.vtensor<[],f16>) {
    %zero = torch.vtensor.literal(dense<0.0> : tensor<f64>) : !torch.vtensor<[],f64>
    %masked = torch.vtensor.literal(dense<0xFFF0000000000000> : tensor<f64>) : !torch.vtensor<[],f64>
    %device = torch.constant.device "cuda:0"
    %half = torch.constant.int 5
    %false = torch.constant.bool false
    %none = torch.constant.none
    %zero_half = torch.aten.to.device %zero, %device, %half, %false, %false, %none : !torch.vtensor<[],f64>, !torch.Device, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[],f16>
    %masked_half = torch.aten.to.device %masked, %device, %half, %false, %false, %none : !torch.vtensor<[],f64>, !torch.Device, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[],f16>
    return %zero_half, %masked_half : !torch.vtensor<[],f16>, !torch.vtensor<[],f16>
  }
  func.func @half_div_integer(%input: !torch.vtensor<[2,3],f16>, %denominator: !torch.vtensor<[3],si64>) -> !torch.vtensor<[2,3],f16> {
    %out = torch.aten.div.Tensor %input, %denominator : !torch.vtensor<[2,3],f16>, !torch.vtensor<[3],si64> -> !torch.vtensor<[2,3],f16>
    return %out : !torch.vtensor<[2,3],f16>
  }
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

func.func @both_computed(%b: !torch.vtensor<[4],f32>, %e: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
  // expected-error@+1 {{failed to legalize operation 'torch.aten.pow.Tensor_Tensor'}}
  %0 = torch.aten.pow.Tensor_Tensor %b, %e : !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
  return %0 : !torch.vtensor<[4],f32>
}

// -----

func.func @base_with_two_numbers(%e: !torch.vtensor<[2],f32>) -> !torch.vtensor<[2],f32> {
  %b = torch.vtensor.literal(dense<[0.5, 0.7]> : tensor<2xf32>) : !torch.vtensor<[2],f32>
  // expected-error@+1 {{failed to legalize operation 'torch.aten.pow.Tensor_Tensor'}}
  %0 = torch.aten.pow.Tensor_Tensor %b, %e : !torch.vtensor<[2],f32>, !torch.vtensor<[2],f32> -> !torch.vtensor<[2],f32>
  return %0 : !torch.vtensor<[2],f32>
}

// -----

// exp(x * ln(b)) has no value for a negative base.
func.func @negative_base(%e: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
  %b = torch.vtensor.literal(dense<-2.0> : tensor<f32>) : !torch.vtensor<[],f32>
  // expected-error@+1 {{failed to legalize operation 'torch.aten.pow.Tensor_Tensor'}}
  %0 = torch.aten.pow.Tensor_Tensor %b, %e : !torch.vtensor<[],f32>, !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
  return %0 : !torch.vtensor<[4],f32>
}

// -----

func.func @zero_base(%e: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
  %b = torch.vtensor.literal(dense<0.0> : tensor<f32>) : !torch.vtensor<[],f32>
  // expected-error@+1 {{failed to legalize operation 'torch.aten.pow.Tensor_Tensor'}}
  %0 = torch.aten.pow.Tensor_Tensor %b, %e : !torch.vtensor<[],f32>, !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
  return %0 : !torch.vtensor<[4],f32>
}

// -----

// The base would make the result larger than the exponents.
func.func @base_larger_than_exponents(%e: !torch.vtensor<[1,3],f32>) -> !torch.vtensor<[4,3],f32> {
  %b = torch.vtensor.literal(dense<0.7> : tensor<4x1xf32>) : !torch.vtensor<[4,1],f32>
  // expected-error@+1 {{failed to legalize operation 'torch.aten.pow.Tensor_Tensor'}}
  %0 = torch.aten.pow.Tensor_Tensor %b, %e : !torch.vtensor<[4,1],f32>, !torch.vtensor<[1,3],f32> -> !torch.vtensor<[4,3],f32>
  return %0 : !torch.vtensor<[4,3],f32>
}

// -----

// 2 ** n with computed integers is exact in PyTorch, exp is not.
func.func @integer_power(%e: !torch.vtensor<[4],si64>) -> !torch.vtensor<[4],si64> {
  %b = torch.vtensor.literal(dense<2> : tensor<si64>) : !torch.vtensor<[],si64>
  // expected-error@+1 {{failed to legalize operation 'torch.aten.pow.Tensor_Tensor'}}
  %0 = torch.aten.pow.Tensor_Tensor %b, %e : !torch.vtensor<[],si64>, !torch.vtensor<[4],si64> -> !torch.vtensor<[4],si64>
  return %0 : !torch.vtensor<[4],si64>
}

// -----

// PyTorch refuses a negative power of integers.
func.func @negative_integer_power(%x: !torch.vtensor<[4],si64>) -> !torch.vtensor<[4],si64> {
  %int-1 = torch.constant.int -1
  // expected-error@+1 {{failed to legalize operation 'torch.aten.pow.Tensor_Scalar'}}
  %0 = torch.aten.pow.Tensor_Scalar %x, %int-1 : !torch.vtensor<[4],si64>, !torch.int -> !torch.vtensor<[4],si64>
  return %0 : !torch.vtensor<[4],si64>
}

// -----

// PyTorch refuses an exponent that overflows the type of the tensor.
func.func @exponent_overflows_half(%x: !torch.vtensor<[4],f16>) -> !torch.vtensor<[4],f16> {
  %float = torch.constant.float 1.000000e+06
  // expected-error@+1 {{failed to legalize operation 'torch.aten.pow.Tensor_Scalar'}}
  %0 = torch.aten.pow.Tensor_Scalar %x, %float : !torch.vtensor<[4],f16>, !torch.float -> !torch.vtensor<[4],f16>
  return %0 : !torch.vtensor<[4],f16>
}

// -----

// The cast kernel has no conversion from INT64 to FP64.
func.func @integer_to_double(%x: !torch.vtensor<[4],si64>) -> !torch.vtensor<[4],f64> {
  %e = torch.vtensor.literal(dense<2.5> : tensor<1xf64>) : !torch.vtensor<[1],f64>
  // expected-error@+1 {{failed to legalize operation 'torch.aten.pow.Tensor_Tensor'}}
  %0 = torch.aten.pow.Tensor_Tensor %x, %e : !torch.vtensor<[4],si64>, !torch.vtensor<[1],f64> -> !torch.vtensor<[4],f64>
  return %0 : !torch.vtensor<[4],f64>
}

// -----

// hip.sqrt has no FP64 kernel, and pow differs from sqrt for -inf and -0.
func.func @double_square_root(%x: !torch.vtensor<[4],f64>) -> !torch.vtensor<[4],f64> {
  %float = torch.constant.float 5.000000e-01
  // expected-error@+1 {{failed to legalize operation 'torch.aten.pow.Tensor_Scalar'}}
  %0 = torch.aten.pow.Tensor_Scalar %x, %float : !torch.vtensor<[4],f64>, !torch.float -> !torch.vtensor<[4],f64>
  return %0 : !torch.vtensor<[4],f64>
}

// -----

// The exponent would make the result larger than the base.
func.func @exponent_larger_than_base(%x: !torch.vtensor<[3],f32>) -> !torch.vtensor<[2,3],f32> {
  %e = torch.vtensor.literal(dense<2.5> : tensor<2x1xf32>) : !torch.vtensor<[2,1],f32>
  // expected-error@+1 {{failed to legalize operation 'torch.aten.pow.Tensor_Tensor'}}
  %0 = torch.aten.pow.Tensor_Tensor %x, %e : !torch.vtensor<[3],f32>, !torch.vtensor<[2,1],f32> -> !torch.vtensor<[2,3],f32>
  return %0 : !torch.vtensor<[2,3],f32>
}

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

// An integer power is exact, exp is not.
func.func @integer_power(%e: !torch.vtensor<[4],si64>) -> !torch.vtensor<[4],si64> {
  %b = torch.vtensor.literal(dense<2> : tensor<si64>) : !torch.vtensor<[],si64>
  // expected-error@+1 {{failed to legalize operation 'torch.aten.pow.Tensor_Tensor'}}
  %0 = torch.aten.pow.Tensor_Tensor %b, %e : !torch.vtensor<[],si64>, !torch.vtensor<[4],si64> -> !torch.vtensor<[4],si64>
  return %0 : !torch.vtensor<[4],si64>
}

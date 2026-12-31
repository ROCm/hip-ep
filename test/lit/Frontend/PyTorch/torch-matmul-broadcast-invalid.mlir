// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

func.func @batches_two_and_three(%a: !torch.vtensor<[2,3,4],f32>, %b: !torch.vtensor<[3,4,5],f32>) -> !torch.vtensor<[3,3,5],f32> {
  // expected-error@+1 {{failed to legalize operation 'torch.aten.matmul'}}
  %0 = torch.aten.matmul %a, %b : !torch.vtensor<[2,3,4],f32>, !torch.vtensor<[3,4,5],f32> -> !torch.vtensor<[3,3,5],f32>
  return %0 : !torch.vtensor<[3,3,5],f32>
}

// -----

func.func @inner_sizes_differ(%a: !torch.vtensor<[3,4],f32>, %b: !torch.vtensor<[2,3,5],f32>) -> !torch.vtensor<[2,3,5],f32> {
  // expected-error@+1 {{failed to legalize operation 'torch.aten.matmul'}}
  %0 = torch.aten.matmul %a, %b : !torch.vtensor<[3,4],f32>, !torch.vtensor<[2,3,5],f32> -> !torch.vtensor<[2,3,5],f32>
  return %0 : !torch.vtensor<[2,3,5],f32>
}

// -----

func.func @wrong_result_shape(%a: !torch.vtensor<[3,4],f32>, %b: !torch.vtensor<[2,4,5],f32>) -> !torch.vtensor<[2,5,3],f32> {
  // expected-error@+1 {{failed to legalize operation 'torch.aten.matmul'}}
  %0 = torch.aten.matmul %a, %b : !torch.vtensor<[3,4],f32>, !torch.vtensor<[2,4,5],f32> -> !torch.vtensor<[2,5,3],f32>
  return %0 : !torch.vtensor<[2,5,3],f32>
}

// -----

// Two sizes known only at run time, with nothing that shows them equal.
func.func @unrelated_batches(%a: !torch.vtensor<[?,3,4],f32>, %b: !torch.vtensor<[?,4,5],f32>) -> !torch.vtensor<[?,3,5],f32> {
  // expected-error@+1 {{failed to legalize operation 'torch.aten.matmul'}}
  %0 = torch.aten.matmul %a, %b : !torch.vtensor<[?,3,4],f32>, !torch.vtensor<[?,4,5],f32> -> !torch.vtensor<[?,3,5],f32>
  return %0 : !torch.vtensor<[?,3,5],f32>
}

// -----

// The unknown batch may be one or two.
func.func @one_or_two_batches(%a: !torch.vtensor<[?,3,4],f32>, %b: !torch.vtensor<[2,4,5],f32>) -> !torch.vtensor<[2,3,5],f32> {
  // expected-error@+1 {{failed to legalize operation 'torch.aten.matmul'}}
  %0 = torch.aten.matmul %a, %b : !torch.vtensor<[?,3,4],f32>, !torch.vtensor<[2,4,5],f32> -> !torch.vtensor<[2,3,5],f32>
  return %0 : !torch.vtensor<[2,3,5],f32>
}

// -----

func.func @bf16(%a: !torch.vtensor<[3,4],bf16>, %b: !torch.vtensor<[2,4,5],bf16>) -> !torch.vtensor<[2,3,5],bf16> {
  // expected-error@+1 {{failed to legalize operation 'torch.aten.matmul'}}
  %0 = torch.aten.matmul %a, %b : !torch.vtensor<[3,4],bf16>, !torch.vtensor<[2,4,5],bf16> -> !torch.vtensor<[2,3,5],bf16>
  return %0 : !torch.vtensor<[2,3,5],bf16>
}

// -----

func.func @empty_batch(%a: !torch.vtensor<[0,3,4],f32>, %b: !torch.vtensor<[4,5],f32>) -> !torch.vtensor<[0,3,5],f32> {
  // expected-error@+1 {{failed to legalize operation 'torch.aten.matmul'}}
  %0 = torch.aten.matmul %a, %b : !torch.vtensor<[0,3,4],f32>, !torch.vtensor<[4,5],f32> -> !torch.vtensor<[0,3,5],f32>
  return %0 : !torch.vtensor<[0,3,5],f32>
}

// -----

// Eight batch axes that alternate do not join; hip.expand has at most 8 axes.
func.func @too_many_axes(%a: !torch.vtensor<[2,1,2,1,2,1,2,1,3,4],f32>, %b: !torch.vtensor<[1,2,1,2,1,2,1,2,4,5],f32>) -> !torch.vtensor<[2,2,2,2,2,2,2,2,3,5],f32> {
  // expected-error@+1 {{failed to legalize operation 'torch.aten.matmul'}}
  %0 = torch.aten.matmul %a, %b : !torch.vtensor<[2,1,2,1,2,1,2,1,3,4],f32>, !torch.vtensor<[1,2,1,2,1,2,1,2,4,5],f32> -> !torch.vtensor<[2,2,2,2,2,2,2,2,3,5],f32>
  return %0 : !torch.vtensor<[2,2,2,2,2,2,2,2,3,5],f32>
}

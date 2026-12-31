// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// PyTorch refuses "same" with a stride other than 1.
func.func @same_with_stride(%x: !torch.vtensor<[1,4,9,9],f32>, %w: !torch.vtensor<[4,4,3,3],f32>) -> !torch.vtensor<[1,4,9,5],f32> {
  %none = torch.constant.none
  %one = torch.constant.int 1
  %two = torch.constant.int 2
  %stride = torch.prim.ListConstruct %one, %two : (!torch.int, !torch.int) -> !torch.list<int>
  %same = torch.constant.str "same"
  %ones = torch.prim.ListConstruct %one, %one : (!torch.int, !torch.int) -> !torch.list<int>
  // expected-error@+1 {{failed to legalize operation 'torch.aten.conv2d.padding'}}
  %r = torch.aten.conv2d.padding %x, %w, %none, %stride, %same, %ones, %one : !torch.vtensor<[1,4,9,9],f32>, !torch.vtensor<[4,4,3,3],f32>, !torch.none, !torch.list<int>, !torch.str, !torch.list<int>, !torch.int -> !torch.vtensor<[1,4,9,5],f32>
  return %r : !torch.vtensor<[1,4,9,5],f32>
}

// -----

func.func @unknown_word(%x: !torch.vtensor<[1,4,9,9],f32>, %w: !torch.vtensor<[4,4,3,3],f32>) -> !torch.vtensor<[1,4,9,9],f32> {
  %none = torch.constant.none
  %one = torch.constant.int 1
  %ones = torch.prim.ListConstruct %one, %one : (!torch.int, !torch.int) -> !torch.list<int>
  %word = torch.constant.str "SAME"
  // expected-error@+1 {{failed to legalize operation 'torch.aten.conv2d.padding'}}
  %r = torch.aten.conv2d.padding %x, %w, %none, %ones, %word, %ones, %one : !torch.vtensor<[1,4,9,9],f32>, !torch.vtensor<[4,4,3,3],f32>, !torch.none, !torch.list<int>, !torch.str, !torch.list<int>, !torch.int -> !torch.vtensor<[1,4,9,9],f32>
  return %r : !torch.vtensor<[1,4,9,9],f32>
}

// -----

// An input without a batch dimension is refused, as with a padding list.
func.func @no_batch(%x: !torch.vtensor<[4,9,9],f32>, %w: !torch.vtensor<[4,4,3,3],f32>) -> !torch.vtensor<[4,9,9],f32> {
  %none = torch.constant.none
  %one = torch.constant.int 1
  %ones = torch.prim.ListConstruct %one, %one : (!torch.int, !torch.int) -> !torch.list<int>
  %same = torch.constant.str "same"
  // expected-error@+1 {{failed to legalize operation 'torch.aten.conv2d.padding'}}
  %r = torch.aten.conv2d.padding %x, %w, %none, %ones, %same, %ones, %one : !torch.vtensor<[4,9,9],f32>, !torch.vtensor<[4,4,3,3],f32>, !torch.none, !torch.list<int>, !torch.str, !torch.list<int>, !torch.int -> !torch.vtensor<[4,9,9],f32>
  return %r : !torch.vtensor<[4,9,9],f32>
}

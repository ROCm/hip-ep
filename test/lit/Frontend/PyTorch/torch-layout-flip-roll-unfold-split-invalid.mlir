// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// Split sizes that do not cover the axis exactly, repeated flip axes and a
// ListUnpack whose arity disagrees with the split are rejected, not lowered.

module {
  func.func @sizes_short(%a: !torch.vtensor<[2,6],f32>) -> (!torch.vtensor<[2,2],f32>, !torch.vtensor<[2,3],f32>) {
    %s0 = torch.constant.int 2
    %s1 = torch.constant.int 3
    %dim = torch.constant.int 1
    %sizes = torch.prim.ListConstruct %s0, %s1 : (!torch.int, !torch.int) -> !torch.list<int>
    // expected-error@+1 {{failed to legalize operation 'torch.aten.split_with_sizes'}}
    %l = torch.aten.split_with_sizes %a, %sizes, %dim : !torch.vtensor<[2,6],f32>, !torch.list<int>, !torch.int -> !torch.list<vtensor<[?,?],f32>>
    %x, %y = torch.prim.ListUnpack %l : !torch.list<vtensor<[?,?],f32>> -> !torch.vtensor<[2,2],f32>, !torch.vtensor<[2,3],f32>
    return %x, %y : !torch.vtensor<[2,2],f32>, !torch.vtensor<[2,3],f32>
  }
}

// -----

module {
  func.func @flip_repeated(%a: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
    %zero = torch.constant.int 0
    %m2 = torch.constant.int -2
    %dims = torch.prim.ListConstruct %zero, %m2 : (!torch.int, !torch.int) -> !torch.list<int>
    // expected-error@+1 {{failed to legalize operation 'torch.aten.flip'}}
    %r = torch.aten.flip %a, %dims : !torch.vtensor<[2,3],f32>, !torch.list<int> -> !torch.vtensor<[2,3],f32>
    return %r : !torch.vtensor<[2,3],f32>
  }
}

// -----

module {
  func.func @unpack_arity(%a: !torch.vtensor<[2,6],f32>) -> (!torch.vtensor<[2,2],f32>, !torch.vtensor<[2,2],f32>) {
    %s = torch.constant.int 2
    %dim = torch.constant.int 1
    %sizes = torch.prim.ListConstruct %s, %s, %s : (!torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %l = torch.aten.split_with_sizes %a, %sizes, %dim : !torch.vtensor<[2,6],f32>, !torch.list<int>, !torch.int -> !torch.list<vtensor<[?,?],f32>>
    // expected-error@+1 {{failed to legalize operation 'torch.prim.ListUnpack'}}
    %x, %y = torch.prim.ListUnpack %l : !torch.list<vtensor<[?,?],f32>> -> !torch.vtensor<[2,2],f32>, !torch.vtensor<[2,2],f32>
    return %x, %y : !torch.vtensor<[2,2],f32>, !torch.vtensor<[2,2],f32>
  }
}

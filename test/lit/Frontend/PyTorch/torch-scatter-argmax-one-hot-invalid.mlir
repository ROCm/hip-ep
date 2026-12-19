// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// The scatter kernel does not check its indices, so an index that is not
// provably in bounds, or that may reach one element twice, must not lower.

// An argmax over a longer axis than the scattered one can exceed it.

module {
  func.func @argmax_axis_too_long(%scores: !torch.vtensor<[6,16],f32>, %zeros: !torch.vtensor<[6,8],f32>, %ones: !torch.vtensor<[6,1],f32>) -> !torch.vtensor<[6,8],f32> {
    %minus_one = torch.constant.int -1
    %one = torch.constant.int 1
    %false = torch.constant.bool false
    %values, %indices = torch.aten.max.dim %scores, %minus_one, %false : !torch.vtensor<[6,16],f32>, !torch.int, !torch.bool -> !torch.vtensor<[6],f32>, !torch.vtensor<[6],si64>
    %shape = torch.prim.ListConstruct %minus_one, %one : (!torch.int, !torch.int) -> !torch.list<int>
    %column = torch.aten.view %indices, %shape : !torch.vtensor<[6],si64>, !torch.list<int> -> !torch.vtensor<[6,1],si64>
    // expected-error@+1 {{failed to legalize operation 'torch.aten.scatter.src'}}
    %r = torch.aten.scatter.src %zeros, %minus_one, %column, %ones : !torch.vtensor<[6,8],f32>, !torch.int, !torch.vtensor<[6,1],si64>, !torch.vtensor<[6,1],f32> -> !torch.vtensor<[6,8],f32>
    return %r : !torch.vtensor<[6,8],f32>
  }
}

// -----

// An index that is a graph input has no bound at all.

module {
  func.func @unbounded_index(%column: !torch.vtensor<[6,1],si64>, %zeros: !torch.vtensor<[6,8],f32>, %ones: !torch.vtensor<[6,1],f32>) -> !torch.vtensor<[6,8],f32> {
    %minus_one = torch.constant.int -1
    // expected-error@+1 {{failed to legalize operation 'torch.aten.scatter.src'}}
    %r = torch.aten.scatter.src %zeros, %minus_one, %column, %ones : !torch.vtensor<[6,8],f32>, !torch.int, !torch.vtensor<[6,1],si64>, !torch.vtensor<[6,1],f32> -> !torch.vtensor<[6,8],f32>
    return %r : !torch.vtensor<[6,8],f32>
  }
}

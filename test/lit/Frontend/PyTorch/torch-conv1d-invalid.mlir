// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// A 1D convolution takes one entry per window list. Two entries describe a 2D
// window, which a rank-3 input cannot have, so the convolution must not lower.

module {
  func.func @conv1d_two_entry_windows(%x: !torch.vtensor<[1,1,16],f32>, %w: !torch.vtensor<[2,1,3],f32>) -> !torch.vtensor<[1,2,14],f32> {
    %false = torch.constant.bool false
    %zero = torch.constant.int 0
    %one = torch.constant.int 1
    %none = torch.constant.none
    %pair = torch.prim.ListConstruct %one, %one : (!torch.int, !torch.int) -> !torch.list<int>
    %zeros = torch.prim.ListConstruct %zero, %zero : (!torch.int, !torch.int) -> !torch.list<int>
    // expected-error@+1 {{failed to legalize operation 'torch.aten.convolution'}}
    %r = torch.aten.convolution %x, %w, %none, %pair, %zeros, %pair, %false, %zeros, %one : !torch.vtensor<[1,1,16],f32>, !torch.vtensor<[2,1,3],f32>, !torch.none, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.list<int>, !torch.int -> !torch.vtensor<[1,2,14],f32>
    return %r : !torch.vtensor<[1,2,14],f32>
  }
}

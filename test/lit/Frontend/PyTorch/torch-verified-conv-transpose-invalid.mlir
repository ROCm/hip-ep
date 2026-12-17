// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// ATen requires output padding below the stride or the dilation; a transposed
// convolution that violates it must fail to legalize.

module {
  func.func @output_padding_equals_stride(%x: !torch.vtensor<[2,8,8,8],f32>, %w: !torch.vtensor<[8,16,2,2],f32>) -> !torch.vtensor<[2,16,18,18],f32> {
    %true = torch.constant.bool true
    %zero = torch.constant.int 0
    %one = torch.constant.int 1
    %two = torch.constant.int 2
    %none = torch.constant.none
    %stride = torch.prim.ListConstruct %two, %two : (!torch.int, !torch.int) -> !torch.list<int>
    %zeros = torch.prim.ListConstruct %zero, %zero : (!torch.int, !torch.int) -> !torch.list<int>
    %ones = torch.prim.ListConstruct %one, %one : (!torch.int, !torch.int) -> !torch.list<int>
    %out_padding = torch.prim.ListConstruct %two, %two : (!torch.int, !torch.int) -> !torch.list<int>
    // expected-error@+1 {{failed to legalize operation 'torch.aten.convolution'}}
    %r = torch.aten.convolution %x, %w, %none, %stride, %zeros, %ones, %true, %out_padding, %one : !torch.vtensor<[2,8,8,8],f32>, !torch.vtensor<[8,16,2,2],f32>, !torch.none, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.list<int>, !torch.int -> !torch.vtensor<[2,16,18,18],f32>
    return %r : !torch.vtensor<[2,16,18,18],f32>
  }
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// A noncontiguous reduction runs once per run of axes, so in bf16 the partial
// sums would round to bf16 between runs where ATen accumulates in FP32. It
// stays unmapped; torch-noncontiguous-reduction.mlir lowers the same sum in
// f32.

module {
  func.func @main(%input: !torch.vtensor<[2,3,4],bf16>) -> !torch.vtensor<[3],bf16> {
    %zero = torch.constant.int 0
    %two = torch.constant.int 2
    %false = torch.constant.bool false
    %none = torch.constant.none
    %axes = torch.prim.ListConstruct %zero, %two : (!torch.int, !torch.int) -> !torch.list<int>
    // expected-error@+1 {{failed to legalize operation 'torch.aten.sum.dim_IntList'}}
    %sum = torch.aten.sum.dim_IntList %input, %axes, %false, %none : !torch.vtensor<[2,3,4],bf16>, !torch.list<int>, !torch.bool, !torch.none -> !torch.vtensor<[3],bf16>
    return %sum : !torch.vtensor<[3],bf16>
  }
}

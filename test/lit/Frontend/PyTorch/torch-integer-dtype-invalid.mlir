// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// A dtype operand that disagrees with an integer result type is a match
// failure, not a process abort.

module {
  func.func @empty_dtype_mismatch() -> !torch.vtensor<[2,3],si64> {
    %two = torch.constant.int 2
    %three = torch.constant.int 3
    %size = torch.prim.ListConstruct %two, %three : (!torch.int, !torch.int) -> !torch.list<int>
    // dtype 6 is torch.float32.
    %dtype = torch.constant.int 6
    %none = torch.constant.none
    %device = torch.constant.device "cuda"
    %false = torch.constant.bool false
    // expected-error@+1 {{failed to legalize operation 'torch.aten.empty.memory_format'}}
    %r = torch.aten.empty.memory_format %size, %dtype, %none, %device, %false, %none : !torch.list<int>, !torch.int, !torch.none, !torch.Device, !torch.bool, !torch.none -> !torch.vtensor<[2,3],si64>
    return %r : !torch.vtensor<[2,3],si64>
  }
}

// -----

module {
  func.func @cumsum_dtype_mismatch(%x: !torch.vtensor<[2,3],si64>) -> !torch.vtensor<[2,3],si64> {
    %dim = torch.constant.int 1
    %dtype = torch.constant.int 3
    // expected-error@+1 {{failed to legalize operation 'torch.aten.cumsum'}}
    %r = torch.aten.cumsum %x, %dim, %dtype : !torch.vtensor<[2,3],si64>, !torch.int, !torch.int -> !torch.vtensor<[2,3],si64>
    return %r : !torch.vtensor<[2,3],si64>
  }
}

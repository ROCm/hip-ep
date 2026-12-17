// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip --verify-diagnostics

// Negative creation/transfer cases for torch-creation-copy.mlir.

module {
  func.func @arange_length_mismatch() -> !torch.vtensor<[4],si64> {
    %start = torch.constant.int 0
    %end = torch.constant.int 5
    %step = torch.constant.int 1
    %long = torch.constant.int 4
    %none = torch.constant.none
    %false = torch.constant.bool false
    %device = torch.constant.device "cuda:0"
    // expected-error@+2 {{range length disagrees with the result shape}}
    // expected-error@+1 {{failed to legalize operation 'torch.aten.arange.start_step'}}
    %r = torch.aten.arange.start_step %start, %end, %step, %long, %none, %device, %false : !torch.int, !torch.int, !torch.int, !torch.int, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[4],si64>
    return %r : !torch.vtensor<[4],si64>
  }
}

// -----

// to.device only accepts "cuda:0".
module {
  func.func @to_device_cuda1() -> !torch.vtensor<[],f32> {
    %input = torch.vtensor.literal(dense<1.000000e-05> : tensor<f64>) : !torch.vtensor<[],f64>
    %device = torch.constant.device "cuda:1"
    %dtype = torch.constant.int 6
    %false = torch.constant.bool false
    %none = torch.constant.none
    // expected-error@+1 {{failed to legalize operation 'torch.aten.to.device'}}
    %out = torch.aten.to.device %input, %device, %dtype, %false, %false, %none : !torch.vtensor<[],f64>, !torch.Device, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[],f32>
    return %out : !torch.vtensor<[],f32>
  }
}

// -----

// eye only accepts "cuda" and "cuda:0".
module {
  func.func @eye_cuda1() -> !torch.vtensor<[2,2],f32> {
    %two = torch.constant.int 2
    %float = torch.constant.int 6
    %none = torch.constant.none
    %false = torch.constant.bool false
    %device = torch.constant.device "cuda:1"
    // expected-error@+1 {{failed to legalize operation 'torch.aten.eye'}}
    %eye = torch.aten.eye %two, %float, %none, %device, %false : !torch.int, !torch.int, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[2,2],f32>
    return %eye : !torch.vtensor<[2,2],f32>
  }
}

// -----

// Every device-taking lowering shares one compile-device check: "cuda" or
// "cuda:0" is accepted and any other ordinal is rejected, because the backend
// compiles for device 0 only.
module {
  func.func @arange_cuda1() -> !torch.vtensor<[5],si64> {
    %start = torch.constant.int 0
    %end = torch.constant.int 5
    %step = torch.constant.int 1
    %long = torch.constant.int 4
    %none = torch.constant.none
    %false = torch.constant.bool false
    %device = torch.constant.device "cuda:1"
    // expected-error@+2 {{requires an unpinned strided ROCm range}}
    // expected-error@+1 {{failed to legalize operation 'torch.aten.arange.start_step'}}
    %r = torch.aten.arange.start_step %start, %end, %step, %long, %none, %device, %false : !torch.int, !torch.int, !torch.int, !torch.int, !torch.none, !torch.Device, !torch.bool -> !torch.vtensor<[5],si64>
    return %r : !torch.vtensor<[5],si64>
  }
}

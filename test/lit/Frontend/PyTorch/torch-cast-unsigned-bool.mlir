// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A cast from an unsigned byte to bool does not depend on the signedness the
// IR cannot carry: it tests for zero. It must lower instead of being rejected
// as an unsigned cast.

module {
  // CHECK-LABEL: func.func @ui8_to_bool(
  // CHECK: hip.cast
  // CHECK-NOT: torch.
  func.func @ui8_to_bool(%arg0: !torch.vtensor<[2,3],ui8>) -> !torch.vtensor<[2,3],i1> {
    %dtype = torch.constant.int 11
    %false = torch.constant.bool false
    %none = torch.constant.none
    %r = torch.aten.to.dtype %arg0, %dtype, %false, %false, %none : !torch.vtensor<[2,3],ui8>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[2,3],i1>
    return %r : !torch.vtensor<[2,3],i1>
  }
}


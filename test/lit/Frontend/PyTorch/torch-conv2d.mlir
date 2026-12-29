// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s | FileCheck %s

// Torch's backend contract carries Conv2d as one aten.convolution over value
// tensors. It must parse, verify and print with its static shapes intact.

// CHECK-LABEL: func.func @main
// CHECK: torch.aten.convolution
// CHECK-SAME: -> !torch.vtensor<[1,3,6,6],f32>

module {
  func.func @main(%arg0: !torch.vtensor<[3,2,3,3],f32>, %arg1: !torch.vtensor<[1,2,8,8],f32>) -> !torch.vtensor<[1,3,6,6],f32> {
    %false = torch.constant.bool false
    %int0 = torch.constant.int 0
    %none = torch.constant.none
    %int1 = torch.constant.int 1
    %0 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
    %1 = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
    %2 = torch.prim.ListConstruct %int1, %int1 : (!torch.int, !torch.int) -> !torch.list<int>
    %3 = torch.prim.ListConstruct %int0, %int0 : (!torch.int, !torch.int) -> !torch.list<int>
    %4 = torch.aten.convolution %arg1, %arg0, %none, %0, %1, %2, %false, %3, %int1 : !torch.vtensor<[1,2,8,8],f32>, !torch.vtensor<[3,2,3,3],f32>, !torch.none, !torch.list<int>, !torch.list<int>, !torch.list<int>, !torch.bool, !torch.list<int>, !torch.int -> !torch.vtensor<[1,3,6,6],f32>
    return %4 : !torch.vtensor<[1,3,6,6],f32>
  }
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A symbolic expansion accepts the ranks the static one does, up to eight. The
// expand kernel takes the target shape at run time and has no rank-four limit.

// CHECK-LABEL: func.func @expand_rank5(
// CHECK: hip.expand({{.*}}) ins({{.*}} : tensor<?x1x1x1x1xf32>, tensor<5xi64>) outs({{.*}} : tensor<?x2x2x2x2xf32>)
// CHECK-NOT: torch.
module {
  func.func @expand_rank5(%arg0: !torch.vtensor<[?,1,1,1,1],f32>) -> !torch.vtensor<[?,2,2,2,2],f32> {
    %int0 = torch.constant.int 0
    %int2 = torch.constant.int 2
    %d0 = torch.aten.size.int %arg0, %int0 : !torch.vtensor<[?,1,1,1,1],f32>, !torch.int -> !torch.int
    %l = torch.prim.ListConstruct %d0, %int2, %int2, %int2, %int2 : (!torch.int, !torch.int, !torch.int, !torch.int, !torch.int) -> !torch.list<int>
    %false = torch.constant.bool false
    %r = torch.aten.expand %arg0, %l, %false : !torch.vtensor<[?,1,1,1,1],f32>, !torch.list<int>, !torch.bool -> !torch.vtensor<[?,2,2,2,2],f32>
    return %r : !torch.vtensor<[?,2,2,2,2],f32>
  }
}

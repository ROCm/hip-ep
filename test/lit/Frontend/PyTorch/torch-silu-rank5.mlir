// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// hip.swish lowers over the flat element count, so rank is not a limit.
module {
  func.func @main(%x: !torch.vtensor<[1,2,3,4,5],f32>) -> !torch.vtensor<[1,2,3,4,5],f32> {
    %y = torch.aten.silu %x : !torch.vtensor<[1,2,3,4,5],f32> -> !torch.vtensor<[1,2,3,4,5],f32>
    return %y : !torch.vtensor<[1,2,3,4,5],f32>
  }
}

// CHECK-LABEL: func.func @main(
// CHECK: hip.swish({{.*}}) ins({{.*}} : tensor<1x2x3x4x5xf32>) outs({{.*}}) : tensor<1x2x3x4x5xf32>
// CHECK-NOT: torch.

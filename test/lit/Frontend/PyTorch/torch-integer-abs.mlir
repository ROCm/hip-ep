// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// The absolute-value kernel has an INT64 variant, so the relative-position
// distances of an attention bias lower without leaving INT64.

// CHECK-LABEL: func.func @distance(
// CHECK: hip.abs({{.*}}) ins({{.*}} : tensor<49x49xi64>) outs({{.*}} : tensor<49x49xi64>)
// CHECK-NOT: torch.
module {
  func.func @distance(%x: !torch.vtensor<[49,49],si64>) -> !torch.vtensor<[49,49],si64> {
    %r = torch.aten.abs %x : !torch.vtensor<[49,49],si64> -> !torch.vtensor<[49,49],si64>
    return %r : !torch.vtensor<[49,49],si64>
  }
}

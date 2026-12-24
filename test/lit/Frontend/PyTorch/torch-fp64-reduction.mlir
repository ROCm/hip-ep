// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Casting to FP64 lowers to a hip.cast whose target is the ONNX FP64 code
// (11), so the result keeps its FP64 dtype instead of being narrowed. Whether
// the runtime can execute it is decided by the runtime, not the frontend.
// CHECK-LABEL: func.func @main
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<1x11x768xf32>) outs(%{{.*}} : tensor<1x11x768xf64>) {to = 11 : i64} : tensor<1x11x768xf64>
// CHECK-NOT: torch.

module {
  func.func @main(%input: !torch.vtensor<[1,11,768],f32>) -> !torch.vtensor<[1,11,768],f64> {
    %dtype = torch.constant.int 7
    %false = torch.constant.bool false
    %none = torch.constant.none
    %wide = torch.aten.to.dtype %input, %dtype, %false, %false, %none : !torch.vtensor<[1,11,768],f32>, !torch.int, !torch.bool, !torch.bool, !torch.none -> !torch.vtensor<[1,11,768],f64>
    return %wide : !torch.vtensor<[1,11,768],f64>
  }
}

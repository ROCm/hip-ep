// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// 4611686293305294849 = 2^62 + 2^39 + 1 rounds to 2^62 + 2^39 in f32 when
// converted directly; going through double first would give 2^62.
module {
  func.func @main(%x: !torch.vtensor<[2],f32>) -> !torch.vtensor<[2],f32> {
    %lo = torch.constant.int 4611686293305294849
    %none = torch.constant.none
    %y = torch.aten.clamp %x, %lo, %none : !torch.vtensor<[2],f32>, !torch.int, !torch.none -> !torch.vtensor<[2],f32>
    return %y : !torch.vtensor<[2],f32>
  }
}

// CHECK-LABEL: func.func @main(
// CHECK: hip.constant {value = dense<4.61168657E+18> : tensor<f32>}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// split_dim on a negative axis is one expand_shape with that axis split.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[IN:%[a-z0-9_]+]]: tensor<2x6x4xf32>) -> tensor<2x2x3x4xf32>
// CHECK: [[OUT:%.*]] = tensor.expand_shape [[IN]] {{\[\[}}0], [1, 2], [3{{\]\]}} output_shape [2, 2, 3, 4] : tensor<2x6x4xf32> into tensor<2x2x3x4xf32>
// CHECK: return [[OUT]] : tensor<2x2x3x4xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%a: !torch.vtensor<[2,6,4],f32>) -> !torch.vtensor<[2,2,3,4],f32> {
    %dim = torch.constant.int -2
    %outer = torch.constant.int 2
    %r = torch.prims.split_dim %a, %dim, %outer : !torch.vtensor<[2,6,4],f32>, !torch.int, !torch.int -> !torch.vtensor<[2,2,3,4],f32>
    return %r : !torch.vtensor<[2,2,3,4],f32>
  }
}

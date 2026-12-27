// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// PyTorch accepts INT32 as well as INT64 embedding indices, and the gather
// kernel reads either width, so INT32 indices are gathered without a cast.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context
// CHECK-SAME: [[WEIGHT:%[a-z0-9_]+]]: tensor<3x4xf32>, [[IDS:%[a-z0-9_]+]]: tensor<2x5xi32>
// CHECK-NOT: hip.cast
// CHECK: [[ROWS:%.*]] = hip.gather([[CTX]]) ins([[WEIGHT]], [[IDS]] : tensor<3x4xf32>, tensor<2x5xi32>) outs({{.*}} : tensor<2x5x4xf32>) : tensor<2x5x4xf32>
// CHECK: return [[ROWS]] : tensor<2x5x4xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%weight: !torch.vtensor<[3,4],f32>, %ids: !torch.vtensor<[2,5],si32>) -> !torch.vtensor<[2,5,4],f32> {
    %false = torch.constant.bool false
    %no_padding = torch.constant.int -1
    %rows = torch.aten.embedding %weight, %ids, %no_padding, %false, %false : !torch.vtensor<[3,4],f32>, !torch.vtensor<[2,5],si32>, !torch.int, !torch.bool, !torch.bool -> !torch.vtensor<[2,5,4],f32>
    return %rows : !torch.vtensor<[2,5,4],f32>
  }
}

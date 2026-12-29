// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// gather becomes GatherElements along the normalized axis. The indices are a
// runtime tensor, so the runtime kernel keeps its own index handling.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[DATA:%[a-z0-9_]+]]: tensor<1x4x3xf32>, [[IDX:%[a-z0-9_]+]]: tensor<1x2x3xi64>) -> tensor<1x2x3xf32>
// CHECK: [[OUT:%.*]] = hip.gather_elements([[CTX]]) ins([[DATA]], [[IDX]] : tensor<1x4x3xf32>, tensor<1x2x3xi64>) outs({{.*}} : tensor<1x2x3xf32>) {axis = 1 : i64} : tensor<1x2x3xf32>
// CHECK: return [[OUT]] : tensor<1x2x3xf32>
// CHECK-NOT: torch.

module {
  func.func @main(%boxes: !torch.vtensor<[1,4,3],f32>, %index: !torch.vtensor<[1,2,3],si64>) -> !torch.vtensor<[1,2,3],f32> {
    %axis = torch.constant.int -2
    %false = torch.constant.bool false
    %selected = torch.aten.gather %boxes, %axis, %index, %false : !torch.vtensor<[1,4,3],f32>, !torch.int, !torch.vtensor<[1,2,3],si64>, !torch.bool -> !torch.vtensor<[1,2,3],f32>
    return %selected : !torch.vtensor<[1,2,3],f32>
  }
}

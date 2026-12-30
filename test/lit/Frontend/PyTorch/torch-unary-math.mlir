// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// A chain of f32 unary ops lowers one hip op per torch op, each with a fresh
// destination, wired output to input in program order.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x3xf32>) -> tensor<2x3xf32>
// CHECK: %[[ABS:.*]] = hip.abs(%[[CTX]]) ins(%[[X]] : tensor<2x3xf32>) outs({{.*}} : tensor<2x3xf32>) : tensor<2x3xf32>
// CHECK: %[[SQRT:.*]] = hip.sqrt(%[[CTX]]) ins(%[[ABS]] : tensor<2x3xf32>) outs({{.*}} : tensor<2x3xf32>) : tensor<2x3xf32>
// CHECK: %[[ERF:.*]] = hip.erf(%[[CTX]]) ins(%[[SQRT]] : tensor<2x3xf32>) outs({{.*}} : tensor<2x3xf32>) : tensor<2x3xf32>
// CHECK: %[[TANH:.*]] = hip.tanh(%[[CTX]]) ins(%[[ERF]] : tensor<2x3xf32>) outs({{.*}} : tensor<2x3xf32>) : tensor<2x3xf32>
// CHECK: %[[NEG:.*]] = hip.neg(%[[CTX]]) ins(%[[TANH]] : tensor<2x3xf32>) outs({{.*}} : tensor<2x3xf32>) : tensor<2x3xf32>
// CHECK: return %[[NEG]] : tensor<2x3xf32>
// CHECK-NOT: torch.


module {
  func.func @main(%input: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
    %abs = torch.aten.abs %input : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
    %sqrt = torch.aten.sqrt %abs : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
    %erf = torch.aten.erf %sqrt : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
    %tanh = torch.aten.tanh %erf : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
    %result = torch.aten.neg %tanh : !torch.vtensor<[2,3],f32> -> !torch.vtensor<[2,3],f32>
    return %result : !torch.vtensor<[2,3],f32>
  }
}

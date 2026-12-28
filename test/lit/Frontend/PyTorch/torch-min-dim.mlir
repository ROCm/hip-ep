// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// min.dim negates the input, takes the arg-max and gathers the values at the
// winning indices; keepdim=false then collapses the kept axis of both results.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: [[CTX:%[a-z0-9_]+]]: !hip.context, [[IN:%[a-z0-9_]+]]: tensor<2x3xf32>) -> (tensor<2xf32>, tensor<2xi64>)
// CHECK: [[NEG:%.*]] = hip.neg([[CTX]]) ins([[IN]] : tensor<2x3xf32>) outs({{.*}} : tensor<2x3xf32>) : tensor<2x3xf32>
// CHECK: [[IDX:%.*]] = hip.arg_max([[CTX]]) ins([[NEG]] : tensor<2x3xf32>) outs({{.*}} : tensor<2x1xi64>) {axis = 1 : i64} : tensor<2x1xi64>
// CHECK: [[VAL:%.*]] = hip.gather_elements([[CTX]]) ins([[IN]], [[IDX]] : tensor<2x3xf32>, tensor<2x1xi64>) outs({{.*}} : tensor<2x1xf32>) {axis = 1 : i64} : tensor<2x1xf32>
// CHECK: [[V:%.*]] = tensor.collapse_shape [[VAL]] {{\[\[}}0, 1{{\]\]}} : tensor<2x1xf32> into tensor<2xf32>
// CHECK: [[I:%.*]] = tensor.collapse_shape [[IDX]] {{\[\[}}0, 1{{\]\]}} : tensor<2x1xi64> into tensor<2xi64>
// CHECK: return [[V]], [[I]] : tensor<2xf32>, tensor<2xi64>
// CHECK-NOT: torch.

module {
  func.func @main(%input: !torch.vtensor<[2,3],f32>) -> (!torch.vtensor<[2],f32>, !torch.vtensor<[2],si64>) {
    %axis = torch.constant.int 1
    %false = torch.constant.bool false
    %value, %index = torch.aten.min.dim %input, %axis, %false : !torch.vtensor<[2,3],f32>, !torch.int, !torch.bool -> !torch.vtensor<[2],f32>, !torch.vtensor<[2],si64>
    return %value, %index : !torch.vtensor<[2],f32>, !torch.vtensor<[2],si64>
  }
}

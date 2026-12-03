// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// On the rocMLIR path a Relu folds into the norm that feeds it only when it
// stays a HIP op. hip.max(norm, +0) gives +0 for a NaN norm as a HIP kernel,
// which is the norm's ReLU; a hip.max that the rocMLIR fusion outlines
// returns the NaN, so the norm must not take it over.
//
// The head runs hip-fold-norm-epilogue with relu=false, then the rocMLIR
// fusion runs, then the tail runs hip-fold-norm-epilogue again. HEAD is the
// first of these alone and CHECK all three.
//
// 1. Add(Relu(norm), r): the fusion outlines the max and the add as one
//    kernel, and the norm keeps no activation
// 2. Relu(norm) with no other pointwise op: one op saves no launch, so the
//    max stays a HIP op and folds into the norm after the fusion
// ============================================================================

// RUN: hip-mlir-opt --split-input-file --hip-fold-norm-epilogue="relu=false" %s \
// RUN:   | FileCheck %s --check-prefix=HEAD
// RUN: hip-mlir-opt --split-input-file --hip-fold-norm-epilogue="relu=false" \
// RUN:   --hip-rocmlir-fusion --hip-fold-norm-epilogue %s | FileCheck %s

// Case 1: Add(Relu(norm), r)

// HEAD-LABEL: func.func @main_graph
// HEAD: %[[N:.*]] = hip.group_norm(
// HEAD-NOT: activation
// HEAD: hip.max(%{{[^)]*}}) ins(%[[N]],
// HEAD: hip.add

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: attributes {rock.elementwise, rock.kernel}
// CHECK: %[[M:.*]] = hip.max({{.*}}) ins(%{{.*}}, %{{.*}} :
// CHECK: %[[A:.*]] = hip.add({{.*}}) ins(%[[M]],
// CHECK: return %[[A]]
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[N:.*]] = hip.group_norm(
// CHECK-NOT: activation
// CHECK-NOT: hip.max
// CHECK: %[[K:.*]] = hip.rocmlir({{.*}}) @mlir_{{[a-z0-9_]+}} ins(%[[N]],
// CHECK: return %[[K]]

func.func @main_graph(%ctx: !hip.context, %X: tensor<2x8x4x4xf32>, %S: tensor<8xf32>, %B: tensor<8xf32>, %R: tensor<2x8x4x4xf32>) -> tensor<2x8x4x4xf32> {
  %e0 = tensor.empty() : tensor<2x8x4x4xf32>
  %n = hip.group_norm(%ctx) ins(%X, %S, %B : tensor<2x8x4x4xf32>, tensor<8xf32>, tensor<8xf32>) outs(%e0 : tensor<2x8x4x4xf32>) {channels_last = 0 : i64, groups = 4 : i64} : tensor<2x8x4x4xf32>
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
  %e1 = tensor.empty() : tensor<2x8x4x4xf32>
  %m = hip.max(%ctx) ins(%n, %zero : tensor<2x8x4x4xf32>, tensor<f32>) outs(%e1 : tensor<2x8x4x4xf32>) : tensor<2x8x4x4xf32>
  %e2 = tensor.empty() : tensor<2x8x4x4xf32>
  %y = hip.add(%ctx) ins(%m, %R : tensor<2x8x4x4xf32>, tensor<2x8x4x4xf32>) outs(%e2 : tensor<2x8x4x4xf32>) -> tensor<2x8x4x4xf32>
  return %y : tensor<2x8x4x4xf32>
}

// -----

// Case 2: Relu(norm) alone

// HEAD-LABEL: func.func @main_graph
// HEAD: %[[N:.*]] = hip.group_norm(
// HEAD-NOT: activation
// HEAD: hip.max(%{{[^)]*}}) ins(%[[N]],

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir
// CHECK-NOT: hip.max
// CHECK: %[[Y:.*]] = hip.group_norm(
// CHECK-SAME: activation = 2 : i64
// CHECK-NOT: hip.max
// CHECK: return %[[Y]]

func.func @main_graph(%ctx: !hip.context, %X: tensor<2x8x4x4xf32>, %S: tensor<8xf32>, %B: tensor<8xf32>) -> tensor<2x8x4x4xf32> {
  %e0 = tensor.empty() : tensor<2x8x4x4xf32>
  %n = hip.group_norm(%ctx) ins(%X, %S, %B : tensor<2x8x4x4xf32>, tensor<8xf32>, tensor<8xf32>) outs(%e0 : tensor<2x8x4x4xf32>) {channels_last = 0 : i64, groups = 4 : i64} : tensor<2x8x4x4xf32>
  %zero = hip.constant {value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
  %e1 = tensor.empty() : tensor<2x8x4x4xf32>
  %y = hip.max(%ctx) ins(%n, %zero : tensor<2x8x4x4xf32>, tensor<f32>) outs(%e1 : tensor<2x8x4x4xf32>) : tensor<2x8x4x4xf32>
  return %y : tensor<2x8x4x4xf32>
}

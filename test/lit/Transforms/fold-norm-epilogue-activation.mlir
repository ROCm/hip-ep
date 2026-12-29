// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// hip-fold-norm-epilogue makes an activation the activation of the
// hip.group_norm that feeds it only when the fused op gives the activation's
// own result on every input.
//
// Positive cases:
// 1. hip.max(norm, +0)                      -> activation 2
// 2. f32 hip.leaky_relu, slope not an f32   -> activation 3 (hip.leaky_relu
//    narrows the slope to f32 for f32 elements itself)
// 3. f64 hip.leaky_relu, slope an f32 value -> activation 3
// 8. hip.max(hip.instance_norm, +0)         -> activation 2, groups = C
//
// relu=false, which the pipeline sets before the rocMLIR fusion, leaves the
// hip.max of cases 1 and 8 and still folds the hip.leaky_relu (NORELU).
//
// Negative cases:
// 4. hip.max(+0, norm): returns a NaN or -0 norm, where hip.max(norm, +0)
//    and the fused ReLU give +0
// 5. hip.max(norm, -0): gives -0 for a negative norm
// 6. f64 hip.leaky_relu, slope below the f32 range (0 as an f32)
// 7. f64 hip.leaky_relu with the default slope (0.01 is not an f32 value)
// ============================================================================

// RUN: hip-mlir-opt --hip-fold-norm-epilogue %s | FileCheck %s
// RUN: hip-mlir-opt --hip-fold-norm-epilogue="relu=false" %s | FileCheck %s --check-prefix=NORELU

// --- Case 1: hip.max(norm, +0) ---
func.func @relu(%ctx: !hip.context, %X: tensor<2x8x4x4xf32>, %S: tensor<8xf32>, %B: tensor<8xf32>) -> tensor<2x8x4x4xf32> {
  %e0 = tensor.empty() : tensor<2x8x4x4xf32>
  %n = hip.group_norm(%ctx) ins(%X, %S, %B : tensor<2x8x4x4xf32>, tensor<8xf32>, tensor<8xf32>) outs(%e0 : tensor<2x8x4x4xf32>) {channels_last = 0 : i64, groups = 4 : i64} : tensor<2x8x4x4xf32>
  %zero = hip.constant {serialization_order = 0 : i64, value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
  %e1 = tensor.empty() : tensor<2x8x4x4xf32>
  %y = hip.max(%ctx) ins(%n, %zero : tensor<2x8x4x4xf32>, tensor<f32>) outs(%e1 : tensor<2x8x4x4xf32>) : tensor<2x8x4x4xf32>
  return %y : tensor<2x8x4x4xf32>
}

// CHECK-LABEL: func.func @relu
// CHECK-NOT: hip.max
// CHECK: %[[Y:.*]] = hip.group_norm(
// CHECK-SAME: activation = 2 : i64
// CHECK-NOT: hip.max
// CHECK: return %[[Y]]

// NORELU-LABEL: func.func @relu
// NORELU: %[[N:.*]] = hip.group_norm(
// NORELU-NOT: activation
// NORELU: %[[Y:.*]] = hip.max(%{{[^)]*}}) ins(%[[N]],
// NORELU: return %[[Y]]

// --- Case 2: f32 hip.leaky_relu whose f64 slope is not an f32 value ---
func.func @leaky_relu_f32(%ctx: !hip.context, %X: tensor<2x8x4x4xf32>, %S: tensor<8xf32>, %B: tensor<8xf32>) -> tensor<2x8x4x4xf32> {
  %e0 = tensor.empty() : tensor<2x8x4x4xf32>
  %n = hip.group_norm(%ctx) ins(%X, %S, %B : tensor<2x8x4x4xf32>, tensor<8xf32>, tensor<8xf32>) outs(%e0 : tensor<2x8x4x4xf32>) {channels_last = 0 : i64, groups = 4 : i64} : tensor<2x8x4x4xf32>
  %e1 = tensor.empty() : tensor<2x8x4x4xf32>
  %y = hip.leaky_relu(%ctx) ins(%n : tensor<2x8x4x4xf32>) outs(%e1 : tensor<2x8x4x4xf32>) {alpha = 3.000000e-01 : f64} : tensor<2x8x4x4xf32>
  return %y : tensor<2x8x4x4xf32>
}

// CHECK-LABEL: func.func @leaky_relu_f32
// CHECK-NOT: hip.leaky_relu
// CHECK: %[[Y:.*]] = hip.group_norm(
// CHECK-SAME: activation = 3 : i64
// CHECK-SAME: alpha = 3.000000e-01 : f32
// CHECK-NOT: hip.leaky_relu
// CHECK: return %[[Y]]

// NORELU-LABEL: func.func @leaky_relu_f32
// NORELU-NOT: hip.leaky_relu
// NORELU: %[[Y:.*]] = hip.group_norm(
// NORELU-SAME: activation = 3 : i64
// NORELU: return %[[Y]]

// --- Case 3: f64 hip.leaky_relu whose slope is an f32 value ---
func.func @leaky_relu_f64(%ctx: !hip.context, %X: tensor<2x8x4x4xf64>, %S: tensor<8xf64>, %B: tensor<8xf64>) -> tensor<2x8x4x4xf64> {
  %e0 = tensor.empty() : tensor<2x8x4x4xf64>
  %n = hip.group_norm(%ctx) ins(%X, %S, %B : tensor<2x8x4x4xf64>, tensor<8xf64>, tensor<8xf64>) outs(%e0 : tensor<2x8x4x4xf64>) {channels_last = 0 : i64, groups = 4 : i64} : tensor<2x8x4x4xf64>
  %e1 = tensor.empty() : tensor<2x8x4x4xf64>
  %y = hip.leaky_relu(%ctx) ins(%n : tensor<2x8x4x4xf64>) outs(%e1 : tensor<2x8x4x4xf64>) {alpha = 2.500000e-01 : f64} : tensor<2x8x4x4xf64>
  return %y : tensor<2x8x4x4xf64>
}

// CHECK-LABEL: func.func @leaky_relu_f64
// CHECK-NOT: hip.leaky_relu
// CHECK: %[[Y:.*]] = hip.group_norm(
// CHECK-SAME: activation = 3 : i64
// CHECK-SAME: alpha = 2.500000e-01 : f32
// CHECK-NOT: hip.leaky_relu
// CHECK: return %[[Y]]

// --- Case 4: hip.max(+0, norm) ---
func.func @max_zero_first(%ctx: !hip.context, %X: tensor<2x8x4x4xf32>, %S: tensor<8xf32>, %B: tensor<8xf32>) -> tensor<2x8x4x4xf32> {
  %e0 = tensor.empty() : tensor<2x8x4x4xf32>
  %n = hip.group_norm(%ctx) ins(%X, %S, %B : tensor<2x8x4x4xf32>, tensor<8xf32>, tensor<8xf32>) outs(%e0 : tensor<2x8x4x4xf32>) {channels_last = 0 : i64, groups = 4 : i64} : tensor<2x8x4x4xf32>
  %zero = hip.constant {serialization_order = 0 : i64, value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
  %e1 = tensor.empty() : tensor<2x8x4x4xf32>
  %y = hip.max(%ctx) ins(%zero, %n : tensor<f32>, tensor<2x8x4x4xf32>) outs(%e1 : tensor<2x8x4x4xf32>) : tensor<2x8x4x4xf32>
  return %y : tensor<2x8x4x4xf32>
}

// CHECK-LABEL: func.func @max_zero_first
// CHECK: %[[N:.*]] = hip.group_norm(
// CHECK-NOT: activation
// CHECK: %[[Y:.*]] = hip.max(%{{[^)]*}}) ins(%{{.*}}, %[[N]] :
// CHECK: return %[[Y]]

// --- Case 5: hip.max(norm, -0) ---
func.func @max_negative_zero(%ctx: !hip.context, %X: tensor<2x8x4x4xf32>, %S: tensor<8xf32>, %B: tensor<8xf32>) -> tensor<2x8x4x4xf32> {
  %e0 = tensor.empty() : tensor<2x8x4x4xf32>
  %n = hip.group_norm(%ctx) ins(%X, %S, %B : tensor<2x8x4x4xf32>, tensor<8xf32>, tensor<8xf32>) outs(%e0 : tensor<2x8x4x4xf32>) {channels_last = 0 : i64, groups = 4 : i64} : tensor<2x8x4x4xf32>
  %zero = hip.constant {serialization_order = 0 : i64, value = dense<-0.000000e+00> : tensor<f32>} : tensor<f32>
  %e1 = tensor.empty() : tensor<2x8x4x4xf32>
  %y = hip.max(%ctx) ins(%n, %zero : tensor<2x8x4x4xf32>, tensor<f32>) outs(%e1 : tensor<2x8x4x4xf32>) : tensor<2x8x4x4xf32>
  return %y : tensor<2x8x4x4xf32>
}

// CHECK-LABEL: func.func @max_negative_zero
// CHECK: %[[N:.*]] = hip.group_norm(
// CHECK-NOT: activation
// CHECK: %[[Y:.*]] = hip.max(%{{[^)]*}}) ins(%[[N]],
// CHECK: return %[[Y]]

// --- Case 6: f64 hip.leaky_relu whose slope is below the f32 range ---
func.func @leaky_relu_f64_tiny_slope(%ctx: !hip.context, %X: tensor<2x8x4x4xf64>, %S: tensor<8xf64>, %B: tensor<8xf64>) -> tensor<2x8x4x4xf64> {
  %e0 = tensor.empty() : tensor<2x8x4x4xf64>
  %n = hip.group_norm(%ctx) ins(%X, %S, %B : tensor<2x8x4x4xf64>, tensor<8xf64>, tensor<8xf64>) outs(%e0 : tensor<2x8x4x4xf64>) {channels_last = 0 : i64, groups = 4 : i64} : tensor<2x8x4x4xf64>
  %e1 = tensor.empty() : tensor<2x8x4x4xf64>
  %y = hip.leaky_relu(%ctx) ins(%n : tensor<2x8x4x4xf64>) outs(%e1 : tensor<2x8x4x4xf64>) {alpha = 1.000000e-50 : f64} : tensor<2x8x4x4xf64>
  return %y : tensor<2x8x4x4xf64>
}

// CHECK-LABEL: func.func @leaky_relu_f64_tiny_slope
// CHECK: %[[N:.*]] = hip.group_norm(
// CHECK-NOT: activation
// CHECK: %[[Y:.*]] = hip.leaky_relu(%{{[^)]*}}) ins(%[[N]] :
// CHECK-SAME: alpha = 1.000000e-50 : f64
// CHECK: return %[[Y]]

// --- Case 7: f64 hip.leaky_relu with the default slope ---
func.func @leaky_relu_f64_default_slope(%ctx: !hip.context, %X: tensor<2x8x4x4xf64>, %S: tensor<8xf64>, %B: tensor<8xf64>) -> tensor<2x8x4x4xf64> {
  %e0 = tensor.empty() : tensor<2x8x4x4xf64>
  %n = hip.group_norm(%ctx) ins(%X, %S, %B : tensor<2x8x4x4xf64>, tensor<8xf64>, tensor<8xf64>) outs(%e0 : tensor<2x8x4x4xf64>) {channels_last = 0 : i64, groups = 4 : i64} : tensor<2x8x4x4xf64>
  %e1 = tensor.empty() : tensor<2x8x4x4xf64>
  %y = hip.leaky_relu(%ctx) ins(%n : tensor<2x8x4x4xf64>) outs(%e1 : tensor<2x8x4x4xf64>) : tensor<2x8x4x4xf64>
  return %y : tensor<2x8x4x4xf64>
}

// CHECK-LABEL: func.func @leaky_relu_f64_default_slope
// CHECK: %[[N:.*]] = hip.group_norm(
// CHECK-NOT: activation
// CHECK: %[[Y:.*]] = hip.leaky_relu(%{{[^)]*}}) ins(%[[N]] :
// CHECK: return %[[Y]]

// --- Case 8: hip.max(hip.instance_norm, +0) ---
func.func @relu_instance_norm(%ctx: !hip.context, %X: tensor<2x8x4x4xf32>, %S: tensor<8xf32>, %B: tensor<8xf32>) -> tensor<2x8x4x4xf32> {
  %e0 = tensor.empty() : tensor<2x8x4x4xf32>
  %n = hip.instance_norm(%ctx) ins(%X, %S, %B : tensor<2x8x4x4xf32>, tensor<8xf32>, tensor<8xf32>) outs(%e0 : tensor<2x8x4x4xf32>) {epsilon = 1.000000e-03 : f32} : tensor<2x8x4x4xf32>
  %zero = hip.constant {serialization_order = 0 : i64, value = dense<0.000000e+00> : tensor<f32>} : tensor<f32>
  %e1 = tensor.empty() : tensor<2x8x4x4xf32>
  %y = hip.max(%ctx) ins(%n, %zero : tensor<2x8x4x4xf32>, tensor<f32>) outs(%e1 : tensor<2x8x4x4xf32>) : tensor<2x8x4x4xf32>
  return %y : tensor<2x8x4x4xf32>
}

// CHECK-LABEL: func.func @relu_instance_norm
// CHECK-NOT: hip.instance_norm
// CHECK-NOT: hip.max
// CHECK: %[[Y:.*]] = hip.group_norm(
// CHECK-SAME: activation = 2 : i64
// CHECK-SAME: channels_last = 0 : i64
// CHECK-SAME: epsilon = 1.000000e-03 : f32
// CHECK-SAME: groups = 8 : i64
// CHECK-NOT: hip.max
// CHECK: return %[[Y]]

// NORELU-LABEL: func.func @relu_instance_norm
// NORELU-NOT: hip.group_norm
// NORELU: %[[N:.*]] = hip.instance_norm(
// NORELU: %[[Y:.*]] = hip.max(%{{[^)]*}}) ins(%[[N]],
// NORELU: return %[[Y]]

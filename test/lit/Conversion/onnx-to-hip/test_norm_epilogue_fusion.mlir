// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify that a Relu, LeakyRelu or residual Add consuming a single-use
// InstanceNormalization or GroupNorm folds into hip.group_norm's epilogue
// (activation, alpha, residual), and that the fusion is refused when it would
// change semantics.
//
// Positive cases:
// 1. Relu(InstanceNormalization)            -> activation 2, groups = C
// 2. Add(InstanceNormalization, r)          -> residual r
// 3. Add(r, InstanceNormalization)          -> residual r (operand order)
// 4. LeakyRelu(GroupNormalization)          -> activation 3, alpha
// 5. Relu(Add(InstanceNormalization, r))    -> residual r and activation 2
// 6. Relu(com.microsoft GroupNorm, NHWC)    -> activation 2, channels_last 1
//    (the default, so not printed)
// 14. f32 LeakyRelu without `alpha`         -> activation 3, default alpha
// 15. f64 LeakyRelu, slope an f32 value     -> activation 3, alpha
//
// Negative cases:
// 7. Norm output with several users         -> no fusion
// 8. Broadcasting residual                  -> no fusion
// 9. Residual of a different type           -> no fusion
// 10. GroupNorm that already applies SiLU   -> no fusion
// 11. Dynamic channel count                 -> no fusion
// 12. No channels (groups would be 0)       -> no fusion
// 13. Residual of the norm's dynamic type   -> no fusion in the conversion
// 16. f64 LeakyRelu without `alpha`         -> no fusion (0.01 is not an f32)
// 17. f64 LeakyRelu, slope below f32 range  -> no fusion
// ============================================================================

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // --- Case 1: Relu(InstanceNormalization) ---
  func.func @relu_instance_norm(%X: tensor<1x8x16x16xf32>, %S: tensor<8xf32>, %B: tensor<8xf32>) -> tensor<1x8x16x16xf32> {
    %n = "onnx.InstanceNormalization"(%X, %S, %B) {epsilon = 1.000000e-03 : f32} : (tensor<1x8x16x16xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<1x8x16x16xf32>
    %y = "onnx.Relu"(%n) : (tensor<1x8x16x16xf32>) -> tensor<1x8x16x16xf32>
    return %y : tensor<1x8x16x16xf32>
  }

  // CHECK-LABEL: func.func @relu_instance_norm
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x8x16x16xf32>, %[[S:.*]]: tensor<8xf32>, %[[B:.*]]: tensor<8xf32>)
  // CHECK-NOT: onnx.
  // CHECK-NOT: hip.max
  // CHECK-NOT: hip.instance_norm
  // CHECK: %[[Y:.*]] = hip.group_norm(%[[CTX]]) ins(%[[X]], %[[S]], %[[B]] :
  // CHECK-NOT: residual(
  // CHECK-SAME: activation = 2 : i64
  // CHECK-SAME: channels_last = 0 : i64
  // CHECK-SAME: epsilon = 1.000000e-03 : f32
  // CHECK-SAME: groups = 8 : i64
  // CHECK-NOT: hip.max
  // CHECK: return %[[Y]]

  // --- Case 2: Add(InstanceNormalization, r) ---
  func.func @add_instance_norm(%X: tensor<1x8x16x16xf32>, %S: tensor<8xf32>, %B: tensor<8xf32>, %R: tensor<1x8x16x16xf32>) -> tensor<1x8x16x16xf32> {
    %n = "onnx.InstanceNormalization"(%X, %S, %B) {epsilon = 1.000000e-05 : f32} : (tensor<1x8x16x16xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<1x8x16x16xf32>
    %y = "onnx.Add"(%n, %R) : (tensor<1x8x16x16xf32>, tensor<1x8x16x16xf32>) -> tensor<1x8x16x16xf32>
    return %y : tensor<1x8x16x16xf32>
  }

  // CHECK-LABEL: func.func @add_instance_norm
  // CHECK-SAME: %[[R:[^:]*]]: tensor<1x8x16x16xf32>)
  // CHECK-NOT: hip.add
  // CHECK: %[[Y:.*]] = hip.group_norm(%{{[^)]*}}) ins(
  // CHECK-SAME: residual(%[[R]] : tensor<1x8x16x16xf32>)
  // CHECK-NOT: activation
  // CHECK-SAME: groups = 8 : i64
  // CHECK-NOT: hip.add
  // CHECK: return %[[Y]]

  // --- Case 3: Add(r, InstanceNormalization) ---
  func.func @add_instance_norm_swapped(%X: tensor<1x8x16x16xf32>, %S: tensor<8xf32>, %B: tensor<8xf32>, %R: tensor<1x8x16x16xf32>) -> tensor<1x8x16x16xf32> {
    %n = "onnx.InstanceNormalization"(%X, %S, %B) {epsilon = 1.000000e-05 : f32} : (tensor<1x8x16x16xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<1x8x16x16xf32>
    %y = "onnx.Add"(%R, %n) : (tensor<1x8x16x16xf32>, tensor<1x8x16x16xf32>) -> tensor<1x8x16x16xf32>
    return %y : tensor<1x8x16x16xf32>
  }

  // CHECK-LABEL: func.func @add_instance_norm_swapped
  // CHECK-SAME: %[[R:[^:]*]]: tensor<1x8x16x16xf32>)
  // CHECK: hip.group_norm(%{{[^)]*}}) ins(
  // CHECK-SAME: residual(%[[R]] : tensor<1x8x16x16xf32>)
  // CHECK-NOT: hip.add

  // --- Case 4: LeakyRelu(GroupNormalization) ---
  func.func @leaky_relu_group_normalization(%X: tensor<2x8x4x4xf16>, %S: tensor<8xf16>, %B: tensor<8xf16>) -> tensor<2x8x4x4xf16> {
    %n = "onnx.GroupNormalization"(%X, %S, %B) {num_groups = 4 : si64, epsilon = 1.000000e-05 : f32} : (tensor<2x8x4x4xf16>, tensor<8xf16>, tensor<8xf16>) -> tensor<2x8x4x4xf16>
    %y = "onnx.LeakyRelu"(%n) {alpha = 2.000000e-01 : f32} : (tensor<2x8x4x4xf16>) -> tensor<2x8x4x4xf16>
    return %y : tensor<2x8x4x4xf16>
  }

  // CHECK-LABEL: func.func @leaky_relu_group_normalization
  // CHECK-NOT: hip.leaky_relu
  // CHECK: %[[Y:.*]] = hip.group_norm(%{{[^)]*}}) ins(
  // CHECK-SAME: activation = 3 : i64
  // CHECK-SAME: alpha = 2.000000e-01 : f32
  // CHECK-SAME: channels_last = 0 : i64
  // CHECK-SAME: groups = 4 : i64
  // CHECK-NOT: hip.leaky_relu
  // CHECK: return %[[Y]]

  // --- Case 5: Relu(Add(InstanceNormalization, r)) ---
  func.func @relu_add_instance_norm(%X: tensor<1x8x16x16xf32>, %S: tensor<8xf32>, %B: tensor<8xf32>, %R: tensor<1x8x16x16xf32>) -> tensor<1x8x16x16xf32> {
    %n = "onnx.InstanceNormalization"(%X, %S, %B) {epsilon = 1.000000e-05 : f32} : (tensor<1x8x16x16xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<1x8x16x16xf32>
    %a = "onnx.Add"(%n, %R) : (tensor<1x8x16x16xf32>, tensor<1x8x16x16xf32>) -> tensor<1x8x16x16xf32>
    %y = "onnx.Relu"(%a) : (tensor<1x8x16x16xf32>) -> tensor<1x8x16x16xf32>
    return %y : tensor<1x8x16x16xf32>
  }

  // CHECK-LABEL: func.func @relu_add_instance_norm
  // CHECK-SAME: %[[R:[^:]*]]: tensor<1x8x16x16xf32>)
  // CHECK-NOT: hip.add
  // CHECK-NOT: hip.max
  // CHECK: %[[Y:.*]] = hip.group_norm(%{{[^)]*}}) ins(
  // CHECK-SAME: residual(%[[R]] : tensor<1x8x16x16xf32>)
  // CHECK-SAME: activation = 2 : i64
  // CHECK-NOT: hip.add
  // CHECK-NOT: hip.max
  // CHECK: return %[[Y]]

  // --- Case 6: Relu(com.microsoft GroupNorm, NHWC) ---
  func.func @relu_ms_group_norm(%X: tensor<1x4x4x8xf16>, %S: tensor<8xf16>, %B: tensor<8xf16>) -> tensor<1x4x4x8xf16> {
    %n = "onnx.Custom"(%X, %S, %B) {domain_name = "com.microsoft", function_name = "GroupNorm", groups = 2 : si64, activation = 0 : si64, channels_last = 1 : si64, epsilon = 1.000000e-05 : f32} : (tensor<1x4x4x8xf16>, tensor<8xf16>, tensor<8xf16>) -> tensor<1x4x4x8xf16>
    %y = "onnx.Relu"(%n) : (tensor<1x4x4x8xf16>) -> tensor<1x4x4x8xf16>
    return %y : tensor<1x4x4x8xf16>
  }

  // CHECK-LABEL: func.func @relu_ms_group_norm
  // CHECK-NOT: hip.max
  // CHECK: hip.group_norm(%{{[^)]*}}) ins(
  // CHECK-SAME: activation = 2 : i64
  // CHECK-NOT: channels_last
  // CHECK-SAME: groups = 2 : i64
  // CHECK-NOT: hip.max

  // --- Case 7: norm output with several users ---
  func.func @multi_use_norm(%X: tensor<1x8x16x16xf32>, %S: tensor<8xf32>, %B: tensor<8xf32>) -> (tensor<1x8x16x16xf32>, tensor<1x8x16x16xf32>) {
    %n = "onnx.InstanceNormalization"(%X, %S, %B) {epsilon = 1.000000e-05 : f32} : (tensor<1x8x16x16xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<1x8x16x16xf32>
    %y = "onnx.Relu"(%n) : (tensor<1x8x16x16xf32>) -> tensor<1x8x16x16xf32>
    return %y, %n : tensor<1x8x16x16xf32>, tensor<1x8x16x16xf32>
  }

  // CHECK-LABEL: func.func @multi_use_norm
  // CHECK-NOT: hip.group_norm
  // CHECK: hip.instance_norm
  // CHECK: hip.max
  // CHECK-NOT: hip.group_norm
  // CHECK: return

  // --- Case 8: broadcasting residual ---
  func.func @broadcast_residual(%X: tensor<1x8x16x16xf32>, %S: tensor<8xf32>, %B: tensor<8xf32>, %R: tensor<1x8x1x1xf32>) -> tensor<1x8x16x16xf32> {
    %n = "onnx.InstanceNormalization"(%X, %S, %B) {epsilon = 1.000000e-05 : f32} : (tensor<1x8x16x16xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<1x8x16x16xf32>
    %y = "onnx.Add"(%n, %R) : (tensor<1x8x16x16xf32>, tensor<1x8x1x1xf32>) -> tensor<1x8x16x16xf32>
    return %y : tensor<1x8x16x16xf32>
  }

  // CHECK-LABEL: func.func @broadcast_residual
  // CHECK-NOT: hip.group_norm
  // CHECK: hip.instance_norm
  // CHECK-NOT: hip.group_norm
  // CHECK: return

  // --- Case 9: residual of a different type ---
  func.func @residual_type_mismatch(%X: tensor<1x8x16x16xf32>, %S: tensor<8xf32>, %B: tensor<8xf32>, %R: tensor<?x8x16x16xf32>) -> tensor<?x8x16x16xf32> {
    %n = "onnx.InstanceNormalization"(%X, %S, %B) {epsilon = 1.000000e-05 : f32} : (tensor<1x8x16x16xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<1x8x16x16xf32>
    %y = "onnx.Add"(%n, %R) : (tensor<1x8x16x16xf32>, tensor<?x8x16x16xf32>) -> tensor<?x8x16x16xf32>
    return %y : tensor<?x8x16x16xf32>
  }

  // CHECK-LABEL: func.func @residual_type_mismatch
  // CHECK-NOT: hip.group_norm
  // CHECK: hip.instance_norm
  // CHECK-NOT: hip.group_norm
  // CHECK: return

  // --- Case 10: GroupNorm that already applies SiLU ---
  func.func @silu_group_norm(%X: tensor<1x4x4x8xf16>, %S: tensor<8xf16>, %B: tensor<8xf16>) -> tensor<1x4x4x8xf16> {
    %n = "onnx.Custom"(%X, %S, %B) {domain_name = "com.microsoft", function_name = "GroupNorm", groups = 2 : si64, activation = 1 : si64, channels_last = 1 : si64, epsilon = 1.000000e-05 : f32} : (tensor<1x4x4x8xf16>, tensor<8xf16>, tensor<8xf16>) -> tensor<1x4x4x8xf16>
    %y = "onnx.Relu"(%n) : (tensor<1x4x4x8xf16>) -> tensor<1x4x4x8xf16>
    return %y : tensor<1x4x4x8xf16>
  }

  // CHECK-LABEL: func.func @silu_group_norm
  // CHECK: hip.group_norm
  // CHECK-SAME: activation = 1 : i64
  // CHECK: hip.max

  // --- Case 11: dynamic channel count ---
  func.func @dynamic_channels(%X: tensor<1x?x16x16xf32>, %S: tensor<?xf32>, %B: tensor<?xf32>) -> tensor<1x?x16x16xf32> {
    %n = "onnx.InstanceNormalization"(%X, %S, %B) {epsilon = 1.000000e-05 : f32} : (tensor<1x?x16x16xf32>, tensor<?xf32>, tensor<?xf32>) -> tensor<1x?x16x16xf32>
    %y = "onnx.Relu"(%n) : (tensor<1x?x16x16xf32>) -> tensor<1x?x16x16xf32>
    return %y : tensor<1x?x16x16xf32>
  }

  // CHECK-LABEL: func.func @dynamic_channels
  // CHECK-NOT: hip.group_norm
  // CHECK: hip.instance_norm
  // CHECK: hip.max

  // --- Case 12: no channels ---
  // hip.group_norm needs at least one group.
  func.func @zero_channels(%X: tensor<1x0x16x16xf32>, %S: tensor<0xf32>, %B: tensor<0xf32>) -> tensor<1x0x16x16xf32> {
    %n = "onnx.InstanceNormalization"(%X, %S, %B) {epsilon = 1.000000e-05 : f32} : (tensor<1x0x16x16xf32>, tensor<0xf32>, tensor<0xf32>) -> tensor<1x0x16x16xf32>
    %y = "onnx.Relu"(%n) : (tensor<1x0x16x16xf32>) -> tensor<1x0x16x16xf32>
    return %y : tensor<1x0x16x16xf32>
  }

  // CHECK-LABEL: func.func @zero_channels
  // CHECK-NOT: hip.group_norm
  // CHECK: hip.instance_norm
  // CHECK: hip.max
  // CHECK-NOT: hip.group_norm
  // CHECK: return

  // --- Case 13: residual of the norm's dynamic type ---
  // [4, 8, H, W] and [1, 8, H, W] both have this type, so the types do not
  // prove the Add is not a broadcast. hip-fold-norm-epilogue folds it when
  // the extents are proven (test/lit/Transforms/fold-norm-epilogue.mlir).
  func.func @dynamic_residual(%X: tensor<?x8x?x?xf32>, %S: tensor<8xf32>, %B: tensor<8xf32>, %R: tensor<?x8x?x?xf32>) -> tensor<?x8x?x?xf32> {
    %n = "onnx.InstanceNormalization"(%X, %S, %B) {epsilon = 1.000000e-05 : f32} : (tensor<?x8x?x?xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<?x8x?x?xf32>
    %a = "onnx.Add"(%n, %R) : (tensor<?x8x?x?xf32>, tensor<?x8x?x?xf32>) -> tensor<?x8x?x?xf32>
    %y = "onnx.Relu"(%a) : (tensor<?x8x?x?xf32>) -> tensor<?x8x?x?xf32>
    return %y : tensor<?x8x?x?xf32>
  }

  // CHECK-LABEL: func.func @dynamic_residual
  // CHECK-NOT: hip.group_norm
  // CHECK: hip.instance_norm
  // CHECK: hip.add
  // CHECK: hip.max
  // CHECK-NOT: hip.group_norm
  // CHECK: return

  // --- Case 14: f32 LeakyRelu without `alpha` ---
  // hip.leaky_relu narrows its slope to f32 for f32 elements too, so the
  // default folds. 0.01 is hip.group_norm's default alpha and is not printed.
  func.func @leaky_relu_f32_default_slope(%X: tensor<2x8x4x4xf32>, %S: tensor<8xf32>, %B: tensor<8xf32>) -> tensor<2x8x4x4xf32> {
    %n = "onnx.GroupNormalization"(%X, %S, %B) {num_groups = 4 : si64, epsilon = 1.000000e-05 : f32} : (tensor<2x8x4x4xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<2x8x4x4xf32>
    %y = "onnx.LeakyRelu"(%n) : (tensor<2x8x4x4xf32>) -> tensor<2x8x4x4xf32>
    return %y : tensor<2x8x4x4xf32>
  }

  // CHECK-LABEL: func.func @leaky_relu_f32_default_slope
  // CHECK-NOT: hip.leaky_relu
  // CHECK: %[[Y:.*]] = hip.group_norm(%{{[^)]*}}) ins(
  // CHECK-SAME: activation = 3 : i64
  // CHECK-NOT: alpha
  // CHECK-NOT: hip.leaky_relu
  // CHECK: return %[[Y]]

  // --- Case 15: f64 LeakyRelu whose slope is an f32 value ---
  func.func @leaky_relu_f64_f32_slope(%X: tensor<2x8x4x4xf64>, %S: tensor<8xf64>, %B: tensor<8xf64>) -> tensor<2x8x4x4xf64> {
    %n = "onnx.GroupNormalization"(%X, %S, %B) {num_groups = 4 : si64, epsilon = 1.000000e-05 : f32} : (tensor<2x8x4x4xf64>, tensor<8xf64>, tensor<8xf64>) -> tensor<2x8x4x4xf64>
    %y = "onnx.LeakyRelu"(%n) {alpha = 2.500000e-01 : f32} : (tensor<2x8x4x4xf64>) -> tensor<2x8x4x4xf64>
    return %y : tensor<2x8x4x4xf64>
  }

  // CHECK-LABEL: func.func @leaky_relu_f64_f32_slope
  // CHECK-NOT: hip.leaky_relu
  // CHECK: %[[Y:.*]] = hip.group_norm(%{{[^)]*}}) ins(
  // CHECK-SAME: activation = 3 : i64
  // CHECK-SAME: alpha = 2.500000e-01 : f32
  // CHECK-NOT: hip.leaky_relu
  // CHECK: return %[[Y]]

  // --- Case 16: f64 LeakyRelu without `alpha` ---
  // hip.leaky_relu multiplies f64 elements by the f64 0.01, which no f32
  // alpha equals.
  func.func @leaky_relu_f64_default_slope(%X: tensor<2x8x4x4xf64>, %S: tensor<8xf64>, %B: tensor<8xf64>) -> tensor<2x8x4x4xf64> {
    %n = "onnx.GroupNormalization"(%X, %S, %B) {num_groups = 4 : si64, epsilon = 1.000000e-05 : f32} : (tensor<2x8x4x4xf64>, tensor<8xf64>, tensor<8xf64>) -> tensor<2x8x4x4xf64>
    %y = "onnx.LeakyRelu"(%n) : (tensor<2x8x4x4xf64>) -> tensor<2x8x4x4xf64>
    return %y : tensor<2x8x4x4xf64>
  }

  // CHECK-LABEL: func.func @leaky_relu_f64_default_slope
  // CHECK: %[[N:.*]] = hip.group_norm(%{{[^)]*}}) ins(
  // CHECK-NOT: activation
  // CHECK: %[[Y:.*]] = hip.leaky_relu(%{{[^)]*}}) ins(%[[N]] :
  // CHECK: return %[[Y]]

  // --- Case 17: f64 LeakyRelu whose slope is below the f32 range ---
  // As an f32 the slope is 0, which would zero every negative output.
  func.func @leaky_relu_f64_tiny_slope(%X: tensor<2x8x4x4xf64>, %S: tensor<8xf64>, %B: tensor<8xf64>) -> tensor<2x8x4x4xf64> {
    %n = "onnx.GroupNormalization"(%X, %S, %B) {num_groups = 4 : si64, epsilon = 1.000000e-05 : f32} : (tensor<2x8x4x4xf64>, tensor<8xf64>, tensor<8xf64>) -> tensor<2x8x4x4xf64>
    %y = "onnx.LeakyRelu"(%n) {alpha = 1.000000e-50 : f64} : (tensor<2x8x4x4xf64>) -> tensor<2x8x4x4xf64>
    return %y : tensor<2x8x4x4xf64>
  }

  // CHECK-LABEL: func.func @leaky_relu_f64_tiny_slope
  // CHECK: %[[N:.*]] = hip.group_norm(%{{[^)]*}}) ins(
  // CHECK-NOT: activation
  // CHECK: %[[Y:.*]] = hip.leaky_relu(%{{[^)]*}}) ins(%[[N]] :
  // CHECK-SAME: alpha = 1.000000e-50 : f64
  // CHECK: return %[[Y]]
}

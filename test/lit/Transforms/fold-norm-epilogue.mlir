// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// hip-fold-norm-epilogue folds a residual hip.add of a dynamic type into the
// norm that feeds it only when every dynamic axis of the residual is proven
// to have the norm's extent, and then folds a following Relu or LeakyRelu.
// convert-onnx-to-hip leaves these: equal dynamic types do not prove equal
// shapes, and the kernel reads the residual with the output's offsets.
//
// Positive cases:
// 1. Add(x, InstanceNormalization(Conv(Pad(x)))): the pad adds 2 and the
//    3-wide window removes 2, so the norm has x's extents
// 2. Relu(Add(InstanceNormalization(x), x))      -> residual and activation 2
// 3. LeakyRelu(Add(x, GroupNormalization(x)))    -> residual and activation 3
// 6. Norm result (and residual) with a static batch where the input's is
//    dynamic                                     -> residual
//
// Negative cases:
// 4. Residual from an unrelated argument of the same dynamic type
// 5. Residual whose extents differ by a constant (the pad without a window)
// ============================================================================

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip --hip-fold-norm-epilogue %s | FileCheck %s

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // --- Case 1: residual block over a padded 3x3 convolution ---
  func.func @residual_block(%X: tensor<?x8x?x?xf32>, %W: tensor<8x8x3x3xf32>, %Bc: tensor<8xf32>, %S: tensor<8xf32>, %B: tensor<8xf32>) -> tensor<?x8x?x?xf32> {
    %p = "onnx.Pad"(%X) {mode = "reflect", pads = [0, 0, 1, 1, 0, 0, 1, 1], value = 0.000000e+00 : f32} : (tensor<?x8x?x?xf32>) -> tensor<?x8x?x?xf32>
    %c = "onnx.Conv"(%p, %W, %Bc) {kernel_shape = [3, 3], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64} : (tensor<?x8x?x?xf32>, tensor<8x8x3x3xf32>, tensor<8xf32>) -> tensor<?x8x?x?xf32>
    %n = "onnx.InstanceNormalization"(%c, %S, %B) {epsilon = 1.000000e-05 : f32} : (tensor<?x8x?x?xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<?x8x?x?xf32>
    %y = "onnx.Add"(%X, %n) : (tensor<?x8x?x?xf32>, tensor<?x8x?x?xf32>) -> tensor<?x8x?x?xf32>
    return %y : tensor<?x8x?x?xf32>
  }

  // CHECK-LABEL: func.func @residual_block
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<?x8x?x?xf32>, %{{.*}}: tensor<8x8x3x3xf32>, %{{.*}}: tensor<8xf32>, %[[S:.*]]: tensor<8xf32>, %[[B:.*]]: tensor<8xf32>)
  // CHECK: %[[C:.*]] = hip.conv(%[[CTX]])
  // CHECK-NOT: hip.instance_norm
  // CHECK-NOT: hip.add
  // CHECK: %[[Y:.*]] = hip.group_norm(%[[CTX]]) ins(%[[C]], %[[S]], %[[B]] :
  // CHECK-SAME: residual(%[[X]] : tensor<?x8x?x?xf32>)
  // CHECK-NOT: activation
  // CHECK-SAME: channels_last = 0 : i64
  // CHECK-SAME: groups = 8 : i64
  // CHECK-NOT: hip.add
  // CHECK: return %[[Y]]

  // --- Case 2: Relu(Add(InstanceNormalization(x), x)) ---
  func.func @relu_add(%X: tensor<?x8x?x?xf16>, %S: tensor<8xf16>, %B: tensor<8xf16>) -> tensor<?x8x?x?xf16> {
    %n = "onnx.InstanceNormalization"(%X, %S, %B) {epsilon = 1.000000e-05 : f32} : (tensor<?x8x?x?xf16>, tensor<8xf16>, tensor<8xf16>) -> tensor<?x8x?x?xf16>
    %a = "onnx.Add"(%n, %X) : (tensor<?x8x?x?xf16>, tensor<?x8x?x?xf16>) -> tensor<?x8x?x?xf16>
    %y = "onnx.Relu"(%a) : (tensor<?x8x?x?xf16>) -> tensor<?x8x?x?xf16>
    return %y : tensor<?x8x?x?xf16>
  }

  // CHECK-LABEL: func.func @relu_add
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<?x8x?x?xf16>, %[[S:.*]]: tensor<8xf16>, %[[B:.*]]: tensor<8xf16>)
  // CHECK-NOT: hip.instance_norm
  // CHECK-NOT: hip.add
  // CHECK-NOT: hip.max
  // CHECK: %[[Y:.*]] = hip.group_norm(%[[CTX]]) ins(%[[X]], %[[S]], %[[B]] :
  // CHECK-SAME: residual(%[[X]] : tensor<?x8x?x?xf16>)
  // CHECK-SAME: activation = 2 : i64
  // CHECK-SAME: groups = 8 : i64
  // CHECK-NOT: hip.add
  // CHECK-NOT: hip.max
  // CHECK: return %[[Y]]

  // --- Case 3: LeakyRelu(Add(x, GroupNormalization(x))) ---
  func.func @leaky_relu_add(%X: tensor<?x8x?x?xf32>, %S: tensor<8xf32>, %B: tensor<8xf32>) -> tensor<?x8x?x?xf32> {
    %n = "onnx.GroupNormalization"(%X, %S, %B) {num_groups = 4 : si64, epsilon = 1.000000e-05 : f32} : (tensor<?x8x?x?xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<?x8x?x?xf32>
    %a = "onnx.Add"(%X, %n) : (tensor<?x8x?x?xf32>, tensor<?x8x?x?xf32>) -> tensor<?x8x?x?xf32>
    %y = "onnx.LeakyRelu"(%a) {alpha = 2.000000e-01 : f32} : (tensor<?x8x?x?xf32>) -> tensor<?x8x?x?xf32>
    return %y : tensor<?x8x?x?xf32>
  }

  // CHECK-LABEL: func.func @leaky_relu_add
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<?x8x?x?xf32>,
  // CHECK-NOT: hip.add
  // CHECK-NOT: hip.leaky_relu
  // CHECK: %[[Y:.*]] = hip.group_norm(%[[CTX]]) ins(%[[X]],
  // CHECK-SAME: residual(%[[X]] : tensor<?x8x?x?xf32>)
  // CHECK-SAME: activation = 3 : i64
  // CHECK-SAME: alpha = 2.000000e-01 : f32
  // CHECK-SAME: groups = 4 : i64
  // CHECK-NOT: hip.add
  // CHECK-NOT: hip.leaky_relu
  // CHECK: return %[[Y]]

  // --- Case 4: residual from an unrelated argument ---
  // [4, 8, H, W] and [1, 8, H, W] both have this type; the Add broadcasts.
  func.func @unproven_residual(%X: tensor<?x8x?x?xf32>, %S: tensor<8xf32>, %B: tensor<8xf32>, %R: tensor<?x8x?x?xf32>) -> tensor<?x8x?x?xf32> {
    %n = "onnx.InstanceNormalization"(%X, %S, %B) {epsilon = 1.000000e-05 : f32} : (tensor<?x8x?x?xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<?x8x?x?xf32>
    %y = "onnx.Add"(%n, %R) : (tensor<?x8x?x?xf32>, tensor<?x8x?x?xf32>) -> tensor<?x8x?x?xf32>
    return %y : tensor<?x8x?x?xf32>
  }

  // CHECK-LABEL: func.func @unproven_residual
  // CHECK-NOT: hip.group_norm
  // CHECK: hip.instance_norm
  // CHECK: hip.add
  // CHECK-NOT: hip.group_norm
  // CHECK: return

  // --- Case 5: extents that differ by a constant ---
  // The padded tensor is 2 larger than x on H and W.
  func.func @offset_residual(%X: tensor<?x8x?x?xf32>, %S: tensor<8xf32>, %B: tensor<8xf32>) -> tensor<?x8x?x?xf32> {
    %p = "onnx.Pad"(%X) {mode = "reflect", pads = [0, 0, 1, 1, 0, 0, 1, 1], value = 0.000000e+00 : f32} : (tensor<?x8x?x?xf32>) -> tensor<?x8x?x?xf32>
    %n = "onnx.InstanceNormalization"(%p, %S, %B) {epsilon = 1.000000e-05 : f32} : (tensor<?x8x?x?xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<?x8x?x?xf32>
    %y = "onnx.Add"(%n, %X) : (tensor<?x8x?x?xf32>, tensor<?x8x?x?xf32>) -> tensor<?x8x?x?xf32>
    return %y : tensor<?x8x?x?xf32>
  }

  // CHECK-LABEL: func.func @offset_residual
  // CHECK-NOT: hip.group_norm
  // CHECK: hip.instance_norm
  // CHECK: hip.add
  // CHECK-NOT: hip.group_norm
  // CHECK: return

  // --- Case 6: norm result refined past its input ---
  // The residual has the type of the norm's result, whose batch is static
  // where the input's is dynamic; H and W trace to x on both sides.
  func.func @refined_result(%X: tensor<?x8x?x?xf32>, %S: tensor<8xf32>, %B: tensor<8xf32>) -> tensor<1x8x?x?xf32> {
    %r = "onnx.Relu"(%X) : (tensor<?x8x?x?xf32>) -> tensor<1x8x?x?xf32>
    %n = "onnx.InstanceNormalization"(%X, %S, %B) {epsilon = 1.000000e-05 : f32} : (tensor<?x8x?x?xf32>, tensor<8xf32>, tensor<8xf32>) -> tensor<1x8x?x?xf32>
    %y = "onnx.Add"(%n, %r) : (tensor<1x8x?x?xf32>, tensor<1x8x?x?xf32>) -> tensor<1x8x?x?xf32>
    return %y : tensor<1x8x?x?xf32>
  }

  // CHECK-LABEL: func.func @refined_result
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<?x8x?x?xf32>, %[[S:.*]]: tensor<8xf32>, %[[B:.*]]: tensor<8xf32>)
  // CHECK: %[[R:.*]] = hip.max(%[[CTX]]) ins(%[[X]],
  // CHECK-NOT: hip.instance_norm
  // CHECK-NOT: hip.add
  // CHECK: %[[Y:.*]] = hip.group_norm(%[[CTX]]) ins(%[[X]], %[[S]], %[[B]] : tensor<?x8x?x?xf32>,
  // CHECK-SAME: residual(%[[R]] : tensor<1x8x?x?xf32>)
  // CHECK-SAME: outs(%{{.*}} : tensor<1x8x?x?xf32>)
  // CHECK-SAME: groups = 8 : i64
  // CHECK-NOT: hip.add
  // CHECK: return %[[Y]]
}

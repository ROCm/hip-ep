// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// A com.microsoft GroupNorm with activation 0 followed by y * Sigmoid(y)
// becomes one hip.group_norm with activation 1 (GroupNormSiluFusion in
// GroupNormDecompositionFusion.cpp).
//
// 1. NHWC GroupNorm, Mul(groupnorm, sigmoid)
// 2. NCHW GroupNorm, Mul(sigmoid, groupnorm)
// 3. The GroupNorm result has a third use: stays unfused
// 4. The Sigmoid result has a second use: stays unfused
// 5. Activation is already 1: the SiLU after it stays

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  func.func @nhwc_silu(%x: tensor<2x8x8x64xf16>, %gamma: tensor<64xf16>, %beta: tensor<64xf16>) -> tensor<2x8x8x64xf16> {
    %n = "onnx.Custom"(%x, %gamma, %beta) {function_name = "GroupNorm", domain_name = "com.microsoft", activation = 0 : si64, channels_last = 1 : si64, epsilon = 9.99999974E-6 : f32, groups = 32 : si64} : (tensor<2x8x8x64xf16>, tensor<64xf16>, tensor<64xf16>) -> tensor<2x8x8x64xf16>
    %sg = "onnx.Sigmoid"(%n) : (tensor<2x8x8x64xf16>) -> tensor<2x8x8x64xf16>
    %y = "onnx.Mul"(%n, %sg) : (tensor<2x8x8x64xf16>, tensor<2x8x8x64xf16>) -> tensor<2x8x8x64xf16>
    return %y : tensor<2x8x8x64xf16>
  }

  // CHECK-LABEL: func.func @nhwc_silu
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x8x8x64xf16>, %[[G:.*]]: tensor<64xf16>, %[[B:.*]]: tensor<64xf16>)
  // CHECK-NOT: hip.sigmoid
  // CHECK: %[[Y:.*]] = hip.group_norm(%[[CTX]]) ins(%[[X]], %[[G]], %[[B]] :
  // CHECK-SAME: activation = 1
  // CHECK-SAME: groups = 32
  // CHECK-NOT: hip.sigmoid
  // CHECK-NOT: hip.mul
  // CHECK: return %[[Y]]

  func.func @nchw_silu_swapped(%x: tensor<1x64x16x16xf32>, %gamma: tensor<64xf32>, %beta: tensor<64xf32>) -> tensor<1x64x16x16xf32> {
    %n = "onnx.Custom"(%x, %gamma, %beta) {function_name = "GroupNorm", domain_name = "com.microsoft", activation = 0 : si64, channels_last = 0 : si64, epsilon = 9.99999997E-7 : f32, groups = 32 : si64} : (tensor<1x64x16x16xf32>, tensor<64xf32>, tensor<64xf32>) -> tensor<1x64x16x16xf32>
    %sg = "onnx.Sigmoid"(%n) : (tensor<1x64x16x16xf32>) -> tensor<1x64x16x16xf32>
    %y = "onnx.Mul"(%sg, %n) : (tensor<1x64x16x16xf32>, tensor<1x64x16x16xf32>) -> tensor<1x64x16x16xf32>
    return %y : tensor<1x64x16x16xf32>
  }

  // CHECK-LABEL: func.func @nchw_silu_swapped
  // CHECK-NOT: hip.sigmoid
  // CHECK: %[[Y:.*]] = hip.group_norm
  // CHECK-SAME: activation = 1
  // CHECK-SAME: channels_last = 0
  // CHECK-SAME: epsilon = 9.99999997E-7
  // CHECK-SAME: groups = 32
  // CHECK-NOT: hip.mul
  // CHECK: return %[[Y]]

  func.func @groupnorm_has_another_use(%x: tensor<2x8x8x64xf16>, %gamma: tensor<64xf16>, %beta: tensor<64xf16>) -> tensor<2x8x8x64xf16> {
    %n = "onnx.Custom"(%x, %gamma, %beta) {function_name = "GroupNorm", domain_name = "com.microsoft", activation = 0 : si64, channels_last = 1 : si64, epsilon = 9.99999974E-6 : f32, groups = 32 : si64} : (tensor<2x8x8x64xf16>, tensor<64xf16>, tensor<64xf16>) -> tensor<2x8x8x64xf16>
    %sg = "onnx.Sigmoid"(%n) : (tensor<2x8x8x64xf16>) -> tensor<2x8x8x64xf16>
    %y = "onnx.Mul"(%n, %sg) : (tensor<2x8x8x64xf16>, tensor<2x8x8x64xf16>) -> tensor<2x8x8x64xf16>
    %z = "onnx.Add"(%y, %n) : (tensor<2x8x8x64xf16>, tensor<2x8x8x64xf16>) -> tensor<2x8x8x64xf16>
    return %z : tensor<2x8x8x64xf16>
  }

  // CHECK-LABEL: func.func @groupnorm_has_another_use
  // CHECK: hip.group_norm
  // CHECK-NOT: activation = 1
  // CHECK: hip.sigmoid
  // CHECK: hip.mul

  func.func @sigmoid_has_another_use(%x: tensor<2x8x8x64xf16>, %gamma: tensor<64xf16>, %beta: tensor<64xf16>) -> tensor<2x8x8x64xf16> {
    %n = "onnx.Custom"(%x, %gamma, %beta) {function_name = "GroupNorm", domain_name = "com.microsoft", activation = 0 : si64, channels_last = 1 : si64, epsilon = 9.99999974E-6 : f32, groups = 32 : si64} : (tensor<2x8x8x64xf16>, tensor<64xf16>, tensor<64xf16>) -> tensor<2x8x8x64xf16>
    %sg = "onnx.Sigmoid"(%n) : (tensor<2x8x8x64xf16>) -> tensor<2x8x8x64xf16>
    %y = "onnx.Mul"(%n, %sg) : (tensor<2x8x8x64xf16>, tensor<2x8x8x64xf16>) -> tensor<2x8x8x64xf16>
    %z = "onnx.Add"(%y, %sg) : (tensor<2x8x8x64xf16>, tensor<2x8x8x64xf16>) -> tensor<2x8x8x64xf16>
    return %z : tensor<2x8x8x64xf16>
  }

  // CHECK-LABEL: func.func @sigmoid_has_another_use
  // CHECK: hip.group_norm
  // CHECK-NOT: activation = 1
  // CHECK: hip.sigmoid
  // CHECK: hip.mul

  func.func @already_silu(%x: tensor<2x8x8x64xf16>, %gamma: tensor<64xf16>, %beta: tensor<64xf16>) -> tensor<2x8x8x64xf16> {
    %n = "onnx.Custom"(%x, %gamma, %beta) {function_name = "GroupNorm", domain_name = "com.microsoft", activation = 1 : si64, channels_last = 1 : si64, epsilon = 9.99999974E-6 : f32, groups = 32 : si64} : (tensor<2x8x8x64xf16>, tensor<64xf16>, tensor<64xf16>) -> tensor<2x8x8x64xf16>
    %sg = "onnx.Sigmoid"(%n) : (tensor<2x8x8x64xf16>) -> tensor<2x8x8x64xf16>
    %y = "onnx.Mul"(%n, %sg) : (tensor<2x8x8x64xf16>, tensor<2x8x8x64xf16>) -> tensor<2x8x8x64xf16>
    return %y : tensor<2x8x8x64xf16>
  }

  // CHECK-LABEL: func.func @already_silu
  // CHECK: hip.group_norm
  // CHECK-SAME: activation = 1
  // CHECK: hip.sigmoid
  // CHECK: hip.mul
}

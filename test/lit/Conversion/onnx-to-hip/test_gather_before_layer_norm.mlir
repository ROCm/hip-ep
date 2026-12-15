// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip --canonicalize %s | FileCheck %s

// An ONNX Gather that reads tokens of a LayerNormalization result gathers
// them first after conversion (lib/Dialect/Hip/IR/HipGatherCanonicalize.cpp).

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // The class token of a classifier: Gather(index 0, axis 1).
  // CHECK-LABEL: func.func @class_token
  // CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<8x197x768xf32>)
  // CHECK: %[[G:.*]] = hip.gather(%[[CTX]]) ins(%[[X]], %{{.*}} : tensor<8x197x768xf32>, tensor<i64>) outs(%{{.*}} : tensor<8x768xf32>) {axis = 1 : i64} : tensor<8x768xf32>
  // CHECK: hip.layer_norm(%[[CTX]]) ins(%[[G]], %{{.*}}, %{{.*}} : tensor<8x768xf32>, tensor<768xf32>, tensor<768xf32>) outs(%{{.*}} : tensor<8x768xf32>) : tensor<8x768xf32>
  // CHECK-NOT: hip.gather
  func.func @class_token(%x: tensor<8x197x768xf32>) -> tensor<8x768xf32> {
    %g = "onnx.Constant"() {value = dense<1.0> : tensor<768xf32>} : () -> tensor<768xf32>
    %b = "onnx.Constant"() {value = dense<0.0> : tensor<768xf32>} : () -> tensor<768xf32>
    %n = "onnx.LayerNormalization"(%x, %g, %b) {axis = -1 : si64, epsilon = 9.99999974E-6 : f32} : (tensor<8x197x768xf32>, tensor<768xf32>, tensor<768xf32>) -> tensor<8x197x768xf32>
    %i = "onnx.Constant"() {value = dense<0> : tensor<i64>} : () -> tensor<i64>
    %y = "onnx.Gather"(%n, %i) {axis = 1 : si64} : (tensor<8x197x768xf32>, tensor<i64>) -> tensor<8x768xf32>
    return %y : tensor<8x768xf32>
  }

  // KEEP: the Gather is along the normalized axis.
  // CHECK-LABEL: func.func @gather_along_normalized_axis
  // CHECK: %[[N:.*]] = hip.layer_norm
  // CHECK: hip.gather(%{{.*}}) ins(%[[N]],
  func.func @gather_along_normalized_axis(%x: tensor<2x197x768xf32>) -> tensor<2x197xf32> {
    %g = "onnx.Constant"() {value = dense<1.0> : tensor<768xf32>} : () -> tensor<768xf32>
    %b = "onnx.Constant"() {value = dense<0.0> : tensor<768xf32>} : () -> tensor<768xf32>
    %n = "onnx.LayerNormalization"(%x, %g, %b) {axis = -1 : si64, epsilon = 9.99999974E-6 : f32} : (tensor<2x197x768xf32>, tensor<768xf32>, tensor<768xf32>) -> tensor<2x197x768xf32>
    %i = "onnx.Constant"() {value = dense<0> : tensor<i64>} : () -> tensor<i64>
    %y = "onnx.Gather"(%n, %i) {axis = 2 : si64} : (tensor<2x197x768xf32>, tensor<i64>) -> tensor<2x197xf32>
    return %y : tensor<2x197xf32>
  }
}

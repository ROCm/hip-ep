// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip --hip-hoist-pointwise-over-upsample %s | FileCheck %s

// ONNX pointwise ops behind nearest Resize ops run in front of one Resize
// after conversion (lib/Dialect/Hip/Transforms/HoistPointwiseOverUpsample.cpp).

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @add_of_two_resizes
  // CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[A:[^:, ]+]]: tensor<1x8x4x4xf32>, %[[B:[^:, ]+]]: tensor<1x8x4x4xf32>)
  // CHECK: %[[S:.*]] = hip.add(%[[CTX]]) ins(%[[A]], %[[B]] : tensor<1x8x4x4xf32>, tensor<1x8x4x4xf32>)
  // CHECK: hip.resize(%[[CTX]]) ins(%[[S]] : tensor<1x8x4x4xf32>) outs(%{{.*}} : tensor<1x8x8x8xf32>)
  // CHECK-NOT: hip.resize
  func.func @add_of_two_resizes(%a: tensor<1x8x4x4xf32>, %b: tensor<1x8x4x4xf32>) -> tensor<1x8x8x8xf32> {
    %roi = "onnx.NoValue"() {value} : () -> none
    %scales = "onnx.Constant"() {value = dense<[1.0, 1.0, 2.0, 2.0]> : tensor<4xf32>} : () -> tensor<4xf32>
    %ra = "onnx.Resize"(%a, %roi, %scales) {mode = "nearest", coordinate_transformation_mode = "asymmetric", nearest_mode = "floor"} : (tensor<1x8x4x4xf32>, none, tensor<4xf32>) -> tensor<1x8x8x8xf32>
    %rb = "onnx.Resize"(%b, %roi, %scales) {mode = "nearest", coordinate_transformation_mode = "asymmetric", nearest_mode = "floor"} : (tensor<1x8x4x4xf32>, none, tensor<4xf32>) -> tensor<1x8x8x8xf32>
    %y = "onnx.Add"(%ra, %rb) : (tensor<1x8x8x8xf32>, tensor<1x8x8x8xf32>) -> tensor<1x8x8x8xf32>
    return %y : tensor<1x8x8x8xf32>
  }

  // A scalar multiply and a Sigmoid behind one Resize.
  // CHECK-LABEL: func.func @scale_and_sigmoid
  // CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[A:[^:, ]+]]: tensor<1x8x4x4xf32>)
  // CHECK: %[[M:.*]] = hip.mul(%[[CTX]]) ins(%[[A]], %{{.*}} : tensor<1x8x4x4xf32>, tensor<f32>)
  // CHECK: %[[G:.*]] = hip.sigmoid(%[[CTX]]) ins(%[[M]] : tensor<1x8x4x4xf32>)
  // CHECK: hip.resize(%[[CTX]]) ins(%[[G]] : tensor<1x8x4x4xf32>) outs(%{{.*}} : tensor<1x8x8x8xf32>)
  func.func @scale_and_sigmoid(%a: tensor<1x8x4x4xf32>) -> tensor<1x8x8x8xf32> {
    %roi = "onnx.NoValue"() {value} : () -> none
    %scales = "onnx.Constant"() {value = dense<[1.0, 1.0, 2.0, 2.0]> : tensor<4xf32>} : () -> tensor<4xf32>
    %half = "onnx.Constant"() {value = dense<0.5> : tensor<f32>} : () -> tensor<f32>
    %ra = "onnx.Resize"(%a, %roi, %scales) {mode = "nearest", coordinate_transformation_mode = "asymmetric", nearest_mode = "floor"} : (tensor<1x8x4x4xf32>, none, tensor<4xf32>) -> tensor<1x8x8x8xf32>
    %m = "onnx.Mul"(%ra, %half) : (tensor<1x8x8x8xf32>, tensor<f32>) -> tensor<1x8x8x8xf32>
    %y = "onnx.Sigmoid"(%m) : (tensor<1x8x8x8xf32>) -> tensor<1x8x8x8xf32>
    return %y : tensor<1x8x8x8xf32>
  }

  // KEEP: a linear Resize.
  // CHECK-LABEL: func.func @linear_resize
  // CHECK: %[[R:.*]] = hip.resize
  // CHECK: hip.sigmoid(%{{.*}}) ins(%[[R]] : tensor<1x8x8x8xf32>)
  func.func @linear_resize(%a: tensor<1x8x4x4xf32>) -> tensor<1x8x8x8xf32> {
    %roi = "onnx.NoValue"() {value} : () -> none
    %scales = "onnx.Constant"() {value = dense<[1.0, 1.0, 2.0, 2.0]> : tensor<4xf32>} : () -> tensor<4xf32>
    %ra = "onnx.Resize"(%a, %roi, %scales) {mode = "linear", coordinate_transformation_mode = "half_pixel"} : (tensor<1x8x4x4xf32>, none, tensor<4xf32>) -> tensor<1x8x8x8xf32>
    %y = "onnx.Sigmoid"(%ra) : (tensor<1x8x8x8xf32>) -> tensor<1x8x8x8xf32>
    return %y : tensor<1x8x8x8xf32>
  }
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip --canonicalize %s | FileCheck %s

// ONNX Runtime copies the input of a Resize whose output extents equal the
// input extents, whatever the mode and the scales are. The Resize conversion
// forwards the input in that case and emits no hip.resize. An Upsample lowers
// to a hip.resize of its own, which the canonicalizer replaces by its input
// (lib/Dialect/Hip/IR/HipResizeCanonicalize.cpp).

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @scales_of_one
  // CHECK-SAME: (%{{.*}}: !hip.context, %[[X:[^:, ]+]]: tensor<1x8x4x4xf32>)
  // CHECK-NEXT: return %[[X]] : tensor<1x8x4x4xf32>
  func.func @scales_of_one(%x: tensor<1x8x4x4xf32>) -> tensor<1x8x4x4xf32> {
    %roi = "onnx.NoValue"() {value} : () -> none
    %scales = "onnx.Constant"() {value = dense<1.0> : tensor<4xf32>} : () -> tensor<4xf32>
    %r = "onnx.Resize"(%x, %roi, %scales) {mode = "linear", coordinate_transformation_mode = "half_pixel"} : (tensor<1x8x4x4xf32>, none, tensor<4xf32>) -> tensor<1x8x4x4xf32>
    return %r : tensor<1x8x4x4xf32>
  }

  // CHECK-LABEL: func.func @sizes_of_the_input
  // CHECK-SAME: (%{{.*}}: !hip.context, %[[X:[^:, ]+]]: tensor<1x8x4x4xf32>)
  // CHECK-NEXT: return %[[X]] : tensor<1x8x4x4xf32>
  func.func @sizes_of_the_input(%x: tensor<1x8x4x4xf32>) -> tensor<1x8x4x4xf32> {
    %none = "onnx.NoValue"() {value} : () -> none
    %sizes = "onnx.Constant"() {value = dense<[1, 8, 4, 4]> : tensor<4xi64>} : () -> tensor<4xi64>
    %r = "onnx.Resize"(%x, %none, %none, %sizes) {mode = "nearest", coordinate_transformation_mode = "asymmetric", nearest_mode = "floor"} : (tensor<1x8x4x4xf32>, none, none, tensor<4xi64>) -> tensor<1x8x4x4xf32>
    return %r : tensor<1x8x4x4xf32>
  }

  // floor(6 * 1.1) is 6 and floor(5 * 1.1) is 5: the extents are unchanged
  // although the scale is not 1.
  // CHECK-LABEL: func.func @fractional_scales
  // CHECK-SAME: (%{{.*}}: !hip.context, %[[X:[^:, ]+]]: tensor<1x8x6x5xf32>)
  // CHECK-NEXT: return %[[X]] : tensor<1x8x6x5xf32>
  func.func @fractional_scales(%x: tensor<1x8x6x5xf32>) -> tensor<1x8x6x5xf32> {
    %roi = "onnx.NoValue"() {value} : () -> none
    %scales = "onnx.Constant"() {value = dense<[1.0, 1.0, 1.1, 1.1]> : tensor<4xf32>} : () -> tensor<4xf32>
    %r = "onnx.Resize"(%x, %roi, %scales) {mode = "linear", coordinate_transformation_mode = "half_pixel"} : (tensor<1x8x6x5xf32>, none, tensor<4xf32>) -> tensor<1x8x6x5xf32>
    return %r : tensor<1x8x6x5xf32>
  }

  // A mode the kernel does not implement is a copy as well.
  // CHECK-LABEL: func.func @cubic
  // CHECK-SAME: (%{{.*}}: !hip.context, %[[X:[^:, ]+]]: tensor<1x8x4x4xf32>)
  // CHECK-NEXT: return %[[X]] : tensor<1x8x4x4xf32>
  func.func @cubic(%x: tensor<1x8x4x4xf32>) -> tensor<1x8x4x4xf32> {
    %roi = "onnx.NoValue"() {value} : () -> none
    %scales = "onnx.Constant"() {value = dense<1.0> : tensor<4xf32>} : () -> tensor<4xf32>
    %r = "onnx.Resize"(%x, %roi, %scales) {mode = "cubic"} : (tensor<1x8x4x4xf32>, none, tensor<4xf32>) -> tensor<1x8x4x4xf32>
    return %r : tensor<1x8x4x4xf32>
  }

  // The deprecated Upsample: a hip.resize with equal extents and no scales.
  // CHECK-LABEL: func.func @upsample_scales_of_one
  // CHECK-SAME: (%{{.*}}: !hip.context, %[[X:[^:, ]+]]: tensor<1x8x4x4xf32>)
  // CHECK-NEXT: return %[[X]] : tensor<1x8x4x4xf32>
  func.func @upsample_scales_of_one(%x: tensor<1x8x4x4xf32>) -> tensor<1x8x4x4xf32> {
    %scales = "onnx.Constant"() {value = dense<1.0> : tensor<4xf32>} : () -> tensor<4xf32>
    %r = "onnx.Upsample"(%x, %scales) {mode = "nearest"} : (tensor<1x8x4x4xf32>, tensor<4xf32>) -> tensor<1x8x4x4xf32>
    return %r : tensor<1x8x4x4xf32>
  }

  // KEEP: equal dynamic types do not give equal extents.
  // CHECK-LABEL: func.func @dynamic_extents
  // CHECK: hip.resize
  func.func @dynamic_extents(%x: tensor<1x8x?x?xf32>) -> tensor<1x8x?x?xf32> {
    %roi = "onnx.NoValue"() {value} : () -> none
    %scales = "onnx.Constant"() {value = dense<[1.0, 1.0, 2.0, 2.0]> : tensor<4xf32>} : () -> tensor<4xf32>
    %r = "onnx.Resize"(%x, %roi, %scales) {mode = "linear", coordinate_transformation_mode = "half_pixel"} : (tensor<1x8x?x?xf32>, none, tensor<4xf32>) -> tensor<1x8x?x?xf32>
    return %r : tensor<1x8x?x?xf32>
  }

  // KEEP: a real upsample.
  // CHECK-LABEL: func.func @scales_of_two
  // CHECK: hip.resize
  func.func @scales_of_two(%x: tensor<1x8x4x4xf32>) -> tensor<1x8x8x8xf32> {
    %roi = "onnx.NoValue"() {value} : () -> none
    %scales = "onnx.Constant"() {value = dense<[1.0, 1.0, 2.0, 2.0]> : tensor<4xf32>} : () -> tensor<4xf32>
    %r = "onnx.Resize"(%x, %roi, %scales) {mode = "linear", coordinate_transformation_mode = "half_pixel"} : (tensor<1x8x4x4xf32>, none, tensor<4xf32>) -> tensor<1x8x8x8xf32>
    return %r : tensor<1x8x8x8xf32>
  }
}

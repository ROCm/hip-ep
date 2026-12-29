// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip --hip-fusion-transform --canonicalize %s | FileCheck %s

// An ONNX Pad of zeros lowers to a hip.pad that the canonicalizer replaces by
// its input (lib/Dialect/Hip/IR/HipPadCanonicalize.cpp), and two constant ONNX
// Pads in a row lower to two hip.pad ops that hip-fusion-transform merges
// (lib/Dialect/Hip/Transforms/fusion_pattern/pad_pad_fusion.cpp).

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @pad_of_zero
  // CHECK-SAME: (%{{.*}}: !hip.context, %[[X:[^:, ]+]]: tensor<1x8x4x4xf32>)
  // CHECK-NEXT: return %[[X]] : tensor<1x8x4x4xf32>
  func.func @pad_of_zero(%x: tensor<1x8x4x4xf32>) -> tensor<1x8x4x4xf32> {
    %pads = "onnx.Constant"() {value = dense<0> : tensor<8xi64>} : () -> tensor<8xi64>
    %none = "onnx.NoValue"() {value} : () -> none
    %r = "onnx.Pad"(%x, %pads, %none, %none) {mode = "constant"} : (tensor<1x8x4x4xf32>, tensor<8xi64>, none, none) -> tensor<1x8x4x4xf32>
    return %r : tensor<1x8x4x4xf32>
  }

  // CHECK-LABEL: func.func @pad_twice
  // CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<1x8x4x4xf32>)
  // CHECK: %[[PADS:.*]] = hip.constant {value = dense<[0, 0, 2, 2, 0, 0, 2, 3]> : tensor<8xi64>} : tensor<8xi64>
  // CHECK: %[[Y:.*]] = hip.pad(%[[CTX]]) ins(%[[X]], %[[PADS]] : tensor<1x8x4x4xf32>, tensor<8xi64>) outs(%{{.*}} : tensor<1x8x8x9xf32>)
  // CHECK-SAME: static_lower_pads = array<i64: 0, 0, 2, 2>
  // CHECK-NOT: hip.pad
  // CHECK: return %[[Y]] : tensor<1x8x8x9xf32>
  func.func @pad_twice(%x: tensor<1x8x4x4xf32>) -> tensor<1x8x8x9xf32> {
    %none = "onnx.NoValue"() {value} : () -> none
    %pads0 = "onnx.Constant"() {value = dense<[0, 0, 1, 1, 0, 0, 1, 1]> : tensor<8xi64>} : () -> tensor<8xi64>
    %p = "onnx.Pad"(%x, %pads0, %none, %none) {mode = "constant"} : (tensor<1x8x4x4xf32>, tensor<8xi64>, none, none) -> tensor<1x8x6x6xf32>
    %pads1 = "onnx.Constant"() {value = dense<[0, 0, 1, 1, 0, 0, 1, 2]> : tensor<8xi64>} : () -> tensor<8xi64>
    %r = "onnx.Pad"(%p, %pads1, %none, %none) {mode = "constant"} : (tensor<1x8x6x6xf32>, tensor<8xi64>, none, none) -> tensor<1x8x8x9xf32>
    return %r : tensor<1x8x8x9xf32>
  }

  // A real pad still runs.
  // CHECK-LABEL: func.func @pad_once
  // CHECK: hip.pad
  func.func @pad_once(%x: tensor<1x8x4x4xf32>) -> tensor<1x8x6x6xf32> {
    %none = "onnx.NoValue"() {value} : () -> none
    %pads = "onnx.Constant"() {value = dense<[0, 0, 1, 1, 0, 0, 1, 1]> : tensor<8xi64>} : () -> tensor<8xi64>
    %r = "onnx.Pad"(%x, %pads, %none, %none) {mode = "constant"} : (tensor<1x8x4x4xf32>, tensor<8xi64>, none, none) -> tensor<1x8x6x6xf32>
    return %r : tensor<1x8x6x6xf32>
  }
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip --canonicalize %s | FileCheck %s

// An ONNX GatherElements whose indices are one index vector, broadcast to the
// data by Expand or Tile, becomes a hip.gather with the vector after
// conversion (lib/Dialect/Hip/IR/HipGatherElementsCanonicalize.cpp).

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // Unsqueeze + Expand, as an exporter writes a gather with per-element
  // indices. The unsqueeze folds away with the collapse to a vector.
  // CHECK-LABEL: func.func @unsqueeze_expand
  // CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<4x32x256xf32>, %[[IDX:[^:, ]+]]: tensor<8xi64>)
  // CHECK-NOT: hip.expand
  // CHECK-NOT: hip.gather_elements
  // CHECK: hip.gather(%[[CTX]]) ins(%[[X]], %[[IDX]] : tensor<4x32x256xf32>, tensor<8xi64>) outs(%{{.*}} : tensor<4x8x256xf32>) {axis = 1 : i64} : tensor<4x8x256xf32>
  func.func @unsqueeze_expand(%x: tensor<4x32x256xf32>, %idx: tensor<8xi64>) -> tensor<4x8x256xf32> {
    %ua = "onnx.Constant"() {value = dense<[0, 2]> : tensor<2xi64>} : () -> tensor<2xi64>
    %u = "onnx.Unsqueeze"(%idx, %ua) : (tensor<8xi64>, tensor<2xi64>) -> tensor<1x8x1xi64>
    %shape = "onnx.Constant"() {value = dense<[4, 8, 256]> : tensor<3xi64>} : () -> tensor<3xi64>
    %i = "onnx.Expand"(%u, %shape) : (tensor<1x8x1xi64>, tensor<3xi64>) -> tensor<4x8x256xi64>
    %y = "onnx.GatherElements"(%x, %i) {axis = 1 : si64} : (tensor<4x32x256xf32>, tensor<4x8x256xi64>) -> tensor<4x8x256xf32>
    return %y : tensor<4x8x256xf32>
  }

  // A static Tile lowers to hip.expand as well.
  // CHECK-LABEL: func.func @tile
  // CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<4x32x256xf32>, %[[IDX:[^:, ]+]]: tensor<1x8x1xi64>)
  // CHECK-NOT: hip.expand
  // CHECK-NOT: hip.gather_elements
  // CHECK: %[[V:.*]] = tensor.collapse_shape %[[IDX]] {{\[\[}}0, 1, 2]] : tensor<1x8x1xi64> into tensor<8xi64>
  // CHECK: hip.gather(%[[CTX]]) ins(%[[X]], %[[V]] : tensor<4x32x256xf32>, tensor<8xi64>) outs(%{{.*}} : tensor<4x8x256xf32>) {axis = 1 : i64} : tensor<4x8x256xf32>
  func.func @tile(%x: tensor<4x32x256xf32>, %idx: tensor<1x8x1xi64>) -> tensor<4x8x256xf32> {
    %reps = "onnx.Constant"() {value = dense<[4, 1, 256]> : tensor<3xi64>} : () -> tensor<3xi64>
    %i = "onnx.Tile"(%idx, %reps) : (tensor<1x8x1xi64>, tensor<3xi64>) -> tensor<4x8x256xi64>
    %y = "onnx.GatherElements"(%x, %i) {axis = 1 : si64} : (tensor<4x32x256xf32>, tensor<4x8x256xi64>) -> tensor<4x8x256xf32>
    return %y : tensor<4x8x256xf32>
  }

  // KEEP: every batch row has its own indices.
  // CHECK-LABEL: func.func @indices_per_batch_row
  // CHECK: hip.expand
  // CHECK: hip.gather_elements
  func.func @indices_per_batch_row(%x: tensor<4x32x256xf32>, %idx: tensor<4x8xi64>) -> tensor<4x8x256xf32> {
    %ua = "onnx.Constant"() {value = dense<[2]> : tensor<1xi64>} : () -> tensor<1xi64>
    %u = "onnx.Unsqueeze"(%idx, %ua) : (tensor<4x8xi64>, tensor<1xi64>) -> tensor<4x8x1xi64>
    %shape = "onnx.Constant"() {value = dense<[4, 8, 256]> : tensor<3xi64>} : () -> tensor<3xi64>
    %i = "onnx.Expand"(%u, %shape) : (tensor<4x8x1xi64>, tensor<3xi64>) -> tensor<4x8x256xi64>
    %y = "onnx.GatherElements"(%x, %i) {axis = 1 : si64} : (tensor<4x32x256xf32>, tensor<4x8x256xi64>) -> tensor<4x8x256xf32>
    return %y : tensor<4x8x256xf32>
  }
}

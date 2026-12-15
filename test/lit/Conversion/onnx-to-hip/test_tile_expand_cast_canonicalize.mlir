// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip --canonicalize %s | FileCheck %s

// An ONNX Tile with repeats of 1, an Expand to the input's own shape and a
// Cast to the input's own type lower to HIP ops that the canonicalizer
// replaces by their input (lib/Dialect/Hip/IR/HipTileExpandCanonicalize.cpp and
// HipCastCanonicalize.cpp).

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // A static Tile lowers to a hip.expand, which keeps every extent here.
  // CHECK-LABEL: func.func @tile_repeats_of_one
  // CHECK-SAME: (%{{.*}}: !hip.context, %[[X:[^:, ]+]]: tensor<1x8x4x4xf32>)
  // CHECK-NEXT: return %[[X]] : tensor<1x8x4x4xf32>
  func.func @tile_repeats_of_one(%x: tensor<1x8x4x4xf32>) -> tensor<1x8x4x4xf32> {
    %repeats = "onnx.Constant"() {value = dense<1> : tensor<4xi64>} : () -> tensor<4xi64>
    %r = "onnx.Tile"(%x, %repeats) : (tensor<1x8x4x4xf32>, tensor<4xi64>) -> tensor<1x8x4x4xf32>
    return %r : tensor<1x8x4x4xf32>
  }

  // A dynamic Tile stays a hip.tile, and the constant repeats show it copies.
  // CHECK-LABEL: func.func @dynamic_tile_repeats_of_one
  // CHECK-SAME: (%{{.*}}: !hip.context, %[[X:[^:, ]+]]: tensor<?x8xf32>)
  // CHECK-NEXT: return %[[X]] : tensor<?x8xf32>
  func.func @dynamic_tile_repeats_of_one(%x: tensor<?x8xf32>) -> tensor<?x8xf32> {
    %repeats = "onnx.Constant"() {value = dense<1> : tensor<2xi64>} : () -> tensor<2xi64>
    %r = "onnx.Tile"(%x, %repeats) : (tensor<?x8xf32>, tensor<2xi64>) -> tensor<?x8xf32>
    return %r : tensor<?x8xf32>
  }

  // CHECK-LABEL: func.func @expand_to_own_shape
  // CHECK-SAME: (%{{.*}}: !hip.context, %[[X:[^:, ]+]]: tensor<1x8x4x4xf32>)
  // CHECK-NEXT: return %[[X]] : tensor<1x8x4x4xf32>
  func.func @expand_to_own_shape(%x: tensor<1x8x4x4xf32>) -> tensor<1x8x4x4xf32> {
    %shape = "onnx.Constant"() {value = dense<[1, 8, 4, 4]> : tensor<4xi64>} : () -> tensor<4xi64>
    %r = "onnx.Expand"(%x, %shape) : (tensor<1x8x4x4xf32>, tensor<4xi64>) -> tensor<1x8x4x4xf32>
    return %r : tensor<1x8x4x4xf32>
  }

  // CHECK-LABEL: func.func @cast_to_own_type
  // CHECK-SAME: (%{{.*}}: !hip.context, %[[X:[^:, ]+]]: tensor<1x8x4x4xf32>)
  // CHECK-NEXT: return %[[X]] : tensor<1x8x4x4xf32>
  func.func @cast_to_own_type(%x: tensor<1x8x4x4xf32>) -> tensor<1x8x4x4xf32> {
    %r = "onnx.Cast"(%x) {to = 1 : si64} : (tensor<1x8x4x4xf32>) -> tensor<1x8x4x4xf32>
    return %r : tensor<1x8x4x4xf32>
  }

  // A real tile still runs.
  // CHECK-LABEL: func.func @tile_repeats
  // CHECK: hip.expand
  func.func @tile_repeats(%x: tensor<1x8x1x4xf32>) -> tensor<1x8x3x4xf32> {
    %repeats = "onnx.Constant"() {value = dense<[1, 1, 3, 1]> : tensor<4xi64>} : () -> tensor<4xi64>
    %r = "onnx.Tile"(%x, %repeats) : (tensor<1x8x1x4xf32>, tensor<4xi64>) -> tensor<1x8x3x4xf32>
    return %r : tensor<1x8x3x4xf32>
  }
}

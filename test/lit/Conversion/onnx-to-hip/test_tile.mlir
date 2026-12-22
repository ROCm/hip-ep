// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  func.func @tile_f32(%input: tensor<2x3xf32>, %repeats: tensor<2xi64>) -> tensor<4x9xf32> {
    %r = "onnx.Tile"(%input, %repeats) : (tensor<2x3xf32>, tensor<2xi64>) -> tensor<4x9xf32>
    return %r : tensor<4x9xf32>
  }

  // CHECK-LABEL: func.func @tile_f32
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[IN:.*]]: tensor<2x3xf32>, %[[R:.*]]: tensor<2xi64>)
  // CHECK: tensor.empty() : tensor<4x9xf32>
  // CHECK: hip.tile(%[[CTX]]) ins(%[[IN]], %[[R]] : tensor<2x3xf32>, tensor<2xi64>) outs({{.*}} : tensor<4x9xf32>)

  func.func @tile_dynamic(%input: tensor<?x?xf32>, %repeats: tensor<2xi64>) -> tensor<?x?xf32> {
    %r = "onnx.Tile"(%input, %repeats) : (tensor<?x?xf32>, tensor<2xi64>) -> tensor<?x?xf32>
    return %r : tensor<?x?xf32>
  }

  // CHECK-LABEL: func.func @tile_dynamic
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[IN:.*]]: tensor<?x?xf32>, %[[R:.*]]: tensor<2xi64>)
  // CHECK-DAG: %[[C1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[C0:.*]] = arith.constant 0 : index
  // CHECK: tensor.extract_slice %[[R]][0] [1] [1] : tensor<2xi64> to tensor<1xi64>
  // CHECK: %[[R0:.*]] = hip.readback_scalar(%[[CTX]], %{{.*}} : tensor<i64>) -> i64
  // CHECK: %[[R0I:.*]] = arith.index_cast %[[R0]] : i64 to index
  // CHECK: %[[D0:.*]] = tensor.dim %[[IN]], %[[C0]] : tensor<?x?xf32>
  // CHECK: %[[E0:.*]] = arith.muli %[[D0]], %[[R0I]] : index
  // CHECK: tensor.extract_slice %[[R]][1] [1] [1] : tensor<2xi64> to tensor<1xi64>
  // CHECK: %[[R1:.*]] = hip.readback_scalar(%[[CTX]], %{{.*}} : tensor<i64>) -> i64
  // CHECK: %[[R1I:.*]] = arith.index_cast %[[R1]] : i64 to index
  // CHECK: %[[D1:.*]] = tensor.dim %[[IN]], %[[C1]] : tensor<?x?xf32>
  // CHECK: %[[E1:.*]] = arith.muli %[[D1]], %[[R1I]] : index
  // CHECK: %[[INIT:.*]] = tensor.empty(%[[E0]], %[[E1]]) : tensor<?x?xf32>
  // CHECK: hip.tile(%[[CTX]]) ins(%[[IN]], %[[R]] : tensor<?x?xf32>, tensor<2xi64>) outs(%[[INIT]] : tensor<?x?xf32>)

  // Constant repeats of unit extents only: a plain broadcast, no reshapes.
  func.func @tile_unit_dims(%input: tensor<1x4x1x8xf32>) -> tensor<1x4x3x8xf32> {
    %repeats = "onnx.Constant"() {value = dense<[1, 1, 3, 1]> : tensor<4xi64>} : () -> tensor<4xi64>
    %r = "onnx.Tile"(%input, %repeats) : (tensor<1x4x1x8xf32>, tensor<4xi64>) -> tensor<1x4x3x8xf32>
    return %r : tensor<1x4x3x8xf32>
  }

  // CHECK-LABEL: func.func @tile_unit_dims
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[IN:.*]]: tensor<1x4x1x8xf32>)
  // CHECK-NEXT: %[[SHAPE:.*]] = hip.constant {value = dense<[1, 4, 3, 8]> : tensor<4xi64>} : tensor<4xi64>
  // CHECK-NEXT: %[[INIT:.*]] = tensor.empty() : tensor<1x4x3x8xf32>
  // CHECK-NEXT: %[[B:.*]] = hip.expand(%[[CTX]]) ins(%[[IN]], %[[SHAPE]] : tensor<1x4x1x8xf32>, tensor<4xi64>) outs(%[[INIT]] : tensor<1x4x3x8xf32>) : tensor<1x4x3x8xf32>
  // CHECK-NEXT: return %[[B]] : tensor<1x4x3x8xf32>
  // CHECK-NEXT: }

  // A repeated extent above one gets its own unit dim to broadcast, then
  // merges back with it; the repeated unit extent broadcasts in place.
  func.func @tile_general(%input: tensor<2x1x3xf32>) -> tensor<4x4x3xf32> {
    %repeats = "onnx.Constant"() {value = dense<[2, 4, 1]> : tensor<3xi64>} : () -> tensor<3xi64>
    %r = "onnx.Tile"(%input, %repeats) : (tensor<2x1x3xf32>, tensor<3xi64>) -> tensor<4x4x3xf32>
    return %r : tensor<4x4x3xf32>
  }

  // CHECK-LABEL: func.func @tile_general
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[IN:.*]]: tensor<2x1x3xf32>)
  // CHECK-NEXT: %[[E:.*]] = tensor.expand_shape %[[IN]] {{\[}}[0, 1], [2], [3]] output_shape [1, 2, 1, 3] : tensor<2x1x3xf32> into tensor<1x2x1x3xf32>
  // CHECK-NEXT: %[[SHAPE:.*]] = hip.constant {value = dense<[2, 2, 4, 3]> : tensor<4xi64>} : tensor<4xi64>
  // CHECK-NEXT: %[[INIT:.*]] = tensor.empty() : tensor<2x2x4x3xf32>
  // CHECK-NEXT: %[[B:.*]] = hip.expand(%[[CTX]]) ins(%[[E]], %[[SHAPE]] : tensor<1x2x1x3xf32>, tensor<4xi64>) outs(%[[INIT]] : tensor<2x2x4x3xf32>) : tensor<2x2x4x3xf32>
  // CHECK-NEXT: %[[Y:.*]] = tensor.collapse_shape %[[B]] {{\[}}[0, 1], [2], [3]] : tensor<2x2x4x3xf32> into tensor<4x4x3xf32>
  // CHECK-NEXT: return %[[Y]] : tensor<4x4x3xf32>
  // CHECK-NEXT: }

  // A zero repeat empties the result; keep hip.tile.
  func.func @tile_zero_repeat(%input: tensor<2x3xf32>) -> tensor<0x3xf32> {
    %repeats = "onnx.Constant"() {value = dense<[0, 1]> : tensor<2xi64>} : () -> tensor<2xi64>
    %r = "onnx.Tile"(%input, %repeats) : (tensor<2x3xf32>, tensor<2xi64>) -> tensor<0x3xf32>
    return %r : tensor<0x3xf32>
  }

  // CHECK-LABEL: func.func @tile_zero_repeat
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[IN:.*]]: tensor<2x3xf32>)
  // CHECK-NEXT: %[[R:.*]] = hip.constant {{.*}}value = dense<[0, 1]> : tensor<2xi64>} : tensor<2xi64>
  // CHECK-NEXT: %[[INIT:.*]] = tensor.empty() : tensor<0x3xf32>
  // CHECK-NEXT: %[[Y:.*]] = hip.tile(%[[CTX]]) ins(%[[IN]], %[[R]] : tensor<2x3xf32>, tensor<2xi64>) outs(%[[INIT]] : tensor<0x3xf32>) : tensor<0x3xf32>
  // CHECK-NEXT: return %[[Y]] : tensor<0x3xf32>
  // CHECK-NEXT: }

  // Dynamic extents with constant repeats; keep hip.tile.
  func.func @tile_dynamic_const_repeats(%input: tensor<?x3xf32>) -> tensor<?x6xf32> {
    %repeats = "onnx.Constant"() {value = dense<[2, 2]> : tensor<2xi64>} : () -> tensor<2xi64>
    %r = "onnx.Tile"(%input, %repeats) : (tensor<?x3xf32>, tensor<2xi64>) -> tensor<?x6xf32>
    return %r : tensor<?x6xf32>
  }

  // CHECK-LABEL: func.func @tile_dynamic_const_repeats
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[IN:.*]]: tensor<?x3xf32>)
  // CHECK-NEXT: %[[C0:.*]] = arith.constant 0 : index
  // CHECK-NEXT: %[[C2:.*]] = arith.constant 2 : index
  // CHECK-NEXT: %[[R:.*]] = hip.constant {{.*}}value = dense<2> : tensor<2xi64>} : tensor<2xi64>
  // CHECK-NEXT: %[[DIM:.*]] = tensor.dim %[[IN]], %[[C0]] : tensor<?x3xf32>
  // CHECK-NEXT: %[[EXT:.*]] = arith.muli %[[DIM]], %[[C2]] : index
  // CHECK-NEXT: %[[INIT:.*]] = tensor.empty(%[[EXT]]) : tensor<?x6xf32>
  // CHECK-NEXT: %[[Y:.*]] = hip.tile(%[[CTX]]) ins(%[[IN]], %[[R]] : tensor<?x3xf32>, tensor<2xi64>) outs(%[[INIT]] : tensor<?x6xf32>) : tensor<?x6xf32>
  // CHECK-NEXT: return %[[Y]] : tensor<?x6xf32>
  // CHECK-NEXT: }

  // Every extent and repeat above one doubles the rank to 10, past what the
  // expand kernel takes; keep hip.tile.
  func.func @tile_rank_cap(%input: tensor<2x2x2x2x2xf32>) -> tensor<4x4x4x4x4xf32> {
    %repeats = "onnx.Constant"() {value = dense<2> : tensor<5xi64>} : () -> tensor<5xi64>
    %r = "onnx.Tile"(%input, %repeats) : (tensor<2x2x2x2x2xf32>, tensor<5xi64>) -> tensor<4x4x4x4x4xf32>
    return %r : tensor<4x4x4x4x4xf32>
  }

  // CHECK-LABEL: func.func @tile_rank_cap
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[IN:.*]]: tensor<2x2x2x2x2xf32>)
  // CHECK-NEXT: %[[R:.*]] = hip.constant {{.*}}value = dense<2> : tensor<5xi64>} : tensor<5xi64>
  // CHECK-NEXT: %[[INIT:.*]] = tensor.empty() : tensor<4x4x4x4x4xf32>
  // CHECK-NEXT: %[[Y:.*]] = hip.tile(%[[CTX]]) ins(%[[IN]], %[[R]] : tensor<2x2x2x2x2xf32>, tensor<5xi64>) outs(%[[INIT]] : tensor<4x4x4x4x4xf32>) : tensor<4x4x4x4x4xf32>
  // CHECK-NEXT: return %[[Y]] : tensor<4x4x4x4x4xf32>
  // CHECK-NEXT: }
}

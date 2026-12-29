// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --canonicalize --verify-each -o %t
// RUN: FileCheck %s < %t
// RUN: hip-mlir-opt %t --canonicalize --verify-each -o %t.again
// RUN: diff %t %t.again

// A hip.tile that repeats nothing, a hip.expand that broadcasts nothing
// (lib/Dialect/Hip/IR/HipTileExpandCanonicalize.cpp) and a hip.cast to the input's
// own type (lib/Dialect/Hip/IR/HipCastCanonicalize.cpp) are replaced by their
// input. Each KEEP case below differs from a folded one in the single fact
// that makes the op change its input, or that leaves the fold unproven.

//===----------------------------------------------------------------------===//
// hip.tile
//===----------------------------------------------------------------------===//

// Static shape and unchanged extents: every repeat is 1.
// CHECK-LABEL: func.func @tile_static_same_shape
// CHECK-SAME: (%{{.*}}: !hip.context, %[[X:[^:, ]+]]: tensor<2x3xf32>
// CHECK-NOT: hip.tile
// CHECK: return %[[X]] : tensor<2x3xf32>
func.func @tile_static_same_shape(%ctx: !hip.context, %x: tensor<2x3xf32>,
    %repeats: tensor<2xi64>) -> tensor<2x3xf32> {
  %e = tensor.empty() : tensor<2x3xf32>
  %y = hip.tile(%ctx) ins(%x, %repeats : tensor<2x3xf32>, tensor<2xi64>)
      outs(%e : tensor<2x3xf32>) : tensor<2x3xf32>
  return %y : tensor<2x3xf32>
}

// Constant repeats of 1 prove it for a dynamic extent.
// CHECK-LABEL: func.func @tile_dynamic_ones
// CHECK-NOT: hip.tile
// CHECK: return %{{.*}} : tensor<?x3xf32>
func.func @tile_dynamic_ones(%ctx: !hip.context, %x: tensor<?x3xf32>,
    %e: tensor<?x3xf32>) -> tensor<?x3xf32> {
  %repeats = arith.constant dense<1> : tensor<2xi64>
  %y = hip.tile(%ctx) ins(%x, %repeats : tensor<?x3xf32>, tensor<2xi64>)
      outs(%e : tensor<?x3xf32>) : tensor<?x3xf32>
  return %y : tensor<?x3xf32>
}

// KEEP: a dynamic extent may be repeated.
// CHECK-LABEL: func.func @tile_dynamic_unknown
// CHECK: hip.tile
func.func @tile_dynamic_unknown(%ctx: !hip.context, %x: tensor<?x3xf32>,
    %repeats: tensor<2xi64>, %e: tensor<?x3xf32>) -> tensor<?x3xf32> {
  %y = hip.tile(%ctx) ins(%x, %repeats : tensor<?x3xf32>, tensor<2xi64>)
      outs(%e : tensor<?x3xf32>) : tensor<?x3xf32>
  return %y : tensor<?x3xf32>
}

// KEEP: a dynamic extent with a repeat of 2.
// CHECK-LABEL: func.func @tile_dynamic_repeats
// CHECK: hip.tile
func.func @tile_dynamic_repeats(%ctx: !hip.context, %x: tensor<?x3xf32>,
    %e: tensor<?x3xf32>) -> tensor<?x3xf32> {
  %repeats = arith.constant dense<[2, 1]> : tensor<2xi64>
  %y = hip.tile(%ctx) ins(%x, %repeats : tensor<?x3xf32>, tensor<2xi64>)
      outs(%e : tensor<?x3xf32>) : tensor<?x3xf32>
  return %y : tensor<?x3xf32>
}

// KEEP: a real tile.
// CHECK-LABEL: func.func @tile_repeats
// CHECK: hip.tile
func.func @tile_repeats(%ctx: !hip.context, %x: tensor<2x3xf32>,
    %repeats: tensor<2xi64>) -> tensor<4x3xf32> {
  %e = tensor.empty() : tensor<4x3xf32>
  %y = hip.tile(%ctx) ins(%x, %repeats : tensor<2x3xf32>, tensor<2xi64>)
      outs(%e : tensor<4x3xf32>) : tensor<4x3xf32>
  return %y : tensor<4x3xf32>
}

//===----------------------------------------------------------------------===//
// hip.expand
//===----------------------------------------------------------------------===//

// A broadcast that keeps every extent, as a static ONNX Tile with repeats of 1
// lowers to.
// CHECK-LABEL: func.func @expand_static_same_shape
// CHECK-SAME: (%{{.*}}: !hip.context, %[[X:[^:, ]+]]: tensor<2x1x3xf16>
// CHECK-NOT: hip.expand
// CHECK: return %[[X]] : tensor<2x1x3xf16>
func.func @expand_static_same_shape(%ctx: !hip.context,
    %x: tensor<2x1x3xf16>) -> tensor<2x1x3xf16> {
  %shape = hip.constant {value = dense<[2, 1, 3]> : tensor<3xi64>}
      : tensor<3xi64>
  %e = tensor.empty() : tensor<2x1x3xf16>
  %y = hip.expand(%ctx) ins(%x, %shape : tensor<2x1x3xf16>, tensor<3xi64>)
      outs(%e : tensor<2x1x3xf16>) : tensor<2x1x3xf16>
  return %y : tensor<2x1x3xf16>
}

// A target shape of ones broadcasts nothing, whatever the dynamic extent is.
// CHECK-LABEL: func.func @expand_dynamic_ones
// CHECK-NOT: hip.expand
// CHECK: return %{{.*}} : tensor<?x3xf32>
func.func @expand_dynamic_ones(%ctx: !hip.context, %x: tensor<?x3xf32>,
    %e: tensor<?x3xf32>) -> tensor<?x3xf32> {
  %shape = arith.constant dense<1> : tensor<2xi64>
  %y = hip.expand(%ctx) ins(%x, %shape : tensor<?x3xf32>, tensor<2xi64>)
      outs(%e : tensor<?x3xf32>) : tensor<?x3xf32>
  return %y : tensor<?x3xf32>
}

// KEEP: a dynamic extent of 1 would broadcast to 4.
// CHECK-LABEL: func.func @expand_dynamic_may_broadcast
// CHECK: hip.expand
func.func @expand_dynamic_may_broadcast(%ctx: !hip.context,
    %x: tensor<?x3xf32>, %e: tensor<?x3xf32>) -> tensor<?x3xf32> {
  %shape = arith.constant dense<[4, 3]> : tensor<2xi64>
  %y = hip.expand(%ctx) ins(%x, %shape : tensor<?x3xf32>, tensor<2xi64>)
      outs(%e : tensor<?x3xf32>) : tensor<?x3xf32>
  return %y : tensor<?x3xf32>
}

// KEEP: a real broadcast.
// CHECK-LABEL: func.func @expand_broadcasts
// CHECK: hip.expand
func.func @expand_broadcasts(%ctx: !hip.context, %x: tensor<2x1x3xf16>,
    %shape: tensor<3xi64>) -> tensor<2x4x3xf16> {
  %e = tensor.empty() : tensor<2x4x3xf16>
  %y = hip.expand(%ctx) ins(%x, %shape : tensor<2x1x3xf16>, tensor<3xi64>)
      outs(%e : tensor<2x4x3xf16>) : tensor<2x4x3xf16>
  return %y : tensor<2x4x3xf16>
}

// KEEP: in memref form the op writes a buffer and has no result to forward.
// CHECK-LABEL: func.func @expand_memref
// CHECK: hip.expand
func.func @expand_memref(%ctx: !hip.context, %x: memref<2x3xf32>,
    %shape: memref<2xi64>, %y: memref<2x3xf32>) {
  hip.expand(%ctx) ins(%x, %shape : memref<2x3xf32>, memref<2xi64>)
      outs(%y : memref<2x3xf32>)
  return
}

//===----------------------------------------------------------------------===//
// hip.cast
//===----------------------------------------------------------------------===//

// A cast to the input's type, for a dynamic extent too: a cast keeps the shape.
// CHECK-LABEL: func.func @cast_same_type
// CHECK-SAME: (%{{.*}}: !hip.context, %[[X:[^:, ]+]]: tensor<?x8xf16>
// CHECK-NOT: hip.cast
// CHECK: return %[[X]] : tensor<?x8xf16>
func.func @cast_same_type(%ctx: !hip.context, %x: tensor<?x8xf16>,
    %e: tensor<?x8xf16>) -> tensor<?x8xf16> {
  %y = hip.cast(%ctx) ins(%x : tensor<?x8xf16>) outs(%e : tensor<?x8xf16>)
      {to = 10 : i64} : tensor<?x8xf16>
  return %y : tensor<?x8xf16>
}

// KEEP: a real conversion.
// CHECK-LABEL: func.func @cast_converts
// CHECK: hip.cast
func.func @cast_converts(%ctx: !hip.context, %x: tensor<4x8xf32>)
    -> tensor<4x8xf16> {
  %e = tensor.empty() : tensor<4x8xf16>
  %y = hip.cast(%ctx) ins(%x : tensor<4x8xf32>) outs(%e : tensor<4x8xf16>)
      {to = 10 : i64} : tensor<4x8xf16>
  return %y : tensor<4x8xf16>
}

// KEEP: a one-element cast that also drops the dimension.
// CHECK-LABEL: func.func @cast_reshapes
// CHECK: hip.cast
func.func @cast_reshapes(%ctx: !hip.context, %x: tensor<1xf32>)
    -> tensor<f32> {
  %e = tensor.empty() : tensor<f32>
  %y = hip.cast(%ctx) ins(%x : tensor<1xf32>) outs(%e : tensor<f32>)
      {to = 1 : i64} : tensor<f32>
  return %y : tensor<f32>
}

//===----------------------------------------------------------------------===//
// Combinations
//===----------------------------------------------------------------------===//

// A chain folds to its source, and a reader in the middle sees the source.
// CHECK-LABEL: func.func @chain_and_other_reader
// CHECK-SAME: (%{{.*}}: !hip.context, %[[X:[^:, ]+]]: tensor<2x3xf32>, %{{.*}}: tensor<2xi64>, %{{.*}}: tensor<2xi64>)
// CHECK-NOT: hip.tile
// CHECK-NOT: hip.expand
// CHECK-NOT: hip.cast
// CHECK: %[[R:.*]] = hip.sigmoid(%{{.*}}) ins(%[[X]] : tensor<2x3xf32>)
// CHECK: return %[[X]], %[[R]]
func.func @chain_and_other_reader(%ctx: !hip.context, %x: tensor<2x3xf32>,
    %repeats: tensor<2xi64>, %shape: tensor<2xi64>)
    -> (tensor<2x3xf32>, tensor<2x3xf32>) {
  %e0 = tensor.empty() : tensor<2x3xf32>
  %t = hip.tile(%ctx) ins(%x, %repeats : tensor<2x3xf32>, tensor<2xi64>)
      outs(%e0 : tensor<2x3xf32>) : tensor<2x3xf32>
  %e1 = tensor.empty() : tensor<2x3xf32>
  %b = hip.expand(%ctx) ins(%t, %shape : tensor<2x3xf32>, tensor<2xi64>)
      outs(%e1 : tensor<2x3xf32>) : tensor<2x3xf32>
  %e2 = tensor.empty() : tensor<2x3xf32>
  %r = hip.sigmoid(%ctx) ins(%b : tensor<2x3xf32>)
      outs(%e2 : tensor<2x3xf32>) : tensor<2x3xf32>
  %e3 = tensor.empty() : tensor<2x3xf32>
  %y = hip.cast(%ctx) ins(%b : tensor<2x3xf32>) outs(%e3 : tensor<2x3xf32>)
      {to = 1 : i64} : tensor<2x3xf32>
  return %y, %r : tensor<2x3xf32>, tensor<2x3xf32>
}

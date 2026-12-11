// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
// RUN: hip-mlir-opt --hip-forward-concat-slots %s | FileCheck %s

!a = memref<2x5x3x16xf16>
!b = memref<2x2x3x16xf16>
!cat = memref<2x7x3x16xf16>
!out = memref<2x3x7x16xf16>

// Different lengths and multiple batches/heads. A reshape of a dense source
// is usable; the two stores must cover disjoint token intervals of ONE output.
// CHECK-LABEL: func.func @direct
// CHECK: %[[A:.*]] = memref.expand_shape
// CHECK: %[[B:.*]] = memref.alloc
// CHECK-NOT: memref<2x7x3x16xf16>
// CHECK: %[[OUT:.*]] = memref.alloc() alignment = 16 : memref<2x3x7x16xf16>
// CHECK-NEXT: %[[VIEW:.*]] = memref.transpose %[[OUT]]
// CHECK-NEXT: %[[FIRST:.*]] = memref.subview %[[VIEW]][0, 0, 0, 0] [2, 5, 3, 16] [1, 1, 1, 1]
// CHECK-NEXT: memref.copy %[[A]], %[[FIRST]]
// CHECK-NEXT: %[[SECOND:.*]] = memref.subview %[[VIEW]][0, 5, 0, 0] [2, 2, 3, 16] [1, 1, 1, 1]
// CHECK-NEXT: memref.copy %[[B]], %[[SECOND]]
// CHECK-NEXT: return %[[OUT]]
func.func @direct(%ctx: !hip.context) -> !out {
  %base = memref.alloc() alignment = 16 : memref<2x5x48xf16>
  %a = memref.expand_shape %base [[0], [1], [2, 3]] output_shape [2, 5, 3, 16]
       : memref<2x5x48xf16> into !a
  %b = memref.alloc() alignment = 32 : !b
  %cat = memref.alloc() : !cat
  hip.concat(%ctx) ins(%a, %b : !a, !b) outs(%cat : !cat) {axis = 1 : i64}
  %dst = memref.alloc() alignment = 16 : !out
  hip.transpose(%ctx) ins(%cat : !cat) outs(%dst : !out) {perm = [0, 2, 1, 3]}
  return %dst : !out
}

// A second reader/escaped alias or shared DPS init precludes erasing the temp.
// CHECK-LABEL: func.func @also_return_alias
// CHECK: hip.concat
// CHECK: hip.transpose
func.func @also_return_alias(%ctx: !hip.context) -> (!out, memref<?x7x3x16xf16>) {
  %a = memref.alloc() alignment = 16 : !a
  %b = memref.alloc() alignment = 16 : !b
  %cat = memref.alloc() : !cat
  hip.concat(%ctx) ins(%a, %b : !a, !b) outs(%cat : !cat) {axis = 1 : i64}
  %dst = memref.alloc() alignment = 16 : !out
  hip.transpose(%ctx) ins(%cat : !cat) outs(%dst : !out) {perm = [0, 2, 1, 3]}
  %alias = memref.cast %cat : !cat to memref<?x7x3x16xf16>
  return %dst, %alias : !out, memref<?x7x3x16xf16>
}

// A write to the source between concat and transpose must not be reordered.
// CHECK-LABEL: func.func @intervening_write
// CHECK: hip.concat
// CHECK: memref.copy
// CHECK: hip.transpose
func.func @intervening_write(%ctx: !hip.context, %new: !a) -> !out {
  %a = memref.alloc() alignment = 16 : !a
  %b = memref.alloc() alignment = 16 : !b
  %cat = memref.alloc() : !cat
  hip.concat(%ctx) ins(%a, %b : !a, !b) outs(%cat : !cat) {axis = 1 : i64}
  %dst = memref.alloc() alignment = 16 : !out
  memref.copy %new, %a : !a to !a
  hip.transpose(%ctx) ins(%cat : !cat) outs(%dst : !out) {perm = [0, 2, 1, 3]}
  return %dst : !out
}

// The final DPS init is not a fresh zero-offset allocation.
// CHECK-LABEL: func.func @offset_dest
// CHECK: hip.concat
// CHECK: hip.transpose
!offset_out = memref<2x3x7x16xf16, strided<[336, 112, 16, 1], offset: 16>>
func.func @offset_dest(%ctx: !hip.context, %dst: !offset_out) {
  %a = memref.alloc() alignment = 16 : !a
  %b = memref.alloc() alignment = 16 : !b
  %cat = memref.alloc() : !cat
  hip.concat(%ctx) ins(%a, %b : !a, !b) outs(%cat : !cat) {axis = 1 : i64}
  hip.transpose(%ctx) ins(%cat : !cat) outs(%dst : !offset_out) {perm = [0, 2, 1, 3]}
  return
}

// CHECK-LABEL: func.func @strided_source
// CHECK: hip.concat
// CHECK: hip.transpose
!strided = memref<2x5x3x16xf16, strided<[480, 96, 32, 1], offset: 3>>
func.func @strided_source(%ctx: !hip.context, %a: !strided) -> !out {
  %b = memref.alloc() alignment = 16 : !b
  %cat = memref.alloc() : !cat
  hip.concat(%ctx) ins(%a, %b : !strided, !b) outs(%cat : !cat) {axis = 1 : i64}
  %dst = memref.alloc() alignment = 16 : !out
  hip.transpose(%ctx) ins(%cat : !cat) outs(%dst : !out) {perm = [0, 2, 1, 3]}
  return %dst : !out
}

// CHECK-LABEL: func.func @dynamic_source
// CHECK: hip.concat
// CHECK: hip.transpose
func.func @dynamic_source(%ctx: !hip.context, %s: index) -> !out {
  %a = memref.alloc(%s) alignment = 16 : memref<2x?x3x16xf16>
  %b = memref.alloc() alignment = 16 : !b
  %cat = memref.alloc() : !cat
  hip.concat(%ctx) ins(%a, %b : memref<2x?x3x16xf16>, !b) outs(%cat : !cat) {axis = 1 : i64}
  %dst = memref.alloc() alignment = 16 : !out
  hip.transpose(%ctx) ins(%cat : !cat) outs(%dst : !out) {perm = [0, 2, 1, 3]}
  return %dst : !out
}

// Unknown or insufficient base alignment leaves the vector path alone.
// CHECK-LABEL: func.func @underaligned
// CHECK: hip.concat
// CHECK: hip.transpose
func.func @underaligned(%ctx: !hip.context) -> !out {
  %a = memref.alloc() alignment = 8 : !a
  %b = memref.alloc() alignment = 16 : !b
  %cat = memref.alloc() : !cat
  hip.concat(%ctx) ins(%a, %b : !a, !b) outs(%cat : !cat) {axis = 1 : i64}
  %dst = memref.alloc() alignment = 16 : !out
  hip.transpose(%ctx) ins(%cat : !cat) outs(%dst : !out) {perm = [0, 2, 1, 3]}
  return %dst : !out
}

// An earlier DPS writer shares the concat init even though the transpose is
// its only reader. Counting only reads would erase a still-used allocation.
// CHECK-LABEL: func.func @shared_init
// CHECK: hip.concat
// CHECK: hip.concat
// CHECK: hip.transpose
func.func @shared_init(%ctx: !hip.context) -> !out {
  %a = memref.alloc() alignment = 16 : !a
  %b = memref.alloc() alignment = 16 : !b
  %cat = memref.alloc() : !cat
  hip.concat(%ctx) ins(%b, %a : !b, !a) outs(%cat : !cat) {axis = 1 : i64}
  hip.concat(%ctx) ins(%a, %b : !a, !b) outs(%cat : !cat) {axis = 1 : i64}
  %dst = memref.alloc() alignment = 16 : !out
  hip.transpose(%ctx) ins(%cat : !cat) outs(%dst : !out) {perm = [0, 2, 1, 3]}
  return %dst : !out
}

// Aligned allocations alone do not align every row/slice of a 14-byte head.
// CHECK-LABEL: func.func @short_row
// CHECK: hip.concat
// CHECK: hip.transpose
!narrow = memref<2x3x4x7xf16>
!joined = memref<2x6x4x7xf16>
!transposed = memref<2x4x6x7xf16>
func.func @short_row(%ctx: !hip.context) -> !transposed {
  %a = memref.alloc() alignment = 16 : !narrow
  %b = memref.alloc() alignment = 16 : !narrow
  %cat = memref.alloc() : !joined
  hip.concat(%ctx) ins(%a, %b : !narrow, !narrow) outs(%cat : !joined) {axis = 1 : i64}
  %dst = memref.alloc() alignment = 16 : !transposed
  hip.transpose(%ctx) ins(%cat : !joined) outs(%dst : !transposed) {perm = [0, 2, 1, 3]}
  return %dst : !transposed
}

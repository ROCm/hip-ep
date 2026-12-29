// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --canonicalize --verify-each -o %t
// RUN: FileCheck %s < %t
// RUN: hip-mlir-opt %t --canonicalize --verify-each -o %t.again
// RUN: diff %t %t.again

// A hip.pad whose amounts are all zero is replaced by its input
// (lib/Dialect/Hip/IR/HipPadCanonicalize.cpp). Each KEEP case below differs from a
// folded one in the single fact that makes the pad change its input, or that
// leaves the fold unproven.

// Static shape, begin pads of 0 and an unchanged extent: the end pads are 0.
// CHECK-LABEL: func.func @pad_static_zero
// CHECK-SAME: (%{{.*}}: !hip.context, %[[X:[^:, ]+]]: tensor<1x8x4x4xf16>, %{{.*}}: tensor<8xi64>)
// CHECK-NOT: hip.pad
// CHECK: return %[[X]] : tensor<1x8x4x4xf16>
func.func @pad_static_zero(%ctx: !hip.context, %x: tensor<1x8x4x4xf16>,
    %pads: tensor<8xi64>) -> tensor<1x8x4x4xf16> {
  %e = tensor.empty() : tensor<1x8x4x4xf16>
  %y = hip.pad(%ctx) ins(%x, %pads : tensor<1x8x4x4xf16>, tensor<8xi64>)
      outs(%e : tensor<1x8x4x4xf16>)
      {mode = "constant", static_lower_pads = array<i64: 0, 0, 0, 0>}
      : tensor<1x8x4x4xf16>
  return %y : tensor<1x8x4x4xf16>
}

// Every mode pads nothing when there is nothing to pad.
// CHECK-LABEL: func.func @pad_reflect_zero
// CHECK-NOT: hip.pad
// CHECK: return %{{.*}} : tensor<1x8x4x4xf32>
func.func @pad_reflect_zero(%ctx: !hip.context, %x: tensor<1x8x4x4xf32>,
    %pads: tensor<8xi64>) -> tensor<1x8x4x4xf32> {
  %e = tensor.empty() : tensor<1x8x4x4xf32>
  %y = hip.pad(%ctx) ins(%x, %pads : tensor<1x8x4x4xf32>, tensor<8xi64>)
      outs(%e : tensor<1x8x4x4xf32>)
      {mode = "reflect", static_lower_pads = array<i64: 0, 0, 0, 0>}
      : tensor<1x8x4x4xf32>
  return %y : tensor<1x8x4x4xf32>
}

// A constant `pads` of zeros proves it for a dynamic extent too, with the
// fill value and the axes still present.
// CHECK-LABEL: func.func @pad_dynamic_constant_zero
// CHECK-SAME: (%{{.*}}: !hip.context, %[[X:[^:, ]+]]: tensor<?x8x?x4xf32>
// CHECK-NOT: hip.pad
// CHECK: return %[[X]] : tensor<?x8x?x4xf32>
func.func @pad_dynamic_constant_zero(%ctx: !hip.context,
    %x: tensor<?x8x?x4xf32>, %cval: tensor<f32>, %axes: tensor<2xi64>,
    %e: tensor<?x8x?x4xf32>) -> tensor<?x8x?x4xf32> {
  %pads = arith.constant dense<0> : tensor<4xi64>
  %y = hip.pad(%ctx) ins(%x, %pads : tensor<?x8x?x4xf32>, tensor<4xi64>)
      cval(%cval : tensor<f32>) axes(%axes : tensor<2xi64>)
      outs(%e : tensor<?x8x?x4xf32>) {mode = "constant"}
      : tensor<?x8x?x4xf32>
  return %y : tensor<?x8x?x4xf32>
}

// An inline hip.constant is read as well.
// CHECK-LABEL: func.func @pad_carrier_zero
// CHECK-NOT: hip.pad
// CHECK: return %{{.*}} : tensor<?x4xf32>
func.func @pad_carrier_zero(%ctx: !hip.context, %x: tensor<?x4xf32>,
    %e: tensor<?x4xf32>) -> tensor<?x4xf32> {
  %pads = hip.constant {value = dense<0> : tensor<4xi64>} : tensor<4xi64>
  %y = hip.pad(%ctx) ins(%x, %pads : tensor<?x4xf32>, tensor<4xi64>)
      outs(%e : tensor<?x4xf32>) {mode = "constant"} : tensor<?x4xf32>
  return %y : tensor<?x4xf32>
}

// KEEP: a begin pad of 1 with an end pad of -1 keeps the extent and shifts
// the data.
// CHECK-LABEL: func.func @pad_shift_keeps_extent
// CHECK: hip.pad
func.func @pad_shift_keeps_extent(%ctx: !hip.context,
    %x: tensor<1x8x4x4xf32>) -> tensor<1x8x4x4xf32> {
  %pads = arith.constant dense<[0, 0, 1, 0, 0, 0, -1, 0]> : tensor<8xi64>
  %e = tensor.empty() : tensor<1x8x4x4xf32>
  %y = hip.pad(%ctx) ins(%x, %pads : tensor<1x8x4x4xf32>, tensor<8xi64>)
      outs(%e : tensor<1x8x4x4xf32>)
      {mode = "constant", static_lower_pads = array<i64: 0, 0, 1, 0>}
      : tensor<1x8x4x4xf32>
  return %y : tensor<1x8x4x4xf32>
}

// KEEP: the same shift when only the begin pads are known.
// CHECK-LABEL: func.func @pad_shift_lower_pads_only
// CHECK: hip.pad
func.func @pad_shift_lower_pads_only(%ctx: !hip.context,
    %x: tensor<1x8x4x4xf32>, %pads: tensor<8xi64>) -> tensor<1x8x4x4xf32> {
  %e = tensor.empty() : tensor<1x8x4x4xf32>
  %y = hip.pad(%ctx) ins(%x, %pads : tensor<1x8x4x4xf32>, tensor<8xi64>)
      outs(%e : tensor<1x8x4x4xf32>)
      {mode = "constant", static_lower_pads = array<i64: 0, 0, 1, 0>}
      : tensor<1x8x4x4xf32>
  return %y : tensor<1x8x4x4xf32>
}

// KEEP: begin pads of 0 say nothing about the end pads of a dynamic extent.
// CHECK-LABEL: func.func @pad_dynamic_lower_pads_only
// CHECK: hip.pad
func.func @pad_dynamic_lower_pads_only(%ctx: !hip.context,
    %x: tensor<?x4xf32>, %pads: tensor<4xi64>, %e: tensor<?x4xf32>)
    -> tensor<?x4xf32> {
  %y = hip.pad(%ctx) ins(%x, %pads : tensor<?x4xf32>, tensor<4xi64>)
      outs(%e : tensor<?x4xf32>)
      {mode = "constant", static_lower_pads = array<i64: 0, 0>}
      : tensor<?x4xf32>
  return %y : tensor<?x4xf32>
}

// KEEP: no pad amount is known.
// CHECK-LABEL: func.func @pad_unknown
// CHECK: hip.pad
func.func @pad_unknown(%ctx: !hip.context, %x: tensor<1x4xf32>,
    %pads: tensor<4xi64>) -> tensor<1x4xf32> {
  %e = tensor.empty() : tensor<1x4xf32>
  %y = hip.pad(%ctx) ins(%x, %pads : tensor<1x4xf32>, tensor<4xi64>)
      outs(%e : tensor<1x4xf32>) {mode = "constant"} : tensor<1x4xf32>
  return %y : tensor<1x4xf32>
}

// KEEP: a real pad.
// CHECK-LABEL: func.func @pad_grows
// CHECK: hip.pad
func.func @pad_grows(%ctx: !hip.context, %x: tensor<1x4xf32>,
    %pads: tensor<4xi64>) -> tensor<1x6xf32> {
  %e = tensor.empty() : tensor<1x6xf32>
  %y = hip.pad(%ctx) ins(%x, %pads : tensor<1x4xf32>, tensor<4xi64>)
      outs(%e : tensor<1x6xf32>)
      {mode = "constant", static_lower_pads = array<i64: 0, 1>}
      : tensor<1x6xf32>
  return %y : tensor<1x6xf32>
}

// KEEP: in memref form the op writes a buffer and has no result to forward.
// CHECK-LABEL: func.func @pad_memref
// CHECK: hip.pad
func.func @pad_memref(%ctx: !hip.context, %x: memref<1x4xf32>,
    %pads: memref<4xi64>, %y: memref<1x4xf32>) {
  hip.pad(%ctx) ins(%x, %pads : memref<1x4xf32>, memref<4xi64>)
      outs(%y : memref<1x4xf32>)
      {mode = "constant", static_lower_pads = array<i64: 0, 0>}
  return
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-fusion-transform --verify-each | FileCheck %s

// A constant-mode hip.pad merges into the constant-mode hip.pad that reads it
// (lib/Dialect/Hip/Transforms/fusion_pattern/pad_pad_fusion.cpp). Each KEEP case
// differs from a merged one in the single fact that makes the sum wrong or
// unproven.

// Constant pads: the amounts add per axis, begin and end.
// CHECK-LABEL: func.func @constant_pads
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<1x8x4x4xf32>)
// CHECK: %[[PADS:.*]] = hip.constant {value = dense<[0, 0, 2, 2, 0, 0, 2, 3]> : tensor<8xi64>} : tensor<8xi64>
// CHECK: %[[Y:.*]] = hip.pad(%[[CTX]]) ins(%[[X]], %[[PADS]] : tensor<1x8x4x4xf32>, tensor<8xi64>) outs(%{{.*}} : tensor<1x8x8x9xf32>)
// CHECK-SAME: static_lower_pads = array<i64: 0, 0, 2, 2>
// CHECK-NOT: hip.pad
// CHECK: return %[[Y]]
func.func @constant_pads(%ctx: !hip.context, %x: tensor<1x8x4x4xf32>)
    -> tensor<1x8x8x9xf32> {
  %pads0 = hip.constant {value = dense<[0, 0, 1, 1, 0, 0, 1, 1]> : tensor<8xi64>} : tensor<8xi64>
  %e0 = tensor.empty() : tensor<1x8x6x6xf32>
  %p = hip.pad(%ctx) ins(%x, %pads0 : tensor<1x8x4x4xf32>, tensor<8xi64>)
      outs(%e0 : tensor<1x8x6x6xf32>)
      {mode = "constant", static_lower_pads = array<i64: 0, 0, 1, 1>}
      : tensor<1x8x6x6xf32>
  %pads1 = hip.constant {value = dense<[0, 0, 1, 1, 0, 0, 1, 2]> : tensor<8xi64>} : tensor<8xi64>
  %e1 = tensor.empty() : tensor<1x8x8x9xf32>
  %y = hip.pad(%ctx) ins(%p, %pads1 : tensor<1x8x6x6xf32>, tensor<8xi64>)
      outs(%e1 : tensor<1x8x8x9xf32>)
      {mode = "constant", static_lower_pads = array<i64: 0, 0, 1, 1>}
      : tensor<1x8x8x9xf32>
  return %y : tensor<1x8x8x9xf32>
}

// Pads that are not constants any more: static_lower_pads and the static
// extents give every amount.
// CHECK-LABEL: func.func @static_lower_pads_only
// CHECK: %[[PADS:.*]] = hip.constant {value = dense<[0, 0, 2, 2, 0, 0, 2, 3]> : tensor<8xi64>} : tensor<8xi64>
// CHECK: hip.pad(%{{.*}}) ins(%{{.*}}, %[[PADS]] : tensor<1x8x4x4xf32>, tensor<8xi64>) outs(%{{.*}} : tensor<1x8x8x9xf32>)
// CHECK-NOT: hip.pad
func.func @static_lower_pads_only(%ctx: !hip.context, %x: tensor<1x8x4x4xf32>,
    %pads0: tensor<8xi64>, %pads1: tensor<8xi64>) -> tensor<1x8x8x9xf32> {
  %e0 = tensor.empty() : tensor<1x8x6x6xf32>
  %p = hip.pad(%ctx) ins(%x, %pads0 : tensor<1x8x4x4xf32>, tensor<8xi64>)
      outs(%e0 : tensor<1x8x6x6xf32>)
      {mode = "constant", static_lower_pads = array<i64: 0, 0, 1, 1>}
      : tensor<1x8x6x6xf32>
  %e1 = tensor.empty() : tensor<1x8x8x9xf32>
  %y = hip.pad(%ctx) ins(%p, %pads1 : tensor<1x8x6x6xf32>, tensor<8xi64>)
      outs(%e1 : tensor<1x8x8x9xf32>)
      {mode = "constant", static_lower_pads = array<i64: 0, 0, 1, 1>}
      : tensor<1x8x8x9xf32>
  return %y : tensor<1x8x8x9xf32>
}

// `axes` selects the padded axes of each pad; the merged pad lists every axis.
// The shared fill value stays an operand and static_constant_value is kept.
// CHECK-LABEL: func.func @axes_and_fill_value
// CHECK-SAME: %[[CVAL:[^:, ]+]]: tensor<f32>
// CHECK: %[[PADS:.*]] = hip.constant {value = dense<[0, 0, 1, 2, 0, 0, 1, 0]> : tensor<8xi64>} : tensor<8xi64>
// CHECK: hip.pad(%{{.*}}) ins(%{{.*}}, %[[PADS]] : tensor<1x8x4x4xf32>, tensor<8xi64>) cval(%[[CVAL]] : tensor<f32>) outs(%{{.*}} : tensor<1x8x6x6xf32>)
// CHECK-SAME: static_constant_value = 1.500000e+00 : f32
// CHECK-SAME: static_lower_pads = array<i64: 0, 0, 1, 2>
// CHECK-NOT: hip.pad
func.func @axes_and_fill_value(%ctx: !hip.context, %x: tensor<1x8x4x4xf32>,
    %cval: tensor<f32>) -> tensor<1x8x6x6xf32> {
  %pads0 = hip.constant {value = dense<[1, 1]> : tensor<2xi64>} : tensor<2xi64>
  %axes0 = hip.constant {value = dense<[2]> : tensor<1xi64>} : tensor<1xi64>
  %e0 = tensor.empty() : tensor<1x8x6x4xf32>
  %p = hip.pad(%ctx) ins(%x, %pads0 : tensor<1x8x4x4xf32>, tensor<2xi64>)
      cval(%cval : tensor<f32>) axes(%axes0 : tensor<1xi64>)
      outs(%e0 : tensor<1x8x6x4xf32>)
      {mode = "constant", static_constant_value = 1.5 : f32,
       static_lower_pads = array<i64: 0, 0, 1, 0>} : tensor<1x8x6x4xf32>
  %pads1 = hip.constant {value = dense<[2, 0]> : tensor<2xi64>} : tensor<2xi64>
  %axes1 = hip.constant {value = dense<[-1]> : tensor<1xi64>} : tensor<1xi64>
  %e1 = tensor.empty() : tensor<1x8x6x6xf32>
  %y = hip.pad(%ctx) ins(%p, %pads1 : tensor<1x8x6x4xf32>, tensor<2xi64>)
      cval(%cval : tensor<f32>) axes(%axes1 : tensor<1xi64>)
      outs(%e1 : tensor<1x8x6x6xf32>)
      {mode = "constant", static_constant_value = 1.5 : f32,
       static_lower_pads = array<i64: 0, 0, 0, 2>} : tensor<1x8x6x6xf32>
  return %y : tensor<1x8x6x6xf32>
}

// A fill value only the runtime knows is the same value when both pads read
// the same operand. The merged pad then reads its pads at run time as well.
// CHECK-LABEL: func.func @runtime_fill_value
// CHECK: %[[PADS:.*]] = hip.constant {value = dense<[0, 2, 0, 2]> : tensor<4xi64>} : tensor<4xi64>
// CHECK: hip.pad(%{{.*}}) ins(%{{.*}}, %[[PADS]] : tensor<?x4xf32>, tensor<4xi64>) cval(%{{.*}} : tensor<f32>) outs(%{{.*}} : tensor<?x8xf32>) : tensor<?x8xf32>
// CHECK-NOT: hip.pad
func.func @runtime_fill_value(%ctx: !hip.context, %x: tensor<?x4xf32>,
    %cval: tensor<f32>, %e0: tensor<?x6xf32>, %e1: tensor<?x8xf32>)
    -> tensor<?x8xf32> {
  %pads = hip.constant {value = dense<[0, 1, 0, 1]> : tensor<4xi64>} : tensor<4xi64>
  %p = hip.pad(%ctx) ins(%x, %pads : tensor<?x4xf32>, tensor<4xi64>)
      cval(%cval : tensor<f32>) outs(%e0 : tensor<?x6xf32>)
      {mode = "constant"} : tensor<?x6xf32>
  %y = hip.pad(%ctx) ins(%p, %pads : tensor<?x6xf32>, tensor<4xi64>)
      cval(%cval : tensor<f32>) outs(%e1 : tensor<?x8xf32>)
      {mode = "constant"} : tensor<?x8xf32>
  return %y : tensor<?x8xf32>
}

// KEEP: the inner pad crops a column that the outer pad fills again; one pad
// of the summed amounts would keep the data there.
// CHECK-LABEL: func.func @inner_pad_crops
// CHECK: hip.pad
// CHECK: hip.pad
func.func @inner_pad_crops(%ctx: !hip.context, %x: tensor<1x4xf32>)
    -> tensor<1x4xf32> {
  %pads0 = hip.constant {value = dense<[0, 0, 0, -1]> : tensor<4xi64>} : tensor<4xi64>
  %e0 = tensor.empty() : tensor<1x3xf32>
  %p = hip.pad(%ctx) ins(%x, %pads0 : tensor<1x4xf32>, tensor<4xi64>)
      outs(%e0 : tensor<1x3xf32>)
      {mode = "constant", static_lower_pads = array<i64: 0, 0>}
      : tensor<1x3xf32>
  %pads1 = hip.constant {value = dense<[0, 0, 0, 1]> : tensor<4xi64>} : tensor<4xi64>
  %e1 = tensor.empty() : tensor<1x4xf32>
  %y = hip.pad(%ctx) ins(%p, %pads1 : tensor<1x3xf32>, tensor<4xi64>)
      outs(%e1 : tensor<1x4xf32>)
      {mode = "constant", static_lower_pads = array<i64: 0, 0>}
      : tensor<1x4xf32>
  return %y : tensor<1x4xf32>
}

// KEEP: the fill values differ.
// CHECK-LABEL: func.func @different_fill_values
// CHECK: hip.pad
// CHECK: hip.pad
func.func @different_fill_values(%ctx: !hip.context, %x: tensor<1x4xf32>,
    %pads: tensor<4xi64>, %cval: tensor<f32>) -> tensor<1x8xf32> {
  %e0 = tensor.empty() : tensor<1x6xf32>
  %p = hip.pad(%ctx) ins(%x, %pads : tensor<1x4xf32>, tensor<4xi64>)
      outs(%e0 : tensor<1x6xf32>)
      {mode = "constant", static_lower_pads = array<i64: 0, 1>}
      : tensor<1x6xf32>
  %e1 = tensor.empty() : tensor<1x8xf32>
  %y = hip.pad(%ctx) ins(%p, %pads : tensor<1x6xf32>, tensor<4xi64>)
      cval(%cval : tensor<f32>) outs(%e1 : tensor<1x8xf32>)
      {mode = "constant", static_constant_value = 1.5 : f32,
       static_lower_pads = array<i64: 0, 1>} : tensor<1x8xf32>
  return %y : tensor<1x8xf32>
}

// KEEP: both pads read one fill operand, but static_constant_value replaces
// it with a different value in each.
// CHECK-LABEL: func.func @shared_operand_different_static_fills
// CHECK: hip.pad
// CHECK: hip.pad
func.func @shared_operand_different_static_fills(%ctx: !hip.context,
    %x: tensor<1x4xf32>, %cval: tensor<f32>) -> tensor<1x8xf32> {
  %pads = hip.constant {value = dense<[0, 1, 0, 1]> : tensor<4xi64>} : tensor<4xi64>
  %e0 = tensor.empty() : tensor<1x6xf32>
  %p = hip.pad(%ctx) ins(%x, %pads : tensor<1x4xf32>, tensor<4xi64>)
      cval(%cval : tensor<f32>) outs(%e0 : tensor<1x6xf32>)
      {mode = "constant", static_constant_value = 1.5 : f32,
       static_lower_pads = array<i64: 0, 1>} : tensor<1x6xf32>
  %e1 = tensor.empty() : tensor<1x8xf32>
  %y = hip.pad(%ctx) ins(%p, %pads : tensor<1x6xf32>, tensor<4xi64>)
      cval(%cval : tensor<f32>) outs(%e1 : tensor<1x8xf32>)
      {mode = "constant", static_constant_value = -2.0 : f32,
       static_lower_pads = array<i64: 0, 1>} : tensor<1x8xf32>
  return %y : tensor<1x8xf32>
}

// KEEP: the inner pad fills with static_constant_value and has no fill
// operand; the outer pad fills with zero.
// CHECK-LABEL: func.func @attribute_only_fill_differs
// CHECK: hip.pad
// CHECK: hip.pad
func.func @attribute_only_fill_differs(%ctx: !hip.context, %x: tensor<1x4xf32>)
    -> tensor<1x8xf32> {
  %pads0 = hip.constant {value = dense<[0, 1, 0, 1]> : tensor<4xi64>} : tensor<4xi64>
  %e0 = tensor.empty() : tensor<1x6xf32>
  %p = hip.pad(%ctx) ins(%x, %pads0 : tensor<1x4xf32>, tensor<4xi64>)
      outs(%e0 : tensor<1x6xf32>)
      {mode = "constant", static_constant_value = 1.5 : f32,
       static_lower_pads = array<i64: 0, 1>} : tensor<1x6xf32>
  %pads1 = hip.constant {value = dense<[0, 1, 0, 1]> : tensor<4xi64>} : tensor<4xi64>
  %e1 = tensor.empty() : tensor<1x8xf32>
  %y = hip.pad(%ctx) ins(%p, %pads1 : tensor<1x6xf32>, tensor<4xi64>)
      outs(%e1 : tensor<1x8xf32>)
      {mode = "constant", static_lower_pads = array<i64: 0, 1>} : tensor<1x8xf32>
  return %y : tensor<1x8xf32>
}

// The same static_constant_value on both pads, with no fill operand: merged,
// and the merged pad keeps the attribute.
// CHECK-LABEL: func.func @attribute_only_fill_on_both
// CHECK: %[[PADS:.*]] = hip.constant {value = dense<[0, 2, 0, 2]> : tensor<4xi64>} : tensor<4xi64>
// CHECK: hip.pad(%{{.*}}) ins(%{{.*}}, %[[PADS]] : tensor<1x4xf32>, tensor<4xi64>) outs(%{{.*}} : tensor<1x8xf32>)
// CHECK-SAME: static_constant_value = 1.500000e+00 : f32
// CHECK-SAME: static_lower_pads = array<i64: 0, 2>
// CHECK-NOT: hip.pad
func.func @attribute_only_fill_on_both(%ctx: !hip.context, %x: tensor<1x4xf32>)
    -> tensor<1x8xf32> {
  %pads0 = hip.constant {value = dense<[0, 1, 0, 1]> : tensor<4xi64>} : tensor<4xi64>
  %e0 = tensor.empty() : tensor<1x6xf32>
  %p = hip.pad(%ctx) ins(%x, %pads0 : tensor<1x4xf32>, tensor<4xi64>)
      outs(%e0 : tensor<1x6xf32>)
      {mode = "constant", static_constant_value = 1.5 : f32,
       static_lower_pads = array<i64: 0, 1>} : tensor<1x6xf32>
  %pads1 = hip.constant {value = dense<[0, 1, 0, 1]> : tensor<4xi64>} : tensor<4xi64>
  %e1 = tensor.empty() : tensor<1x8xf32>
  %y = hip.pad(%ctx) ins(%p, %pads1 : tensor<1x6xf32>, tensor<4xi64>)
      outs(%e1 : tensor<1x8xf32>)
      {mode = "constant", static_constant_value = 1.5 : f32,
       static_lower_pads = array<i64: 0, 1>} : tensor<1x8xf32>
  return %y : tensor<1x8xf32>
}

// An empty `axes` names every axis, like an absent one.
// CHECK-LABEL: func.func @empty_axes
// CHECK: %[[PADS:.*]] = hip.constant {value = dense<[0, 2, 0, 2]> : tensor<4xi64>} : tensor<4xi64>
// CHECK: hip.pad(%{{.*}}) ins(%{{.*}}, %[[PADS]] : tensor<1x4xf32>, tensor<4xi64>) outs(%{{.*}} : tensor<1x8xf32>)
// CHECK-NOT: hip.pad
func.func @empty_axes(%ctx: !hip.context, %x: tensor<1x4xf32>)
    -> tensor<1x8xf32> {
  %pads0 = hip.constant {value = dense<[0, 1, 0, 1]> : tensor<4xi64>} : tensor<4xi64>
  %e0 = tensor.empty() : tensor<1x6xf32>
  %p = hip.pad(%ctx) ins(%x, %pads0 : tensor<1x4xf32>, tensor<4xi64>)
      outs(%e0 : tensor<1x6xf32>) {mode = "constant"} : tensor<1x6xf32>
  %pads1 = hip.constant {value = dense<[0, 1, 0, 1]> : tensor<4xi64>} : tensor<4xi64>
  %axes1 = hip.constant {value = dense<[]> : tensor<0xi64>} : tensor<0xi64>
  %e1 = tensor.empty() : tensor<1x8xf32>
  %y = hip.pad(%ctx) ins(%p, %pads1 : tensor<1x6xf32>, tensor<4xi64>)
      axes(%axes1 : tensor<0xi64>)
      outs(%e1 : tensor<1x8xf32>) {mode = "constant"} : tensor<1x8xf32>
  return %y : tensor<1x8xf32>
}

// KEEP: an axis named twice. The runtime pads it with its last entry only, so
// the entries must not be added up.
// CHECK-LABEL: func.func @repeated_axis
// CHECK: hip.pad
// CHECK: hip.pad
func.func @repeated_axis(%ctx: !hip.context, %x: tensor<?x4xf32>,
                         %e0: tensor<?x4xf32>, %e1: tensor<?x6xf32>)
    -> tensor<?x6xf32> {
  %pads0 = hip.constant {value = dense<[1, 2, 1, 1]> : tensor<4xi64>} : tensor<4xi64>
  %axes0 = hip.constant {value = dense<[0, 0]> : tensor<2xi64>} : tensor<2xi64>
  %p = hip.pad(%ctx) ins(%x, %pads0 : tensor<?x4xf32>, tensor<4xi64>)
      axes(%axes0 : tensor<2xi64>)
      outs(%e0 : tensor<?x4xf32>) {mode = "constant"} : tensor<?x4xf32>
  %pads1 = hip.constant {value = dense<[1, 1]> : tensor<2xi64>} : tensor<2xi64>
  %axes1 = hip.constant {value = dense<[1]> : tensor<1xi64>} : tensor<1xi64>
  %y = hip.pad(%ctx) ins(%p, %pads1 : tensor<?x4xf32>, tensor<2xi64>)
      axes(%axes1 : tensor<1xi64>)
      outs(%e1 : tensor<?x6xf32>) {mode = "constant"} : tensor<?x6xf32>
  return %y : tensor<?x6xf32>
}

// KEEP: a reflect pad reads the border of its own input.
// CHECK-LABEL: func.func @reflect_mode
// CHECK: hip.pad
// CHECK: hip.pad
func.func @reflect_mode(%ctx: !hip.context, %x: tensor<1x4xf32>,
    %pads: tensor<4xi64>) -> tensor<1x8xf32> {
  %e0 = tensor.empty() : tensor<1x6xf32>
  %p = hip.pad(%ctx) ins(%x, %pads : tensor<1x4xf32>, tensor<4xi64>)
      outs(%e0 : tensor<1x6xf32>)
      {mode = "constant", static_lower_pads = array<i64: 0, 1>}
      : tensor<1x6xf32>
  %e1 = tensor.empty() : tensor<1x8xf32>
  %y = hip.pad(%ctx) ins(%p, %pads : tensor<1x6xf32>, tensor<4xi64>)
      outs(%e1 : tensor<1x8xf32>)
      {mode = "reflect", static_lower_pads = array<i64: 0, 1>}
      : tensor<1x8xf32>
  return %y : tensor<1x8xf32>
}

// KEEP: the inner pad has another reader, so it runs either way.
// CHECK-LABEL: func.func @inner_pad_has_another_reader
// CHECK: hip.pad
// CHECK: hip.pad
func.func @inner_pad_has_another_reader(%ctx: !hip.context,
    %x: tensor<1x4xf32>, %pads: tensor<4xi64>)
    -> (tensor<1x6xf32>, tensor<1x8xf32>) {
  %e0 = tensor.empty() : tensor<1x6xf32>
  %p = hip.pad(%ctx) ins(%x, %pads : tensor<1x4xf32>, tensor<4xi64>)
      outs(%e0 : tensor<1x6xf32>)
      {mode = "constant", static_lower_pads = array<i64: 0, 1>}
      : tensor<1x6xf32>
  %e1 = tensor.empty() : tensor<1x8xf32>
  %y = hip.pad(%ctx) ins(%p, %pads : tensor<1x6xf32>, tensor<4xi64>)
      outs(%e1 : tensor<1x8xf32>)
      {mode = "constant", static_lower_pads = array<i64: 0, 1>}
      : tensor<1x8xf32>
  return %p, %y : tensor<1x6xf32>, tensor<1x8xf32>
}

// KEEP: the amounts of a dynamic extent are known only from constant pads.
// CHECK-LABEL: func.func @dynamic_unknown_pads
// CHECK: hip.pad
// CHECK: hip.pad
func.func @dynamic_unknown_pads(%ctx: !hip.context, %x: tensor<?x4xf32>,
    %pads: tensor<4xi64>, %e0: tensor<?x6xf32>, %e1: tensor<?x8xf32>)
    -> tensor<?x8xf32> {
  %p = hip.pad(%ctx) ins(%x, %pads : tensor<?x4xf32>, tensor<4xi64>)
      outs(%e0 : tensor<?x6xf32>)
      {mode = "constant", static_lower_pads = array<i64: 0, 1>}
      : tensor<?x6xf32>
  %y = hip.pad(%ctx) ins(%p, %pads : tensor<?x6xf32>, tensor<4xi64>)
      outs(%e1 : tensor<?x8xf32>)
      {mode = "constant", static_lower_pads = array<i64: 0, 1>}
      : tensor<?x8xf32>
  return %y : tensor<?x8xf32>
}

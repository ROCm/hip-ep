// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-hoist-pointwise-over-upsample --verify-each -o %t
// RUN: FileCheck %s < %t
// RUN: hip-mlir-opt %t --hip-hoist-pointwise-over-upsample --verify-each -o %t.again
// RUN: diff %t %t.again

// hip-hoist-pointwise-over-upsample rebuilds a pointwise op on the inputs of
// the nearest upsamples that feed it and upsamples the result once
// (lib/Dialect/Hip/Transforms/HoistPointwiseOverUpsample.cpp). Each KEEP case
// below differs from a rewritten one in the single fact that makes the op and
// the upsample not commute, or the rewrite not a gain.

// Both operands are the same upsample of two tensors of one type.
// CHECK-LABEL: func.func @two_upsamples
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[A:[^:, ]+]]: tensor<1x8x4x4xf16>, %[[B:[^:, ]+]]: tensor<1x8x4x4xf16>)
// CHECK: %[[E0:.*]] = tensor.empty() : tensor<1x8x4x4xf16>
// CHECK: %[[SUM:.*]] = hip.add(%[[CTX]]) ins(%[[A]], %[[B]] : tensor<1x8x4x4xf16>, tensor<1x8x4x4xf16>) outs(%[[E0]] : tensor<1x8x4x4xf16>) -> tensor<1x8x4x4xf16>
// CHECK: %[[E1:.*]] = tensor.empty() : tensor<1x8x8x8xf16>
// CHECK: %[[Y:.*]] = hip.resize(%[[CTX]]) ins(%[[SUM]] : tensor<1x8x4x4xf16>) outs(%[[E1]] : tensor<1x8x8x8xf16>) {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 0 : i64} : tensor<1x8x8x8xf16>
// CHECK-NOT: hip.resize
// CHECK: return %[[Y]]
func.func @two_upsamples(%ctx: !hip.context, %a: tensor<1x8x4x4xf16>,
    %b: tensor<1x8x4x4xf16>) -> tensor<1x8x8x8xf16> {
  %e0 = tensor.empty() : tensor<1x8x8x8xf16>
  %ra = hip.resize(%ctx) ins(%a : tensor<1x8x4x4xf16>) outs(%e0 : tensor<1x8x8x8xf16>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 0 : i64} : tensor<1x8x8x8xf16>
  %e1 = tensor.empty() : tensor<1x8x8x8xf16>
  %rb = hip.resize(%ctx) ins(%b : tensor<1x8x4x4xf16>) outs(%e1 : tensor<1x8x8x8xf16>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 0 : i64} : tensor<1x8x8x8xf16>
  %e2 = tensor.empty() : tensor<1x8x8x8xf16>
  %y = hip.add(%ctx) ins(%ra, %rb : tensor<1x8x8x8xf16>, tensor<1x8x8x8xf16>)
      outs(%e2 : tensor<1x8x8x8xf16>) -> tensor<1x8x8x8xf16>
  return %y : tensor<1x8x8x8xf16>
}

// One upsampled operand and a single-element one, then a unary op: both ops
// move in front of the upsample, one after the other.
// CHECK-LABEL: func.func @scalar_operand_then_unary
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[A:[^:, ]+]]: tensor<1x8x4x4xf16>, %[[C:[^:, ]+]]: tensor<f16>)
// CHECK: %[[M:.*]] = hip.mul(%[[CTX]]) ins(%[[A]], %[[C]] : tensor<1x8x4x4xf16>, tensor<f16>) outs(%{{.*}} : tensor<1x8x4x4xf16>) -> tensor<1x8x4x4xf16>
// CHECK: %[[G:.*]] = hip.sigmoid(%[[CTX]]) ins(%[[M]] : tensor<1x8x4x4xf16>) outs(%{{.*}} : tensor<1x8x4x4xf16>) : tensor<1x8x4x4xf16>
// CHECK: %[[Y:.*]] = hip.resize(%[[CTX]]) ins(%[[G]] : tensor<1x8x4x4xf16>) outs(%{{.*}} : tensor<1x8x8x8xf16>)
// CHECK: return %[[Y]]
func.func @scalar_operand_then_unary(%ctx: !hip.context, %a: tensor<1x8x4x4xf16>,
    %c: tensor<f16>) -> tensor<1x8x8x8xf16> {
  %e0 = tensor.empty() : tensor<1x8x8x8xf16>
  %ra = hip.resize(%ctx) ins(%a : tensor<1x8x4x4xf16>) outs(%e0 : tensor<1x8x8x8xf16>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 0 : i64} : tensor<1x8x8x8xf16>
  %e1 = tensor.empty() : tensor<1x8x8x8xf16>
  %m = hip.mul(%ctx) ins(%ra, %c : tensor<1x8x8x8xf16>, tensor<f16>)
      outs(%e1 : tensor<1x8x8x8xf16>) -> tensor<1x8x8x8xf16>
  %e2 = tensor.empty() : tensor<1x8x8x8xf16>
  %y = hip.sigmoid(%ctx) ins(%m : tensor<1x8x8x8xf16>) outs(%e2 : tensor<1x8x8x8xf16>)
      : tensor<1x8x8x8xf16>
  return %y : tensor<1x8x8x8xf16>
}

// Both operands are one upsample result.
// CHECK-LABEL: func.func @one_upsample_read_twice
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[A:[^:, ]+]]: tensor<1x8x4x4xf16>)
// CHECK: %[[Q:.*]] = hip.mul(%[[CTX]]) ins(%[[A]], %[[A]] : tensor<1x8x4x4xf16>, tensor<1x8x4x4xf16>)
// CHECK: %[[Y:.*]] = hip.resize(%[[CTX]]) ins(%[[Q]] : tensor<1x8x4x4xf16>)
// CHECK: return %[[Y]]
func.func @one_upsample_read_twice(%ctx: !hip.context, %a: tensor<1x8x4x4xf16>)
    -> tensor<1x8x8x8xf16> {
  %e0 = tensor.empty() : tensor<1x8x8x8xf16>
  %ra = hip.resize(%ctx) ins(%a : tensor<1x8x4x4xf16>) outs(%e0 : tensor<1x8x8x8xf16>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 0 : i64} : tensor<1x8x8x8xf16>
  %e1 = tensor.empty() : tensor<1x8x8x8xf16>
  %y = hip.mul(%ctx) ins(%ra, %ra : tensor<1x8x8x8xf16>, tensor<1x8x8x8xf16>)
      outs(%e1 : tensor<1x8x8x8xf16>) -> tensor<1x8x8x8xf16>
  return %y : tensor<1x8x8x8xf16>
}

// KEEP: a linear resize computes new values; the op of an interpolation is
// not the interpolation of the op.
// CHECK-LABEL: func.func @linear_resize
// CHECK: %[[R:.*]] = hip.resize
// CHECK: hip.sigmoid(%{{.*}}) ins(%[[R]] : tensor<1x8x8x8xf16>)
func.func @linear_resize(%ctx: !hip.context, %a: tensor<1x8x4x4xf16>) -> tensor<1x8x8x8xf16> {
  %e0 = tensor.empty() : tensor<1x8x8x8xf16>
  %ra = hip.resize(%ctx) ins(%a : tensor<1x8x4x4xf16>) outs(%e0 : tensor<1x8x8x8xf16>)
      {coord_transform = 0 : i64, mode = 1 : i64, nearest_mode = 0 : i64} : tensor<1x8x8x8xf16>
  %e1 = tensor.empty() : tensor<1x8x8x8xf16>
  %y = hip.sigmoid(%ctx) ins(%ra : tensor<1x8x8x8xf16>) outs(%e1 : tensor<1x8x8x8xf16>)
      : tensor<1x8x8x8xf16>
  return %y : tensor<1x8x8x8xf16>
}

// KEEP: the two upsamples sample differently (asymmetric and half_pixel), so
// an output position reads different input positions of %a and %b.
// CHECK-LABEL: func.func @upsamples_differ
// CHECK: %[[RA:.*]] = hip.resize
// CHECK: %[[RB:.*]] = hip.resize
// CHECK: hip.add(%{{.*}}) ins(%[[RA]], %[[RB]] : tensor<1x8x8x8xf16>, tensor<1x8x8x8xf16>)
func.func @upsamples_differ(%ctx: !hip.context, %a: tensor<1x8x4x4xf16>,
    %b: tensor<1x8x4x4xf16>) -> tensor<1x8x8x8xf16> {
  %e0 = tensor.empty() : tensor<1x8x8x8xf16>
  %ra = hip.resize(%ctx) ins(%a : tensor<1x8x4x4xf16>) outs(%e0 : tensor<1x8x8x8xf16>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 0 : i64} : tensor<1x8x8x8xf16>
  %e1 = tensor.empty() : tensor<1x8x8x8xf16>
  %rb = hip.resize(%ctx) ins(%b : tensor<1x8x4x4xf16>) outs(%e1 : tensor<1x8x8x8xf16>)
      {coord_transform = 0 : i64, mode = 0 : i64, nearest_mode = 0 : i64} : tensor<1x8x8x8xf16>
  %e2 = tensor.empty() : tensor<1x8x8x8xf16>
  %y = hip.add(%ctx) ins(%ra, %rb : tensor<1x8x8x8xf16>, tensor<1x8x8x8xf16>)
      outs(%e2 : tensor<1x8x8x8xf16>) -> tensor<1x8x8x8xf16>
  return %y : tensor<1x8x8x8xf16>
}

// KEEP: %a is upsampled by 2 and %b by 4.
// CHECK-LABEL: func.func @inputs_of_two_sizes
// CHECK: %[[RA:.*]] = hip.resize
// CHECK: %[[RB:.*]] = hip.resize
// CHECK: hip.add(%{{.*}}) ins(%[[RA]], %[[RB]] : tensor<1x8x8x8xf16>, tensor<1x8x8x8xf16>)
func.func @inputs_of_two_sizes(%ctx: !hip.context, %a: tensor<1x8x4x4xf16>,
    %b: tensor<1x8x2x2xf16>) -> tensor<1x8x8x8xf16> {
  %e0 = tensor.empty() : tensor<1x8x8x8xf16>
  %ra = hip.resize(%ctx) ins(%a : tensor<1x8x4x4xf16>) outs(%e0 : tensor<1x8x8x8xf16>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 0 : i64} : tensor<1x8x8x8xf16>
  %e1 = tensor.empty() : tensor<1x8x8x8xf16>
  %rb = hip.resize(%ctx) ins(%b : tensor<1x8x2x2xf16>) outs(%e1 : tensor<1x8x8x8xf16>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 0 : i64} : tensor<1x8x8x8xf16>
  %e2 = tensor.empty() : tensor<1x8x8x8xf16>
  %y = hip.add(%ctx) ins(%ra, %rb : tensor<1x8x8x8xf16>, tensor<1x8x8x8xf16>)
      outs(%e2 : tensor<1x8x8x8xf16>) -> tensor<1x8x8x8xf16>
  return %y : tensor<1x8x8x8xf16>
}

// KEEP: the other operand is a full tensor that no upsample produced.
// CHECK-LABEL: func.func @other_operand_not_upsampled
// CHECK: %[[RA:.*]] = hip.resize
// CHECK: hip.add(%{{.*}}) ins(%[[RA]], %{{.*}} : tensor<1x8x8x8xf16>, tensor<1x8x8x8xf16>)
func.func @other_operand_not_upsampled(%ctx: !hip.context, %a: tensor<1x8x4x4xf16>,
    %c: tensor<1x8x8x8xf16>) -> tensor<1x8x8x8xf16> {
  %e0 = tensor.empty() : tensor<1x8x8x8xf16>
  %ra = hip.resize(%ctx) ins(%a : tensor<1x8x4x4xf16>) outs(%e0 : tensor<1x8x8x8xf16>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 0 : i64} : tensor<1x8x8x8xf16>
  %e2 = tensor.empty() : tensor<1x8x8x8xf16>
  %y = hip.add(%ctx) ins(%ra, %c : tensor<1x8x8x8xf16>, tensor<1x8x8x8xf16>)
      outs(%e2 : tensor<1x8x8x8xf16>) -> tensor<1x8x8x8xf16>
  return %y : tensor<1x8x8x8xf16>
}

// KEEP: the upsampled tensor has another reader, so the upsample runs either
// way.
// CHECK-LABEL: func.func @upsample_has_another_reader
// CHECK: %[[RA:.*]] = hip.resize
// CHECK: %[[Y:.*]] = hip.sigmoid(%{{.*}}) ins(%[[RA]] : tensor<1x8x8x8xf16>)
// CHECK: return %[[Y]], %[[RA]]
func.func @upsample_has_another_reader(%ctx: !hip.context, %a: tensor<1x8x4x4xf16>)
    -> (tensor<1x8x8x8xf16>, tensor<1x8x8x8xf16>) {
  %e0 = tensor.empty() : tensor<1x8x8x8xf16>
  %ra = hip.resize(%ctx) ins(%a : tensor<1x8x4x4xf16>) outs(%e0 : tensor<1x8x8x8xf16>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 0 : i64} : tensor<1x8x8x8xf16>
  %e1 = tensor.empty() : tensor<1x8x8x8xf16>
  %y = hip.sigmoid(%ctx) ins(%ra : tensor<1x8x8x8xf16>) outs(%e1 : tensor<1x8x8x8xf16>)
      : tensor<1x8x8x8xf16>
  return %y, %ra : tensor<1x8x8x8xf16>, tensor<1x8x8x8xf16>
}

// KEEP: the resize returns fewer elements than it reads; the op is cheaper
// behind it.
// CHECK-LABEL: func.func @downsample
// CHECK: %[[RA:.*]] = hip.resize
// CHECK: hip.sigmoid(%{{.*}}) ins(%[[RA]] : tensor<1x8x4x4xf16>)
func.func @downsample(%ctx: !hip.context, %a: tensor<1x8x8x8xf16>) -> tensor<1x8x4x4xf16> {
  %e0 = tensor.empty() : tensor<1x8x4x4xf16>
  %ra = hip.resize(%ctx) ins(%a : tensor<1x8x8x8xf16>) outs(%e0 : tensor<1x8x4x4xf16>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 0 : i64} : tensor<1x8x4x4xf16>
  %e1 = tensor.empty() : tensor<1x8x4x4xf16>
  %y = hip.sigmoid(%ctx) ins(%ra : tensor<1x8x4x4xf16>) outs(%e1 : tensor<1x8x4x4xf16>)
      : tensor<1x8x4x4xf16>
  return %y : tensor<1x8x4x4xf16>
}

// KEEP: the op changes the element type, and the upsample would have to run
// on the new type.
// CHECK-LABEL: func.func @op_changes_element_type
// CHECK: %[[RA:.*]] = hip.resize
// CHECK: hip.cast(%{{.*}}) ins(%[[RA]] : tensor<1x8x8x8xf16>)
func.func @op_changes_element_type(%ctx: !hip.context, %a: tensor<1x8x4x4xf16>)
    -> tensor<1x8x8x8xf32> {
  %e0 = tensor.empty() : tensor<1x8x8x8xf16>
  %ra = hip.resize(%ctx) ins(%a : tensor<1x8x4x4xf16>) outs(%e0 : tensor<1x8x8x8xf16>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 0 : i64} : tensor<1x8x8x8xf16>
  %e1 = tensor.empty() : tensor<1x8x8x8xf32>
  %y = hip.cast(%ctx) ins(%ra : tensor<1x8x8x8xf16>) outs(%e1 : tensor<1x8x8x8xf32>)
      {to = 1 : i64} : tensor<1x8x8x8xf32>
  return %y : tensor<1x8x8x8xf32>
}

// KEEP: an integer divide in front of the upsample would also divide the
// elements the upsample does not copy.
// CHECK-LABEL: func.func @integer_divide
// CHECK: %[[RA:.*]] = hip.resize
// CHECK: %[[RB:.*]] = hip.resize
// CHECK: hip.div(%{{.*}}) ins(%[[RA]], %[[RB]] : tensor<1x8x8x8xi8>, tensor<1x8x8x8xi8>)
func.func @integer_divide(%ctx: !hip.context, %a: tensor<1x8x4x4xi8>,
    %b: tensor<1x8x4x4xi8>) -> tensor<1x8x8x8xi8> {
  %e0 = tensor.empty() : tensor<1x8x8x8xi8>
  %ra = hip.resize(%ctx) ins(%a : tensor<1x8x4x4xi8>) outs(%e0 : tensor<1x8x8x8xi8>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 0 : i64} : tensor<1x8x8x8xi8>
  %e1 = tensor.empty() : tensor<1x8x8x8xi8>
  %rb = hip.resize(%ctx) ins(%b : tensor<1x8x4x4xi8>) outs(%e1 : tensor<1x8x8x8xi8>)
      {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 0 : i64} : tensor<1x8x8x8xi8>
  %e2 = tensor.empty() : tensor<1x8x8x8xi8>
  %y = hip.div(%ctx) ins(%ra, %rb : tensor<1x8x8x8xi8>, tensor<1x8x8x8xi8>)
      outs(%e2 : tensor<1x8x8x8xi8>) : tensor<1x8x8x8xi8>
  return %y : tensor<1x8x8x8xi8>
}

// A chain of moves: both operands are the same DepthToSpace (reshape,
// transpose, reshape) of two tensors of one type. The chain keeps the element
// count, but one chain replaces two and the add reads the chain inputs.
// CHECK-LABEL: func.func @add_of_two_depth_to_space
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[A:[^:, ]+]]: tensor<1x8x4x4xf16>, %[[B:[^:, ]+]]: tensor<1x8x4x4xf16>)
// CHECK: %[[SUM:.*]] = hip.add(%[[CTX]]) ins(%[[A]], %[[B]] : tensor<1x8x4x4xf16>, tensor<1x8x4x4xf16>) outs(%{{.*}} : tensor<1x8x4x4xf16>) -> tensor<1x8x4x4xf16>
// CHECK: %[[X:.*]] = tensor.expand_shape %[[SUM]] {{\[}}[0], [1, 2, 3], [4], [5]] output_shape [1, 2, 2, 2, 4, 4] : tensor<1x8x4x4xf16> into tensor<1x2x2x2x4x4xf16>
// CHECK: %[[T:.*]] = hip.transpose(%[[CTX]]) ins(%[[X]] : tensor<1x2x2x2x4x4xf16>) outs(%{{.*}} : tensor<1x2x4x2x4x2xf16>) {perm = [0, 3, 4, 1, 5, 2]}
// CHECK: %[[Y:.*]] = tensor.collapse_shape %[[T]] {{\[}}[0], [1], [2, 3], [4, 5]] : tensor<1x2x4x2x4x2xf16> into tensor<1x2x8x8xf16>
// CHECK-NOT: hip.transpose
// CHECK: return %[[Y]]
func.func @add_of_two_depth_to_space(%ctx: !hip.context, %a: tensor<1x8x4x4xf16>,
                                     %b: tensor<1x8x4x4xf16>) -> tensor<1x2x8x8xf16> {
  %xa = tensor.expand_shape %a [[0], [1, 2, 3], [4], [5]] output_shape [1, 2, 2, 2, 4, 4] : tensor<1x8x4x4xf16> into tensor<1x2x2x2x4x4xf16>
  %ea = tensor.empty() : tensor<1x2x4x2x4x2xf16>
  %ta = hip.transpose(%ctx) ins(%xa : tensor<1x2x2x2x4x4xf16>) outs(%ea : tensor<1x2x4x2x4x2xf16>) {perm = [0, 3, 4, 1, 5, 2]} : tensor<1x2x4x2x4x2xf16>
  %da = tensor.collapse_shape %ta [[0], [1], [2, 3], [4, 5]] : tensor<1x2x4x2x4x2xf16> into tensor<1x2x8x8xf16>
  %xb = tensor.expand_shape %b [[0], [1, 2, 3], [4], [5]] output_shape [1, 2, 2, 2, 4, 4] : tensor<1x8x4x4xf16> into tensor<1x2x2x2x4x4xf16>
  %eb = tensor.empty() : tensor<1x2x4x2x4x2xf16>
  %tb = hip.transpose(%ctx) ins(%xb : tensor<1x2x2x2x4x4xf16>) outs(%eb : tensor<1x2x4x2x4x2xf16>) {perm = [0, 3, 4, 1, 5, 2]} : tensor<1x2x4x2x4x2xf16>
  %db = tensor.collapse_shape %tb [[0], [1], [2, 3], [4, 5]] : tensor<1x2x4x2x4x2xf16> into tensor<1x2x8x8xf16>
  %e = tensor.empty() : tensor<1x2x8x8xf16>
  %y = hip.add(%ctx) ins(%da, %db : tensor<1x2x8x8xf16>, tensor<1x2x8x8xf16>) outs(%e : tensor<1x2x8x8xf16>) -> tensor<1x2x8x8xf16>
  return %y : tensor<1x2x8x8xf16>
}

// The chains agree only in their last move: the transposes differ, so the add
// moves in front of the shared reshape and stays behind the transposes.
// CHECK-LABEL: func.func @chains_share_the_last_move
// CHECK: %[[TA:.*]] = hip.transpose(%{{.*}}) ins(%{{.*}} : tensor<1x2x4x8xf16>) outs(%{{.*}} : tensor<1x8x2x4xf16>) {perm = [0, 3, 1, 2]}
// CHECK: %[[TB:.*]] = hip.transpose(%{{.*}}) ins(%{{.*}} : tensor<1x4x2x8xf16>) outs(%{{.*}} : tensor<1x8x2x4xf16>) {perm = [0, 3, 2, 1]}
// CHECK: %[[SUM:.*]] = hip.add(%{{.*}}) ins(%[[TA]], %[[TB]] : tensor<1x8x2x4xf16>, tensor<1x8x2x4xf16>)
// CHECK: %[[Y:.*]] = tensor.collapse_shape %[[SUM]] {{\[}}[0], [1], [2, 3]] : tensor<1x8x2x4xf16> into tensor<1x8x8xf16>
// CHECK-NOT: tensor.collapse_shape
// CHECK: return %[[Y]]
func.func @chains_share_the_last_move(%ctx: !hip.context, %a: tensor<1x2x4x8xf16>,
                                      %b: tensor<1x4x2x8xf16>) -> tensor<1x8x8xf16> {
  %ea = tensor.empty() : tensor<1x8x2x4xf16>
  %ta = hip.transpose(%ctx) ins(%a : tensor<1x2x4x8xf16>) outs(%ea : tensor<1x8x2x4xf16>) {perm = [0, 3, 1, 2]} : tensor<1x8x2x4xf16>
  %ca = tensor.collapse_shape %ta [[0], [1], [2, 3]] : tensor<1x8x2x4xf16> into tensor<1x8x8xf16>
  %eb = tensor.empty() : tensor<1x8x2x4xf16>
  %tb = hip.transpose(%ctx) ins(%b : tensor<1x4x2x8xf16>) outs(%eb : tensor<1x8x2x4xf16>) {perm = [0, 3, 2, 1]} : tensor<1x8x2x4xf16>
  %cb = tensor.collapse_shape %tb [[0], [1], [2, 3]] : tensor<1x8x2x4xf16> into tensor<1x8x8xf16>
  %e = tensor.empty() : tensor<1x8x8xf16>
  %y = hip.add(%ctx) ins(%ca, %cb : tensor<1x8x8xf16>, tensor<1x8x8xf16>) outs(%e : tensor<1x8x8xf16>) -> tensor<1x8x8xf16>
  return %y : tensor<1x8x8xf16>
}

// An upsample followed by a reshape, with a single-element operand: the op
// moves in front of both.
// CHECK-LABEL: func.func @upsample_then_reshape
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[A:[^:, ]+]]: tensor<1x8x4x4xf16>, %[[C:[^:, ]+]]: tensor<f16>)
// CHECK: %[[M:.*]] = hip.mul(%[[CTX]]) ins(%[[A]], %[[C]] : tensor<1x8x4x4xf16>, tensor<f16>) outs(%{{.*}} : tensor<1x8x4x4xf16>)
// CHECK: %[[R:.*]] = hip.resize(%[[CTX]]) ins(%[[M]] : tensor<1x8x4x4xf16>) outs(%{{.*}} : tensor<1x8x8x8xf16>)
// CHECK: %[[Y:.*]] = tensor.collapse_shape %[[R]] {{\[}}[0], [1], [2, 3]] : tensor<1x8x8x8xf16> into tensor<1x8x64xf16>
// CHECK: return %[[Y]]
func.func @upsample_then_reshape(%ctx: !hip.context, %a: tensor<1x8x4x4xf16>,
                                 %c: tensor<f16>) -> tensor<1x8x64xf16> {
  %e0 = tensor.empty() : tensor<1x8x8x8xf16>
  %r = hip.resize(%ctx) ins(%a : tensor<1x8x4x4xf16>) outs(%e0 : tensor<1x8x8x8xf16>) {coord_transform = 1 : i64, mode = 0 : i64, nearest_mode = 2 : i64} : tensor<1x8x8x8xf16>
  %f = tensor.collapse_shape %r [[0], [1], [2, 3]] : tensor<1x8x8x8xf16> into tensor<1x8x64xf16>
  %e1 = tensor.empty() : tensor<1x8x64xf16>
  %y = hip.mul(%ctx) ins(%f, %c : tensor<1x8x64xf16>, tensor<f16>) outs(%e1 : tensor<1x8x64xf16>) -> tensor<1x8x64xf16>
  return %y : tensor<1x8x64xf16>
}

// KEEP: one operand through a chain that keeps the element count. The op
// would run on as many elements in front of it, and no chain is saved.
// CHECK-LABEL: func.func @one_operand_same_count
// CHECK: %[[T:.*]] = hip.transpose
// CHECK: %[[D:.*]] = tensor.collapse_shape %[[T]]
// CHECK: hip.sigmoid(%{{.*}}) ins(%[[D]] : tensor<1x2x8x8xf16>)
func.func @one_operand_same_count(%ctx: !hip.context, %a: tensor<1x8x4x4xf16>) -> tensor<1x2x8x8xf16> {
  %xa = tensor.expand_shape %a [[0], [1, 2, 3], [4], [5]] output_shape [1, 2, 2, 2, 4, 4] : tensor<1x8x4x4xf16> into tensor<1x2x2x2x4x4xf16>
  %ea = tensor.empty() : tensor<1x2x4x2x4x2xf16>
  %ta = hip.transpose(%ctx) ins(%xa : tensor<1x2x2x2x4x4xf16>) outs(%ea : tensor<1x2x4x2x4x2xf16>) {perm = [0, 3, 4, 1, 5, 2]} : tensor<1x2x4x2x4x2xf16>
  %da = tensor.collapse_shape %ta [[0], [1], [2, 3], [4, 5]] : tensor<1x2x4x2x4x2xf16> into tensor<1x2x8x8xf16>
  %e = tensor.empty() : tensor<1x2x8x8xf16>
  %y = hip.sigmoid(%ctx) ins(%da : tensor<1x2x8x8xf16>) outs(%e : tensor<1x2x8x8xf16>) : tensor<1x2x8x8xf16>
  return %y : tensor<1x2x8x8xf16>
}

// KEEP: the DepthToSpace of %a has another reader, so that chain runs either
// way and nothing is saved.
// CHECK-LABEL: func.func @chain_has_another_reader
// CHECK: %[[DA:.*]] = tensor.collapse_shape
// CHECK: %[[DB:.*]] = tensor.collapse_shape
// CHECK: %[[Y:.*]] = hip.add(%{{.*}}) ins(%[[DA]], %[[DB]] : tensor<1x2x8x8xf16>, tensor<1x2x8x8xf16>)
// CHECK: return %[[Y]], %[[DA]]
func.func @chain_has_another_reader(%ctx: !hip.context, %a: tensor<1x8x4x4xf16>,
                                    %b: tensor<1x8x4x4xf16>)
    -> (tensor<1x2x8x8xf16>, tensor<1x2x8x8xf16>) {
  %xa = tensor.expand_shape %a [[0], [1, 2, 3], [4], [5]] output_shape [1, 2, 2, 2, 4, 4] : tensor<1x8x4x4xf16> into tensor<1x2x2x2x4x4xf16>
  %ea = tensor.empty() : tensor<1x2x4x2x4x2xf16>
  %ta = hip.transpose(%ctx) ins(%xa : tensor<1x2x2x2x4x4xf16>) outs(%ea : tensor<1x2x4x2x4x2xf16>) {perm = [0, 3, 4, 1, 5, 2]} : tensor<1x2x4x2x4x2xf16>
  %da = tensor.collapse_shape %ta [[0], [1], [2, 3], [4, 5]] : tensor<1x2x4x2x4x2xf16> into tensor<1x2x8x8xf16>
  %xb = tensor.expand_shape %b [[0], [1, 2, 3], [4], [5]] output_shape [1, 2, 2, 2, 4, 4] : tensor<1x8x4x4xf16> into tensor<1x2x2x2x4x4xf16>
  %eb = tensor.empty() : tensor<1x2x4x2x4x2xf16>
  %tb = hip.transpose(%ctx) ins(%xb : tensor<1x2x2x2x4x4xf16>) outs(%eb : tensor<1x2x4x2x4x2xf16>) {perm = [0, 3, 4, 1, 5, 2]} : tensor<1x2x4x2x4x2xf16>
  %db = tensor.collapse_shape %tb [[0], [1], [2, 3], [4, 5]] : tensor<1x2x4x2x4x2xf16> into tensor<1x2x8x8xf16>
  %e = tensor.empty() : tensor<1x2x8x8xf16>
  %y = hip.add(%ctx) ins(%da, %db : tensor<1x2x8x8xf16>, tensor<1x2x8x8xf16>) outs(%e : tensor<1x2x8x8xf16>) -> tensor<1x2x8x8xf16>
  return %y, %da : tensor<1x2x8x8xf16>, tensor<1x2x8x8xf16>
}

// A broadcast (hip.expand) and a scalar: the multiply and the add run on the
// per-channel input, and the result is broadcast once.
// CHECK-LABEL: func.func @scalar_ops_over_expand
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[A:[^:, ]+]]: tensor<1x8x1x1xf16>, %[[C:[^:, ]+]]: tensor<f16>)
// CHECK: %[[M:.*]] = hip.mul(%[[CTX]]) ins(%[[A]], %[[C]] : tensor<1x8x1x1xf16>, tensor<f16>) outs(%{{.*}} : tensor<1x8x1x1xf16>)
// CHECK: %[[S:.*]] = hip.add(%[[CTX]]) ins(%[[M]], %[[C]] : tensor<1x8x1x1xf16>, tensor<f16>) outs(%{{.*}} : tensor<1x8x1x1xf16>)
// CHECK: %[[Y:.*]] = hip.expand(%[[CTX]]) ins(%[[S]], %{{.*}} : tensor<1x8x1x1xf16>, tensor<4xi64>) outs(%{{.*}} : tensor<1x8x16x16xf16>)
// CHECK-NOT: hip.expand
// CHECK: return %[[Y]]
func.func @scalar_ops_over_expand(%ctx: !hip.context, %a: tensor<1x8x1x1xf16>,
                                  %c: tensor<f16>) -> tensor<1x8x16x16xf16> {
  %shape = hip.constant {value = dense<[1, 8, 16, 16]> : tensor<4xi64>} : tensor<4xi64>
  %e0 = tensor.empty() : tensor<1x8x16x16xf16>
  %x = hip.expand(%ctx) ins(%a, %shape : tensor<1x8x1x1xf16>, tensor<4xi64>) outs(%e0 : tensor<1x8x16x16xf16>) : tensor<1x8x16x16xf16>
  %e1 = tensor.empty() : tensor<1x8x16x16xf16>
  %m = hip.mul(%ctx) ins(%x, %c : tensor<1x8x16x16xf16>, tensor<f16>) outs(%e1 : tensor<1x8x16x16xf16>) -> tensor<1x8x16x16xf16>
  %e2 = tensor.empty() : tensor<1x8x16x16xf16>
  %y = hip.add(%ctx) ins(%m, %c : tensor<1x8x16x16xf16>, tensor<f16>) outs(%e2 : tensor<1x8x16x16xf16>) -> tensor<1x8x16x16xf16>
  return %y : tensor<1x8x16x16xf16>
}

// Two broadcasts of two tensors to one shape, written with two shape
// constants of equal value: the add runs once on the inputs.
// CHECK-LABEL: func.func @add_of_two_expands
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[A:[^:, ]+]]: tensor<4x1xf32>, %[[B:[^:, ]+]]: tensor<4x1xf32>)
// CHECK: %[[S:.*]] = hip.add(%[[CTX]]) ins(%[[A]], %[[B]] : tensor<4x1xf32>, tensor<4x1xf32>) outs(%{{.*}} : tensor<4x1xf32>)
// CHECK: %[[Y:.*]] = hip.expand(%[[CTX]]) ins(%[[S]], %{{.*}} : tensor<4x1xf32>, tensor<2xi64>) outs(%{{.*}} : tensor<4x6xf32>)
// CHECK-NOT: hip.expand
// CHECK: return %[[Y]]
func.func @add_of_two_expands(%ctx: !hip.context, %a: tensor<4x1xf32>,
                              %b: tensor<4x1xf32>) -> tensor<4x6xf32> {
  %sa = hip.constant {value = dense<[4, 6]> : tensor<2xi64>} : tensor<2xi64>
  %ea = tensor.empty() : tensor<4x6xf32>
  %xa = hip.expand(%ctx) ins(%a, %sa : tensor<4x1xf32>, tensor<2xi64>) outs(%ea : tensor<4x6xf32>) : tensor<4x6xf32>
  %sb = hip.constant {value = dense<[4, 6]> : tensor<2xi64>} : tensor<2xi64>
  %eb = tensor.empty() : tensor<4x6xf32>
  %xb = hip.expand(%ctx) ins(%b, %sb : tensor<4x1xf32>, tensor<2xi64>) outs(%eb : tensor<4x6xf32>) : tensor<4x6xf32>
  %e = tensor.empty() : tensor<4x6xf32>
  %y = hip.add(%ctx) ins(%xa, %xb : tensor<4x6xf32>, tensor<4x6xf32>) outs(%e : tensor<4x6xf32>) -> tensor<4x6xf32>
  return %y : tensor<4x6xf32>
}

// KEEP: the shape constants differ ([4, 6] and [1, 6]). Both give a 4x6
// result here, but the pass compares operands, not what they broadcast to,
// so the add stays.
// CHECK-LABEL: func.func @expands_with_other_shapes
// CHECK: hip.expand
// CHECK: hip.expand
// CHECK: hip.add
func.func @expands_with_other_shapes(%ctx: !hip.context, %a: tensor<4x1xf32>,
                                     %b: tensor<4x1xf32>) -> tensor<4x6xf32> {
  %sa = hip.constant {value = dense<[4, 6]> : tensor<2xi64>} : tensor<2xi64>
  %ea = tensor.empty() : tensor<4x6xf32>
  %xa = hip.expand(%ctx) ins(%a, %sa : tensor<4x1xf32>, tensor<2xi64>) outs(%ea : tensor<4x6xf32>) : tensor<4x6xf32>
  %sb = hip.constant {value = dense<[1, 6]> : tensor<2xi64>} : tensor<2xi64>
  %eb = tensor.empty() : tensor<4x6xf32>
  %xb = hip.expand(%ctx) ins(%b, %sb : tensor<4x1xf32>, tensor<2xi64>) outs(%eb : tensor<4x6xf32>) : tensor<4x6xf32>
  %e = tensor.empty() : tensor<4x6xf32>
  %y = hip.add(%ctx) ins(%xa, %xb : tensor<4x6xf32>, tensor<4x6xf32>) outs(%e : tensor<4x6xf32>) -> tensor<4x6xf32>
  return %y : tensor<4x6xf32>
}

// KEEP: the other operand is a full tensor, not a broadcast.
// CHECK-LABEL: func.func @expand_and_full_tensor
// CHECK: %[[X:.*]] = hip.expand
// CHECK: hip.add(%{{.*}}) ins(%[[X]], %{{.*}} : tensor<4x6xf32>, tensor<4x6xf32>)
func.func @expand_and_full_tensor(%ctx: !hip.context, %a: tensor<4x1xf32>,
                                  %b: tensor<4x6xf32>) -> tensor<4x6xf32> {
  %sa = hip.constant {value = dense<[4, 6]> : tensor<2xi64>} : tensor<2xi64>
  %ea = tensor.empty() : tensor<4x6xf32>
  %xa = hip.expand(%ctx) ins(%a, %sa : tensor<4x1xf32>, tensor<2xi64>) outs(%ea : tensor<4x6xf32>) : tensor<4x6xf32>
  %e = tensor.empty() : tensor<4x6xf32>
  %y = hip.add(%ctx) ins(%xa, %b : tensor<4x6xf32>, tensor<4x6xf32>) outs(%e : tensor<4x6xf32>) -> tensor<4x6xf32>
  return %y : tensor<4x6xf32>
}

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

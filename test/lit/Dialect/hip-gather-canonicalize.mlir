// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --canonicalize --verify-each -o %t
// RUN: FileCheck %s < %t
// RUN: hip-mlir-opt %t --canonicalize --verify-each -o %t.again
// RUN: diff %t %t.again

// A hip.gather that is the only reader of a hip.layer_norm, along an axis in
// front of the normalized ones, moves in front of the norm
// (lib/Dialect/Hip/IR/HipGatherCanonicalize.cpp). Each KEEP case below differs
// from a rewritten one in the single fact that makes the two ops not commute,
// or the rewrite not a gain.

// One token of 197: the norm runs on 8 rows instead of 1576.
// CHECK-LABEL: func.func @one_token
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<8x197x768xf16>, %[[S:[^:, ]+]]: tensor<768xf16>, %[[B:[^:, ]+]]: tensor<768xf16>, %[[I:[^:, ]+]]: tensor<i64>)
// CHECK: %[[G:.*]] = hip.gather(%[[CTX]]) ins(%[[X]], %[[I]] : tensor<8x197x768xf16>, tensor<i64>) outs(%{{.*}} : tensor<8x768xf16>) {axis = 1 : i64} : tensor<8x768xf16>
// CHECK: %[[Y:.*]] = hip.layer_norm(%[[CTX]]) ins(%[[G]], %[[S]], %[[B]] : tensor<8x768xf16>, tensor<768xf16>, tensor<768xf16>) outs(%{{.*}} : tensor<8x768xf16>) : tensor<8x768xf16>
// CHECK-NOT: hip.gather
// CHECK: return %[[Y]]
func.func @one_token(%ctx: !hip.context, %x: tensor<8x197x768xf16>,
    %scale: tensor<768xf16>, %bias: tensor<768xf16>, %index: tensor<i64>)
    -> tensor<8x768xf16> {
  %e0 = tensor.empty() : tensor<8x197x768xf16>
  %n = hip.layer_norm(%ctx) ins(%x, %scale, %bias : tensor<8x197x768xf16>, tensor<768xf16>, tensor<768xf16>)
      outs(%e0 : tensor<8x197x768xf16>) : tensor<8x197x768xf16>
  %e1 = tensor.empty() : tensor<8x768xf16>
  %y = hip.gather(%ctx) ins(%n, %index : tensor<8x197x768xf16>, tensor<i64>)
      outs(%e1 : tensor<8x768xf16>) {axis = 1 : i64} : tensor<8x768xf16>
  return %y : tensor<8x768xf16>
}

// The norm is over the last two axes, written as the positive axis 2, and has
// no bias. The gather drops axis 1, so the same two axes are axis -2 of the
// gathered tensor.
// CHECK-LABEL: func.func @two_normalized_axes
// CHECK: %[[G:.*]] = hip.gather(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<4x16x128x128xf32>, tensor<i64>) outs(%{{.*}} : tensor<4x128x128xf32>) {axis = 1 : i64} : tensor<4x128x128xf32>
// CHECK: hip.layer_norm(%{{.*}}) ins(%[[G]], %{{.*}} : tensor<4x128x128xf32>, tensor<128x128xf32>) outs(%{{.*}} : tensor<4x128x128xf32>) {axis = -2 : i64} : tensor<4x128x128xf32>
func.func @two_normalized_axes(%ctx: !hip.context, %x: tensor<4x16x128x128xf32>,
    %scale: tensor<128x128xf32>, %index: tensor<i64>) -> tensor<4x128x128xf32> {
  %e0 = tensor.empty() : tensor<4x16x128x128xf32>
  %n = hip.layer_norm(%ctx) ins(%x, %scale : tensor<4x16x128x128xf32>, tensor<128x128xf32>)
      outs(%e0 : tensor<4x16x128x128xf32>) {axis = 2 : i64} : tensor<4x16x128x128xf32>
  %e1 = tensor.empty() : tensor<4x128x128xf32>
  %y = hip.gather(%ctx) ins(%n, %index : tensor<4x16x128x128xf32>, tensor<i64>)
      outs(%e1 : tensor<4x128x128xf32>) {axis = 1 : i64} : tensor<4x128x128xf32>
  return %y : tensor<4x128x128xf32>
}

// Three tokens, and a batch known only at run time: the new destination of the
// norm is sized like the gather's.
// CHECK-LABEL: func.func @dynamic_batch
// CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<?x1576x768xf16>, %{{[^:, ]+}}: tensor<768xf16>, %{{[^:, ]+}}: tensor<3xi64>, %[[N:[^:, ]+]]: index)
// CHECK: %[[G:.*]] = hip.gather(%[[CTX]]) ins(%[[X]], %{{.*}} : tensor<?x1576x768xf16>, tensor<3xi64>) outs(%{{.*}} : tensor<?x3x768xf16>) {axis = 1 : i64} : tensor<?x3x768xf16>
// CHECK: %[[E:.*]] = tensor.empty(%[[N]]) : tensor<?x3x768xf16>
// CHECK: hip.layer_norm(%[[CTX]]) ins(%[[G]], %{{.*}} : tensor<?x3x768xf16>, tensor<768xf16>) outs(%[[E]] : tensor<?x3x768xf16>) : tensor<?x3x768xf16>
func.func @dynamic_batch(%ctx: !hip.context, %x: tensor<?x1576x768xf16>,
    %scale: tensor<768xf16>, %index: tensor<3xi64>, %batch: index)
    -> tensor<?x3x768xf16> {
  %e0 = tensor.empty(%batch) : tensor<?x1576x768xf16>
  %n = hip.layer_norm(%ctx) ins(%x, %scale : tensor<?x1576x768xf16>, tensor<768xf16>)
      outs(%e0 : tensor<?x1576x768xf16>) : tensor<?x1576x768xf16>
  %e1 = tensor.empty(%batch) : tensor<?x3x768xf16>
  %y = hip.gather(%ctx) ins(%n, %index : tensor<?x1576x768xf16>, tensor<3xi64>)
      outs(%e1 : tensor<?x3x768xf16>) {axis = 1 : i64} : tensor<?x3x768xf16>
  return %y : tensor<?x3x768xf16>
}

// KEEP: the gather is along the normalized axis, so it picks elements out of
// rows that were normalized as a whole.
// CHECK-LABEL: func.func @gather_along_normalized_axis
// CHECK: %[[NORM:.*]] = hip.layer_norm
// CHECK: hip.gather(%{{.*}}) ins(%[[NORM]],
func.func @gather_along_normalized_axis(%ctx: !hip.context,
    %x: tensor<8x197x768xf16>, %scale: tensor<768xf16>, %index: tensor<i64>)
    -> tensor<8x197xf16> {
  %e0 = tensor.empty() : tensor<8x197x768xf16>
  %n = hip.layer_norm(%ctx) ins(%x, %scale : tensor<8x197x768xf16>, tensor<768xf16>)
      outs(%e0 : tensor<8x197x768xf16>) : tensor<8x197x768xf16>
  %e1 = tensor.empty() : tensor<8x197xf16>
  %y = hip.gather(%ctx) ins(%n, %index : tensor<8x197x768xf16>, tensor<i64>)
      outs(%e1 : tensor<8x197xf16>) {axis = 2 : i64} : tensor<8x197xf16>
  return %y : tensor<8x197xf16>
}

// KEEP: the normalized tensor has another reader, so every row is needed.
// CHECK-LABEL: func.func @norm_has_another_reader
// CHECK: %[[NORM:.*]] = hip.layer_norm
// CHECK: %[[Y:.*]] = hip.gather(%{{.*}}) ins(%[[NORM]],
// CHECK: return %[[Y]], %[[NORM]]
func.func @norm_has_another_reader(%ctx: !hip.context,
    %x: tensor<8x197x768xf16>, %scale: tensor<768xf16>, %index: tensor<i64>)
    -> (tensor<8x768xf16>, tensor<8x197x768xf16>) {
  %e0 = tensor.empty() : tensor<8x197x768xf16>
  %n = hip.layer_norm(%ctx) ins(%x, %scale : tensor<8x197x768xf16>, tensor<768xf16>)
      outs(%e0 : tensor<8x197x768xf16>) : tensor<8x197x768xf16>
  %e1 = tensor.empty() : tensor<8x768xf16>
  %y = hip.gather(%ctx) ins(%n, %index : tensor<8x197x768xf16>, tensor<i64>)
      outs(%e1 : tensor<8x768xf16>) {axis = 1 : i64} : tensor<8x768xf16>
  return %y, %n : tensor<8x768xf16>, tensor<8x197x768xf16>
}

// KEEP: the scale has a value per token, so it does not broadcast the same
// onto the gathered rows.
// CHECK-LABEL: func.func @scale_per_token
// CHECK: %[[NORM:.*]] = hip.layer_norm
// CHECK: hip.gather(%{{.*}}) ins(%[[NORM]],
func.func @scale_per_token(%ctx: !hip.context, %x: tensor<8x197x768xf16>,
    %scale: tensor<197x768xf16>, %index: tensor<i64>) -> tensor<8x768xf16> {
  %e0 = tensor.empty() : tensor<8x197x768xf16>
  %n = hip.layer_norm(%ctx) ins(%x, %scale : tensor<8x197x768xf16>, tensor<197x768xf16>)
      outs(%e0 : tensor<8x197x768xf16>) : tensor<8x197x768xf16>
  %e1 = tensor.empty() : tensor<8x768xf16>
  %y = hip.gather(%ctx) ins(%n, %index : tensor<8x197x768xf16>, tensor<i64>)
      outs(%e1 : tensor<8x768xf16>) {axis = 1 : i64} : tensor<8x768xf16>
  return %y : tensor<8x768xf16>
}

// KEEP: the gather reads as many tokens as there are (a permutation, say), so
// the norm would not shrink.
// CHECK-LABEL: func.func @gather_reads_every_row
// CHECK: %[[NORM:.*]] = hip.layer_norm
// CHECK: hip.gather(%{{.*}}) ins(%[[NORM]],
func.func @gather_reads_every_row(%ctx: !hip.context, %x: tensor<8x4x768xf16>,
    %scale: tensor<768xf16>, %index: tensor<4xi64>) -> tensor<8x4x768xf16> {
  %e0 = tensor.empty() : tensor<8x4x768xf16>
  %n = hip.layer_norm(%ctx) ins(%x, %scale : tensor<8x4x768xf16>, tensor<768xf16>)
      outs(%e0 : tensor<8x4x768xf16>) : tensor<8x4x768xf16>
  %e1 = tensor.empty() : tensor<8x4x768xf16>
  %y = hip.gather(%ctx) ins(%n, %index : tensor<8x4x768xf16>, tensor<4xi64>)
      outs(%e1 : tensor<8x4x768xf16>) {axis = 1 : i64} : tensor<8x4x768xf16>
  return %y : tensor<8x4x768xf16>
}

// KEEP: the data is not a layer normalization.
// CHECK-LABEL: func.func @gather_of_sigmoid
// CHECK: %[[S:.*]] = hip.sigmoid
// CHECK: hip.gather(%{{.*}}) ins(%[[S]],
func.func @gather_of_sigmoid(%ctx: !hip.context, %x: tensor<8x197x768xf16>,
    %index: tensor<i64>) -> tensor<8x768xf16> {
  %e0 = tensor.empty() : tensor<8x197x768xf16>
  %n = hip.sigmoid(%ctx) ins(%x : tensor<8x197x768xf16>)
      outs(%e0 : tensor<8x197x768xf16>) : tensor<8x197x768xf16>
  %e1 = tensor.empty() : tensor<8x768xf16>
  %y = hip.gather(%ctx) ins(%n, %index : tensor<8x197x768xf16>, tensor<i64>)
      outs(%e1 : tensor<8x768xf16>) {axis = 1 : i64} : tensor<8x768xf16>
  return %y : tensor<8x768xf16>
}

// KEEP: the norm reads 2 * 197 * 768 elements, fewer than the 2^20 from which
// the rows left out cost more than the gather kernel the rewrite adds.
// CHECK-LABEL: func.func @small_norm
// CHECK: %[[N:.*]] = hip.layer_norm
// CHECK: hip.gather(%{{.*}}) ins(%[[N]],
func.func @small_norm(%ctx: !hip.context, %x: tensor<2x197x768xf16>,
    %scale: tensor<768xf16>, %index: tensor<i64>) -> tensor<2x768xf16> {
  %e0 = tensor.empty() : tensor<2x197x768xf16>
  %n = hip.layer_norm(%ctx) ins(%x, %scale : tensor<2x197x768xf16>, tensor<768xf16>)
      outs(%e0 : tensor<2x197x768xf16>) : tensor<2x197x768xf16>
  %e1 = tensor.empty() : tensor<2x768xf16>
  %y = hip.gather(%ctx) ins(%n, %index : tensor<2x197x768xf16>, tensor<i64>)
      outs(%e1 : tensor<2x768xf16>) {axis = 1 : i64} : tensor<2x768xf16>
  return %y : tensor<2x768xf16>
}

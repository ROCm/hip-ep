// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-fold-layer-norm --split-input-file %s | FileCheck %s

// The residual add's destination may be produced by a side-effecting op.
// The add folds into hip.skip_layer_norm, and that producer stays.
// CHECK-LABEL: func.func @residual_keeps_side_effecting_init
// CHECK: call @make_init_and_record
// CHECK-NOT: hip.add
// CHECK: hip.skip_layer_norm
func.func private @make_init_and_record() -> tensor<2x8xf32>
func.func @residual_keeps_side_effecting_init(%ctx: !hip.context,
                                              %x: tensor<2x8xf32>,
                                              %r: tensor<2x8xf32>,
                                              %g: tensor<8xf32>)
    -> tensor<2x8xf32> {
  %init = func.call @make_init_and_record() : () -> tensor<2x8xf32>
  %s = hip.add(%ctx) ins(%x, %r : tensor<2x8xf32>, tensor<2x8xf32>)
       outs(%init : tensor<2x8xf32>) -> tensor<2x8xf32>
  %e = tensor.empty() : tensor<2x8xf32>
  %y = hip.layer_norm(%ctx) ins(%s, %g : tensor<2x8xf32>, tensor<8xf32>)
       outs(%e : tensor<2x8xf32>)
       {axis = -1 : i64, epsilon = 9.99999974e-06 : f32, stash_type = 1 : i64}
       : tensor<2x8xf32>
  return %y : tensor<2x8xf32>
}

// -----

// The same for a destination in the primitive chain.
// CHECK-LABEL: func.func @chain_keeps_side_effecting_init
// CHECK: call @make_sub_init
// CHECK-NOT: hip.sub
// CHECK: hip.layer_norm
func.func private @make_sub_init() -> tensor<2x8xf32>
func.func @chain_keeps_side_effecting_init(%ctx: !hip.context,
                                           %x: tensor<2x8xf32>)
    -> tensor<2x8xf32> {
  %axes = arith.constant dense<-1> : tensor<1xi64>
  %eps = hip.constant {value = dense<9.99999974E-6> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<2x1xf32>
  %mean = hip.reduce_mean(%ctx) ins(%x, %axes : tensor<2x8xf32>, tensor<1xi64>)
          outs(%e0 : tensor<2x1xf32>) {reduced_axes = array<i64: 1>}
          : tensor<2x1xf32>
  %init = func.call @make_sub_init() : () -> tensor<2x8xf32>
  %d = hip.sub(%ctx) ins(%x, %mean : tensor<2x8xf32>, tensor<2x1xf32>)
       outs(%init : tensor<2x8xf32>) : tensor<2x8xf32>
  %e1 = tensor.empty() : tensor<2x8xf32>
  %sq = hip.mul(%ctx) ins(%d, %d : tensor<2x8xf32>, tensor<2x8xf32>)
        outs(%e1 : tensor<2x8xf32>) -> tensor<2x8xf32>
  %e2 = tensor.empty() : tensor<2x1xf32>
  %var = hip.reduce_mean(%ctx) ins(%sq, %axes : tensor<2x8xf32>, tensor<1xi64>)
         outs(%e2 : tensor<2x1xf32>) {reduced_axes = array<i64: 1>}
         : tensor<2x1xf32>
  %e3 = tensor.empty() : tensor<2x1xf32>
  %a = hip.add(%ctx) ins(%var, %eps : tensor<2x1xf32>, tensor<f32>)
       outs(%e3 : tensor<2x1xf32>) -> tensor<2x1xf32>
  %e4 = tensor.empty() : tensor<2x1xf32>
  %std = hip.sqrt(%ctx) ins(%a : tensor<2x1xf32>)
         outs(%e4 : tensor<2x1xf32>) : tensor<2x1xf32>
  %e5 = tensor.empty() : tensor<2x1xf32>
  %r = hip.reciprocal(%ctx) ins(%std : tensor<2x1xf32>)
       outs(%e5 : tensor<2x1xf32>) : tensor<2x1xf32>
  %e6 = tensor.empty() : tensor<2x8xf32>
  %n = hip.mul(%ctx) ins(%d, %r : tensor<2x8xf32>, tensor<2x1xf32>)
       outs(%e6 : tensor<2x8xf32>) -> tensor<2x8xf32>
  return %n : tensor<2x8xf32>
}

// -----

// The norm writes into the sum, which is also read later: the fused op gets
// a fresh output buffer, not its own sum result.
// CHECK-LABEL: func.func @norm_writes_into_sum
// CHECK: %[[R:.*]]:2 = hip.skip_layer_norm
// CHECK-SAME: round_sum
// CHECK: hip.mul(%{{.*}}) ins(%[[R]]#1,
// CHECK: return %[[R]]#0,
func.func @norm_writes_into_sum(%ctx: !hip.context, %x: tensor<2x8xf32>,
                                %r: tensor<2x8xf32>, %g: tensor<8xf32>)
    -> (tensor<2x8xf32>, tensor<2x8xf32>) {
  %e = tensor.empty() : tensor<2x8xf32>
  %s = hip.add(%ctx) ins(%x, %r : tensor<2x8xf32>, tensor<2x8xf32>)
       outs(%e : tensor<2x8xf32>) -> tensor<2x8xf32>
  %y = hip.layer_norm(%ctx) ins(%s, %g : tensor<2x8xf32>, tensor<8xf32>)
       outs(%s : tensor<2x8xf32>)
       {axis = -1 : i64, epsilon = 9.99999974e-06 : f32, stash_type = 1 : i64}
       : tensor<2x8xf32>
  %e2 = tensor.empty() : tensor<2x8xf32>
  %z = hip.mul(%ctx) ins(%s, %x : tensor<2x8xf32>, tensor<2x8xf32>)
       outs(%e2 : tensor<2x8xf32>) -> tensor<2x8xf32>
  return %y, %z : tensor<2x8xf32>, tensor<2x8xf32>
}

// -----

// The scale is viewed as [2, 1], so it scales rows of the [2, 2] norm, not
// channels: the norm folds and the multiply stays after it.
// CHECK-LABEL: func.func @scale_view_on_rows
// CHECK: hip.layer_norm
// CHECK: hip.mul(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<2x2xf32>, tensor<2x1xf32>)
func.func @scale_view_on_rows(%ctx: !hip.context, %x: tensor<2x2xf32>,
                              %g: tensor<2xf32>) -> tensor<2x2xf32> {
  %axes = arith.constant dense<-1> : tensor<1xi64>
  %eps = hip.constant {value = dense<9.99999974E-6> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<2x1xf32>
  %mean = hip.reduce_mean(%ctx) ins(%x, %axes : tensor<2x2xf32>, tensor<1xi64>)
          outs(%e0 : tensor<2x1xf32>) {reduced_axes = array<i64: 1>}
          : tensor<2x1xf32>
  %e1 = tensor.empty() : tensor<2x2xf32>
  %d = hip.sub(%ctx) ins(%x, %mean : tensor<2x2xf32>, tensor<2x1xf32>)
       outs(%e1 : tensor<2x2xf32>) : tensor<2x2xf32>
  %e2 = tensor.empty() : tensor<2x2xf32>
  %sq = hip.mul(%ctx) ins(%d, %d : tensor<2x2xf32>, tensor<2x2xf32>)
        outs(%e2 : tensor<2x2xf32>) -> tensor<2x2xf32>
  %e3 = tensor.empty() : tensor<2x1xf32>
  %var = hip.reduce_mean(%ctx) ins(%sq, %axes : tensor<2x2xf32>, tensor<1xi64>)
         outs(%e3 : tensor<2x1xf32>) {reduced_axes = array<i64: 1>}
         : tensor<2x1xf32>
  %e4 = tensor.empty() : tensor<2x1xf32>
  %a = hip.add(%ctx) ins(%var, %eps : tensor<2x1xf32>, tensor<f32>)
       outs(%e4 : tensor<2x1xf32>) -> tensor<2x1xf32>
  %e5 = tensor.empty() : tensor<2x1xf32>
  %std = hip.sqrt(%ctx) ins(%a : tensor<2x1xf32>)
         outs(%e5 : tensor<2x1xf32>) : tensor<2x1xf32>
  %e6 = tensor.empty() : tensor<2x2xf32>
  %n = hip.div(%ctx) ins(%d, %std : tensor<2x2xf32>, tensor<2x1xf32>)
       outs(%e6 : tensor<2x2xf32>) : tensor<2x2xf32>
  %gv = tensor.expand_shape %g [[0, 1]] output_shape [2, 1]
        : tensor<2xf32> into tensor<2x1xf32>
  %e7 = tensor.empty() : tensor<2x2xf32>
  %y = hip.mul(%ctx) ins(%n, %gv : tensor<2x2xf32>, tensor<2x1xf32>)
       outs(%e7 : tensor<2x2xf32>) -> tensor<2x2xf32>
  return %y : tensor<2x2xf32>
}

// -----

// x [1, 2, 2] is packed to [2, 2] but its [1, 2, 1] mean to [1, 2], so the
// packed Sub subtracts the row means by column. Not a LayerNorm.
// CHECK-LABEL: func.func @pack_groups_disagree
// CHECK-NOT: hip.layer_norm
// CHECK: return
func.func @pack_groups_disagree(%ctx: !hip.context, %x: tensor<1x2x2xf32>)
    -> tensor<1x2x2xf32> {
  %axes = arith.constant dense<-1> : tensor<1xi64>
  %eps = hip.constant {value = dense<9.99999974E-6> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<1x2x1xf32>
  %mean = hip.reduce_mean(%ctx) ins(%x, %axes : tensor<1x2x2xf32>, tensor<1xi64>)
          outs(%e0 : tensor<1x2x1xf32>) {reduced_axes = array<i64: 2>}
          : tensor<1x2x1xf32>
  %xp = tensor.collapse_shape %x [[0, 1], [2]]
        : tensor<1x2x2xf32> into tensor<2x2xf32>
  %mp = tensor.collapse_shape %mean [[0], [1, 2]]
        : tensor<1x2x1xf32> into tensor<1x2xf32>
  %e1 = tensor.empty() : tensor<2x2xf32>
  %dp = hip.sub(%ctx) ins(%xp, %mp : tensor<2x2xf32>, tensor<1x2xf32>)
        outs(%e1 : tensor<2x2xf32>) : tensor<2x2xf32>
  %d = tensor.expand_shape %dp [[0, 1], [2]] output_shape [1, 2, 2]
       : tensor<2x2xf32> into tensor<1x2x2xf32>
  %e2 = tensor.empty() : tensor<1x2x2xf32>
  %sq = hip.mul(%ctx) ins(%d, %d : tensor<1x2x2xf32>, tensor<1x2x2xf32>)
        outs(%e2 : tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
  %e3 = tensor.empty() : tensor<1x2x1xf32>
  %var = hip.reduce_mean(%ctx) ins(%sq, %axes : tensor<1x2x2xf32>, tensor<1xi64>)
         outs(%e3 : tensor<1x2x1xf32>) {reduced_axes = array<i64: 2>}
         : tensor<1x2x1xf32>
  %e4 = tensor.empty() : tensor<1x2x1xf32>
  %a = hip.add(%ctx) ins(%var, %eps : tensor<1x2x1xf32>, tensor<f32>)
       outs(%e4 : tensor<1x2x1xf32>) -> tensor<1x2x1xf32>
  %e5 = tensor.empty() : tensor<1x2x1xf32>
  %std = hip.sqrt(%ctx) ins(%a : tensor<1x2x1xf32>)
         outs(%e5 : tensor<1x2x1xf32>) : tensor<1x2x1xf32>
  %e6 = tensor.empty() : tensor<1x2x2xf32>
  %n = hip.div(%ctx) ins(%d, %std : tensor<1x2x2xf32>, tensor<1x2x1xf32>)
       outs(%e6 : tensor<1x2x2xf32>) : tensor<1x2x2xf32>
  return %n : tensor<1x2x2xf32>
}

// -----

// The pack restores [B, S, 4, 5, 8] as [S, B, 4, 5, 8]. Both are
// tensor<?x?x4x5x8xf32>, but a norm sized from x would change the result
// shape when B and S differ.
// CHECK-LABEL: func.func @pack_restore_swaps_dynamic_extents
// CHECK-NOT: hip.layer_norm
// CHECK: return
func.func @pack_restore_swaps_dynamic_extents(%ctx: !hip.context,
                                              %x: tensor<?x?x4x5x8xf32>)
    -> tensor<?x?x4x5x8xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %b = tensor.dim %x, %c0 : tensor<?x?x4x5x8xf32>
  %s = tensor.dim %x, %c1 : tensor<?x?x4x5x8xf32>
  %axes = arith.constant dense<-1> : tensor<1xi64>
  %eps = hip.constant {value = dense<9.99999974E-6> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty(%b, %s) : tensor<?x?x4x5x1xf32>
  %mean = hip.reduce_mean(%ctx) ins(%x, %axes : tensor<?x?x4x5x8xf32>, tensor<1xi64>)
          outs(%e0 : tensor<?x?x4x5x1xf32>) {reduced_axes = array<i64: 4>}
          : tensor<?x?x4x5x1xf32>
  %e1 = tensor.empty(%b, %s) : tensor<?x?x4x5x8xf32>
  %d = hip.sub(%ctx) ins(%x, %mean : tensor<?x?x4x5x8xf32>, tensor<?x?x4x5x1xf32>)
       outs(%e1 : tensor<?x?x4x5x8xf32>) : tensor<?x?x4x5x8xf32>
  %e2 = tensor.empty(%b, %s) : tensor<?x?x4x5x8xf32>
  %sq = hip.mul(%ctx) ins(%d, %d : tensor<?x?x4x5x8xf32>, tensor<?x?x4x5x8xf32>)
        outs(%e2 : tensor<?x?x4x5x8xf32>) -> tensor<?x?x4x5x8xf32>
  %e3 = tensor.empty(%b, %s) : tensor<?x?x4x5x1xf32>
  %var = hip.reduce_mean(%ctx) ins(%sq, %axes : tensor<?x?x4x5x8xf32>, tensor<1xi64>)
         outs(%e3 : tensor<?x?x4x5x1xf32>) {reduced_axes = array<i64: 4>}
         : tensor<?x?x4x5x1xf32>
  %e4 = tensor.empty(%b, %s) : tensor<?x?x4x5x1xf32>
  %a = hip.add(%ctx) ins(%var, %eps : tensor<?x?x4x5x1xf32>, tensor<f32>)
       outs(%e4 : tensor<?x?x4x5x1xf32>) -> tensor<?x?x4x5x1xf32>
  %e5 = tensor.empty(%b, %s) : tensor<?x?x4x5x1xf32>
  %std = hip.sqrt(%ctx) ins(%a : tensor<?x?x4x5x1xf32>)
         outs(%e5 : tensor<?x?x4x5x1xf32>) : tensor<?x?x4x5x1xf32>
  %dp = tensor.collapse_shape %d [[0, 1], [2], [3], [4]]
        : tensor<?x?x4x5x8xf32> into tensor<?x4x5x8xf32>
  %sp = tensor.collapse_shape %std [[0, 1], [2], [3], [4]]
        : tensor<?x?x4x5x1xf32> into tensor<?x4x5x1xf32>
  %bs = arith.muli %b, %s : index
  %e6 = tensor.empty(%bs) : tensor<?x4x5x8xf32>
  %np = hip.div(%ctx) ins(%dp, %sp : tensor<?x4x5x8xf32>, tensor<?x4x5x1xf32>)
        outs(%e6 : tensor<?x4x5x8xf32>) : tensor<?x4x5x8xf32>
  %n = tensor.expand_shape %np [[0, 1], [2], [3], [4]] output_shape [%s, %b, 4, 5, 8]
       : tensor<?x4x5x8xf32> into tensor<?x?x4x5x8xf32>
  return %n : tensor<?x?x4x5x8xf32>
}

// -----

// A residual Add packed for rank > 4 whose restore regroups the dynamic
// extents ([B, S] restored as [S, B]) is not an lhs-shaped sum: no fold.
// CHECK-LABEL: func.func @residual_pack_restore_swaps_dynamic_extents
// CHECK-NOT: hip.skip_layer_norm
// CHECK: hip.layer_norm
func.func @residual_pack_restore_swaps_dynamic_extents(
    %ctx: !hip.context, %x: tensor<?x?x4x5x8xf32>, %g: tensor<8xf32>)
    -> tensor<?x?x4x5x8xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %b = tensor.dim %x, %c0 : tensor<?x?x4x5x8xf32>
  %s = tensor.dim %x, %c1 : tensor<?x?x4x5x8xf32>
  %xp = tensor.collapse_shape %x [[0, 1], [2], [3], [4]]
        : tensor<?x?x4x5x8xf32> into tensor<?x4x5x8xf32>
  %bs = arith.muli %b, %s : index
  %e0 = tensor.empty(%bs) : tensor<?x4x5x8xf32>
  %sp = hip.add(%ctx) ins(%xp, %xp : tensor<?x4x5x8xf32>, tensor<?x4x5x8xf32>)
        outs(%e0 : tensor<?x4x5x8xf32>) -> tensor<?x4x5x8xf32>
  %sum = tensor.expand_shape %sp [[0, 1], [2], [3], [4]] output_shape [%s, %b, 4, 5, 8]
         : tensor<?x4x5x8xf32> into tensor<?x?x4x5x8xf32>
  %e1 = tensor.empty(%s, %b) : tensor<?x?x4x5x8xf32>
  %y = hip.layer_norm(%ctx) ins(%sum, %g : tensor<?x?x4x5x8xf32>, tensor<8xf32>)
       outs(%e1 : tensor<?x?x4x5x8xf32>)
       {axis = -1 : i64, epsilon = 9.99999974e-06 : f32, stash_type = 1 : i64}
       : tensor<?x?x4x5x8xf32>
  return %y : tensor<?x?x4x5x8xf32>
}

// -----

// The same packed residual Add restored to its own extents folds.
// CHECK-LABEL: func.func @residual_pack_restore_keeps_dynamic_extents
// CHECK-NOT: hip.add
// CHECK: hip.skip_layer_norm
func.func @residual_pack_restore_keeps_dynamic_extents(
    %ctx: !hip.context, %x: tensor<?x?x4x5x8xf32>, %g: tensor<8xf32>)
    -> tensor<?x?x4x5x8xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %b = tensor.dim %x, %c0 : tensor<?x?x4x5x8xf32>
  %s = tensor.dim %x, %c1 : tensor<?x?x4x5x8xf32>
  %xp = tensor.collapse_shape %x [[0, 1], [2], [3], [4]]
        : tensor<?x?x4x5x8xf32> into tensor<?x4x5x8xf32>
  %bs = arith.muli %b, %s : index
  %e0 = tensor.empty(%bs) : tensor<?x4x5x8xf32>
  %sp = hip.add(%ctx) ins(%xp, %xp : tensor<?x4x5x8xf32>, tensor<?x4x5x8xf32>)
        outs(%e0 : tensor<?x4x5x8xf32>) -> tensor<?x4x5x8xf32>
  %sum = tensor.expand_shape %sp [[0, 1], [2], [3], [4]] output_shape [%b, %s, 4, 5, 8]
         : tensor<?x4x5x8xf32> into tensor<?x?x4x5x8xf32>
  %e1 = tensor.empty(%b, %s) : tensor<?x?x4x5x8xf32>
  %y = hip.layer_norm(%ctx) ins(%sum, %g : tensor<?x?x4x5x8xf32>, tensor<8xf32>)
       outs(%e1 : tensor<?x?x4x5x8xf32>)
       {axis = -1 : i64, epsilon = 9.99999974e-06 : f32, stash_type = 1 : i64}
       : tensor<?x?x4x5x8xf32>
  return %y : tensor<?x?x4x5x8xf32>
}

// -----

// A mixed-precision LayerNorm that widens (x - mean) from f16 to f64 for
// variance and division and narrows back to f16 before the affine tail folds
// into a single hip.layer_norm.
// CHECK-LABEL: func.func @widened_f16_via_f64_layer_norm
// CHECK-NOT: hip.cast
// CHECK-NOT: hip.reduce_mean
// CHECK-NOT: hip.div
// CHECK: hip.layer_norm(%arg0) ins(%arg1, %arg2, %arg3 : tensor<1x4x8xf16>, tensor<8xf16>, tensor<8xf16>)
func.func @widened_f16_via_f64_layer_norm(
    %ctx: !hip.context, %x: tensor<1x4x8xf16>, %g: tensor<8xf16>,
    %b: tensor<8xf16>) -> tensor<1x4x8xf16> {
  %axes = arith.constant dense<-1> : tensor<1xi64>
  %eps = arith.constant dense<1.0e-5> : tensor<f64>
  %e0 = tensor.empty() : tensor<1x4x1xf16>
  %mean = hip.reduce_mean(%ctx) ins(%x, %axes : tensor<1x4x8xf16>, tensor<1xi64>)
          outs(%e0 : tensor<1x4x1xf16>) {keepdims = 1 : i64, reduced_axes = array<i64: -1>}
          : tensor<1x4x1xf16>
  %e1 = tensor.empty() : tensor<1x4x8xf16>
  %d = hip.sub(%ctx) ins(%x, %mean : tensor<1x4x8xf16>, tensor<1x4x1xf16>)
       outs(%e1 : tensor<1x4x8xf16>) : tensor<1x4x8xf16>
  %e2 = tensor.empty() : tensor<1x4x8xf64>
  %d64 = hip.cast(%ctx) ins(%d : tensor<1x4x8xf16>) outs(%e2 : tensor<1x4x8xf64>)
         {to = 11 : i64} : tensor<1x4x8xf64>
  %e3 = tensor.empty() : tensor<1x4x8xf64>
  %sq = hip.pow(%ctx) ins(%d64 : tensor<1x4x8xf64>) outs(%e3 : tensor<1x4x8xf64>)
        {exponent = 2.0 : f64} : tensor<1x4x8xf64>
  %e4 = tensor.empty() : tensor<1x4x1xf64>
  %var = hip.reduce_mean(%ctx) ins(%sq, %axes : tensor<1x4x8xf64>, tensor<1xi64>)
         outs(%e4 : tensor<1x4x1xf64>) {keepdims = 1 : i64, reduced_axes = array<i64: -1>}
         : tensor<1x4x1xf64>
  %e5 = tensor.empty() : tensor<1x4x1xf64>
  %a = hip.add(%ctx) ins(%var, %eps : tensor<1x4x1xf64>, tensor<f64>)
       outs(%e5 : tensor<1x4x1xf64>) -> tensor<1x4x1xf64>
  %e6 = tensor.empty() : tensor<1x4x1xf64>
  %std = hip.sqrt(%ctx) ins(%a : tensor<1x4x1xf64>) outs(%e6 : tensor<1x4x1xf64>)
         : tensor<1x4x1xf64>
  %e7 = tensor.empty() : tensor<1x4x8xf64>
  %n64 = hip.div(%ctx) ins(%d64, %std : tensor<1x4x8xf64>, tensor<1x4x1xf64>)
         outs(%e7 : tensor<1x4x8xf64>) : tensor<1x4x8xf64>
  %e8 = tensor.empty() : tensor<1x4x8xf16>
  %n = hip.cast(%ctx) ins(%n64 : tensor<1x4x8xf64>) outs(%e8 : tensor<1x4x8xf16>)
       {to = 10 : i64} : tensor<1x4x8xf16>
  %e9 = tensor.empty() : tensor<1x4x8xf16>
  %m = hip.mul(%ctx) ins(%n, %g : tensor<1x4x8xf16>, tensor<8xf16>)
       outs(%e9 : tensor<1x4x8xf16>) -> tensor<1x4x8xf16>
  %e10 = tensor.empty() : tensor<1x4x8xf16>
  %y = hip.add(%ctx) ins(%m, %b : tensor<1x4x8xf16>, tensor<8xf16>)
       outs(%e10 : tensor<1x4x8xf16>) -> tensor<1x4x8xf16>
  return %y : tensor<1x4x8xf16>
}

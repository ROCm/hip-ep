// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip-fold-layer-norm folds a same-shape hip.add feeding a hip.rms_norm into
// hip.skip_rms_norm {round_sum}: the separate add rounded its sum to the
// element type, so the fused norm must normalize the rounded sum. It also
// folds rms_norm(x) * swish(z) with a plain f32 SiLU into
// hip.gated_rms_norm {silu}.

// RUN: hip-mlir-opt --hip-fold-layer-norm --split-input-file %s | FileCheck %s

// CHECK-LABEL: func.func @residual_rms
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[A:.*]]: tensor<4x1024xf16>, %[[B:.*]]: tensor<4x1024xf16>, %[[S:.*]]: tensor<1024xf16>)
// CHECK-NOT: hip.add
// CHECK: %[[N:.*]] = hip.skip_rms_norm(%[[CTX]]) ins(%[[A]], %[[B]], %[[S]] :
// CHECK-SAME: round_sum
// CHECK-NOT: hip.rms_norm
// CHECK: return %[[N]]
func.func @residual_rms(%ctx: !hip.context, %a: tensor<4x1024xf16>,
                        %b: tensor<4x1024xf16>, %s: tensor<1024xf16>)
    -> tensor<4x1024xf16> {
  %e0 = tensor.empty() : tensor<4x1024xf16>
  %sum = hip.add(%ctx) ins(%a, %b : tensor<4x1024xf16>, tensor<4x1024xf16>)
         outs(%e0 : tensor<4x1024xf16>) -> tensor<4x1024xf16>
  %e1 = tensor.empty() : tensor<4x1024xf16>
  %n = hip.rms_norm(%ctx) ins(%sum, %s : tensor<4x1024xf16>, tensor<1024xf16>)
       outs(%e1 : tensor<4x1024xf16>)
       {axis = -1 : i64, epsilon = 1.0e-6 : f32, stash_type = 1 : i64}
       : tensor<4x1024xf16>
  return %n : tensor<4x1024xf16>
}

// -----

// The sum feeds the next residual, so the fused norm also writes it.
// CHECK-LABEL: func.func @residual_rms_sum_reused
// CHECK-NOT: hip.add
// CHECK: %[[N:.*]]:2 = hip.skip_rms_norm
// CHECK-SAME: round_sum
// CHECK: return %[[N]]#0, %[[N]]#1
func.func @residual_rms_sum_reused(%ctx: !hip.context, %a: tensor<1x1x1024xf16>,
                                   %b: tensor<1x1x1024xf16>,
                                   %s: tensor<1024xf32>)
    -> (tensor<1x1x1024xf16>, tensor<1x1x1024xf16>) {
  %e0 = tensor.empty() : tensor<1x1x1024xf16>
  %sum = hip.add(%ctx) ins(%a, %b : tensor<1x1x1024xf16>, tensor<1x1x1024xf16>)
         outs(%e0 : tensor<1x1x1024xf16>) -> tensor<1x1x1024xf16>
  %e1 = tensor.empty() : tensor<1x1x1024xf16>
  %n = hip.rms_norm(%ctx) ins(%sum, %s : tensor<1x1x1024xf16>, tensor<1024xf32>)
       outs(%e1 : tensor<1x1x1024xf16>)
       {axis = -1 : i64, epsilon = 1.0e-6 : f32, stash_type = 1 : i64}
       : tensor<1x1x1024xf16>
  return %n, %sum : tensor<1x1x1024xf16>, tensor<1x1x1024xf16>
}

// -----

// A broadcasting add is not a residual.
// CHECK-LABEL: func.func @residual_broadcast_kept
// CHECK: hip.add
// CHECK: hip.rms_norm
// CHECK-NOT: hip.skip_rms_norm
func.func @residual_broadcast_kept(%ctx: !hip.context, %a: tensor<4x1024xf16>,
                                   %b: tensor<1x1024xf16>, %s: tensor<1024xf16>)
    -> tensor<4x1024xf16> {
  %e0 = tensor.empty() : tensor<4x1024xf16>
  %sum = hip.add(%ctx) ins(%a, %b : tensor<4x1024xf16>, tensor<1x1024xf16>)
         outs(%e0 : tensor<4x1024xf16>) -> tensor<4x1024xf16>
  %e1 = tensor.empty() : tensor<4x1024xf16>
  %n = hip.rms_norm(%ctx) ins(%sum, %s : tensor<4x1024xf16>, tensor<1024xf16>)
       outs(%e1 : tensor<4x1024xf16>)
       {axis = -1 : i64, epsilon = 1.0e-6 : f32, stash_type = 1 : i64}
       : tensor<4x1024xf16>
  return %n : tensor<4x1024xf16>
}

// -----

// CHECK-LABEL: func.func @gated_silu
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<16x128xf32>, %[[Z:.*]]: tensor<16x128xf32>, %[[S:.*]]: tensor<128xf32>)
// CHECK-NOT: hip.swish
// CHECK: %[[G:.*]] = hip.gated_rms_norm(%[[CTX]]) ins(%[[X]], %[[S]], %[[Z]] :
// CHECK-SAME: activation = "silu"
// CHECK-NOT: hip.mul
// CHECK: return %[[G]]
func.func @gated_silu(%ctx: !hip.context, %x: tensor<16x128xf32>,
                      %z: tensor<16x128xf32>, %s: tensor<128xf32>)
    -> tensor<16x128xf32> {
  %e0 = tensor.empty() : tensor<16x128xf32>
  %n = hip.rms_norm(%ctx) ins(%x, %s : tensor<16x128xf32>, tensor<128xf32>)
       outs(%e0 : tensor<16x128xf32>)
       {axis = -1 : i64, epsilon = 1.0e-6 : f32, stash_type = 1 : i64}
       : tensor<16x128xf32>
  %e1 = tensor.empty() : tensor<16x128xf32>
  %g = hip.swish(%ctx) ins(%z : tensor<16x128xf32>)
       outs(%e1 : tensor<16x128xf32>) : tensor<16x128xf32>
  %e2 = tensor.empty() : tensor<16x128xf32>
  %y = hip.mul(%ctx) ins(%g, %n : tensor<16x128xf32>, tensor<16x128xf32>)
       outs(%e2 : tensor<16x128xf32>) -> tensor<16x128xf32>
  return %y : tensor<16x128xf32>
}

// -----

// The norm and the swish write into one tensor.empty. It dies with the second
// producer and must be erased once.
// CHECK-LABEL: func.func @gated_shared_init
// CHECK-NOT: hip.swish
// CHECK-NOT: tensor.empty() : tensor<16x128xf32>{{$}}
// CHECK: hip.gated_rms_norm
// CHECK-NOT: hip.mul
func.func @gated_shared_init(%ctx: !hip.context, %x: tensor<16x128xf32>,
                             %z: tensor<16x128xf32>, %s: tensor<128xf32>,
                             %e2: tensor<16x128xf32>) -> tensor<16x128xf32> {
  %e0 = tensor.empty() : tensor<16x128xf32>
  %n = hip.rms_norm(%ctx) ins(%x, %s : tensor<16x128xf32>, tensor<128xf32>)
       outs(%e0 : tensor<16x128xf32>)
       {axis = -1 : i64, epsilon = 1.0e-6 : f32, stash_type = 1 : i64}
       : tensor<16x128xf32>
  %g = hip.swish(%ctx) ins(%z : tensor<16x128xf32>)
       outs(%e0 : tensor<16x128xf32>) : tensor<16x128xf32>
  %y = hip.mul(%ctx) ins(%g, %n : tensor<16x128xf32>, tensor<16x128xf32>)
       outs(%e2 : tensor<16x128xf32>) -> tensor<16x128xf32>
  return %y : tensor<16x128xf32>
}

// -----

// A scaled swish is not SiLU.
// CHECK-LABEL: func.func @gated_alpha_kept
// CHECK-NOT: hip.gated_rms_norm
// CHECK: hip.swish
func.func @gated_alpha_kept(%ctx: !hip.context, %x: tensor<16x128xf32>,
                            %z: tensor<16x128xf32>, %s: tensor<128xf32>)
    -> tensor<16x128xf32> {
  %e0 = tensor.empty() : tensor<16x128xf32>
  %n = hip.rms_norm(%ctx) ins(%x, %s : tensor<16x128xf32>, tensor<128xf32>)
       outs(%e0 : tensor<16x128xf32>)
       {axis = -1 : i64, epsilon = 1.0e-6 : f32, stash_type = 1 : i64}
       : tensor<16x128xf32>
  %e1 = tensor.empty() : tensor<16x128xf32>
  %g = hip.swish(%ctx) ins(%z : tensor<16x128xf32>)
       outs(%e1 : tensor<16x128xf32>) {alpha = 1.702 : f64} : tensor<16x128xf32>
  %e2 = tensor.empty() : tensor<16x128xf32>
  %y = hip.mul(%ctx) ins(%n, %g : tensor<16x128xf32>, tensor<16x128xf32>)
       outs(%e2 : tensor<16x128xf32>) -> tensor<16x128xf32>
  return %y : tensor<16x128xf32>
}

// -----

// The gate is read with the norm input's rows, so a gate that may broadcast
// along them keeps the separate ops.
// CHECK-LABEL: func.func @gated_broadcast_kept
// CHECK-NOT: hip.gated_rms_norm
// CHECK: hip.mul
func.func @gated_broadcast_kept(%ctx: !hip.context, %x: tensor<16x128xf32>,
                                %z: tensor<1x128xf32>, %s: tensor<128xf32>)
    -> tensor<16x128xf32> {
  %e0 = tensor.empty() : tensor<16x128xf32>
  %n = hip.rms_norm(%ctx) ins(%x, %s : tensor<16x128xf32>, tensor<128xf32>)
       outs(%e0 : tensor<16x128xf32>)
       {axis = -1 : i64, epsilon = 1.0e-6 : f32, stash_type = 1 : i64}
       : tensor<16x128xf32>
  %e1 = tensor.empty() : tensor<1x128xf32>
  %g = hip.swish(%ctx) ins(%z : tensor<1x128xf32>)
       outs(%e1 : tensor<1x128xf32>) : tensor<1x128xf32>
  %e2 = tensor.empty() : tensor<16x128xf32>
  %y = hip.mul(%ctx) ins(%n, %g : tensor<16x128xf32>, tensor<1x128xf32>)
       outs(%e2 : tensor<16x128xf32>) -> tensor<16x128xf32>
  return %y : tensor<16x128xf32>
}

// -----

// The residual is a projection of the same activation, so the prover shows
// the dynamic row counts agree and the add cannot broadcast.
// CHECK-LABEL: func.func @residual_dynamic_proven
// CHECK-NOT: hip.add
// CHECK: hip.skip_rms_norm
func.func @residual_dynamic_proven(%ctx: !hip.context, %a: tensor<?x1024xf16>,
                                   %w: tensor<1024x1024xf16>,
                                   %s: tensor<1024xf16>) -> tensor<?x1024xf16> {
  %c0 = arith.constant 0 : index
  %d = tensor.dim %a, %c0 : tensor<?x1024xf16>
  %e = tensor.empty(%d) : tensor<?x1024xf16>
  %p = hip.matmul(%ctx) ins(%a, %w : tensor<?x1024xf16>, tensor<1024x1024xf16>)
       outs(%e : tensor<?x1024xf16>) : tensor<?x1024xf16>
  %e0 = tensor.empty(%d) : tensor<?x1024xf16>
  %sum = hip.add(%ctx) ins(%a, %p : tensor<?x1024xf16>, tensor<?x1024xf16>)
         outs(%e0 : tensor<?x1024xf16>) -> tensor<?x1024xf16>
  %e1 = tensor.empty(%d) : tensor<?x1024xf16>
  %n = hip.rms_norm(%ctx) ins(%sum, %s : tensor<?x1024xf16>, tensor<1024xf16>)
       outs(%e1 : tensor<?x1024xf16>)
       {axis = -1 : i64, epsilon = 1.0e-6 : f32, stash_type = 1 : i64}
       : tensor<?x1024xf16>
  return %n : tensor<?x1024xf16>
}

// -----

// Two unrelated dynamic inputs may differ in rows (one may be 1), so the add
// stays.
// CHECK-LABEL: func.func @residual_dynamic_unproven
// CHECK: hip.add
// CHECK-NOT: hip.skip_rms_norm
func.func @residual_dynamic_unproven(%ctx: !hip.context, %a: tensor<?x1024xf16>,
                                     %b: tensor<?x1024xf16>,
                                     %s: tensor<1024xf16>) -> tensor<?x1024xf16> {
  %c0 = arith.constant 0 : index
  %d = tensor.dim %a, %c0 : tensor<?x1024xf16>
  %e0 = tensor.empty(%d) : tensor<?x1024xf16>
  %sum = hip.add(%ctx) ins(%a, %b : tensor<?x1024xf16>, tensor<?x1024xf16>)
         outs(%e0 : tensor<?x1024xf16>) -> tensor<?x1024xf16>
  %e1 = tensor.empty(%d) : tensor<?x1024xf16>
  %n = hip.rms_norm(%ctx) ins(%sum, %s : tensor<?x1024xf16>, tensor<1024xf16>)
       outs(%e1 : tensor<?x1024xf16>)
       {axis = -1 : i64, epsilon = 1.0e-6 : f32, stash_type = 1 : i64}
       : tensor<?x1024xf16>
  return %n : tensor<?x1024xf16>
}

// -----

// Row counts 3 and 4 are distinct constants other than 0 and 1, so the add
// could only fail at runtime and the fused op never sees a broadcast.
// CHECK-LABEL: func.func @residual_const_extents_cannot_broadcast
// CHECK-NOT: hip.add
// CHECK: hip.skip_rms_norm
func.func @residual_const_extents_cannot_broadcast(%ctx: !hip.context,
    %s: tensor<1024xf16>) -> tensor<?x1024xf16> {
  %c3 = arith.constant 3 : index
  %c4 = arith.constant 4 : index
  %a = tensor.empty(%c3) : tensor<?x1024xf16>
  %b = tensor.empty(%c4) : tensor<?x1024xf16>
  %e0 = tensor.empty(%c4) : tensor<?x1024xf16>
  %sum = hip.add(%ctx) ins(%a, %b : tensor<?x1024xf16>, tensor<?x1024xf16>)
         outs(%e0 : tensor<?x1024xf16>) -> tensor<?x1024xf16>
  %e1 = tensor.empty(%c4) : tensor<?x1024xf16>
  %n = hip.rms_norm(%ctx) ins(%sum, %s : tensor<?x1024xf16>, tensor<1024xf16>)
       outs(%e1 : tensor<?x1024xf16>)
       {axis = -1 : i64, epsilon = 1.0e-6 : f32, stash_type = 1 : i64}
       : tensor<?x1024xf16>
  return %n : tensor<?x1024xf16>
}

// -----

// An operand with a 0 extent is not a broadcast error: the runtime's
// elementwise path treats the empty operand as an identity, so the add stays.
// CHECK-LABEL: func.func @residual_zero_extent_kept
// CHECK: hip.add
// CHECK-NOT: hip.skip_rms_norm
func.func @residual_zero_extent_kept(%ctx: !hip.context,
    %s: tensor<1024xf16>) -> tensor<?x1024xf16> {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %a = tensor.empty(%c0) : tensor<?x1024xf16>
  %b = tensor.empty(%c4) : tensor<?x1024xf16>
  %e0 = tensor.empty(%c4) : tensor<?x1024xf16>
  %sum = hip.add(%ctx) ins(%a, %b : tensor<?x1024xf16>, tensor<?x1024xf16>)
         outs(%e0 : tensor<?x1024xf16>) -> tensor<?x1024xf16>
  %e1 = tensor.empty(%c4) : tensor<?x1024xf16>
  %n = hip.rms_norm(%ctx) ins(%sum, %s : tensor<?x1024xf16>, tensor<1024xf16>)
       outs(%e1 : tensor<?x1024xf16>)
       {axis = -1 : i64, epsilon = 1.0e-6 : f32, stash_type = 1 : i64}
       : tensor<?x1024xf16>
  return %n : tensor<?x1024xf16>
}

// -----

// Neither fused kernel has a round_steps form, so both neighbours stay.
// CHECK-LABEL: func.func @round_steps_kept
// CHECK: hip.add
// CHECK: hip.rms_norm
// CHECK-SAME: round_steps
// CHECK: hip.swish
// CHECK: hip.mul
func.func @round_steps_kept(%ctx: !hip.context, %a: tensor<16x128xf32>,
                            %b: tensor<16x128xf32>, %z: tensor<16x128xf32>,
                            %s: tensor<128xf32>) -> tensor<16x128xf32> {
  %e = tensor.empty() : tensor<16x128xf32>
  %sum = hip.add(%ctx) ins(%a, %b : tensor<16x128xf32>, tensor<16x128xf32>)
         outs(%e : tensor<16x128xf32>) -> tensor<16x128xf32>
  %n = hip.rms_norm(%ctx) ins(%sum, %s : tensor<16x128xf32>, tensor<128xf32>)
       outs(%e : tensor<16x128xf32>)
       {axis = -1 : i64, epsilon = 1.0e-6 : f32, round_steps, stash_type = 1 : i64}
       : tensor<16x128xf32>
  %g = hip.swish(%ctx) ins(%z : tensor<16x128xf32>)
       outs(%e : tensor<16x128xf32>) : tensor<16x128xf32>
  %y = hip.mul(%ctx) ins(%n, %g : tensor<16x128xf32>, tensor<16x128xf32>)
       outs(%e : tensor<16x128xf32>) -> tensor<16x128xf32>
  return %y : tensor<16x128xf32>
}

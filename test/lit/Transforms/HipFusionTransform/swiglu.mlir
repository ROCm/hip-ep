// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// Gated-MLP decoders lower SwiGLU to three primitive HIP ops:
//
//   s = hip.sigmoid(gate); a = hip.mul(gate, s); y = hip.mul(a, up)
//
// hip-fusion-transform collapses that into one hip.swiglu. Both multiplies
// are commutative, so every operand ordering has to match, and the
// temporaries must be single-use or the fusion would change what the graph
// computes.

// CHECK-LABEL: func.func @swiglu_canonical
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[GATE:.*]]: tensor<8x16xf16>, %[[UP:.*]]: tensor<8x16xf16>)
// CHECK-NOT: hip.sigmoid
// CHECK-NOT: hip.mul
// CHECK: hip.swiglu(%[[CTX]]) ins(%[[GATE]], %[[UP]] : tensor<8x16xf16>, tensor<8x16xf16>)
// CHECK-SAME: outs(%{{.*}} : tensor<8x16xf16>) : tensor<8x16xf16>
func.func @swiglu_canonical(%ctx: !hip.context, %gate: tensor<8x16xf16>,
                            %up: tensor<8x16xf16>) -> tensor<8x16xf16> {
  %e0 = tensor.empty() : tensor<8x16xf16>
  %s = hip.sigmoid(%ctx) ins(%gate : tensor<8x16xf16>)
       outs(%e0 : tensor<8x16xf16>) : tensor<8x16xf16>
  %e1 = tensor.empty() : tensor<8x16xf16>
  %a = hip.mul(%ctx) ins(%gate, %s : tensor<8x16xf16>, tensor<8x16xf16>)
       outs(%e1 : tensor<8x16xf16>) -> tensor<8x16xf16>
  %e2 = tensor.empty() : tensor<8x16xf16>
  %y = hip.mul(%ctx) ins(%a, %up : tensor<8x16xf16>, tensor<8x16xf16>)
       outs(%e2 : tensor<8x16xf16>) -> tensor<8x16xf16>
  return %y : tensor<8x16xf16>
}

// -----

// One tensor.empty feeds both the sigmoid and the inner multiply. It becomes
// dead after the fusion and must be erased exactly once.
// CHECK-LABEL: func.func @swiglu_shared_init
// CHECK: tensor.empty
// CHECK-NOT: tensor.empty
// CHECK-NOT: hip.sigmoid
// CHECK-NOT: hip.mul
// CHECK: hip.swiglu
func.func @swiglu_shared_init(%ctx: !hip.context, %gate: tensor<8x16xf16>,
                              %up: tensor<8x16xf16>) -> tensor<8x16xf16> {
  %e0 = tensor.empty() : tensor<8x16xf16>
  %s = hip.sigmoid(%ctx) ins(%gate : tensor<8x16xf16>)
       outs(%e0 : tensor<8x16xf16>) : tensor<8x16xf16>
  %a = hip.mul(%ctx) ins(%gate, %s : tensor<8x16xf16>, tensor<8x16xf16>)
       outs(%e0 : tensor<8x16xf16>) -> tensor<8x16xf16>
  %e2 = tensor.empty() : tensor<8x16xf16>
  %y = hip.mul(%ctx) ins(%a, %up : tensor<8x16xf16>, tensor<8x16xf16>)
       outs(%e2 : tensor<8x16xf16>) -> tensor<8x16xf16>
  return %y : tensor<8x16xf16>
}

// -----

// Both multiplies commuted relative to the export.
// CHECK-LABEL: func.func @swiglu_commuted
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[GATE:.*]]: tensor<4x32xf32>, %[[UP:.*]]: tensor<4x32xf32>)
// CHECK-NOT: hip.mul
// CHECK: hip.swiglu(%[[CTX]]) ins(%[[GATE]], %[[UP]] : tensor<4x32xf32>, tensor<4x32xf32>)
func.func @swiglu_commuted(%ctx: !hip.context, %gate: tensor<4x32xf32>,
                           %up: tensor<4x32xf32>) -> tensor<4x32xf32> {
  %e0 = tensor.empty() : tensor<4x32xf32>
  %s = hip.sigmoid(%ctx) ins(%gate : tensor<4x32xf32>)
       outs(%e0 : tensor<4x32xf32>) : tensor<4x32xf32>
  %e1 = tensor.empty() : tensor<4x32xf32>
  %a = hip.mul(%ctx) ins(%s, %gate : tensor<4x32xf32>, tensor<4x32xf32>)
       outs(%e1 : tensor<4x32xf32>) -> tensor<4x32xf32>
  %e2 = tensor.empty() : tensor<4x32xf32>
  %y = hip.mul(%ctx) ins(%up, %a : tensor<4x32xf32>, tensor<4x32xf32>)
       outs(%e2 : tensor<4x32xf32>) -> tensor<4x32xf32>
  return %y : tensor<4x32xf32>
}

// -----

// Dynamic leading dims share one activation, so each dynamic axis of the
// gate and up projections is that activation's axis. The fused op reuses
// the outer mul's destination.
// CHECK-LABEL: func.func @swiglu_dynamic_bf16
// CHECK-NOT: hip.sigmoid
// CHECK-NOT: {{hip\.mul\(}}
// CHECK: hip.swiglu
func.func @swiglu_dynamic_bf16(%ctx: !hip.context,
                               %hidden: tensor<?x?x4096xbf16>,
                               %wGate: tensor<4096x14336xbf16>,
                               %wUp: tensor<4096x14336xbf16>)
    -> tensor<?x?x14336xbf16> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %d0 = tensor.dim %hidden, %c0 : tensor<?x?x4096xbf16>
  %d1 = tensor.dim %hidden, %c1 : tensor<?x?x4096xbf16>
  %eg = tensor.empty(%d0, %d1) : tensor<?x?x14336xbf16>
  %gate = hip.matmul(%ctx)
      ins(%hidden, %wGate : tensor<?x?x4096xbf16>, tensor<4096x14336xbf16>)
      outs(%eg : tensor<?x?x14336xbf16>) : tensor<?x?x14336xbf16>
  %eu = tensor.empty(%d0, %d1) : tensor<?x?x14336xbf16>
  %up = hip.matmul(%ctx)
      ins(%hidden, %wUp : tensor<?x?x4096xbf16>, tensor<4096x14336xbf16>)
      outs(%eu : tensor<?x?x14336xbf16>) : tensor<?x?x14336xbf16>
  %e0 = tensor.empty(%d0, %d1) : tensor<?x?x14336xbf16>
  %s = hip.sigmoid(%ctx) ins(%gate : tensor<?x?x14336xbf16>)
       outs(%e0 : tensor<?x?x14336xbf16>) : tensor<?x?x14336xbf16>
  %e1 = tensor.empty(%d0, %d1) : tensor<?x?x14336xbf16>
  %a = hip.mul(%ctx) ins(%gate, %s : tensor<?x?x14336xbf16>, tensor<?x?x14336xbf16>)
       outs(%e1 : tensor<?x?x14336xbf16>) -> tensor<?x?x14336xbf16>
  %e2 = tensor.empty(%d0, %d1) : tensor<?x?x14336xbf16>
  %y = hip.mul(%ctx) ins(%a, %up : tensor<?x?x14336xbf16>, tensor<?x?x14336xbf16>)
       outs(%e2 : tensor<?x?x14336xbf16>) -> tensor<?x?x14336xbf16>
  return %y : tensor<?x?x14336xbf16>
}

// -----

// Dynamic export: convert-onnx-to-hip sizes the outer mul's init with
// tensor.dim of the inner product. Those queries are not value uses. The
// fused op retargets them to the gate. The projections share one activation,
// which is what makes the dynamic axes equal.
// CHECK-LABEL: func.func @swiglu_dim_of_intermediate
// CHECK-SAME: (%[[CTX:arg[0-9]+]]: !hip.context, %[[HIDDEN:arg[0-9]+]]: tensor<?x?x4096xf16>,
// CHECK-NOT: hip.sigmoid
// CHECK-NOT: {{hip\.mul\(}}
// CHECK: %[[GATE:.*]] = hip.matmul
// CHECK: tensor.dim %[[GATE]]
// CHECK: hip.swiglu(%[[CTX]]) ins(%[[GATE]], %{{.*}} : tensor<?x?x14336xf16>, tensor<?x?x14336xf16>)
func.func @swiglu_dim_of_intermediate(%ctx: !hip.context,
                                      %hidden: tensor<?x?x4096xf16>,
                                      %wGate: tensor<4096x14336xf16>,
                                      %wUp: tensor<4096x14336xf16>)
    -> tensor<?x?x14336xf16> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %d0 = tensor.dim %hidden, %c0 : tensor<?x?x4096xf16>
  %d1 = tensor.dim %hidden, %c1 : tensor<?x?x4096xf16>
  %eg = tensor.empty(%d0, %d1) : tensor<?x?x14336xf16>
  %gate = hip.matmul(%ctx)
      ins(%hidden, %wGate : tensor<?x?x4096xf16>, tensor<4096x14336xf16>)
      outs(%eg : tensor<?x?x14336xf16>) : tensor<?x?x14336xf16>
  %eu = tensor.empty(%d0, %d1) : tensor<?x?x14336xf16>
  %up = hip.matmul(%ctx)
      ins(%hidden, %wUp : tensor<?x?x4096xf16>, tensor<4096x14336xf16>)
      outs(%eu : tensor<?x?x14336xf16>) : tensor<?x?x14336xf16>
  %dg0 = tensor.dim %gate, %c0 : tensor<?x?x14336xf16>
  %dg1 = tensor.dim %gate, %c1 : tensor<?x?x14336xf16>
  %e0 = tensor.empty(%dg0, %dg1) : tensor<?x?x14336xf16>
  %s = hip.sigmoid(%ctx) ins(%gate : tensor<?x?x14336xf16>)
       outs(%e0 : tensor<?x?x14336xf16>) : tensor<?x?x14336xf16>
  %e1 = tensor.empty(%dg0, %dg1) : tensor<?x?x14336xf16>
  %a = hip.mul(%ctx) ins(%gate, %s : tensor<?x?x14336xf16>, tensor<?x?x14336xf16>)
       outs(%e1 : tensor<?x?x14336xf16>) -> tensor<?x?x14336xf16>
  %d2 = tensor.dim %a, %c0 : tensor<?x?x14336xf16>
  %d3 = tensor.dim %a, %c1 : tensor<?x?x14336xf16>
  %e2 = tensor.empty(%d2, %d3) : tensor<?x?x14336xf16>
  %y = hip.mul(%ctx) ins(%a, %up : tensor<?x?x14336xf16>, tensor<?x?x14336xf16>)
       outs(%e2 : tensor<?x?x14336xf16>) -> tensor<?x?x14336xf16>
  return %y : tensor<?x?x14336xf16>
}

// -----

// `gate` feeding another consumer does not block the fusion: the fused op
// re-reads it exactly like the primitive chain did.
// CHECK-LABEL: func.func @swiglu_gate_reused
// CHECK: hip.swiglu
// CHECK: hip.add
func.func @swiglu_gate_reused(%ctx: !hip.context, %gate: tensor<8x16xf16>,
                              %up: tensor<8x16xf16>)
    -> (tensor<8x16xf16>, tensor<8x16xf16>) {
  %e0 = tensor.empty() : tensor<8x16xf16>
  %s = hip.sigmoid(%ctx) ins(%gate : tensor<8x16xf16>)
       outs(%e0 : tensor<8x16xf16>) : tensor<8x16xf16>
  %e1 = tensor.empty() : tensor<8x16xf16>
  %a = hip.mul(%ctx) ins(%gate, %s : tensor<8x16xf16>, tensor<8x16xf16>)
       outs(%e1 : tensor<8x16xf16>) -> tensor<8x16xf16>
  %e2 = tensor.empty() : tensor<8x16xf16>
  %y = hip.mul(%ctx) ins(%a, %up : tensor<8x16xf16>, tensor<8x16xf16>)
       outs(%e2 : tensor<8x16xf16>) -> tensor<8x16xf16>
  %e3 = tensor.empty() : tensor<8x16xf16>
  %extra = hip.add(%ctx) ins(%gate, %up : tensor<8x16xf16>, tensor<8x16xf16>)
           outs(%e3 : tensor<8x16xf16>) -> tensor<8x16xf16>
  return %y, %extra : tensor<8x16xf16>, tensor<8x16xf16>
}

// -----

// No gating multiply at all: this is not a SwiGLU chain.
// CHECK-LABEL: func.func @silu_ungated
// CHECK-NOT: hip.swiglu
// CHECK: hip.sigmoid
// CHECK: hip.mul
func.func @silu_ungated(%ctx: !hip.context, %x: tensor<8x16xf16>) -> tensor<8x16xf16> {
  %e0 = tensor.empty() : tensor<8x16xf16>
  %s = hip.sigmoid(%ctx) ins(%x : tensor<8x16xf16>)
       outs(%e0 : tensor<8x16xf16>) : tensor<8x16xf16>
  %e1 = tensor.empty() : tensor<8x16xf16>
  %a = hip.mul(%ctx) ins(%x, %s : tensor<8x16xf16>, tensor<8x16xf16>)
       outs(%e1 : tensor<8x16xf16>) -> tensor<8x16xf16>
  return %a : tensor<8x16xf16>
}

// -----

// The SiLU result has a second reader, so materializing it is still required.
// CHECK-LABEL: func.func @swiglu_blocked_silu_multi_use
// CHECK-NOT: hip.swiglu
// CHECK: hip.sigmoid
// CHECK: hip.mul
func.func @swiglu_blocked_silu_multi_use(%ctx: !hip.context,
                                         %gate: tensor<8x16xf16>,
                                         %up: tensor<8x16xf16>)
    -> (tensor<8x16xf16>, tensor<8x16xf16>) {
  %e0 = tensor.empty() : tensor<8x16xf16>
  %s = hip.sigmoid(%ctx) ins(%gate : tensor<8x16xf16>)
       outs(%e0 : tensor<8x16xf16>) : tensor<8x16xf16>
  %e1 = tensor.empty() : tensor<8x16xf16>
  %a = hip.mul(%ctx) ins(%gate, %s : tensor<8x16xf16>, tensor<8x16xf16>)
       outs(%e1 : tensor<8x16xf16>) -> tensor<8x16xf16>
  %e2 = tensor.empty() : tensor<8x16xf16>
  %y = hip.mul(%ctx) ins(%a, %up : tensor<8x16xf16>, tensor<8x16xf16>)
       outs(%e2 : tensor<8x16xf16>) -> tensor<8x16xf16>
  return %y, %a : tensor<8x16xf16>, tensor<8x16xf16>
}

// -----

// The sigmoid result has a second reader, so the chain must stay.
// CHECK-LABEL: func.func @swiglu_blocked_sigmoid_multi_use
// CHECK-NOT: hip.swiglu
// CHECK: hip.sigmoid
func.func @swiglu_blocked_sigmoid_multi_use(%ctx: !hip.context,
                                            %gate: tensor<8x16xf16>,
                                            %up: tensor<8x16xf16>)
    -> (tensor<8x16xf16>, tensor<8x16xf16>) {
  %e0 = tensor.empty() : tensor<8x16xf16>
  %s = hip.sigmoid(%ctx) ins(%gate : tensor<8x16xf16>)
       outs(%e0 : tensor<8x16xf16>) : tensor<8x16xf16>
  %e1 = tensor.empty() : tensor<8x16xf16>
  %a = hip.mul(%ctx) ins(%gate, %s : tensor<8x16xf16>, tensor<8x16xf16>)
       outs(%e1 : tensor<8x16xf16>) -> tensor<8x16xf16>
  %e2 = tensor.empty() : tensor<8x16xf16>
  %y = hip.mul(%ctx) ins(%a, %up : tensor<8x16xf16>, tensor<8x16xf16>)
       outs(%e2 : tensor<8x16xf16>) -> tensor<8x16xf16>
  return %y, %s : tensor<8x16xf16>, tensor<8x16xf16>
}

// -----

// Broadcasting gate/up shapes have no flat-indexed fused form.
// CHECK-LABEL: func.func @swiglu_blocked_broadcast
// CHECK-NOT: hip.swiglu
// CHECK: hip.sigmoid
// CHECK: hip.mul
func.func @swiglu_blocked_broadcast(%ctx: !hip.context, %gate: tensor<8x16xf16>,
                                    %up: tensor<1x16xf16>) -> tensor<8x16xf16> {
  %e0 = tensor.empty() : tensor<8x16xf16>
  %s = hip.sigmoid(%ctx) ins(%gate : tensor<8x16xf16>)
       outs(%e0 : tensor<8x16xf16>) : tensor<8x16xf16>
  %e1 = tensor.empty() : tensor<8x16xf16>
  %a = hip.mul(%ctx) ins(%gate, %s : tensor<8x16xf16>, tensor<8x16xf16>)
       outs(%e1 : tensor<8x16xf16>) -> tensor<8x16xf16>
  %e2 = tensor.empty() : tensor<8x16xf16>
  %y = hip.mul(%ctx) ins(%a, %up : tensor<8x16xf16>, tensor<1x16xf16>)
       outs(%e2 : tensor<8x16xf16>) -> tensor<8x16xf16>
  return %y : tensor<8x16xf16>
}

// -----

// Two unbound dynamic tensors have the same type and may still differ at
// runtime, including a 1 that hip.mul broadcasts. hip.swiglu does not.
// CHECK-LABEL: func.func @swiglu_blocked_dynamic_broadcast
// CHECK-NOT: hip.swiglu
// CHECK: hip.sigmoid
// CHECK: hip.mul
func.func @swiglu_blocked_dynamic_broadcast(%ctx: !hip.context,
                                            %gate: tensor<?x?x14336xf16>,
                                            %up: tensor<?x?x14336xf16>)
    -> tensor<?x?x14336xf16> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %d0 = tensor.dim %gate, %c0 : tensor<?x?x14336xf16>
  %d1 = tensor.dim %gate, %c1 : tensor<?x?x14336xf16>
  %e0 = tensor.empty(%d0, %d1) : tensor<?x?x14336xf16>
  %s = hip.sigmoid(%ctx) ins(%gate : tensor<?x?x14336xf16>)
       outs(%e0 : tensor<?x?x14336xf16>) : tensor<?x?x14336xf16>
  %e1 = tensor.empty(%d0, %d1) : tensor<?x?x14336xf16>
  %a = hip.mul(%ctx) ins(%gate, %s : tensor<?x?x14336xf16>, tensor<?x?x14336xf16>)
       outs(%e1 : tensor<?x?x14336xf16>) -> tensor<?x?x14336xf16>
  %e2 = tensor.empty(%d0, %d1) : tensor<?x?x14336xf16>
  %y = hip.mul(%ctx) ins(%a, %up : tensor<?x?x14336xf16>, tensor<?x?x14336xf16>)
       outs(%e2 : tensor<?x?x14336xf16>) -> tensor<?x?x14336xf16>
  return %y : tensor<?x?x14336xf16>
}

// -----

// Projections of different activations do not share dynamic extents.
// CHECK-LABEL: func.func @swiglu_blocked_distinct_projections
// CHECK-NOT: hip.swiglu
// CHECK: hip.sigmoid
// CHECK: hip.mul
func.func @swiglu_blocked_distinct_projections(
    %ctx: !hip.context, %hiddenGate: tensor<?x?x4096xf16>,
    %hiddenUp: tensor<?x?x4096xf16>, %wGate: tensor<4096x14336xf16>,
    %wUp: tensor<4096x14336xf16>) -> tensor<?x?x14336xf16> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %g0 = tensor.dim %hiddenGate, %c0 : tensor<?x?x4096xf16>
  %g1 = tensor.dim %hiddenGate, %c1 : tensor<?x?x4096xf16>
  %eg = tensor.empty(%g0, %g1) : tensor<?x?x14336xf16>
  %gate = hip.matmul(%ctx)
      ins(%hiddenGate, %wGate : tensor<?x?x4096xf16>, tensor<4096x14336xf16>)
      outs(%eg : tensor<?x?x14336xf16>) : tensor<?x?x14336xf16>
  %u0 = tensor.dim %hiddenUp, %c0 : tensor<?x?x4096xf16>
  %u1 = tensor.dim %hiddenUp, %c1 : tensor<?x?x4096xf16>
  %eu = tensor.empty(%u0, %u1) : tensor<?x?x14336xf16>
  %up = hip.matmul(%ctx)
      ins(%hiddenUp, %wUp : tensor<?x?x4096xf16>, tensor<4096x14336xf16>)
      outs(%eu : tensor<?x?x14336xf16>) : tensor<?x?x14336xf16>
  %e0 = tensor.empty(%g0, %g1) : tensor<?x?x14336xf16>
  %s = hip.sigmoid(%ctx) ins(%gate : tensor<?x?x14336xf16>)
       outs(%e0 : tensor<?x?x14336xf16>) : tensor<?x?x14336xf16>
  %e1 = tensor.empty(%g0, %g1) : tensor<?x?x14336xf16>
  %a = hip.mul(%ctx) ins(%gate, %s : tensor<?x?x14336xf16>, tensor<?x?x14336xf16>)
       outs(%e1 : tensor<?x?x14336xf16>) -> tensor<?x?x14336xf16>
  %e2 = tensor.empty(%g0, %g1) : tensor<?x?x14336xf16>
  %y = hip.mul(%ctx) ins(%a, %up : tensor<?x?x14336xf16>, tensor<?x?x14336xf16>)
       outs(%e2 : tensor<?x?x14336xf16>) -> tensor<?x?x14336xf16>
  return %y : tensor<?x?x14336xf16>
}

// -----

// Both projections share one activation, but their weights carry a dynamic
// batch axis too. The batch axis broadcasts, so [1, S, 4096] x [4, 4096, N]
// and [1, S, 4096] x [1, 4096, N] give a gate of batch 4 and an up of batch
// 1, which hip.mul broadcasts and hip.swiglu does not.
// CHECK-LABEL: func.func @swiglu_blocked_broadcast_batch
// CHECK-NOT: hip.swiglu
// CHECK: hip.sigmoid
// CHECK: hip.mul
func.func @swiglu_blocked_broadcast_batch(
    %ctx: !hip.context, %hidden: tensor<?x?x4096xf16>,
    %wGate: tensor<?x4096x14336xf16>, %wUp: tensor<?x4096x14336xf16>,
    %eg: tensor<?x?x14336xf16>, %eu: tensor<?x?x14336xf16>)
    -> tensor<?x?x14336xf16> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %gate = hip.matmul(%ctx)
      ins(%hidden, %wGate : tensor<?x?x4096xf16>, tensor<?x4096x14336xf16>)
      outs(%eg : tensor<?x?x14336xf16>) : tensor<?x?x14336xf16>
  %up = hip.matmul(%ctx)
      ins(%hidden, %wUp : tensor<?x?x4096xf16>, tensor<?x4096x14336xf16>)
      outs(%eu : tensor<?x?x14336xf16>) : tensor<?x?x14336xf16>
  %d0 = tensor.dim %gate, %c0 : tensor<?x?x14336xf16>
  %d1 = tensor.dim %gate, %c1 : tensor<?x?x14336xf16>
  %e0 = tensor.empty(%d0, %d1) : tensor<?x?x14336xf16>
  %s = hip.sigmoid(%ctx) ins(%gate : tensor<?x?x14336xf16>)
       outs(%e0 : tensor<?x?x14336xf16>) : tensor<?x?x14336xf16>
  %e1 = tensor.empty(%d0, %d1) : tensor<?x?x14336xf16>
  %a = hip.mul(%ctx) ins(%gate, %s : tensor<?x?x14336xf16>, tensor<?x?x14336xf16>)
       outs(%e1 : tensor<?x?x14336xf16>) -> tensor<?x?x14336xf16>
  %e2 = tensor.empty(%d0, %d1) : tensor<?x?x14336xf16>
  %y = hip.mul(%ctx) ins(%a, %up : tensor<?x?x14336xf16>, tensor<?x?x14336xf16>)
       outs(%e2 : tensor<?x?x14336xf16>) -> tensor<?x?x14336xf16>
  return %y : tensor<?x?x14336xf16>
}

// -----

// The sigmoid destination may be produced by a side-effecting op. Fusion
// still drops the primitive chain, and that producer stays.
// CHECK-LABEL: func.func @swiglu_keeps_side_effecting_init
// CHECK: call @make_init_and_record
// CHECK-NOT: hip.sigmoid
// CHECK-NOT: hip.mul
// CHECK: hip.swiglu
func.func private @make_init_and_record() -> tensor<8x16xf16>
func.func @swiglu_keeps_side_effecting_init(%ctx: !hip.context,
                                            %gate: tensor<8x16xf16>,
                                            %up: tensor<8x16xf16>)
    -> tensor<8x16xf16> {
  %init = func.call @make_init_and_record() : () -> tensor<8x16xf16>
  %s = hip.sigmoid(%ctx) ins(%gate : tensor<8x16xf16>)
       outs(%init : tensor<8x16xf16>) : tensor<8x16xf16>
  %e1 = tensor.empty() : tensor<8x16xf16>
  %a = hip.mul(%ctx) ins(%gate, %s : tensor<8x16xf16>, tensor<8x16xf16>)
       outs(%e1 : tensor<8x16xf16>) -> tensor<8x16xf16>
  %e2 = tensor.empty() : tensor<8x16xf16>
  %y = hip.mul(%ctx) ins(%a, %up : tensor<8x16xf16>, tensor<8x16xf16>)
       outs(%e2 : tensor<8x16xf16>) -> tensor<8x16xf16>
  return %y : tensor<8x16xf16>
}

// -----

// ONNX Swish lowers the SiLU to one hip.swish; up * swish(gate) is the same
// SwiGLU.
// CHECK-LABEL: func.func @swiglu_from_swish
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[GATE:.*]]: tensor<8x16xf16>, %[[UP:.*]]: tensor<8x16xf16>)
// CHECK-NOT: hip.swish
// CHECK-NOT: hip.mul
// CHECK: hip.swiglu(%[[CTX]]) ins(%[[GATE]], %[[UP]] : tensor<8x16xf16>, tensor<8x16xf16>)
func.func @swiglu_from_swish(%ctx: !hip.context, %gate: tensor<8x16xf16>,
                             %up: tensor<8x16xf16>) -> tensor<8x16xf16> {
  %e0 = tensor.empty() : tensor<8x16xf16>
  %s = hip.swish(%ctx) ins(%gate : tensor<8x16xf16>)
       outs(%e0 : tensor<8x16xf16>) : tensor<8x16xf16>
  %e1 = tensor.empty() : tensor<8x16xf16>
  %y = hip.mul(%ctx) ins(%up, %s : tensor<8x16xf16>, tensor<8x16xf16>)
       outs(%e1 : tensor<8x16xf16>) -> tensor<8x16xf16>
  return %y : tensor<8x16xf16>
}

// -----

// QuickGelu is hip.swish with alpha 1.702, not SiLU.
// CHECK-LABEL: func.func @swish_alpha_not_swiglu
// CHECK: hip.swish
// CHECK: hip.mul
// CHECK-NOT: hip.swiglu
func.func @swish_alpha_not_swiglu(%ctx: !hip.context, %gate: tensor<8x16xf16>,
                                  %up: tensor<8x16xf16>) -> tensor<8x16xf16> {
  %e0 = tensor.empty() : tensor<8x16xf16>
  %s = hip.swish(%ctx) ins(%gate : tensor<8x16xf16>)
       outs(%e0 : tensor<8x16xf16>) {alpha = 1.702 : f64} : tensor<8x16xf16>
  %e1 = tensor.empty() : tensor<8x16xf16>
  %y = hip.mul(%ctx) ins(%s, %up : tensor<8x16xf16>, tensor<8x16xf16>)
       outs(%e1 : tensor<8x16xf16>) -> tensor<8x16xf16>
  return %y : tensor<8x16xf16>
}

// -----

// The swish result also leaves the function: fusing would drop it.
// CHECK-LABEL: func.func @swish_multi_use_not_swiglu
// CHECK: hip.swish
// CHECK: hip.mul
// CHECK-NOT: hip.swiglu
func.func @swish_multi_use_not_swiglu(%ctx: !hip.context, %gate: tensor<8x16xf16>,
                                      %up: tensor<8x16xf16>)
    -> (tensor<8x16xf16>, tensor<8x16xf16>) {
  %e0 = tensor.empty() : tensor<8x16xf16>
  %s = hip.swish(%ctx) ins(%gate : tensor<8x16xf16>)
       outs(%e0 : tensor<8x16xf16>) : tensor<8x16xf16>
  %e1 = tensor.empty() : tensor<8x16xf16>
  %y = hip.mul(%ctx) ins(%s, %up : tensor<8x16xf16>, tensor<8x16xf16>)
       outs(%e1 : tensor<8x16xf16>) -> tensor<8x16xf16>
  return %y, %s : tensor<8x16xf16>, tensor<8x16xf16>
}

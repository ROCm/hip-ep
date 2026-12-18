// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// tosa.matmul takes rank-3 operands and will not broadcast a size-1 batch
// against a larger one, so hip.matmul's leading dims have to be folded away
// before it. Which dimension absorbs them depends on which operand is batched.
//
// RUN: hip-mlir-opt --convert-hip-to-tosa --split-input-file \
// RUN:   --verify-diagnostics %s | FileCheck %s

// An unbatched B is the same matrix for every batch element, so A's leading
// dims fold into M and the batch dimension stays 1.

// CHECK-LABEL: func.func @unbatched_b
// CHECK: %[[A:.*]] = tosa.reshape %arg1, {{.*}} -> tensor<1x36000x1280xf16>
// CHECK: %[[B:.*]] = tosa.reshape %arg2, {{.*}} -> tensor<1x1280x1280xf16>
// CHECK: %[[MM:.*]] = tosa.matmul %[[A]], %[[B]]
// CHECK-SAME: -> tensor<1x36000x1280xf16>
// CHECK: tosa.reshape %[[MM]], {{.*}} -> tensor<24x1500x1280xf16>
// CHECK-NOT: hip.matmul
func.func @unbatched_b(%ctx: !hip.context, %a: tensor<24x1500x1280xf16>,
                       %b: tensor<1280x1280xf16>,
                       %init: tensor<24x1500x1280xf16>)
    -> tensor<24x1500x1280xf16> attributes {rock.kernel} {
  %r = hip.matmul(%ctx) ins(%a, %b :
      tensor<24x1500x1280xf16>, tensor<1280x1280xf16>)
      outs(%init : tensor<24x1500x1280xf16>)
      {transA = 0 : i64, transB = 0 : i64} : tensor<24x1500x1280xf16>
  return %r : tensor<24x1500x1280xf16>
}

// -----

// Attention's Q@K^T: every (batch, head) pair has its own B, so folding the
// leading dims into M would be wrong. They collapse into tosa.matmul's batch
// dimension instead, which is legal here because both sides agree on them.

// CHECK-LABEL: func.func @batched_b
// CHECK: %[[A:.*]] = tosa.reshape %arg1, {{.*}} -> tensor<480x1500x64xf16>
// CHECK: %[[B:.*]] = tosa.reshape %arg2, {{.*}} -> tensor<480x64x1500xf16>
// CHECK: %[[MM:.*]] = tosa.matmul %[[A]], %[[B]]
// CHECK-SAME: -> tensor<480x1500x1500xf16>
// CHECK: tosa.reshape %[[MM]], {{.*}} -> tensor<24x20x1500x1500xf16>
// CHECK-NOT: hip.matmul
func.func @batched_b(%ctx: !hip.context, %a: tensor<24x20x1500x64xf16>,
                     %b: tensor<24x20x64x1500xf16>,
                     %init: tensor<24x20x1500x1500xf16>)
    -> tensor<24x20x1500x1500xf16> attributes {rock.kernel} {
  %r = hip.matmul(%ctx) ins(%a, %b :
      tensor<24x20x1500x64xf16>, tensor<24x20x64x1500xf16>)
      outs(%init : tensor<24x20x1500x1500xf16>)
      {transA = 0 : i64, transB = 0 : i64} : tensor<24x20x1500x1500xf16>
  return %r : tensor<24x20x1500x1500xf16>
}

// -----

// Attention's attn@V, the same shape with K and N swapped.

// CHECK-LABEL: func.func @batched_b_second
// CHECK: %[[A:.*]] = tosa.reshape %arg1, {{.*}} -> tensor<480x1500x1500xf16>
// CHECK: %[[B:.*]] = tosa.reshape %arg2, {{.*}} -> tensor<480x1500x64xf16>
// CHECK: %[[MM:.*]] = tosa.matmul %[[A]], %[[B]]
// CHECK-SAME: -> tensor<480x1500x64xf16>
// CHECK: tosa.reshape %[[MM]], {{.*}} -> tensor<24x20x1500x64xf16>
func.func @batched_b_second(%ctx: !hip.context,
                            %a: tensor<24x20x1500x1500xf16>,
                            %b: tensor<24x20x1500x64xf16>,
                            %init: tensor<24x20x1500x64xf16>)
    -> tensor<24x20x1500x64xf16> attributes {rock.kernel} {
  %r = hip.matmul(%ctx) ins(%a, %b :
      tensor<24x20x1500x1500xf16>, tensor<24x20x1500x64xf16>)
      outs(%init : tensor<24x20x1500x64xf16>)
      {transA = 0 : i64, transB = 0 : i64} : tensor<24x20x1500x64xf16>
  return %r : tensor<24x20x1500x64xf16>
}

// -----

// A rank-3 B is batched too -- nothing about the collapse is specific to
// rank 4.

// CHECK-LABEL: func.func @batched_b_rank3
// CHECK: %[[A:.*]] = tosa.reshape %arg1, {{.*}} -> tensor<8x4x16xf32>
// CHECK: %[[B:.*]] = tosa.reshape %arg2, {{.*}} -> tensor<8x16x32xf32>
// CHECK: tosa.matmul %[[A]], %[[B]]
// CHECK-SAME: -> tensor<8x4x32xf32>
func.func @batched_b_rank3(%ctx: !hip.context, %a: tensor<8x4x16xf32>,
                           %b: tensor<8x16x32xf32>, %init: tensor<8x4x32xf32>)
    -> tensor<8x4x32xf32> attributes {rock.kernel} {
  %r = hip.matmul(%ctx) ins(%a, %b : tensor<8x4x16xf32>, tensor<8x16x32xf32>)
      outs(%init : tensor<8x4x32xf32>)
      {transA = 0 : i64, transB = 0 : i64} : tensor<8x4x32xf32>
  return %r : tensor<8x4x32xf32>
}

// -----

// transB is attention's Q@K^T as the importer leaves it, having folded the
// onnx.Transpose into the flag. tosa.matmul has no such flag, so the
// transpose comes back as a real op on B's trailing two dims; the batch dims
// stay where they are.

// CHECK-LABEL: func.func @trans_b
// CHECK: %[[BT:.*]] = tosa.transpose %arg2 perms([0, 1, 3, 2])
// CHECK-SAME: -> tensor<1x12x64x577xf16>
// CHECK: %[[A:.*]] = tosa.reshape %arg1, {{.*}} -> tensor<12x577x64xf16>
// CHECK: %[[B:.*]] = tosa.reshape %[[BT]], {{.*}} -> tensor<12x64x577xf16>
// CHECK: %[[MM:.*]] = tosa.matmul %[[A]], %[[B]]
// CHECK-SAME: -> tensor<12x577x577xf16>
// CHECK: tosa.reshape %[[MM]], {{.*}} -> tensor<1x12x577x577xf16>
// CHECK-NOT: hip.matmul
func.func @trans_b(%ctx: !hip.context, %a: tensor<1x12x577x64xf16>,
                   %b: tensor<1x12x577x64xf16>,
                   %init: tensor<1x12x577x577xf16>)
    -> tensor<1x12x577x577xf16> attributes {rock.kernel} {
  %r = hip.matmul(%ctx) ins(%a, %b :
      tensor<1x12x577x64xf16>, tensor<1x12x577x64xf16>)
      outs(%init : tensor<1x12x577x577xf16>)
      {transA = 0 : i64, transB = 1 : i64} : tensor<1x12x577x577xf16>
  return %r : tensor<1x12x577x577xf16>
}

// -----

// transA on a rank-3 operand: K is the leading of the two trailing dims.

// CHECK-LABEL: func.func @trans_a_rank3
// CHECK: %[[AT:.*]] = tosa.transpose %arg1 perms([0, 2, 1])
// CHECK-SAME: -> tensor<8x4x16xf32>
// CHECK: %[[A:.*]] = tosa.reshape %[[AT]], {{.*}} -> tensor<8x4x16xf32>
// CHECK: %[[B:.*]] = tosa.reshape %arg2, {{.*}} -> tensor<8x16x32xf32>
// CHECK: tosa.matmul %[[A]], %[[B]]
// CHECK-SAME: -> tensor<8x4x32xf32>
func.func @trans_a_rank3(%ctx: !hip.context, %a: tensor<8x16x4xf32>,
                         %b: tensor<8x16x32xf32>, %init: tensor<8x4x32xf32>)
    -> tensor<8x4x32xf32> attributes {rock.kernel} {
  %r = hip.matmul(%ctx) ins(%a, %b : tensor<8x16x4xf32>, tensor<8x16x32xf32>)
      outs(%init : tensor<8x4x32xf32>)
      {transA = 1 : i64, transB = 0 : i64} : tensor<8x4x32xf32>
  return %r : tensor<8x4x32xf32>
}

// -----

// Both flags at once, against an unbatched B: A's leading dims still fold
// into M, which is valid because the transpose has already put M and K back
// in their logical order.

// CHECK-LABEL: func.func @trans_both_unbatched_b
// CHECK-DAG: %[[AT:.*]] = tosa.transpose %arg1 perms([0, 2, 1])
// CHECK-DAG: %[[BT:.*]] = tosa.transpose %arg2 perms([1, 0])
// CHECK: %[[A:.*]] = tosa.reshape %[[AT]], {{.*}} -> tensor<1x24x16xf32>
// CHECK: %[[B:.*]] = tosa.reshape %[[BT]], {{.*}} -> tensor<1x16x32xf32>
// CHECK: %[[MM:.*]] = tosa.matmul %[[A]], %[[B]]
// CHECK-SAME: -> tensor<1x24x32xf32>
// CHECK: tosa.reshape %[[MM]], {{.*}} -> tensor<8x3x32xf32>
// CHECK-NOT: hip.matmul
func.func @trans_both_unbatched_b(%ctx: !hip.context, %a: tensor<8x16x3xf32>,
                                  %b: tensor<32x16xf32>,
                                  %init: tensor<8x3x32xf32>)
    -> tensor<8x3x32xf32> attributes {rock.kernel} {
  %r = hip.matmul(%ctx) ins(%a, %b : tensor<8x16x3xf32>, tensor<32x16xf32>)
      outs(%init : tensor<8x3x32xf32>)
      {transA = 1 : i64, transB = 1 : i64} : tensor<8x3x32xf32>
  return %r : tensor<8x3x32xf32>
}

// -----

// A B operand with only unit batch dimensions is also the same matrix for
// every A batch. Drop that prefix before lowering to tosa.matmul.

// CHECK-LABEL: func.func @unit_broadcast_batch_first
// CHECK: %[[A:.*]] = tosa.reshape %arg1, {{.*}} -> tensor<1x120x96xf32>
// CHECK: %[[B:.*]] = tosa.reshape %arg2, {{.*}} -> tensor<1x96x119xf32>
// CHECK: %[[MM:.*]] = tosa.matmul %[[A]], %[[B]]
// CHECK-SAME: -> tensor<1x120x119xf32>
// CHECK: tosa.reshape %[[MM]], {{.*}} -> tensor<1x2x60x119xf32>
// CHECK-NOT: hip.matmul
func.func @unit_broadcast_batch_first(
    %ctx: !hip.context, %a: tensor<1x2x60x96xf32>,
    %b: tensor<1x1x96x119xf32>, %init: tensor<1x2x60x119xf32>)
    -> tensor<1x2x60x119xf32> attributes {rock.kernel} {
  %r = hip.matmul(%ctx) ins(%a, %b :
      tensor<1x2x60x96xf32>, tensor<1x1x96x119xf32>)
      outs(%init : tensor<1x2x60x119xf32>)
      {transA = 0 : i64, transB = 0 : i64} : tensor<1x2x60x119xf32>
  return %r : tensor<1x2x60x119xf32>
}

// CHECK-LABEL: func.func @unit_broadcast_batch_second
// CHECK: %[[A:.*]] = tosa.reshape %arg1, {{.*}} -> tensor<1x120x119xf32>
// CHECK: %[[B:.*]] = tosa.reshape %arg2, {{.*}} -> tensor<1x119x96xf32>
// CHECK: %[[MM:.*]] = tosa.matmul %[[A]], %[[B]]
// CHECK-SAME: -> tensor<1x120x96xf32>
// CHECK: tosa.reshape %[[MM]], {{.*}} -> tensor<1x2x60x96xf32>
// CHECK-NOT: hip.matmul
func.func @unit_broadcast_batch_second(
    %ctx: !hip.context, %a: tensor<1x2x60x119xf32>,
    %b: tensor<1x1x119x96xf32>, %init: tensor<1x2x60x96xf32>)
    -> tensor<1x2x60x96xf32> attributes {rock.kernel} {
  %r = hip.matmul(%ctx) ins(%a, %b :
      tensor<1x2x60x119xf32>, tensor<1x1x119x96xf32>)
      outs(%init : tensor<1x2x60x96xf32>)
      {transA = 0 : i64, transB = 0 : i64} : tensor<1x2x60x96xf32>
  return %r : tensor<1x2x60x96xf32>
}

// -----

// The mirror case: an unbatched A is the same matrix for every B, so B's
// leading dims fold into N. B is transposed to put the batch next to N, and the
// product is transposed back, instead of A being copied once per batch element.

// CHECK-LABEL: func.func @unbatched_a
// CHECK: %[[B3:.*]] = tosa.reshape %arg2, {{.*}} -> tensor<6336x64x1xf16>
// CHECK: %[[BT:.*]] = tosa.transpose %[[B3]] perms([1, 0, 2])
// CHECK-SAME: -> tensor<64x6336x1xf16>
// CHECK: %[[B:.*]] = tosa.reshape %[[BT]], {{.*}} -> tensor<1x64x6336xf16>
// CHECK: %[[A:.*]] = tosa.reshape %arg1, {{.*}} -> tensor<1x64x64xf16>
// CHECK: %[[MM:.*]] = tosa.matmul %[[A]], %[[B]]
// CHECK-SAME: -> tensor<1x64x6336xf16>
// CHECK: %[[P:.*]] = tosa.reshape %[[MM]], {{.*}} -> tensor<64x6336x1xf16>
// CHECK: %[[PT:.*]] = tosa.transpose %[[P]] perms([1, 0, 2])
// CHECK-SAME: -> tensor<6336x64x1xf16>
// CHECK: tosa.reshape %[[PT]], {{.*}} -> tensor<192x33x64x1xf16>
// CHECK-NOT: hip.matmul
func.func @unbatched_a(%ctx: !hip.context, %a: tensor<64x64xf16>,
                       %b: tensor<192x33x64x1xf16>,
                       %init: tensor<192x33x64x1xf16>)
    -> tensor<192x33x64x1xf16> attributes {rock.kernel} {
  %r = hip.matmul(%ctx) ins(%a, %b :
      tensor<64x64xf16>, tensor<192x33x64x1xf16>)
      outs(%init : tensor<192x33x64x1xf16>)
      {transA = 0 : i64, transB = 0 : i64} : tensor<192x33x64x1xf16>
  return %r : tensor<192x33x64x1xf16>
}

// -----

// An A with only unit batch dims is unbatched too, and transB still becomes a
// real transpose of B's trailing dims before the fold.

// CHECK-LABEL: func.func @unit_batch_a_trans_b
// CHECK: %[[BT0:.*]] = tosa.transpose %arg2 perms([0, 1, 3, 2])
// CHECK-SAME: -> tensor<2x3x8x5xf32>
// CHECK: %[[B3:.*]] = tosa.reshape %[[BT0]], {{.*}} -> tensor<6x8x5xf32>
// CHECK: %[[BT:.*]] = tosa.transpose %[[B3]] perms([1, 0, 2])
// CHECK-SAME: -> tensor<8x6x5xf32>
// CHECK: %[[B:.*]] = tosa.reshape %[[BT]], {{.*}} -> tensor<1x8x30xf32>
// CHECK: %[[A:.*]] = tosa.reshape %arg1, {{.*}} -> tensor<1x4x8xf32>
// CHECK: %[[MM:.*]] = tosa.matmul %[[A]], %[[B]]
// CHECK-SAME: -> tensor<1x4x30xf32>
// CHECK: %[[P:.*]] = tosa.reshape %[[MM]], {{.*}} -> tensor<4x6x5xf32>
// CHECK: %[[PT:.*]] = tosa.transpose %[[P]] perms([1, 0, 2])
// CHECK-SAME: -> tensor<6x4x5xf32>
// CHECK: tosa.reshape %[[PT]], {{.*}} -> tensor<2x3x4x5xf32>
// CHECK-NOT: hip.matmul
func.func @unit_batch_a_trans_b(%ctx: !hip.context, %a: tensor<1x1x4x8xf32>,
                                %b: tensor<2x3x5x8xf32>,
                                %init: tensor<2x3x4x5xf32>)
    -> tensor<2x3x4x5xf32> attributes {rock.kernel} {
  %r = hip.matmul(%ctx) ins(%a, %b :
      tensor<1x1x4x8xf32>, tensor<2x3x5x8xf32>)
      outs(%init : tensor<2x3x4x5xf32>)
      {transA = 0 : i64, transB = 1 : i64} : tensor<2x3x4x5xf32>
  return %r : tensor<2x3x4x5xf32>
}

// -----

// CHECK-LABEL: func.func @unbatched_a_i32
// CHECK: %[[ZP:.*]] = tosa.const values(dense<0> : tensor<1xi32>) : () -> tensor<1xi32>
// CHECK: tosa.matmul {{.*}}, %[[ZP]], %[[ZP]]
// CHECK-SAME: -> tensor<1x2x20xi32>
// CHECK-NOT: hip.matmul
func.func @unbatched_a_i32(%ctx: !hip.context, %a: tensor<2x3xi32>,
                           %b: tensor<4x3x5xi32>, %init: tensor<4x2x5xi32>)
    -> tensor<4x2x5xi32> attributes {rock.kernel} {
  %r = hip.matmul(%ctx) ins(%a, %b : tensor<2x3xi32>, tensor<4x3x5xi32>)
      outs(%init : tensor<4x2x5xi32>)
      {transA = 0 : i64, transB = 0 : i64} : tensor<4x2x5xi32>
  return %r : tensor<4x2x5xi32>
}

// -----

// An i32 matmul passes explicit zero points. The quant-info builder leaves
// those operands empty for a non-quantized integer.

// CHECK-LABEL: func.func @matmul_i32
// CHECK: %[[ZP:.*]] = tosa.const values(dense<0> : tensor<1xi32>) : () -> tensor<1xi32>
// CHECK: tosa.matmul {{.*}}, %[[ZP]], %[[ZP]]
// CHECK-SAME: -> tensor<1x2x5xi32>
// CHECK-NOT: hip.matmul
func.func @matmul_i32(%ctx: !hip.context, %a: tensor<2x3xi32>,
                      %b: tensor<3x5xi32>, %init: tensor<2x5xi32>)
    -> tensor<2x5xi32> attributes {rock.kernel} {
  %r = hip.matmul(%ctx) ins(%a, %b : tensor<2x3xi32>, tensor<3x5xi32>)
      outs(%init : tensor<2x5xi32>)
      {transA = 0 : i64, transB = 0 : i64} : tensor<2x5xi32>
  return %r : tensor<2x5xi32>
}

// -----

// CHECK-LABEL: func.func @matmul_i32_batched
// CHECK: %[[ZP:.*]] = tosa.const values(dense<0> : tensor<1xi32>) : () -> tensor<1xi32>
// CHECK: tosa.matmul {{.*}}, %[[ZP]], %[[ZP]]
// CHECK-SAME: -> tensor<4x2x5xi32>
// CHECK-NOT: hip.matmul
func.func @matmul_i32_batched(%ctx: !hip.context, %a: tensor<4x2x3xi32>,
                              %b: tensor<4x3x5xi32>, %init: tensor<4x2x5xi32>)
    -> tensor<4x2x5xi32> attributes {rock.kernel} {
  %r = hip.matmul(%ctx) ins(%a, %b : tensor<4x2x3xi32>, tensor<4x3x5xi32>)
      outs(%init : tensor<4x2x5xi32>)
      {transA = 0 : i64, transB = 0 : i64} : tensor<4x2x5xi32>
  return %r : tensor<4x2x5xi32>
}

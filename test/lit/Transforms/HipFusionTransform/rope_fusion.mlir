// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// Rotary embedding spelled out on the two halves of each head,
// Concat(x0 * cos - x1 * sin, x0 * sin + x1 * cos), becomes hip.rope without
// position_ids.

// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// Token-major rows of a dynamic token count with cos and sin of another
// dynamic extent, as a paged-attention export feeds them. x is read as
// [1, S, H * D] and cos and sin as [1, S', D / 2].
// CHECK-LABEL: func.func @token_major_dynamic
// CHECK:         %[[R:.*]] = hip.rope(%arg0) ins(%{{[^,]+}}, %{{[^,]+}}, %{{[^ ]+}} :
// CHECK-SAME:      tensor<1x?x4096xf16>, tensor<1x?x64xf16>, tensor<1x?x64xf16>)
// CHECK-NOT:       position_ids
// CHECK-SAME:      interleaved = 0 : i64, num_heads = 32 : i64, rotary_embedding_dim = 128 : i64
// CHECK:         %[[Y:.*]] = tensor.expand_shape %{{.*}} {{\[}}[0], [1, 2]] {{.*}} into tensor<?x32x128xf16>
// CHECK-NOT:     hip.mul
// CHECK-NOT:     hip.sub
// CHECK-NOT:     hip.add
// CHECK:         return %[[Y]]
func.func @token_major_dynamic(%ctx: !hip.context, %x: tensor<?x32x128xf16>,
                               %cos: tensor<?x1x64xf16>, %sin: tensor<?x1x64xf16>)
    -> tensor<?x32x128xf16> {
  %c0 = arith.constant 0 : index
  %n = tensor.dim %x, %c0 : tensor<?x32x128xf16>
  %x0 = tensor.extract_slice %x[0, 0, 0] [%n, 32, 64] [1, 1, 1]
      : tensor<?x32x128xf16> to tensor<?x32x64xf16>
  %x1 = tensor.extract_slice %x[0, 0, 64] [%n, 32, 64] [1, 1, 1]
      : tensor<?x32x128xf16> to tensor<?x32x64xf16>
  %e0 = tensor.empty(%n) : tensor<?x32x64xf16>
  %a = hip.mul(%ctx) ins(%x0, %cos : tensor<?x32x64xf16>, tensor<?x1x64xf16>)
      outs(%e0 : tensor<?x32x64xf16>) -> tensor<?x32x64xf16>
  %e1 = tensor.empty(%n) : tensor<?x32x64xf16>
  %b = hip.mul(%ctx) ins(%x1, %sin : tensor<?x32x64xf16>, tensor<?x1x64xf16>)
      outs(%e1 : tensor<?x32x64xf16>) -> tensor<?x32x64xf16>
  %da = tensor.dim %a, %c0 : tensor<?x32x64xf16>
  %e2 = tensor.empty(%da) : tensor<?x32x64xf16>
  %lo = hip.sub(%ctx) ins(%a, %b : tensor<?x32x64xf16>, tensor<?x32x64xf16>)
      outs(%e2 : tensor<?x32x64xf16>) : tensor<?x32x64xf16>
  %e3 = tensor.empty(%n) : tensor<?x32x64xf16>
  %c = hip.mul(%ctx) ins(%x0, %sin : tensor<?x32x64xf16>, tensor<?x1x64xf16>)
      outs(%e3 : tensor<?x32x64xf16>) -> tensor<?x32x64xf16>
  %e4 = tensor.empty(%n) : tensor<?x32x64xf16>
  %d = hip.mul(%ctx) ins(%x1, %cos : tensor<?x32x64xf16>, tensor<?x1x64xf16>)
      outs(%e4 : tensor<?x32x64xf16>) -> tensor<?x32x64xf16>
  %dc = tensor.dim %c, %c0 : tensor<?x32x64xf16>
  %e5 = tensor.empty(%dc) : tensor<?x32x64xf16>
  %hi = hip.add(%ctx) ins(%c, %d : tensor<?x32x64xf16>, tensor<?x32x64xf16>)
      outs(%e5 : tensor<?x32x64xf16>) -> tensor<?x32x64xf16>
  %dl = tensor.dim %lo, %c0 : tensor<?x32x64xf16>
  %e = tensor.empty(%dl) : tensor<?x32x128xf16>
  %y0 = tensor.insert_slice %lo into %e[0, 0, 0] [%dl, 32, 64] [1, 1, 1]
      : tensor<?x32x64xf16> into tensor<?x32x128xf16>
  %dh = tensor.dim %hi, %c0 : tensor<?x32x64xf16>
  %y = tensor.insert_slice %hi into %y0[0, 0, 64] [%dh, 32, 64] [1, 1, 1]
      : tensor<?x32x64xf16> into tensor<?x32x128xf16>
  return %y : tensor<?x32x128xf16>
}

// -----

// Every product and the sum commute.
// CHECK-LABEL: func.func @commuted_static
// CHECK:         hip.rope(%arg0) ins(%{{[^,]+}}, %{{[^,]+}}, %{{[^ ]+}} :
// CHECK-SAME:      tensor<1x4x256xf16>, tensor<1x4x64xf16>, tensor<1x4x64xf16>)
// CHECK-SAME:      num_heads = 2 : i64, rotary_embedding_dim = 128 : i64
// CHECK-NOT:     hip.mul
// CHECK-NOT:     hip.add
func.func @commuted_static(%ctx: !hip.context, %x: tensor<4x2x128xf16>,
                           %cos: tensor<4x1x64xf16>, %sin: tensor<4x1x64xf16>)
    -> tensor<4x2x128xf16> {
  %x0 = tensor.extract_slice %x[0, 0, 0] [4, 2, 64] [1, 1, 1]
      : tensor<4x2x128xf16> to tensor<4x2x64xf16>
  %x1 = tensor.extract_slice %x[0, 0, 64] [4, 2, 64] [1, 1, 1]
      : tensor<4x2x128xf16> to tensor<4x2x64xf16>
  %e0 = tensor.empty() : tensor<4x2x64xf16>
  %a = hip.mul(%ctx) ins(%cos, %x0 : tensor<4x1x64xf16>, tensor<4x2x64xf16>)
      outs(%e0 : tensor<4x2x64xf16>) -> tensor<4x2x64xf16>
  %e1 = tensor.empty() : tensor<4x2x64xf16>
  %b = hip.mul(%ctx) ins(%sin, %x1 : tensor<4x1x64xf16>, tensor<4x2x64xf16>)
      outs(%e1 : tensor<4x2x64xf16>) -> tensor<4x2x64xf16>
  %e2 = tensor.empty() : tensor<4x2x64xf16>
  %lo = hip.sub(%ctx) ins(%a, %b : tensor<4x2x64xf16>, tensor<4x2x64xf16>)
      outs(%e2 : tensor<4x2x64xf16>) : tensor<4x2x64xf16>
  %e3 = tensor.empty() : tensor<4x2x64xf16>
  %c = hip.mul(%ctx) ins(%sin, %x0 : tensor<4x1x64xf16>, tensor<4x2x64xf16>)
      outs(%e3 : tensor<4x2x64xf16>) -> tensor<4x2x64xf16>
  %e4 = tensor.empty() : tensor<4x2x64xf16>
  %d = hip.mul(%ctx) ins(%cos, %x1 : tensor<4x1x64xf16>, tensor<4x2x64xf16>)
      outs(%e4 : tensor<4x2x64xf16>) -> tensor<4x2x64xf16>
  %e5 = tensor.empty() : tensor<4x2x64xf16>
  %hi = hip.add(%ctx) ins(%d, %c : tensor<4x2x64xf16>, tensor<4x2x64xf16>)
      outs(%e5 : tensor<4x2x64xf16>) -> tensor<4x2x64xf16>
  %e = tensor.empty() : tensor<4x2x128xf16>
  %y0 = tensor.insert_slice %lo into %e[0, 0, 0] [4, 2, 64] [1, 1, 1]
      : tensor<4x2x64xf16> into tensor<4x2x128xf16>
  %y = tensor.insert_slice %hi into %y0[0, 0, 64] [4, 2, 64] [1, 1, 1]
      : tensor<4x2x64xf16> into tensor<4x2x128xf16>
  return %y : tensor<4x2x128xf16>
}

// -----

// One cos row shared by every token: hip.rope gets a one-row table.
// CHECK-LABEL: func.func @shared_row
// CHECK:         hip.rope(%arg0) ins(%{{[^,]+}}, %{{[^,]+}}, %{{[^ ]+}} :
// CHECK-SAME:      tensor<1x?x256xf32>, tensor<1x1x64xf32>, tensor<1x1x64xf32>)
func.func @shared_row(%ctx: !hip.context, %x: tensor<?x2x128xf32>,
                      %cos: tensor<1x1x64xf32>, %sin: tensor<1x1x64xf32>)
    -> tensor<?x2x128xf32> {
  %c0 = arith.constant 0 : index
  %n = tensor.dim %x, %c0 : tensor<?x2x128xf32>
  %x0 = tensor.extract_slice %x[0, 0, 0] [%n, 2, 64] [1, 1, 1]
      : tensor<?x2x128xf32> to tensor<?x2x64xf32>
  %x1 = tensor.extract_slice %x[0, 0, 64] [%n, 2, 64] [1, 1, 1]
      : tensor<?x2x128xf32> to tensor<?x2x64xf32>
  %e0 = tensor.empty(%n) : tensor<?x2x64xf32>
  %a = hip.mul(%ctx) ins(%x0, %cos : tensor<?x2x64xf32>, tensor<1x1x64xf32>)
      outs(%e0 : tensor<?x2x64xf32>) -> tensor<?x2x64xf32>
  %e1 = tensor.empty(%n) : tensor<?x2x64xf32>
  %b = hip.mul(%ctx) ins(%x1, %sin : tensor<?x2x64xf32>, tensor<1x1x64xf32>)
      outs(%e1 : tensor<?x2x64xf32>) -> tensor<?x2x64xf32>
  %e2 = tensor.empty(%n) : tensor<?x2x64xf32>
  %lo = hip.sub(%ctx) ins(%a, %b : tensor<?x2x64xf32>, tensor<?x2x64xf32>)
      outs(%e2 : tensor<?x2x64xf32>) : tensor<?x2x64xf32>
  %e3 = tensor.empty(%n) : tensor<?x2x64xf32>
  %c = hip.mul(%ctx) ins(%x0, %sin : tensor<?x2x64xf32>, tensor<1x1x64xf32>)
      outs(%e3 : tensor<?x2x64xf32>) -> tensor<?x2x64xf32>
  %e4 = tensor.empty(%n) : tensor<?x2x64xf32>
  %d = hip.mul(%ctx) ins(%x1, %cos : tensor<?x2x64xf32>, tensor<1x1x64xf32>)
      outs(%e4 : tensor<?x2x64xf32>) -> tensor<?x2x64xf32>
  %e5 = tensor.empty(%n) : tensor<?x2x64xf32>
  %hi = hip.add(%ctx) ins(%c, %d : tensor<?x2x64xf32>, tensor<?x2x64xf32>)
      outs(%e5 : tensor<?x2x64xf32>) -> tensor<?x2x64xf32>
  %dl = tensor.dim %lo, %c0 : tensor<?x2x64xf32>
  %e = tensor.empty(%dl) : tensor<?x2x128xf32>
  %y0 = tensor.insert_slice %lo into %e[0, 0, 0] [%dl, 2, 64] [1, 1, 1]
      : tensor<?x2x64xf32> into tensor<?x2x128xf32>
  %dh = tensor.dim %hi, %c0 : tensor<?x2x64xf32>
  %y = tensor.insert_slice %hi into %y0[0, 0, 64] [%dh, 2, 64] [1, 1, 1]
      : tensor<?x2x64xf32> into tensor<?x2x128xf32>
  return %y : tensor<?x2x128xf32>
}

// -----

// BSNH: x [B, S, H, D] is read as [B, S, H * D], cos [1, S, 1, D / 2] as
// [1, S, D / 2], and the result expanded back.
// CHECK-LABEL: func.func @bsnh
// CHECK:         %[[R:.*]] = hip.rope(%arg0) ins(%{{[^,]+}}, %{{[^,]+}}, %{{[^ ]+}} :
// CHECK-SAME:      tensor<2x8x256xf16>, tensor<1x8x32xf16>, tensor<1x8x32xf16>)
// CHECK-SAME:      num_heads = 4 : i64, rotary_embedding_dim = 64 : i64
// CHECK:         %[[Y:.*]] = tensor.expand_shape %[[R]] {{\[}}[0], [1], [2, 3]] {{.*}} into tensor<2x8x4x64xf16>
// CHECK:         return %[[Y]]
func.func @bsnh(%ctx: !hip.context, %x: tensor<2x8x4x64xf16>,
                %cos: tensor<1x8x1x32xf16>, %sin: tensor<1x8x1x32xf16>)
    -> tensor<2x8x4x64xf16> {
  %x0 = tensor.extract_slice %x[0, 0, 0, 0] [2, 8, 4, 32] [1, 1, 1, 1]
      : tensor<2x8x4x64xf16> to tensor<2x8x4x32xf16>
  %x1 = tensor.extract_slice %x[0, 0, 0, 32] [2, 8, 4, 32] [1, 1, 1, 1]
      : tensor<2x8x4x64xf16> to tensor<2x8x4x32xf16>
  %e0 = tensor.empty() : tensor<2x8x4x32xf16>
  %a = hip.mul(%ctx) ins(%x0, %cos : tensor<2x8x4x32xf16>, tensor<1x8x1x32xf16>)
      outs(%e0 : tensor<2x8x4x32xf16>) -> tensor<2x8x4x32xf16>
  %e1 = tensor.empty() : tensor<2x8x4x32xf16>
  %b = hip.mul(%ctx) ins(%x1, %sin : tensor<2x8x4x32xf16>, tensor<1x8x1x32xf16>)
      outs(%e1 : tensor<2x8x4x32xf16>) -> tensor<2x8x4x32xf16>
  %e2 = tensor.empty() : tensor<2x8x4x32xf16>
  %lo = hip.sub(%ctx) ins(%a, %b : tensor<2x8x4x32xf16>, tensor<2x8x4x32xf16>)
      outs(%e2 : tensor<2x8x4x32xf16>) : tensor<2x8x4x32xf16>
  %e3 = tensor.empty() : tensor<2x8x4x32xf16>
  %c = hip.mul(%ctx) ins(%x0, %sin : tensor<2x8x4x32xf16>, tensor<1x8x1x32xf16>)
      outs(%e3 : tensor<2x8x4x32xf16>) -> tensor<2x8x4x32xf16>
  %e4 = tensor.empty() : tensor<2x8x4x32xf16>
  %d = hip.mul(%ctx) ins(%x1, %cos : tensor<2x8x4x32xf16>, tensor<1x8x1x32xf16>)
      outs(%e4 : tensor<2x8x4x32xf16>) -> tensor<2x8x4x32xf16>
  %e5 = tensor.empty() : tensor<2x8x4x32xf16>
  %hi = hip.add(%ctx) ins(%c, %d : tensor<2x8x4x32xf16>, tensor<2x8x4x32xf16>)
      outs(%e5 : tensor<2x8x4x32xf16>) -> tensor<2x8x4x32xf16>
  %e = tensor.empty() : tensor<2x8x4x64xf16>
  %y0 = tensor.insert_slice %lo into %e[0, 0, 0, 0] [2, 8, 4, 32] [1, 1, 1, 1]
      : tensor<2x8x4x32xf16> into tensor<2x8x4x64xf16>
  %y = tensor.insert_slice %hi into %y0[0, 0, 0, 32] [2, 8, 4, 32] [1, 1, 1, 1]
      : tensor<2x8x4x32xf16> into tensor<2x8x4x64xf16>
  return %y : tensor<2x8x4x64xf16>
}

// -----

// BNSH with a table per batch and token: x is read as it is, cos
// [B, 1, S, D / 2] as [B, S, D / 2].
// CHECK-LABEL: func.func @bnsh_per_batch
// CHECK:         %[[R:.*]] = hip.rope(%arg0) ins(%arg1, %{{[^,]+}}, %{{[^ ]+}} :
// CHECK-SAME:      tensor<2x4x8x64xf16>, tensor<2x8x32xf16>, tensor<2x8x32xf16>)
// CHECK-SAME:      num_heads = 4 : i64, rotary_embedding_dim = 64 : i64
// CHECK:         return %[[R]]
func.func @bnsh_per_batch(%ctx: !hip.context, %x: tensor<2x4x8x64xf16>,
                          %cos: tensor<2x1x8x32xf16>, %sin: tensor<2x1x8x32xf16>)
    -> tensor<2x4x8x64xf16> {
  %x0 = tensor.extract_slice %x[0, 0, 0, 0] [2, 4, 8, 32] [1, 1, 1, 1]
      : tensor<2x4x8x64xf16> to tensor<2x4x8x32xf16>
  %x1 = tensor.extract_slice %x[0, 0, 0, 32] [2, 4, 8, 32] [1, 1, 1, 1]
      : tensor<2x4x8x64xf16> to tensor<2x4x8x32xf16>
  %e0 = tensor.empty() : tensor<2x4x8x32xf16>
  %a = hip.mul(%ctx) ins(%x0, %cos : tensor<2x4x8x32xf16>, tensor<2x1x8x32xf16>)
      outs(%e0 : tensor<2x4x8x32xf16>) -> tensor<2x4x8x32xf16>
  %e1 = tensor.empty() : tensor<2x4x8x32xf16>
  %b = hip.mul(%ctx) ins(%x1, %sin : tensor<2x4x8x32xf16>, tensor<2x1x8x32xf16>)
      outs(%e1 : tensor<2x4x8x32xf16>) -> tensor<2x4x8x32xf16>
  %e2 = tensor.empty() : tensor<2x4x8x32xf16>
  %lo = hip.sub(%ctx) ins(%a, %b : tensor<2x4x8x32xf16>, tensor<2x4x8x32xf16>)
      outs(%e2 : tensor<2x4x8x32xf16>) : tensor<2x4x8x32xf16>
  %e3 = tensor.empty() : tensor<2x4x8x32xf16>
  %c = hip.mul(%ctx) ins(%x0, %sin : tensor<2x4x8x32xf16>, tensor<2x1x8x32xf16>)
      outs(%e3 : tensor<2x4x8x32xf16>) -> tensor<2x4x8x32xf16>
  %e4 = tensor.empty() : tensor<2x4x8x32xf16>
  %d = hip.mul(%ctx) ins(%x1, %cos : tensor<2x4x8x32xf16>, tensor<2x1x8x32xf16>)
      outs(%e4 : tensor<2x4x8x32xf16>) -> tensor<2x4x8x32xf16>
  %e5 = tensor.empty() : tensor<2x4x8x32xf16>
  %hi = hip.add(%ctx) ins(%c, %d : tensor<2x4x8x32xf16>, tensor<2x4x8x32xf16>)
      outs(%e5 : tensor<2x4x8x32xf16>) -> tensor<2x4x8x32xf16>
  %e = tensor.empty() : tensor<2x4x8x64xf16>
  %y0 = tensor.insert_slice %lo into %e[0, 0, 0, 0] [2, 4, 8, 32] [1, 1, 1, 1]
      : tensor<2x4x8x32xf16> into tensor<2x4x8x64xf16>
  %y = tensor.insert_slice %hi into %y0[0, 0, 0, 32] [2, 4, 8, 32] [1, 1, 1, 1]
      : tensor<2x4x8x32xf16> into tensor<2x4x8x64xf16>
  return %y : tensor<2x4x8x64xf16>
}

// -----

// A table per batch with one row per batch would have B rows, which hip.rope
// cannot tell from one row per token when B equals S.
// CHECK-LABEL: func.func @bnsh_row_per_batch_not_fused
// CHECK-NOT:     hip.rope
// CHECK:         hip.sub
func.func @bnsh_row_per_batch_not_fused(%ctx: !hip.context, %x: tensor<2x4x8x64xf16>,
                                        %cos: tensor<2x1x1x32xf16>, %sin: tensor<2x1x1x32xf16>)
    -> tensor<2x4x8x64xf16> {
  %x0 = tensor.extract_slice %x[0, 0, 0, 0] [2, 4, 8, 32] [1, 1, 1, 1]
      : tensor<2x4x8x64xf16> to tensor<2x4x8x32xf16>
  %x1 = tensor.extract_slice %x[0, 0, 0, 32] [2, 4, 8, 32] [1, 1, 1, 1]
      : tensor<2x4x8x64xf16> to tensor<2x4x8x32xf16>
  %e0 = tensor.empty() : tensor<2x4x8x32xf16>
  %a = hip.mul(%ctx) ins(%x0, %cos : tensor<2x4x8x32xf16>, tensor<2x1x1x32xf16>)
      outs(%e0 : tensor<2x4x8x32xf16>) -> tensor<2x4x8x32xf16>
  %e1 = tensor.empty() : tensor<2x4x8x32xf16>
  %b = hip.mul(%ctx) ins(%x1, %sin : tensor<2x4x8x32xf16>, tensor<2x1x1x32xf16>)
      outs(%e1 : tensor<2x4x8x32xf16>) -> tensor<2x4x8x32xf16>
  %e2 = tensor.empty() : tensor<2x4x8x32xf16>
  %lo = hip.sub(%ctx) ins(%a, %b : tensor<2x4x8x32xf16>, tensor<2x4x8x32xf16>)
      outs(%e2 : tensor<2x4x8x32xf16>) : tensor<2x4x8x32xf16>
  %e3 = tensor.empty() : tensor<2x4x8x32xf16>
  %c = hip.mul(%ctx) ins(%x0, %sin : tensor<2x4x8x32xf16>, tensor<2x1x1x32xf16>)
      outs(%e3 : tensor<2x4x8x32xf16>) -> tensor<2x4x8x32xf16>
  %e4 = tensor.empty() : tensor<2x4x8x32xf16>
  %d = hip.mul(%ctx) ins(%x1, %cos : tensor<2x4x8x32xf16>, tensor<2x1x1x32xf16>)
      outs(%e4 : tensor<2x4x8x32xf16>) -> tensor<2x4x8x32xf16>
  %e5 = tensor.empty() : tensor<2x4x8x32xf16>
  %hi = hip.add(%ctx) ins(%c, %d : tensor<2x4x8x32xf16>, tensor<2x4x8x32xf16>)
      outs(%e5 : tensor<2x4x8x32xf16>) -> tensor<2x4x8x32xf16>
  %e = tensor.empty() : tensor<2x4x8x64xf16>
  %y0 = tensor.insert_slice %lo into %e[0, 0, 0, 0] [2, 4, 8, 32] [1, 1, 1, 1]
      : tensor<2x4x8x32xf16> into tensor<2x4x8x64xf16>
  %y = tensor.insert_slice %hi into %y0[0, 0, 0, 32] [2, 4, 8, 32] [1, 1, 1, 1]
      : tensor<2x4x8x32xf16> into tensor<2x4x8x64xf16>
  return %y : tensor<2x4x8x64xf16>
}

// -----

// A dynamic batch of cos rows may be 1 or B at run time, and B rows are not
// a form hip.rope reads.
// CHECK-LABEL: func.func @bsnh_dynamic_table_batch_not_fused
// CHECK-NOT:     hip.rope
// CHECK:         hip.sub
func.func @bsnh_dynamic_table_batch_not_fused(%ctx: !hip.context, %x: tensor<?x8x4x64xf16>,
                                              %cos: tensor<?x8x1x32xf16>,
                                              %sin: tensor<?x8x1x32xf16>)
    -> tensor<?x8x4x64xf16> {
  %c0 = arith.constant 0 : index
  %n = tensor.dim %x, %c0 : tensor<?x8x4x64xf16>
  %x0 = tensor.extract_slice %x[0, 0, 0, 0] [%n, 8, 4, 32] [1, 1, 1, 1]
      : tensor<?x8x4x64xf16> to tensor<?x8x4x32xf16>
  %x1 = tensor.extract_slice %x[0, 0, 0, 32] [%n, 8, 4, 32] [1, 1, 1, 1]
      : tensor<?x8x4x64xf16> to tensor<?x8x4x32xf16>
  %e0 = tensor.empty(%n) : tensor<?x8x4x32xf16>
  %a = hip.mul(%ctx) ins(%x0, %cos : tensor<?x8x4x32xf16>, tensor<?x8x1x32xf16>)
      outs(%e0 : tensor<?x8x4x32xf16>) -> tensor<?x8x4x32xf16>
  %e1 = tensor.empty(%n) : tensor<?x8x4x32xf16>
  %b = hip.mul(%ctx) ins(%x1, %sin : tensor<?x8x4x32xf16>, tensor<?x8x1x32xf16>)
      outs(%e1 : tensor<?x8x4x32xf16>) -> tensor<?x8x4x32xf16>
  %e2 = tensor.empty(%n) : tensor<?x8x4x32xf16>
  %lo = hip.sub(%ctx) ins(%a, %b : tensor<?x8x4x32xf16>, tensor<?x8x4x32xf16>)
      outs(%e2 : tensor<?x8x4x32xf16>) : tensor<?x8x4x32xf16>
  %e3 = tensor.empty(%n) : tensor<?x8x4x32xf16>
  %c = hip.mul(%ctx) ins(%x0, %sin : tensor<?x8x4x32xf16>, tensor<?x8x1x32xf16>)
      outs(%e3 : tensor<?x8x4x32xf16>) -> tensor<?x8x4x32xf16>
  %e4 = tensor.empty(%n) : tensor<?x8x4x32xf16>
  %d = hip.mul(%ctx) ins(%x1, %cos : tensor<?x8x4x32xf16>, tensor<?x8x1x32xf16>)
      outs(%e4 : tensor<?x8x4x32xf16>) -> tensor<?x8x4x32xf16>
  %e5 = tensor.empty(%n) : tensor<?x8x4x32xf16>
  %hi = hip.add(%ctx) ins(%c, %d : tensor<?x8x4x32xf16>, tensor<?x8x4x32xf16>)
      outs(%e5 : tensor<?x8x4x32xf16>) -> tensor<?x8x4x32xf16>
  %dl = tensor.dim %lo, %c0 : tensor<?x8x4x32xf16>
  %e = tensor.empty(%dl) : tensor<?x8x4x64xf16>
  %y0 = tensor.insert_slice %lo into %e[0, 0, 0, 0] [%dl, 8, 4, 32] [1, 1, 1, 1]
      : tensor<?x8x4x32xf16> into tensor<?x8x4x64xf16>
  %dh = tensor.dim %hi, %c0 : tensor<?x8x4x32xf16>
  %y = tensor.insert_slice %hi into %y0[0, 0, 0, 32] [%dh, 8, 4, 32] [1, 1, 1, 1]
      : tensor<?x8x4x32xf16> into tensor<?x8x4x64xf16>
  return %y : tensor<?x8x4x64xf16>
}

// -----

// x0 * cos + x1 * sin in the lower half is not a rotation.
// CHECK-LABEL: func.func @wrong_sign_not_fused
// CHECK-NOT:     hip.rope
func.func @wrong_sign_not_fused(%ctx: !hip.context, %x: tensor<4x2x128xf16>,
                                %cos: tensor<4x1x64xf16>, %sin: tensor<4x1x64xf16>)
    -> tensor<4x2x128xf16> {
  %x0 = tensor.extract_slice %x[0, 0, 0] [4, 2, 64] [1, 1, 1]
      : tensor<4x2x128xf16> to tensor<4x2x64xf16>
  %x1 = tensor.extract_slice %x[0, 0, 64] [4, 2, 64] [1, 1, 1]
      : tensor<4x2x128xf16> to tensor<4x2x64xf16>
  %e0 = tensor.empty() : tensor<4x2x64xf16>
  %a = hip.mul(%ctx) ins(%x0, %cos : tensor<4x2x64xf16>, tensor<4x1x64xf16>)
      outs(%e0 : tensor<4x2x64xf16>) -> tensor<4x2x64xf16>
  %e1 = tensor.empty() : tensor<4x2x64xf16>
  %b = hip.mul(%ctx) ins(%x1, %sin : tensor<4x2x64xf16>, tensor<4x1x64xf16>)
      outs(%e1 : tensor<4x2x64xf16>) -> tensor<4x2x64xf16>
  %e2 = tensor.empty() : tensor<4x2x64xf16>
  %lo = hip.add(%ctx) ins(%a, %b : tensor<4x2x64xf16>, tensor<4x2x64xf16>)
      outs(%e2 : tensor<4x2x64xf16>) -> tensor<4x2x64xf16>
  %e3 = tensor.empty() : tensor<4x2x64xf16>
  %c = hip.mul(%ctx) ins(%x0, %sin : tensor<4x2x64xf16>, tensor<4x1x64xf16>)
      outs(%e3 : tensor<4x2x64xf16>) -> tensor<4x2x64xf16>
  %e4 = tensor.empty() : tensor<4x2x64xf16>
  %d = hip.mul(%ctx) ins(%x1, %cos : tensor<4x2x64xf16>, tensor<4x1x64xf16>)
      outs(%e4 : tensor<4x2x64xf16>) -> tensor<4x2x64xf16>
  %e5 = tensor.empty() : tensor<4x2x64xf16>
  %hi = hip.add(%ctx) ins(%c, %d : tensor<4x2x64xf16>, tensor<4x2x64xf16>)
      outs(%e5 : tensor<4x2x64xf16>) -> tensor<4x2x64xf16>
  %e = tensor.empty() : tensor<4x2x128xf16>
  %y0 = tensor.insert_slice %lo into %e[0, 0, 0] [4, 2, 64] [1, 1, 1]
      : tensor<4x2x64xf16> into tensor<4x2x128xf16>
  %y = tensor.insert_slice %hi into %y0[0, 0, 64] [4, 2, 64] [1, 1, 1]
      : tensor<4x2x64xf16> into tensor<4x2x128xf16>
  return %y : tensor<4x2x128xf16>
}

// -----

// A product with a second consumer has to reach memory.
// CHECK-LABEL: func.func @product_escapes_not_fused
// CHECK-NOT:     hip.rope
// CHECK:         hip.sub
func.func @product_escapes_not_fused(%ctx: !hip.context, %x: tensor<4x2x128xf16>,
                                     %cos: tensor<4x1x64xf16>, %sin: tensor<4x1x64xf16>)
    -> (tensor<4x2x128xf16>, tensor<4x2x64xf16>) {
  %x0 = tensor.extract_slice %x[0, 0, 0] [4, 2, 64] [1, 1, 1]
      : tensor<4x2x128xf16> to tensor<4x2x64xf16>
  %x1 = tensor.extract_slice %x[0, 0, 64] [4, 2, 64] [1, 1, 1]
      : tensor<4x2x128xf16> to tensor<4x2x64xf16>
  %e0 = tensor.empty() : tensor<4x2x64xf16>
  %a = hip.mul(%ctx) ins(%x0, %cos : tensor<4x2x64xf16>, tensor<4x1x64xf16>)
      outs(%e0 : tensor<4x2x64xf16>) -> tensor<4x2x64xf16>
  %e1 = tensor.empty() : tensor<4x2x64xf16>
  %b = hip.mul(%ctx) ins(%x1, %sin : tensor<4x2x64xf16>, tensor<4x1x64xf16>)
      outs(%e1 : tensor<4x2x64xf16>) -> tensor<4x2x64xf16>
  %e2 = tensor.empty() : tensor<4x2x64xf16>
  %lo = hip.sub(%ctx) ins(%a, %b : tensor<4x2x64xf16>, tensor<4x2x64xf16>)
      outs(%e2 : tensor<4x2x64xf16>) : tensor<4x2x64xf16>
  %e3 = tensor.empty() : tensor<4x2x64xf16>
  %c = hip.mul(%ctx) ins(%x0, %sin : tensor<4x2x64xf16>, tensor<4x1x64xf16>)
      outs(%e3 : tensor<4x2x64xf16>) -> tensor<4x2x64xf16>
  %e4 = tensor.empty() : tensor<4x2x64xf16>
  %d = hip.mul(%ctx) ins(%x1, %cos : tensor<4x2x64xf16>, tensor<4x1x64xf16>)
      outs(%e4 : tensor<4x2x64xf16>) -> tensor<4x2x64xf16>
  %e5 = tensor.empty() : tensor<4x2x64xf16>
  %hi = hip.add(%ctx) ins(%c, %d : tensor<4x2x64xf16>, tensor<4x2x64xf16>)
      outs(%e5 : tensor<4x2x64xf16>) -> tensor<4x2x64xf16>
  %e = tensor.empty() : tensor<4x2x128xf16>
  %y0 = tensor.insert_slice %lo into %e[0, 0, 0] [4, 2, 64] [1, 1, 1]
      : tensor<4x2x64xf16> into tensor<4x2x128xf16>
  %y = tensor.insert_slice %hi into %y0[0, 0, 64] [4, 2, 64] [1, 1, 1]
      : tensor<4x2x64xf16> into tensor<4x2x128xf16>
  return %y, %a : tensor<4x2x128xf16>, tensor<4x2x64xf16>
}

// -----

// x of one row against four rows of cos would broadcast onto cos; hip.rope
// keeps x's shape.
// CHECK-LABEL: func.func @x_one_row_not_fused
// CHECK-NOT:     hip.rope
// CHECK:         hip.sub
func.func @x_one_row_not_fused(%ctx: !hip.context, %x: tensor<1x32x128xf16>, %cos: tensor<4x1x64xf16>, %sin: tensor<4x1x64xf16>)
    -> (tensor<4x32x128xf16>) {
  %x0 = tensor.extract_slice %x[0, 0, 0] [1, 32, 64] [1, 1, 1]
      : tensor<1x32x128xf16> to tensor<1x32x64xf16>
  %x1 = tensor.extract_slice %x[0, 0, 64] [1, 32, 64] [1, 1, 1]
      : tensor<1x32x128xf16> to tensor<1x32x64xf16>
  %e1 = tensor.empty() : tensor<4x32x64xf16>
  %a = hip.mul(%ctx) ins(%x0, %cos : tensor<1x32x64xf16>, tensor<4x1x64xf16>)
      outs(%e1 : tensor<4x32x64xf16>) -> tensor<4x32x64xf16>
  %e2 = tensor.empty() : tensor<4x32x64xf16>
  %b = hip.mul(%ctx) ins(%x1, %sin : tensor<1x32x64xf16>, tensor<4x1x64xf16>)
      outs(%e2 : tensor<4x32x64xf16>) -> tensor<4x32x64xf16>
  %e3 = tensor.empty() : tensor<4x32x64xf16>
  %lo = hip.sub(%ctx) ins(%a, %b : tensor<4x32x64xf16>, tensor<4x32x64xf16>)
      outs(%e3 : tensor<4x32x64xf16>) : tensor<4x32x64xf16>
  %e4 = tensor.empty() : tensor<4x32x64xf16>
  %c = hip.mul(%ctx) ins(%x0, %sin : tensor<1x32x64xf16>, tensor<4x1x64xf16>)
      outs(%e4 : tensor<4x32x64xf16>) -> tensor<4x32x64xf16>
  %e5 = tensor.empty() : tensor<4x32x64xf16>
  %d = hip.mul(%ctx) ins(%x1, %cos : tensor<1x32x64xf16>, tensor<4x1x64xf16>)
      outs(%e5 : tensor<4x32x64xf16>) -> tensor<4x32x64xf16>
  %e6 = tensor.empty() : tensor<4x32x64xf16>
  %hi = hip.add(%ctx) ins(%c, %d : tensor<4x32x64xf16>, tensor<4x32x64xf16>)
      outs(%e6 : tensor<4x32x64xf16>) -> tensor<4x32x64xf16>
  %e = tensor.empty() : tensor<4x32x128xf16>
  %y0 = tensor.insert_slice %lo into %e[0, 0, 0] [4, 32, 64] [1, 1, 1]
      : tensor<4x32x64xf16> into tensor<4x32x128xf16>
  %y = tensor.insert_slice %hi into %y0[0, 0, 64] [4, 32, 64] [1, 1, 1]
      : tensor<4x32x64xf16> into tensor<4x32x128xf16>
  return %y : tensor<4x32x128xf16>
}

// -----

// BSNH with a dynamic batch and a cos shared by the batch.
// CHECK-LABEL: func.func @bsnh_dynamic_batch
// CHECK:         hip.rope(%arg0) ins(%{{[^,]+}}, %{{[^,]+}}, %{{[^ ]+}} :
// CHECK-SAME:      tensor<?x8x256xf16>, tensor<1x8x32xf16>, tensor<1x8x32xf16>)
// CHECK-SAME:      num_heads = 4 : i64, rotary_embedding_dim = 64 : i64
// CHECK-NOT:     hip.sub
func.func @bsnh_dynamic_batch(%ctx: !hip.context, %x: tensor<?x8x4x64xf16>, %cos: tensor<1x8x1x32xf16>, %sin: tensor<1x8x1x32xf16>)
    -> (tensor<?x8x4x64xf16>) {
  %c0 = arith.constant 0 : index
  %n = tensor.dim %x, %c0 : tensor<?x8x4x64xf16>
  %x0 = tensor.extract_slice %x[0, 0, 0, 0] [%n, 8, 4, 32] [1, 1, 1, 1]
      : tensor<?x8x4x64xf16> to tensor<?x8x4x32xf16>
  %x1 = tensor.extract_slice %x[0, 0, 0, 32] [%n, 8, 4, 32] [1, 1, 1, 1]
      : tensor<?x8x4x64xf16> to tensor<?x8x4x32xf16>
  %e1 = tensor.empty(%n) : tensor<?x8x4x32xf16>
  %a = hip.mul(%ctx) ins(%x0, %cos : tensor<?x8x4x32xf16>, tensor<1x8x1x32xf16>)
      outs(%e1 : tensor<?x8x4x32xf16>) -> tensor<?x8x4x32xf16>
  %e2 = tensor.empty(%n) : tensor<?x8x4x32xf16>
  %b = hip.mul(%ctx) ins(%x1, %sin : tensor<?x8x4x32xf16>, tensor<1x8x1x32xf16>)
      outs(%e2 : tensor<?x8x4x32xf16>) -> tensor<?x8x4x32xf16>
  %e3 = tensor.empty(%n) : tensor<?x8x4x32xf16>
  %lo = hip.sub(%ctx) ins(%a, %b : tensor<?x8x4x32xf16>, tensor<?x8x4x32xf16>)
      outs(%e3 : tensor<?x8x4x32xf16>) : tensor<?x8x4x32xf16>
  %e4 = tensor.empty(%n) : tensor<?x8x4x32xf16>
  %c = hip.mul(%ctx) ins(%x0, %sin : tensor<?x8x4x32xf16>, tensor<1x8x1x32xf16>)
      outs(%e4 : tensor<?x8x4x32xf16>) -> tensor<?x8x4x32xf16>
  %e5 = tensor.empty(%n) : tensor<?x8x4x32xf16>
  %d = hip.mul(%ctx) ins(%x1, %cos : tensor<?x8x4x32xf16>, tensor<1x8x1x32xf16>)
      outs(%e5 : tensor<?x8x4x32xf16>) -> tensor<?x8x4x32xf16>
  %e6 = tensor.empty(%n) : tensor<?x8x4x32xf16>
  %hi = hip.add(%ctx) ins(%c, %d : tensor<?x8x4x32xf16>, tensor<?x8x4x32xf16>)
      outs(%e6 : tensor<?x8x4x32xf16>) -> tensor<?x8x4x32xf16>
  %e = tensor.empty(%n) : tensor<?x8x4x64xf16>
  %y0 = tensor.insert_slice %lo into %e[0, 0, 0, 0] [%n, 8, 4, 32] [1, 1, 1, 1]
      : tensor<?x8x4x32xf16> into tensor<?x8x4x64xf16>
  %y = tensor.insert_slice %hi into %y0[0, 0, 0, 32] [%n, 8, 4, 32] [1, 1, 1, 1]
      : tensor<?x8x4x32xf16> into tensor<?x8x4x64xf16>
  return %y : tensor<?x8x4x64xf16>
}

// -----

// BNSH with a dynamic sequence: x is read as it is.
// CHECK-LABEL: func.func @bnsh_dynamic_seq
// CHECK:         hip.rope(%arg0) ins(%arg1, %{{[^,]+}}, %{{[^ ]+}} :
// CHECK-SAME:      tensor<2x4x?x64xf16>, tensor<1x?x32xf16>, tensor<1x?x32xf16>)
// CHECK-SAME:      num_heads = 4 : i64, rotary_embedding_dim = 64 : i64
// CHECK-NOT:     hip.sub
func.func @bnsh_dynamic_seq(%ctx: !hip.context, %x: tensor<2x4x?x64xf16>, %cos: tensor<1x1x?x32xf16>, %sin: tensor<1x1x?x32xf16>)
    -> (tensor<2x4x?x64xf16>) {
  %c2 = arith.constant 2 : index
  %n = tensor.dim %x, %c2 : tensor<2x4x?x64xf16>
  %x0 = tensor.extract_slice %x[0, 0, 0, 0] [2, 4, %n, 32] [1, 1, 1, 1]
      : tensor<2x4x?x64xf16> to tensor<2x4x?x32xf16>
  %x1 = tensor.extract_slice %x[0, 0, 0, 32] [2, 4, %n, 32] [1, 1, 1, 1]
      : tensor<2x4x?x64xf16> to tensor<2x4x?x32xf16>
  %e1 = tensor.empty(%n) : tensor<2x4x?x32xf16>
  %a = hip.mul(%ctx) ins(%x0, %cos : tensor<2x4x?x32xf16>, tensor<1x1x?x32xf16>)
      outs(%e1 : tensor<2x4x?x32xf16>) -> tensor<2x4x?x32xf16>
  %e2 = tensor.empty(%n) : tensor<2x4x?x32xf16>
  %b = hip.mul(%ctx) ins(%x1, %sin : tensor<2x4x?x32xf16>, tensor<1x1x?x32xf16>)
      outs(%e2 : tensor<2x4x?x32xf16>) -> tensor<2x4x?x32xf16>
  %e3 = tensor.empty(%n) : tensor<2x4x?x32xf16>
  %lo = hip.sub(%ctx) ins(%a, %b : tensor<2x4x?x32xf16>, tensor<2x4x?x32xf16>)
      outs(%e3 : tensor<2x4x?x32xf16>) : tensor<2x4x?x32xf16>
  %e4 = tensor.empty(%n) : tensor<2x4x?x32xf16>
  %c = hip.mul(%ctx) ins(%x0, %sin : tensor<2x4x?x32xf16>, tensor<1x1x?x32xf16>)
      outs(%e4 : tensor<2x4x?x32xf16>) -> tensor<2x4x?x32xf16>
  %e5 = tensor.empty(%n) : tensor<2x4x?x32xf16>
  %d = hip.mul(%ctx) ins(%x1, %cos : tensor<2x4x?x32xf16>, tensor<1x1x?x32xf16>)
      outs(%e5 : tensor<2x4x?x32xf16>) -> tensor<2x4x?x32xf16>
  %e6 = tensor.empty(%n) : tensor<2x4x?x32xf16>
  %hi = hip.add(%ctx) ins(%c, %d : tensor<2x4x?x32xf16>, tensor<2x4x?x32xf16>)
      outs(%e6 : tensor<2x4x?x32xf16>) -> tensor<2x4x?x32xf16>
  %e = tensor.empty(%n) : tensor<2x4x?x64xf16>
  %y0 = tensor.insert_slice %lo into %e[0, 0, 0, 0] [2, 4, %n, 32] [1, 1, 1, 1]
      : tensor<2x4x?x32xf16> into tensor<2x4x?x64xf16>
  %y = tensor.insert_slice %hi into %y0[0, 0, 0, 32] [2, 4, %n, 32] [1, 1, 1, 1]
      : tensor<2x4x?x32xf16> into tensor<2x4x?x64xf16>
  return %y : tensor<2x4x?x64xf16>
}

// -----

// A shape query of an intermediate's last axis is the half width.
// CHECK-LABEL: func.func @last_axis_query_folded
// CHECK-DAG:     %[[W:.*]] = arith.constant 64 : index
// CHECK:         %[[R:.*]] = hip.rope
// CHECK-NOT:     hip.sub
// CHECK:         return %{{.*}}, %[[W]]
func.func @last_axis_query_folded(%ctx: !hip.context, %x: tensor<?x2x128xf16>, %cos: tensor<?x1x64xf16>, %sin: tensor<?x1x64xf16>)
    -> (tensor<?x2x128xf16>, index) {
  %c0 = arith.constant 0 : index
  %n = tensor.dim %x, %c0 : tensor<?x2x128xf16>
  %x0 = tensor.extract_slice %x[0, 0, 0] [%n, 2, 64] [1, 1, 1]
      : tensor<?x2x128xf16> to tensor<?x2x64xf16>
  %x1 = tensor.extract_slice %x[0, 0, 64] [%n, 2, 64] [1, 1, 1]
      : tensor<?x2x128xf16> to tensor<?x2x64xf16>
  %e1 = tensor.empty(%n) : tensor<?x2x64xf16>
  %a = hip.mul(%ctx) ins(%x0, %cos : tensor<?x2x64xf16>, tensor<?x1x64xf16>)
      outs(%e1 : tensor<?x2x64xf16>) -> tensor<?x2x64xf16>
  %e2 = tensor.empty(%n) : tensor<?x2x64xf16>
  %b = hip.mul(%ctx) ins(%x1, %sin : tensor<?x2x64xf16>, tensor<?x1x64xf16>)
      outs(%e2 : tensor<?x2x64xf16>) -> tensor<?x2x64xf16>
  %e3 = tensor.empty(%n) : tensor<?x2x64xf16>
  %lo = hip.sub(%ctx) ins(%a, %b : tensor<?x2x64xf16>, tensor<?x2x64xf16>)
      outs(%e3 : tensor<?x2x64xf16>) : tensor<?x2x64xf16>
  %e4 = tensor.empty(%n) : tensor<?x2x64xf16>
  %c = hip.mul(%ctx) ins(%x0, %sin : tensor<?x2x64xf16>, tensor<?x1x64xf16>)
      outs(%e4 : tensor<?x2x64xf16>) -> tensor<?x2x64xf16>
  %e5 = tensor.empty(%n) : tensor<?x2x64xf16>
  %d = hip.mul(%ctx) ins(%x1, %cos : tensor<?x2x64xf16>, tensor<?x1x64xf16>)
      outs(%e5 : tensor<?x2x64xf16>) -> tensor<?x2x64xf16>
  %e6 = tensor.empty(%n) : tensor<?x2x64xf16>
  %hi = hip.add(%ctx) ins(%c, %d : tensor<?x2x64xf16>, tensor<?x2x64xf16>)
      outs(%e6 : tensor<?x2x64xf16>) -> tensor<?x2x64xf16>
  %e = tensor.empty(%n) : tensor<?x2x128xf16>
  %y0 = tensor.insert_slice %lo into %e[0, 0, 0] [%n, 2, 64] [1, 1, 1]
      : tensor<?x2x64xf16> into tensor<?x2x128xf16>
  %y = tensor.insert_slice %hi into %y0[0, 0, 64] [%n, 2, 64] [1, 1, 1]
      : tensor<?x2x64xf16> into tensor<?x2x128xf16>
  %c2 = arith.constant 2 : index
  %w = tensor.dim %lo, %c2 : tensor<?x2x64xf16>
  return %y, %w : tensor<?x2x128xf16>, index
}

// -----

// A batch of one-token decodes, BSNH with a table per batch: cos is 1 on both
// middle axes, so BSNH is taken once BNSH's checks fail.
// CHECK-LABEL: func.func @bsnh_batched_decode
// CHECK:         hip.rope(%arg0) ins(%{{[^,]+}}, %{{[^,]+}}, %{{[^ ]+}} :
// CHECK-SAME:      tensor<2x1x256xf16>, tensor<2x1x32xf16>, tensor<2x1x32xf16>)
// CHECK-SAME:      num_heads = 4 : i64, rotary_embedding_dim = 64 : i64
func.func @bsnh_batched_decode(%ctx: !hip.context, %x: tensor<2x1x4x64xf16>, %cos: tensor<2x1x1x32xf16>, %sin: tensor<2x1x1x32xf16>)
    -> (tensor<2x1x4x64xf16>) {
  %x0 = tensor.extract_slice %x[0, 0, 0, 0] [2, 1, 4, 32] [1, 1, 1, 1]
      : tensor<2x1x4x64xf16> to tensor<2x1x4x32xf16>
  %x1 = tensor.extract_slice %x[0, 0, 0, 32] [2, 1, 4, 32] [1, 1, 1, 1]
      : tensor<2x1x4x64xf16> to tensor<2x1x4x32xf16>
  %e1 = tensor.empty() : tensor<2x1x4x32xf16>
  %a = hip.mul(%ctx) ins(%x0, %cos : tensor<2x1x4x32xf16>, tensor<2x1x1x32xf16>)
      outs(%e1 : tensor<2x1x4x32xf16>) -> tensor<2x1x4x32xf16>
  %e2 = tensor.empty() : tensor<2x1x4x32xf16>
  %b = hip.mul(%ctx) ins(%x1, %sin : tensor<2x1x4x32xf16>, tensor<2x1x1x32xf16>)
      outs(%e2 : tensor<2x1x4x32xf16>) -> tensor<2x1x4x32xf16>
  %e3 = tensor.empty() : tensor<2x1x4x32xf16>
  %lo = hip.sub(%ctx) ins(%a, %b : tensor<2x1x4x32xf16>, tensor<2x1x4x32xf16>)
      outs(%e3 : tensor<2x1x4x32xf16>) : tensor<2x1x4x32xf16>
  %e4 = tensor.empty() : tensor<2x1x4x32xf16>
  %c = hip.mul(%ctx) ins(%x0, %sin : tensor<2x1x4x32xf16>, tensor<2x1x1x32xf16>)
      outs(%e4 : tensor<2x1x4x32xf16>) -> tensor<2x1x4x32xf16>
  %e5 = tensor.empty() : tensor<2x1x4x32xf16>
  %d = hip.mul(%ctx) ins(%x1, %cos : tensor<2x1x4x32xf16>, tensor<2x1x1x32xf16>)
      outs(%e5 : tensor<2x1x4x32xf16>) -> tensor<2x1x4x32xf16>
  %e6 = tensor.empty() : tensor<2x1x4x32xf16>
  %hi = hip.add(%ctx) ins(%c, %d : tensor<2x1x4x32xf16>, tensor<2x1x4x32xf16>)
      outs(%e6 : tensor<2x1x4x32xf16>) -> tensor<2x1x4x32xf16>
  %e = tensor.empty() : tensor<2x1x4x64xf16>
  %y0 = tensor.insert_slice %lo into %e[0, 0, 0, 0] [2, 1, 4, 32] [1, 1, 1, 1]
      : tensor<2x1x4x32xf16> into tensor<2x1x4x64xf16>
  %y = tensor.insert_slice %hi into %y0[0, 0, 0, 32] [2, 1, 4, 32] [1, 1, 1, 1]
      : tensor<2x1x4x32xf16> into tensor<2x1x4x64xf16>
  return %y : tensor<2x1x4x64xf16>
}

// -----

// cos and sin sliced from one wider table, on the left of each product: only
// x's halves are taken for x.
// CHECK-LABEL: func.func @tables_sliced_from_wider
// CHECK:         hip.rope(%arg0) ins(%{{[^,]+}}, %{{[^,]+}}, %{{[^ ]+}} :
// CHECK-SAME:      tensor<1x4x256xf16>, tensor<1x4x64xf16>, tensor<1x4x64xf16>)
// CHECK-NOT:     hip.sub
func.func @tables_sliced_from_wider(%ctx: !hip.context, %x: tensor<4x2x128xf16>, %tab: tensor<4x1x128xf16>)
    -> (tensor<4x2x128xf16>) {
  %x0 = tensor.extract_slice %x[0, 0, 0] [4, 2, 64] [1, 1, 1]
      : tensor<4x2x128xf16> to tensor<4x2x64xf16>
  %x1 = tensor.extract_slice %x[0, 0, 64] [4, 2, 64] [1, 1, 1]
      : tensor<4x2x128xf16> to tensor<4x2x64xf16>
  %cos = tensor.extract_slice %tab[0, 0, 0] [4, 1, 64] [1, 1, 1]
      : tensor<4x1x128xf16> to tensor<4x1x64xf16>
  %sin = tensor.extract_slice %tab[0, 0, 64] [4, 1, 64] [1, 1, 1]
      : tensor<4x1x128xf16> to tensor<4x1x64xf16>
  %e1 = tensor.empty() : tensor<4x2x64xf16>
  %a = hip.mul(%ctx) ins(%cos, %x0 : tensor<4x1x64xf16>, tensor<4x2x64xf16>)
      outs(%e1 : tensor<4x2x64xf16>) -> tensor<4x2x64xf16>
  %e2 = tensor.empty() : tensor<4x2x64xf16>
  %b = hip.mul(%ctx) ins(%sin, %x1 : tensor<4x1x64xf16>, tensor<4x2x64xf16>)
      outs(%e2 : tensor<4x2x64xf16>) -> tensor<4x2x64xf16>
  %e3 = tensor.empty() : tensor<4x2x64xf16>
  %lo = hip.sub(%ctx) ins(%a, %b : tensor<4x2x64xf16>, tensor<4x2x64xf16>)
      outs(%e3 : tensor<4x2x64xf16>) : tensor<4x2x64xf16>
  %e4 = tensor.empty() : tensor<4x2x64xf16>
  %c = hip.mul(%ctx) ins(%x0, %sin : tensor<4x2x64xf16>, tensor<4x1x64xf16>)
      outs(%e4 : tensor<4x2x64xf16>) -> tensor<4x2x64xf16>
  %e5 = tensor.empty() : tensor<4x2x64xf16>
  %d = hip.mul(%ctx) ins(%x1, %cos : tensor<4x2x64xf16>, tensor<4x1x64xf16>)
      outs(%e5 : tensor<4x2x64xf16>) -> tensor<4x2x64xf16>
  %e6 = tensor.empty() : tensor<4x2x64xf16>
  %hi = hip.add(%ctx) ins(%c, %d : tensor<4x2x64xf16>, tensor<4x2x64xf16>)
      outs(%e6 : tensor<4x2x64xf16>) -> tensor<4x2x64xf16>
  %e = tensor.empty() : tensor<4x2x128xf16>
  %y0 = tensor.insert_slice %lo into %e[0, 0, 0] [4, 2, 64] [1, 1, 1]
      : tensor<4x2x64xf16> into tensor<4x2x128xf16>
  %y = tensor.insert_slice %hi into %y0[0, 0, 64] [4, 2, 64] [1, 1, 1]
      : tensor<4x2x64xf16> into tensor<4x2x128xf16>
  return %y : tensor<4x2x128xf16>
}

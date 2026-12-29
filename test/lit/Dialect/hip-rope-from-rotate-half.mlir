// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --canonicalize --verify-each -o %t
// RUN: FileCheck %s < %t
// RUN: hip-mlir-opt %t --canonicalize --verify-each -o %t.again
// RUN: diff %t %t.again

// q * cos + rotate_half(q) * sin, as a Llama-style export writes it, with q
// in [batch, heads, seq, head_dim] and cos, sin = Cos, Sin(Concat(freqs,
// freqs)) broadcast over the heads: one hip.rope that reads the first halves
// of cos and sin as [batch, seq, head_dim / 2].
// CHECK-LABEL: func.func @bnsh
// CHECK-SAME: %[[Q:[a-z0-9]+]]: tensor<1x4x8x16xf32>)
// CHECK-NOT: hip.neg
// CHECK-NOT: hip.add
// CHECK: %[[Y:.*]] = hip.rope(%{{.*}}) ins(%[[Q]], %{{.*}}, %{{.*}} : tensor<1x4x8x16xf32>, tensor<1x8x8xf32>, tensor<1x8x8xf32>) outs(%{{.*}} : tensor<1x4x8x16xf32>) {interleaved = 0 : i64, num_heads = 4 : i64, rotary_embedding_dim = 16 : i64}
// CHECK-NOT: hip.mul
// CHECK: return %[[Y]]
func.func @bnsh(%ctx: !hip.context, %freqs: tensor<1x8x8xf32>,
                %q: tensor<1x4x8x16xf32>) -> tensor<1x4x8x16xf32> {
  %e0 = tensor.empty() : tensor<1x16x8xf32>
  %i0 = tensor.insert_slice %freqs into %e0[0, 0, 0] [1, 8, 8] [1, 1, 1] : tensor<1x8x8xf32> into tensor<1x16x8xf32>
  %i1 = tensor.insert_slice %freqs into %i0[0, 8, 0] [1, 8, 8] [1, 1, 1] : tensor<1x8x8xf32> into tensor<1x16x8xf32>
  %et = tensor.empty() : tensor<1x8x16xf32>
  %emb = hip.transpose(%ctx) ins(%i1 : tensor<1x16x8xf32>) outs(%et : tensor<1x8x16xf32>) {perm = [0, 2, 1]} : tensor<1x8x16xf32>
  %ec = tensor.empty() : tensor<1x8x16xf32>
  %c = hip.cos(%ctx) ins(%emb : tensor<1x8x16xf32>) outs(%ec : tensor<1x8x16xf32>) : tensor<1x8x16xf32>
  %cos = tensor.expand_shape %c [[0], [1, 2], [3]] output_shape [1, 1, 8, 16] : tensor<1x8x16xf32> into tensor<1x1x8x16xf32>
  %es = tensor.empty() : tensor<1x8x16xf32>
  %s = hip.sin(%ctx) ins(%emb : tensor<1x8x16xf32>) outs(%es : tensor<1x8x16xf32>) : tensor<1x8x16xf32>
  %sin = tensor.expand_shape %s [[0], [1, 2], [3]] output_shape [1, 1, 8, 16] : tensor<1x8x16xf32> into tensor<1x1x8x16xf32>
  %e1 = tensor.empty() : tensor<1x4x8x16xf32>
  %qc = hip.mul(%ctx) ins(%q, %cos : tensor<1x4x8x16xf32>, tensor<1x1x8x16xf32>) outs(%e1 : tensor<1x4x8x16xf32>) -> tensor<1x4x8x16xf32>
  %lo = tensor.extract_slice %q[0, 0, 0, 0] [1, 4, 8, 8] [1, 1, 1, 1] : tensor<1x4x8x16xf32> to tensor<1x4x8x8xf32>
  %hi = tensor.extract_slice %q[0, 0, 0, 8] [1, 4, 8, 8] [1, 1, 1, 1] : tensor<1x4x8x16xf32> to tensor<1x4x8x8xf32>
  %e2 = tensor.empty() : tensor<1x4x8x8xf32>
  %n = hip.neg(%ctx) ins(%hi : tensor<1x4x8x8xf32>) outs(%e2 : tensor<1x4x8x8xf32>) : tensor<1x4x8x8xf32>
  %e3 = tensor.empty() : tensor<1x4x8x16xf32>
  %r0 = tensor.insert_slice %n into %e3[0, 0, 0, 0] [1, 4, 8, 8] [1, 1, 1, 1] : tensor<1x4x8x8xf32> into tensor<1x4x8x16xf32>
  %r1 = tensor.insert_slice %lo into %r0[0, 0, 0, 8] [1, 4, 8, 8] [1, 1, 1, 1] : tensor<1x4x8x8xf32> into tensor<1x4x8x16xf32>
  %e4 = tensor.empty() : tensor<1x4x8x16xf32>
  %rs = hip.mul(%ctx) ins(%r1, %sin : tensor<1x4x8x16xf32>, tensor<1x1x8x16xf32>) outs(%e4 : tensor<1x4x8x16xf32>) -> tensor<1x4x8x16xf32>
  %e5 = tensor.empty() : tensor<1x4x8x16xf32>
  %y = hip.add(%ctx) ins(%qc, %rs : tensor<1x4x8x16xf32>, tensor<1x4x8x16xf32>) outs(%e5 : tensor<1x4x8x16xf32>) -> tensor<1x4x8x16xf32>
  return %y : tensor<1x4x8x16xf32>
}

// q in [batch, seq, heads, head_dim] (cos broadcast on axis 2), rotate_half
// as a hip.concat, operands of the add and the muls in the other order, and
// cos and sin scaled by a single element: hip.rope runs on [batch, seq,
// heads * head_dim].
// CHECK-LABEL: func.func @bsnh
// CHECK-SAME: %[[Q:[a-z0-9]+]]: tensor<1x8x4x16xf16>
// CHECK: %[[F:.*]] = tensor.collapse_shape %[[Q]] {{\[}}[0], [1], [2, 3]] : tensor<1x8x4x16xf16> into tensor<1x8x64xf16>
// CHECK: %[[R:.*]] = hip.rope(%{{.*}}) ins(%[[F]], %{{.*}}, %{{.*}} : tensor<1x8x64xf16>, tensor<1x8x8xf16>, tensor<1x8x8xf16>) outs(%{{.*}} : tensor<1x8x64xf16>) {interleaved = 0 : i64, num_heads = 4 : i64, rotary_embedding_dim = 16 : i64}
// CHECK: %[[Y:.*]] = tensor.expand_shape %[[R]] {{\[}}[0], [1], [2, 3]] output_shape [1, 8, 4, 16] : tensor<1x8x64xf16> into tensor<1x8x4x16xf16>
// CHECK-NOT: hip.concat
// CHECK: return %[[Y]]
func.func @bsnh(%ctx: !hip.context, %freqs: tensor<1x8x8xf16>,
                %scale: tensor<1xf16>,
                %q: tensor<1x8x4x16xf16>) -> tensor<1x8x4x16xf16> {
  %e0 = tensor.empty() : tensor<1x8x16xf16>
  %emb = hip.concat(%ctx) ins(%freqs, %freqs : tensor<1x8x8xf16>, tensor<1x8x8xf16>) outs(%e0 : tensor<1x8x16xf16>) {axis = 2 : i64} : tensor<1x8x16xf16>
  %ec = tensor.empty() : tensor<1x8x16xf16>
  %c = hip.cos(%ctx) ins(%emb : tensor<1x8x16xf16>) outs(%ec : tensor<1x8x16xf16>) : tensor<1x8x16xf16>
  %ecs = tensor.empty() : tensor<1x8x16xf16>
  %cs = hip.mul(%ctx) ins(%c, %scale : tensor<1x8x16xf16>, tensor<1xf16>) outs(%ecs : tensor<1x8x16xf16>) -> tensor<1x8x16xf16>
  %cos = tensor.expand_shape %cs [[0], [1, 2], [3]] output_shape [1, 8, 1, 16] : tensor<1x8x16xf16> into tensor<1x8x1x16xf16>
  %es = tensor.empty() : tensor<1x8x16xf16>
  %s = hip.sin(%ctx) ins(%emb : tensor<1x8x16xf16>) outs(%es : tensor<1x8x16xf16>) : tensor<1x8x16xf16>
  %ess = tensor.empty() : tensor<1x8x16xf16>
  %ss = hip.mul(%ctx) ins(%scale, %s : tensor<1xf16>, tensor<1x8x16xf16>) outs(%ess : tensor<1x8x16xf16>) -> tensor<1x8x16xf16>
  %sin = tensor.expand_shape %ss [[0], [1, 2], [3]] output_shape [1, 8, 1, 16] : tensor<1x8x16xf16> into tensor<1x8x1x16xf16>
  %e1 = tensor.empty() : tensor<1x8x4x16xf16>
  %qc = hip.mul(%ctx) ins(%cos, %q : tensor<1x8x1x16xf16>, tensor<1x8x4x16xf16>) outs(%e1 : tensor<1x8x4x16xf16>) -> tensor<1x8x4x16xf16>
  %lo = tensor.extract_slice %q[0, 0, 0, 0] [1, 8, 4, 8] [1, 1, 1, 1] : tensor<1x8x4x16xf16> to tensor<1x8x4x8xf16>
  %hi = tensor.extract_slice %q[0, 0, 0, 8] [1, 8, 4, 8] [1, 1, 1, 1] : tensor<1x8x4x16xf16> to tensor<1x8x4x8xf16>
  %e2 = tensor.empty() : tensor<1x8x4x8xf16>
  %n = hip.neg(%ctx) ins(%hi : tensor<1x8x4x8xf16>) outs(%e2 : tensor<1x8x4x8xf16>) : tensor<1x8x4x8xf16>
  %e3 = tensor.empty() : tensor<1x8x4x16xf16>
  %r = hip.concat(%ctx) ins(%n, %lo : tensor<1x8x4x8xf16>, tensor<1x8x4x8xf16>) outs(%e3 : tensor<1x8x4x16xf16>) {axis = 3 : i64} : tensor<1x8x4x16xf16>
  %e4 = tensor.empty() : tensor<1x8x4x16xf16>
  %rs = hip.mul(%ctx) ins(%sin, %r : tensor<1x8x1x16xf16>, tensor<1x8x4x16xf16>) outs(%e4 : tensor<1x8x4x16xf16>) -> tensor<1x8x4x16xf16>
  %e5 = tensor.empty() : tensor<1x8x4x16xf16>
  %y = hip.add(%ctx) ins(%rs, %qc : tensor<1x8x4x16xf16>, tensor<1x8x4x16xf16>) outs(%e5 : tensor<1x8x4x16xf16>) -> tensor<1x8x4x16xf16>
  return %y : tensor<1x8x4x16xf16>
}

// One head, q in [batch, seq, head_dim], and cos and sin shared by a batch of
// two: the tables are broadcast to the batch.
// CHECK-LABEL: func.func @one_head_batch
// CHECK: %[[C:.*]] = hip.expand(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x8x4xf32>, tensor<3xi64>) outs(%{{.*}} : tensor<2x8x4xf32>)
// CHECK: %[[S:.*]] = hip.expand(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x8x4xf32>, tensor<3xi64>) outs(%{{.*}} : tensor<2x8x4xf32>)
// CHECK: hip.rope(%{{.*}}) ins(%arg2, %[[C]], %[[S]] : tensor<2x8x8xf32>, tensor<2x8x4xf32>, tensor<2x8x4xf32>) outs(%{{.*}} : tensor<2x8x8xf32>) {interleaved = 0 : i64, num_heads = 1 : i64, rotary_embedding_dim = 8 : i64}
func.func @one_head_batch(%ctx: !hip.context, %freqs: tensor<1x8x4xf32>,
                          %q: tensor<2x8x8xf32>) -> tensor<2x8x8xf32> {
  %e0 = tensor.empty() : tensor<1x8x8xf32>
  %emb = hip.concat(%ctx) ins(%freqs, %freqs : tensor<1x8x4xf32>, tensor<1x8x4xf32>) outs(%e0 : tensor<1x8x8xf32>) {axis = 2 : i64} : tensor<1x8x8xf32>
  %ec = tensor.empty() : tensor<1x8x8xf32>
  %cos = hip.cos(%ctx) ins(%emb : tensor<1x8x8xf32>) outs(%ec : tensor<1x8x8xf32>) : tensor<1x8x8xf32>
  %es = tensor.empty() : tensor<1x8x8xf32>
  %sin = hip.sin(%ctx) ins(%emb : tensor<1x8x8xf32>) outs(%es : tensor<1x8x8xf32>) : tensor<1x8x8xf32>
  %e1 = tensor.empty() : tensor<2x8x8xf32>
  %qc = hip.mul(%ctx) ins(%q, %cos : tensor<2x8x8xf32>, tensor<1x8x8xf32>) outs(%e1 : tensor<2x8x8xf32>) -> tensor<2x8x8xf32>
  %lo = tensor.extract_slice %q[0, 0, 0] [2, 8, 4] [1, 1, 1] : tensor<2x8x8xf32> to tensor<2x8x4xf32>
  %hi = tensor.extract_slice %q[0, 0, 4] [2, 8, 4] [1, 1, 1] : tensor<2x8x8xf32> to tensor<2x8x4xf32>
  %e2 = tensor.empty() : tensor<2x8x4xf32>
  %n = hip.neg(%ctx) ins(%hi : tensor<2x8x4xf32>) outs(%e2 : tensor<2x8x4xf32>) : tensor<2x8x4xf32>
  %e3 = tensor.empty() : tensor<2x8x8xf32>
  %r = hip.concat(%ctx) ins(%n, %lo : tensor<2x8x4xf32>, tensor<2x8x4xf32>) outs(%e3 : tensor<2x8x8xf32>) {axis = 2 : i64} : tensor<2x8x8xf32>
  %e4 = tensor.empty() : tensor<2x8x8xf32>
  %rs = hip.mul(%ctx) ins(%r, %sin : tensor<2x8x8xf32>, tensor<1x8x8xf32>) outs(%e4 : tensor<2x8x8xf32>) -> tensor<2x8x8xf32>
  %e5 = tensor.empty() : tensor<2x8x8xf32>
  %y = hip.add(%ctx) ins(%qc, %rs : tensor<2x8x8xf32>, tensor<2x8x8xf32>) outs(%e5 : tensor<2x8x8xf32>) -> tensor<2x8x8xf32>
  return %y : tensor<2x8x8xf32>
}

// cos and sin of lower rank than q, [seq, head_dim], broadcast onto q in
// [batch, heads, seq, head_dim].
// CHECK-LABEL: func.func @lower_rank_tables
// CHECK: hip.rope(%{{.*}}) ins(%arg2, %{{.*}}, %{{.*}} : tensor<2x4x8x16xf32>, tensor<2x8x8xf32>, tensor<2x8x8xf32>) outs(%{{.*}} : tensor<2x4x8x16xf32>) {interleaved = 0 : i64, num_heads = 4 : i64, rotary_embedding_dim = 16 : i64}
func.func @lower_rank_tables(%ctx: !hip.context, %freqs: tensor<8x8xf32>,
                             %q: tensor<2x4x8x16xf32>) -> tensor<2x4x8x16xf32> {
  %e0 = tensor.empty() : tensor<8x16xf32>
  %emb = hip.concat(%ctx) ins(%freqs, %freqs : tensor<8x8xf32>, tensor<8x8xf32>) outs(%e0 : tensor<8x16xf32>) {axis = 1 : i64} : tensor<8x16xf32>
  %ec = tensor.empty() : tensor<8x16xf32>
  %cos = hip.cos(%ctx) ins(%emb : tensor<8x16xf32>) outs(%ec : tensor<8x16xf32>) : tensor<8x16xf32>
  %es = tensor.empty() : tensor<8x16xf32>
  %sin = hip.sin(%ctx) ins(%emb : tensor<8x16xf32>) outs(%es : tensor<8x16xf32>) : tensor<8x16xf32>
  %e1 = tensor.empty() : tensor<2x4x8x16xf32>
  %qc = hip.mul(%ctx) ins(%q, %cos : tensor<2x4x8x16xf32>, tensor<8x16xf32>) outs(%e1 : tensor<2x4x8x16xf32>) -> tensor<2x4x8x16xf32>
  %lo = tensor.extract_slice %q[0, 0, 0, 0] [2, 4, 8, 8] [1, 1, 1, 1] : tensor<2x4x8x16xf32> to tensor<2x4x8x8xf32>
  %hi = tensor.extract_slice %q[0, 0, 0, 8] [2, 4, 8, 8] [1, 1, 1, 1] : tensor<2x4x8x16xf32> to tensor<2x4x8x8xf32>
  %e2 = tensor.empty() : tensor<2x4x8x8xf32>
  %n = hip.neg(%ctx) ins(%hi : tensor<2x4x8x8xf32>) outs(%e2 : tensor<2x4x8x8xf32>) : tensor<2x4x8x8xf32>
  %e3 = tensor.empty() : tensor<2x4x8x16xf32>
  %r = hip.concat(%ctx) ins(%n, %lo : tensor<2x4x8x8xf32>, tensor<2x4x8x8xf32>) outs(%e3 : tensor<2x4x8x16xf32>) {axis = 3 : i64} : tensor<2x4x8x16xf32>
  %e4 = tensor.empty() : tensor<2x4x8x16xf32>
  %rs = hip.mul(%ctx) ins(%r, %sin : tensor<2x4x8x16xf32>, tensor<8x16xf32>) outs(%e4 : tensor<2x4x8x16xf32>) -> tensor<2x4x8x16xf32>
  %e5 = tensor.empty() : tensor<2x4x8x16xf32>
  %y = hip.add(%ctx) ins(%qc, %rs : tensor<2x4x8x16xf32>, tensor<2x4x8x16xf32>) outs(%e5 : tensor<2x4x8x16xf32>) -> tensor<2x4x8x16xf32>
  return %y : tensor<2x4x8x16xf32>
}

// Inline constant tables whose halves hold equal values.
// CHECK-LABEL: func.func @constant_tables
// CHECK: hip.rope(%{{.*}}) ins(%arg1, %{{.*}}, %{{.*}} : tensor<1x2x4xf32>, tensor<1x2x2xf32>, tensor<1x2x2xf32>)
func.func @constant_tables(%ctx: !hip.context,
                           %q: tensor<1x2x4xf32>) -> tensor<1x2x4xf32> {
  %cos = hip.constant {value = dense<[[[1.0, 0.5, 1.0, 0.5], [0.25, 2.0, 0.25, 2.0]]]> : tensor<1x2x4xf32>} : tensor<1x2x4xf32>
  %sin = hip.constant {value = dense<[[[0.0, 0.5, 0.0, 0.5], [0.75, 1.0, 0.75, 1.0]]]> : tensor<1x2x4xf32>} : tensor<1x2x4xf32>
  %e1 = tensor.empty() : tensor<1x2x4xf32>
  %qc = hip.mul(%ctx) ins(%q, %cos : tensor<1x2x4xf32>, tensor<1x2x4xf32>) outs(%e1 : tensor<1x2x4xf32>) -> tensor<1x2x4xf32>
  %lo = tensor.extract_slice %q[0, 0, 0] [1, 2, 2] [1, 1, 1] : tensor<1x2x4xf32> to tensor<1x2x2xf32>
  %hi = tensor.extract_slice %q[0, 0, 2] [1, 2, 2] [1, 1, 1] : tensor<1x2x4xf32> to tensor<1x2x2xf32>
  %e2 = tensor.empty() : tensor<1x2x2xf32>
  %n = hip.neg(%ctx) ins(%hi : tensor<1x2x2xf32>) outs(%e2 : tensor<1x2x2xf32>) : tensor<1x2x2xf32>
  %e3 = tensor.empty() : tensor<1x2x4xf32>
  %r = hip.concat(%ctx) ins(%n, %lo : tensor<1x2x2xf32>, tensor<1x2x2xf32>) outs(%e3 : tensor<1x2x4xf32>) {axis = 2 : i64} : tensor<1x2x4xf32>
  %e4 = tensor.empty() : tensor<1x2x4xf32>
  %rs = hip.mul(%ctx) ins(%r, %sin : tensor<1x2x4xf32>, tensor<1x2x4xf32>) outs(%e4 : tensor<1x2x4xf32>) -> tensor<1x2x4xf32>
  %e5 = tensor.empty() : tensor<1x2x4xf32>
  %y = hip.add(%ctx) ins(%qc, %rs : tensor<1x2x4xf32>, tensor<1x2x4xf32>) outs(%e5 : tensor<1x2x4xf32>) -> tensor<1x2x4xf32>
  return %y : tensor<1x2x4xf32>
}

// A prefill-sized q (2^23 elements, above the bound on the tables that are
// followed element by element): q is matched by its structure only.
// CHECK-LABEL: func.func @long_sequence
// CHECK: hip.rope(%{{.*}}) ins(%arg2, %{{.*}}, %{{.*}} : tensor<1x32x2048x128xf16>, tensor<1x2048x64xf16>, tensor<1x2048x64xf16>)
// CHECK-NOT: hip.add
func.func @long_sequence(%ctx: !hip.context, %f: tensor<1x1x2048x64xf16>,
                         %q: tensor<1x32x2048x128xf16>) -> tensor<1x32x2048x128xf16> {
  %ec = tensor.empty() : tensor<1x1x2048x128xf16>
  %emb = hip.concat(%ctx) ins(%f, %f : tensor<1x1x2048x64xf16>, tensor<1x1x2048x64xf16>) outs(%ec : tensor<1x1x2048x128xf16>) {axis = 3 : i64} : tensor<1x1x2048x128xf16>
  %e0 = tensor.empty() : tensor<1x1x2048x128xf16>
  %cos = hip.cos(%ctx) ins(%emb : tensor<1x1x2048x128xf16>) outs(%e0 : tensor<1x1x2048x128xf16>) : tensor<1x1x2048x128xf16>
  %e00 = tensor.empty() : tensor<1x1x2048x128xf16>
  %sin = hip.sin(%ctx) ins(%emb : tensor<1x1x2048x128xf16>) outs(%e00 : tensor<1x1x2048x128xf16>) : tensor<1x1x2048x128xf16>
  %e1 = tensor.empty() : tensor<1x32x2048x128xf16>
  %qc = hip.mul(%ctx) ins(%q, %cos : tensor<1x32x2048x128xf16>, tensor<1x1x2048x128xf16>) outs(%e1 : tensor<1x32x2048x128xf16>) -> tensor<1x32x2048x128xf16>
  %lo = tensor.extract_slice %q[0, 0, 0, 0] [1, 32, 2048, 64] [1, 1, 1, 1] : tensor<1x32x2048x128xf16> to tensor<1x32x2048x64xf16>
  %hi = tensor.extract_slice %q[0, 0, 0, 64] [1, 32, 2048, 64] [1, 1, 1, 1] : tensor<1x32x2048x128xf16> to tensor<1x32x2048x64xf16>
  %e2 = tensor.empty() : tensor<1x32x2048x64xf16>
  %n = hip.neg(%ctx) ins(%hi : tensor<1x32x2048x64xf16>) outs(%e2 : tensor<1x32x2048x64xf16>) : tensor<1x32x2048x64xf16>
  %e3 = tensor.empty() : tensor<1x32x2048x128xf16>
  %r = hip.concat(%ctx) ins(%n, %lo : tensor<1x32x2048x64xf16>, tensor<1x32x2048x64xf16>) outs(%e3 : tensor<1x32x2048x128xf16>) {axis = 3 : i64} : tensor<1x32x2048x128xf16>
  %e4 = tensor.empty() : tensor<1x32x2048x128xf16>
  %rs = hip.mul(%ctx) ins(%r, %sin : tensor<1x32x2048x128xf16>, tensor<1x1x2048x128xf16>) outs(%e4 : tensor<1x32x2048x128xf16>) -> tensor<1x32x2048x128xf16>
  %e5 = tensor.empty() : tensor<1x32x2048x128xf16>
  %y = hip.add(%ctx) ins(%qc, %rs : tensor<1x32x2048x128xf16>, tensor<1x32x2048x128xf16>) outs(%e5 : tensor<1x32x2048x128xf16>) -> tensor<1x32x2048x128xf16>
  return %y : tensor<1x32x2048x128xf16>
}

// Kept: cos and sin of unknown content, which need not repeat their first
// half.
// CHECK-LABEL: func.func @unknown_tables
// CHECK-NOT: hip.rope
// CHECK: hip.add
func.func @unknown_tables(%ctx: !hip.context, %cos: tensor<1x8x8xf32>,
                          %sin: tensor<1x8x8xf32>,
                          %q: tensor<1x8x8xf32>) -> tensor<1x8x8xf32> {
  %e1 = tensor.empty() : tensor<1x8x8xf32>
  %qc = hip.mul(%ctx) ins(%q, %cos : tensor<1x8x8xf32>, tensor<1x8x8xf32>) outs(%e1 : tensor<1x8x8xf32>) -> tensor<1x8x8xf32>
  %lo = tensor.extract_slice %q[0, 0, 0] [1, 8, 4] [1, 1, 1] : tensor<1x8x8xf32> to tensor<1x8x4xf32>
  %hi = tensor.extract_slice %q[0, 0, 4] [1, 8, 4] [1, 1, 1] : tensor<1x8x8xf32> to tensor<1x8x4xf32>
  %e2 = tensor.empty() : tensor<1x8x4xf32>
  %n = hip.neg(%ctx) ins(%hi : tensor<1x8x4xf32>) outs(%e2 : tensor<1x8x4xf32>) : tensor<1x8x4xf32>
  %e3 = tensor.empty() : tensor<1x8x8xf32>
  %r = hip.concat(%ctx) ins(%n, %lo : tensor<1x8x4xf32>, tensor<1x8x4xf32>) outs(%e3 : tensor<1x8x8xf32>) {axis = 2 : i64} : tensor<1x8x8xf32>
  %e4 = tensor.empty() : tensor<1x8x8xf32>
  %rs = hip.mul(%ctx) ins(%r, %sin : tensor<1x8x8xf32>, tensor<1x8x8xf32>) outs(%e4 : tensor<1x8x8xf32>) -> tensor<1x8x8xf32>
  %e5 = tensor.empty() : tensor<1x8x8xf32>
  %y = hip.add(%ctx) ins(%qc, %rs : tensor<1x8x8xf32>, tensor<1x8x8xf32>) outs(%e5 : tensor<1x8x8xf32>) -> tensor<1x8x8xf32>
  return %y : tensor<1x8x8xf32>
}

// Kept: scalar cos and sin broadcast onto q but have no last axis that could
// hold two halves.
// CHECK-LABEL: func.func @scalar_tables
// CHECK-NOT: hip.rope
// CHECK: hip.add
func.func @scalar_tables(%ctx: !hip.context, %cos: tensor<f32>,
                         %sin: tensor<f32>,
                         %q: tensor<1x8x8xf32>) -> tensor<1x8x8xf32> {
  %e1 = tensor.empty() : tensor<1x8x8xf32>
  %qc = hip.mul(%ctx) ins(%q, %cos : tensor<1x8x8xf32>, tensor<f32>) outs(%e1 : tensor<1x8x8xf32>) -> tensor<1x8x8xf32>
  %lo = tensor.extract_slice %q[0, 0, 0] [1, 8, 4] [1, 1, 1] : tensor<1x8x8xf32> to tensor<1x8x4xf32>
  %hi = tensor.extract_slice %q[0, 0, 4] [1, 8, 4] [1, 1, 1] : tensor<1x8x8xf32> to tensor<1x8x4xf32>
  %e2 = tensor.empty() : tensor<1x8x4xf32>
  %n = hip.neg(%ctx) ins(%hi : tensor<1x8x4xf32>) outs(%e2 : tensor<1x8x4xf32>) : tensor<1x8x4xf32>
  %e3 = tensor.empty() : tensor<1x8x8xf32>
  %r = hip.concat(%ctx) ins(%n, %lo : tensor<1x8x4xf32>, tensor<1x8x4xf32>) outs(%e3 : tensor<1x8x8xf32>) {axis = 2 : i64} : tensor<1x8x8xf32>
  %e4 = tensor.empty() : tensor<1x8x8xf32>
  %rs = hip.mul(%ctx) ins(%r, %sin : tensor<1x8x8xf32>, tensor<f32>) outs(%e4 : tensor<1x8x8xf32>) -> tensor<1x8x8xf32>
  %e5 = tensor.empty() : tensor<1x8x8xf32>
  %y = hip.add(%ctx) ins(%qc, %rs : tensor<1x8x8xf32>, tensor<1x8x8xf32>) outs(%e5 : tensor<1x8x8xf32>) -> tensor<1x8x8xf32>
  return %y : tensor<1x8x8xf32>
}

// Kept: the two halves of cos come from different tensors.
// CHECK-LABEL: func.func @different_halves
// CHECK-NOT: hip.rope
// CHECK: hip.add
func.func @different_halves(%ctx: !hip.context, %f: tensor<1x8x4xf32>,
                            %g: tensor<1x8x4xf32>,
                            %q: tensor<1x8x8xf32>) -> tensor<1x8x8xf32> {
  %e0 = tensor.empty() : tensor<1x8x8xf32>
  %emb = hip.concat(%ctx) ins(%f, %g : tensor<1x8x4xf32>, tensor<1x8x4xf32>) outs(%e0 : tensor<1x8x8xf32>) {axis = 2 : i64} : tensor<1x8x8xf32>
  %e00 = tensor.empty() : tensor<1x8x8xf32>
  %same = hip.concat(%ctx) ins(%f, %f : tensor<1x8x4xf32>, tensor<1x8x4xf32>) outs(%e00 : tensor<1x8x8xf32>) {axis = 2 : i64} : tensor<1x8x8xf32>
  %ec = tensor.empty() : tensor<1x8x8xf32>
  %cos = hip.cos(%ctx) ins(%emb : tensor<1x8x8xf32>) outs(%ec : tensor<1x8x8xf32>) : tensor<1x8x8xf32>
  %es = tensor.empty() : tensor<1x8x8xf32>
  %sin = hip.sin(%ctx) ins(%same : tensor<1x8x8xf32>) outs(%es : tensor<1x8x8xf32>) : tensor<1x8x8xf32>
  %e1 = tensor.empty() : tensor<1x8x8xf32>
  %qc = hip.mul(%ctx) ins(%q, %cos : tensor<1x8x8xf32>, tensor<1x8x8xf32>) outs(%e1 : tensor<1x8x8xf32>) -> tensor<1x8x8xf32>
  %lo = tensor.extract_slice %q[0, 0, 0] [1, 8, 4] [1, 1, 1] : tensor<1x8x8xf32> to tensor<1x8x4xf32>
  %hi = tensor.extract_slice %q[0, 0, 4] [1, 8, 4] [1, 1, 1] : tensor<1x8x8xf32> to tensor<1x8x4xf32>
  %e2 = tensor.empty() : tensor<1x8x4xf32>
  %n = hip.neg(%ctx) ins(%hi : tensor<1x8x4xf32>) outs(%e2 : tensor<1x8x4xf32>) : tensor<1x8x4xf32>
  %e3 = tensor.empty() : tensor<1x8x8xf32>
  %r = hip.concat(%ctx) ins(%n, %lo : tensor<1x8x4xf32>, tensor<1x8x4xf32>) outs(%e3 : tensor<1x8x8xf32>) {axis = 2 : i64} : tensor<1x8x8xf32>
  %e4 = tensor.empty() : tensor<1x8x8xf32>
  %rs = hip.mul(%ctx) ins(%r, %sin : tensor<1x8x8xf32>, tensor<1x8x8xf32>) outs(%e4 : tensor<1x8x8xf32>) -> tensor<1x8x8xf32>
  %e5 = tensor.empty() : tensor<1x8x8xf32>
  %y = hip.add(%ctx) ins(%qc, %rs : tensor<1x8x8xf32>, tensor<1x8x8xf32>) outs(%e5 : tensor<1x8x8xf32>) -> tensor<1x8x8xf32>
  return %y : tensor<1x8x8xf32>
}

// Kept: the negated half is the first one, a rotation the other way.
// CHECK-LABEL: func.func @other_rotation
// CHECK-NOT: hip.rope
// CHECK: hip.add
func.func @other_rotation(%ctx: !hip.context, %freqs: tensor<1x8x4xf32>,
                          %q: tensor<1x8x8xf32>) -> tensor<1x8x8xf32> {
  %e0 = tensor.empty() : tensor<1x8x8xf32>
  %emb = hip.concat(%ctx) ins(%freqs, %freqs : tensor<1x8x4xf32>, tensor<1x8x4xf32>) outs(%e0 : tensor<1x8x8xf32>) {axis = 2 : i64} : tensor<1x8x8xf32>
  %ec = tensor.empty() : tensor<1x8x8xf32>
  %cos = hip.cos(%ctx) ins(%emb : tensor<1x8x8xf32>) outs(%ec : tensor<1x8x8xf32>) : tensor<1x8x8xf32>
  %es = tensor.empty() : tensor<1x8x8xf32>
  %sin = hip.sin(%ctx) ins(%emb : tensor<1x8x8xf32>) outs(%es : tensor<1x8x8xf32>) : tensor<1x8x8xf32>
  %e1 = tensor.empty() : tensor<1x8x8xf32>
  %qc = hip.mul(%ctx) ins(%q, %cos : tensor<1x8x8xf32>, tensor<1x8x8xf32>) outs(%e1 : tensor<1x8x8xf32>) -> tensor<1x8x8xf32>
  %lo = tensor.extract_slice %q[0, 0, 0] [1, 8, 4] [1, 1, 1] : tensor<1x8x8xf32> to tensor<1x8x4xf32>
  %hi = tensor.extract_slice %q[0, 0, 4] [1, 8, 4] [1, 1, 1] : tensor<1x8x8xf32> to tensor<1x8x4xf32>
  %e2 = tensor.empty() : tensor<1x8x4xf32>
  %n = hip.neg(%ctx) ins(%lo : tensor<1x8x4xf32>) outs(%e2 : tensor<1x8x4xf32>) : tensor<1x8x4xf32>
  %e3 = tensor.empty() : tensor<1x8x8xf32>
  %r = hip.concat(%ctx) ins(%hi, %n : tensor<1x8x4xf32>, tensor<1x8x4xf32>) outs(%e3 : tensor<1x8x8xf32>) {axis = 2 : i64} : tensor<1x8x8xf32>
  %e4 = tensor.empty() : tensor<1x8x8xf32>
  %rs = hip.mul(%ctx) ins(%r, %sin : tensor<1x8x8xf32>, tensor<1x8x8xf32>) outs(%e4 : tensor<1x8x8xf32>) -> tensor<1x8x8xf32>
  %e5 = tensor.empty() : tensor<1x8x8xf32>
  %y = hip.add(%ctx) ins(%qc, %rs : tensor<1x8x8xf32>, tensor<1x8x8xf32>) outs(%e5 : tensor<1x8x8xf32>) -> tensor<1x8x8xf32>
  return %y : tensor<1x8x8xf32>
}

// Kept: q * cos is read again, so it would be computed anyway.
// CHECK-LABEL: func.func @shared_product
// CHECK-NOT: hip.rope
// CHECK: hip.add
func.func @shared_product(%ctx: !hip.context, %freqs: tensor<1x8x4xf32>,
                          %q: tensor<1x8x8xf32>)
    -> (tensor<1x8x8xf32>, tensor<1x8x8xf32>) {
  %e0 = tensor.empty() : tensor<1x8x8xf32>
  %emb = hip.concat(%ctx) ins(%freqs, %freqs : tensor<1x8x4xf32>, tensor<1x8x4xf32>) outs(%e0 : tensor<1x8x8xf32>) {axis = 2 : i64} : tensor<1x8x8xf32>
  %ec = tensor.empty() : tensor<1x8x8xf32>
  %cos = hip.cos(%ctx) ins(%emb : tensor<1x8x8xf32>) outs(%ec : tensor<1x8x8xf32>) : tensor<1x8x8xf32>
  %es = tensor.empty() : tensor<1x8x8xf32>
  %sin = hip.sin(%ctx) ins(%emb : tensor<1x8x8xf32>) outs(%es : tensor<1x8x8xf32>) : tensor<1x8x8xf32>
  %e1 = tensor.empty() : tensor<1x8x8xf32>
  %qc = hip.mul(%ctx) ins(%q, %cos : tensor<1x8x8xf32>, tensor<1x8x8xf32>) outs(%e1 : tensor<1x8x8xf32>) -> tensor<1x8x8xf32>
  %lo = tensor.extract_slice %q[0, 0, 0] [1, 8, 4] [1, 1, 1] : tensor<1x8x8xf32> to tensor<1x8x4xf32>
  %hi = tensor.extract_slice %q[0, 0, 4] [1, 8, 4] [1, 1, 1] : tensor<1x8x8xf32> to tensor<1x8x4xf32>
  %e2 = tensor.empty() : tensor<1x8x4xf32>
  %n = hip.neg(%ctx) ins(%hi : tensor<1x8x4xf32>) outs(%e2 : tensor<1x8x4xf32>) : tensor<1x8x4xf32>
  %e3 = tensor.empty() : tensor<1x8x8xf32>
  %r = hip.concat(%ctx) ins(%n, %lo : tensor<1x8x4xf32>, tensor<1x8x4xf32>) outs(%e3 : tensor<1x8x8xf32>) {axis = 2 : i64} : tensor<1x8x8xf32>
  %e4 = tensor.empty() : tensor<1x8x8xf32>
  %rs = hip.mul(%ctx) ins(%r, %sin : tensor<1x8x8xf32>, tensor<1x8x8xf32>) outs(%e4 : tensor<1x8x8xf32>) -> tensor<1x8x8xf32>
  %e5 = tensor.empty() : tensor<1x8x8xf32>
  %y = hip.add(%ctx) ins(%qc, %rs : tensor<1x8x8xf32>, tensor<1x8x8xf32>) outs(%e5 : tensor<1x8x8xf32>) -> tensor<1x8x8xf32>
  return %y, %qc : tensor<1x8x8xf32>, tensor<1x8x8xf32>
}

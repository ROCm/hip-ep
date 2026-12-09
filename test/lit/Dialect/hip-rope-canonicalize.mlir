// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --canonicalize --verify-each -o %t
// RUN: FileCheck %s < %t
// RUN: hip-mlir-opt %t --canonicalize --verify-each -o %t.again
// RUN: diff %t %t.again

// Partial rotary embedding, q in [batch, heads, seq, head_dim]: the rope of
// the first 8 of 16 channels, concatenated with the other 8, is one rope of q
// rotating 8 channels.
// CHECK-LABEL: func.func @partial_bnsh
// CHECK-SAME: %[[Q:[a-z0-9]+]]: tensor<1x4x8x16xf32>, %[[COS:[a-z0-9]+]]: tensor<1x8x4xf32>, %[[SIN:[a-z0-9]+]]: tensor<1x8x4xf32>
// CHECK-NOT: tensor.extract_slice
// CHECK: %[[Y:.*]] = hip.rope(%{{.*}}) ins(%[[Q]], %[[COS]], %[[SIN]] : tensor<1x4x8x16xf32>, tensor<1x8x4xf32>, tensor<1x8x4xf32>) outs(%{{.*}} : tensor<1x4x8x16xf32>) {interleaved = 0 : i64, num_heads = 4 : i64, rotary_embedding_dim = 8 : i64}
// CHECK-NOT: hip.concat
// CHECK: return %[[Y]]
func.func @partial_bnsh(%ctx: !hip.context, %q: tensor<1x4x8x16xf32>,
                        %cos: tensor<1x8x4xf32>, %sin: tensor<1x8x4xf32>)
    -> tensor<1x4x8x16xf32> {
  %lo = tensor.extract_slice %q[0, 0, 0, 0] [1, 4, 8, 8] [1, 1, 1, 1] : tensor<1x4x8x16xf32> to tensor<1x4x8x8xf32>
  %hi = tensor.extract_slice %q[0, 0, 0, 8] [1, 4, 8, 8] [1, 1, 1, 1] : tensor<1x4x8x16xf32> to tensor<1x4x8x8xf32>
  %e = tensor.empty() : tensor<1x4x8x8xf32>
  %r = hip.rope(%ctx) ins(%lo, %cos, %sin : tensor<1x4x8x8xf32>, tensor<1x8x4xf32>, tensor<1x8x4xf32>) outs(%e : tensor<1x4x8x8xf32>)
      {interleaved = 0 : i64, num_heads = 4 : i64, rotary_embedding_dim = 8 : i64} : tensor<1x4x8x8xf32>
  %ec = tensor.empty() : tensor<1x4x8x16xf32>
  %y = hip.concat(%ctx) ins(%r, %hi : tensor<1x4x8x8xf32>, tensor<1x4x8x8xf32>) outs(%ec : tensor<1x4x8x16xf32>) {axis = 3 : i64} : tensor<1x4x8x16xf32>
  return %y : tensor<1x4x8x16xf32>
}

// q in [batch, seq, heads, head_dim], 4 of 16 channels rotating: the rope
// reads the slice as [b, s, n * 4]; the result is a rope of q read as
// [b, s, n * 16], expanded back. The pieces are insert_slices.
// CHECK-LABEL: func.func @partial_bsnh
// CHECK-SAME: %[[Q:[a-z0-9]+]]: tensor<1x8x2x16xf16>
// CHECK: %[[F:.*]] = tensor.collapse_shape %[[Q]] {{\[}}[0], [1], [2, 3]] : tensor<1x8x2x16xf16> into tensor<1x8x32xf16>
// CHECK: %[[R:.*]] = hip.rope(%{{.*}}) ins(%[[F]], %{{.*}}, %{{.*}} : tensor<1x8x32xf16>, tensor<1x8x2xf16>, tensor<1x8x2xf16>) outs(%{{.*}} : tensor<1x8x32xf16>) {interleaved = 0 : i64, num_heads = 2 : i64, rotary_embedding_dim = 4 : i64}
// CHECK: %[[Y:.*]] = tensor.expand_shape %[[R]] {{\[}}[0], [1], [2, 3]] output_shape [1, 8, 2, 16] : tensor<1x8x32xf16> into tensor<1x8x2x16xf16>
// CHECK-NOT: tensor.insert_slice
// CHECK: return %[[Y]]
func.func @partial_bsnh(%ctx: !hip.context, %q: tensor<1x8x2x16xf16>,
                        %cos: tensor<1x8x2xf16>, %sin: tensor<1x8x2xf16>)
    -> tensor<1x8x2x16xf16> {
  %lo = tensor.extract_slice %q[0, 0, 0, 0] [1, 8, 2, 4] [1, 1, 1, 1] : tensor<1x8x2x16xf16> to tensor<1x8x2x4xf16>
  %hi = tensor.extract_slice %q[0, 0, 0, 4] [1, 8, 2, 12] [1, 1, 1, 1] : tensor<1x8x2x16xf16> to tensor<1x8x2x12xf16>
  %f = tensor.collapse_shape %lo [[0], [1], [2, 3]] : tensor<1x8x2x4xf16> into tensor<1x8x8xf16>
  %e = tensor.empty() : tensor<1x8x8xf16>
  %r = hip.rope(%ctx) ins(%f, %cos, %sin : tensor<1x8x8xf16>, tensor<1x8x2xf16>, tensor<1x8x2xf16>) outs(%e : tensor<1x8x8xf16>)
      {interleaved = 0 : i64, num_heads = 2 : i64, rotary_embedding_dim = 4 : i64} : tensor<1x8x8xf16>
  %x = tensor.expand_shape %r [[0], [1], [2, 3]] output_shape [1, 8, 2, 4] : tensor<1x8x8xf16> into tensor<1x8x2x4xf16>
  %ec = tensor.empty() : tensor<1x8x2x16xf16>
  %i0 = tensor.insert_slice %x into %ec[0, 0, 0, 0] [1, 8, 2, 4] [1, 1, 1, 1] : tensor<1x8x2x4xf16> into tensor<1x8x2x16xf16>
  %y = tensor.insert_slice %hi into %i0[0, 0, 0, 4] [1, 8, 2, 12] [1, 1, 1, 1] : tensor<1x8x2x12xf16> into tensor<1x8x2x16xf16>
  return %y : tensor<1x8x2x16xf16>
}

// A rope of all channels with constant tables, scaled by one constant: the
// scale is folded into the tables and the multiply goes away.
// CHECK-LABEL: func.func @scaled
// CHECK-SAME: %[[Q:[a-z0-9]+]]: tensor<1x2x2x4xf32>
// CHECK-DAG: %[[CS:.*]] = hip.constant {value = dense<{{\[\[\[}}5.000000e-01, 1.000000e+00], [1.500000e+00, 2.000000e+00]]]> : tensor<1x2x2xf32>}
// CHECK-DAG: %[[SS:.*]] = hip.constant {value = dense<{{\[\[\[}}2.500000e+00, 3.000000e+00], [3.500000e+00, 4.000000e+00]]]> : tensor<1x2x2xf32>}
// CHECK: %[[Y:.*]] = hip.rope(%{{.*}}) ins(%[[Q]], %[[CS]], %[[SS]] : tensor<1x2x2x4xf32>, tensor<1x2x2xf32>, tensor<1x2x2xf32>)
// CHECK-NOT: hip.mul
// CHECK: return %[[Y]]
func.func @scaled(%ctx: !hip.context, %q: tensor<1x2x2x4xf32>)
    -> tensor<1x2x2x4xf32> {
  %cos = hip.constant {value = dense<[[[1.0, 2.0], [3.0, 4.0]]]> : tensor<1x2x2xf32>} : tensor<1x2x2xf32>
  %sin = hip.constant {value = dense<[[[5.0, 6.0], [7.0, 8.0]]]> : tensor<1x2x2xf32>} : tensor<1x2x2xf32>
  %c = hip.constant {value = dense<5.000000e-01> : tensor<f32>} : tensor<f32>
  %e = tensor.empty() : tensor<1x2x2x4xf32>
  %r = hip.rope(%ctx) ins(%q, %cos, %sin : tensor<1x2x2x4xf32>, tensor<1x2x2xf32>, tensor<1x2x2xf32>) outs(%e : tensor<1x2x2x4xf32>)
      {interleaved = 0 : i64, num_heads = 2 : i64, rotary_embedding_dim = 4 : i64} : tensor<1x2x2x4xf32>
  %em = tensor.empty() : tensor<1x2x2x4xf32>
  %y = hip.mul(%ctx) ins(%r, %c : tensor<1x2x2x4xf32>, tensor<f32>) outs(%em : tensor<1x2x2x4xf32>) -> tensor<1x2x2x4xf32>
  return %y : tensor<1x2x2x4xf32>
}

// The tables as the recognition of the rotate-half form leaves them: the
// first half of each row of a [1, 1, seq, head_dim] constant, read through a
// slice and a reshape. The scaled tables are new constants of the half rows.
// CHECK-LABEL: func.func @scaled_tables_behind_views
// CHECK-SAME: %[[Q:[a-z0-9]+]]: tensor<1x2x2x4xf32>
// CHECK-DAG: %[[CS:.*]] = hip.constant {value = dense<{{\[\[\[}}5.000000e-01, 1.000000e+00], [2.500000e+00, 3.000000e+00]]]> : tensor<1x2x2xf32>}
// CHECK-DAG: %[[SS:.*]] = hip.constant {value = dense<{{\[\[\[}}4.500000e+00, 5.000000e+00], [6.500000e+00, 7.000000e+00]]]> : tensor<1x2x2xf32>}
// CHECK: %[[Y:.*]] = hip.rope(%{{.*}}) ins(%[[Q]], %[[CS]], %[[SS]] : tensor<1x2x2x4xf32>, tensor<1x2x2xf32>, tensor<1x2x2xf32>)
// CHECK-NOT: hip.mul
// CHECK: return %[[Y]]
func.func @scaled_tables_behind_views(%ctx: !hip.context, %q: tensor<1x2x2x4xf32>)
    -> tensor<1x2x2x4xf32> {
  %cos4 = hip.constant {value = dense<[[[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]]]> : tensor<1x1x2x4xf32>} : tensor<1x1x2x4xf32>
  %sin4 = hip.constant {value = dense<[[[[9.0, 10.0, 11.0, 12.0], [13.0, 14.0, 15.0, 16.0]]]]> : tensor<1x1x2x4xf32>} : tensor<1x1x2x4xf32>
  %cosh = tensor.extract_slice %cos4[0, 0, 0, 0] [1, 1, 2, 2] [1, 1, 1, 1] : tensor<1x1x2x4xf32> to tensor<1x1x2x2xf32>
  %cos = tensor.collapse_shape %cosh [[0, 1], [2], [3]] : tensor<1x1x2x2xf32> into tensor<1x2x2xf32>
  %sinh = tensor.extract_slice %sin4[0, 0, 0, 0] [1, 1, 2, 2] [1, 1, 1, 1] : tensor<1x1x2x4xf32> to tensor<1x1x2x2xf32>
  %sin = tensor.collapse_shape %sinh [[0, 1], [2], [3]] : tensor<1x1x2x2xf32> into tensor<1x2x2xf32>
  %c = hip.constant {value = dense<5.000000e-01> : tensor<f32>} : tensor<f32>
  %e = tensor.empty() : tensor<1x2x2x4xf32>
  %r = hip.rope(%ctx) ins(%q, %cos, %sin : tensor<1x2x2x4xf32>, tensor<1x2x2xf32>, tensor<1x2x2xf32>) outs(%e : tensor<1x2x2x4xf32>)
      {interleaved = 0 : i64, num_heads = 2 : i64, rotary_embedding_dim = 4 : i64} : tensor<1x2x2x4xf32>
  %em = tensor.empty() : tensor<1x2x2x4xf32>
  %y = hip.mul(%ctx) ins(%r, %c : tensor<1x2x2x4xf32>, tensor<f32>) outs(%em : tensor<1x2x2x4xf32>) -> tensor<1x2x2x4xf32>
  return %y : tensor<1x2x2x4xf32>
}

// KEEP: tables known only at run time. Scaling them would be two launches
// on every inference, where the multiply can ride in the kernel that reads
// it.
// CHECK-LABEL: func.func @scaled_runtime_tables_kept
// CHECK: %[[R:.*]] = hip.rope
// CHECK: %[[Y:.*]] = hip.mul(%{{.*}}) ins(%[[R]],
// CHECK: return %[[Y]]
func.func @scaled_runtime_tables_kept(%ctx: !hip.context, %q: tensor<1x4x8x16xf32>,
                  %cos: tensor<1x8x8xf32>, %sin: tensor<1x8x8xf32>)
    -> tensor<1x4x8x16xf32> {
  %c = hip.constant {value = dense<5.000000e-01> : tensor<f32>} : tensor<f32>
  %e = tensor.empty() : tensor<1x4x8x16xf32>
  %r = hip.rope(%ctx) ins(%q, %cos, %sin : tensor<1x4x8x16xf32>, tensor<1x8x8xf32>, tensor<1x8x8xf32>) outs(%e : tensor<1x4x8x16xf32>)
      {interleaved = 0 : i64, num_heads = 4 : i64, rotary_embedding_dim = 16 : i64} : tensor<1x4x8x16xf32>
  %em = tensor.empty() : tensor<1x4x8x16xf32>
  %y = hip.mul(%ctx) ins(%r, %c : tensor<1x4x8x16xf32>, tensor<f32>) outs(%em : tensor<1x4x8x16xf32>) -> tensor<1x4x8x16xf32>
  return %y : tensor<1x4x8x16xf32>
}

// KEEP: a scale of a partial rope would leave the copied channels unscaled
// if moved onto the tables.
// CHECK-LABEL: func.func @scaled_partial_kept
// CHECK: hip.rope
// CHECK: hip.mul
// CHECK-SAME: tensor<1x4x8x16xf32>, tensor<f32>
func.func @scaled_partial_kept(%ctx: !hip.context, %q: tensor<1x4x8x16xf32>)
    -> tensor<1x4x8x16xf32> {
  %cos = hip.constant {value = dense<1.000000e+00> : tensor<1x8x4xf32>} : tensor<1x8x4xf32>
  %sin = hip.constant {value = dense<2.000000e+00> : tensor<1x8x4xf32>} : tensor<1x8x4xf32>
  %c = hip.constant {value = dense<5.000000e-01> : tensor<f32>} : tensor<f32>
  %e = tensor.empty() : tensor<1x4x8x16xf32>
  %r = hip.rope(%ctx) ins(%q, %cos, %sin : tensor<1x4x8x16xf32>, tensor<1x8x4xf32>, tensor<1x8x4xf32>) outs(%e : tensor<1x4x8x16xf32>)
      {interleaved = 0 : i64, num_heads = 4 : i64, rotary_embedding_dim = 8 : i64} : tensor<1x4x8x16xf32>
  %em = tensor.empty() : tensor<1x4x8x16xf32>
  %y = hip.mul(%ctx) ins(%r, %c : tensor<1x4x8x16xf32>, tensor<f32>) outs(%em : tensor<1x4x8x16xf32>) -> tensor<1x4x8x16xf32>
  return %y : tensor<1x4x8x16xf32>
}

// KEEP: the passed-through channels come from another tensor.
// CHECK-LABEL: func.func @other_tensor_kept
// CHECK: hip.rope
// CHECK-SAME: tensor<1x4x8x8xf32>
// CHECK: hip.concat
func.func @other_tensor_kept(%ctx: !hip.context, %q: tensor<1x4x8x16xf32>,
                             %k: tensor<1x4x8x16xf32>,
                             %cos: tensor<1x8x4xf32>, %sin: tensor<1x8x4xf32>)
    -> tensor<1x4x8x16xf32> {
  %lo = tensor.extract_slice %q[0, 0, 0, 0] [1, 4, 8, 8] [1, 1, 1, 1] : tensor<1x4x8x16xf32> to tensor<1x4x8x8xf32>
  %hi = tensor.extract_slice %k[0, 0, 0, 8] [1, 4, 8, 8] [1, 1, 1, 1] : tensor<1x4x8x16xf32> to tensor<1x4x8x8xf32>
  %e = tensor.empty() : tensor<1x4x8x8xf32>
  %r = hip.rope(%ctx) ins(%lo, %cos, %sin : tensor<1x4x8x8xf32>, tensor<1x8x4xf32>, tensor<1x8x4xf32>) outs(%e : tensor<1x4x8x8xf32>)
      {interleaved = 0 : i64, num_heads = 4 : i64, rotary_embedding_dim = 8 : i64} : tensor<1x4x8x8xf32>
  %ec = tensor.empty() : tensor<1x4x8x16xf32>
  %y = hip.concat(%ctx) ins(%r, %hi : tensor<1x4x8x8xf32>, tensor<1x4x8x8xf32>) outs(%ec : tensor<1x4x8x16xf32>) {axis = 3 : i64} : tensor<1x4x8x16xf32>
  return %y : tensor<1x4x8x16xf32>
}

// KEEP: the rope result is also returned, so it is needed anyway.
// CHECK-LABEL: func.func @rope_read_twice_kept
// CHECK: hip.concat
func.func @rope_read_twice_kept(%ctx: !hip.context, %q: tensor<1x4x8x16xf32>,
                                %cos: tensor<1x8x4xf32>, %sin: tensor<1x8x4xf32>)
    -> (tensor<1x4x8x16xf32>, tensor<1x4x8x8xf32>) {
  %lo = tensor.extract_slice %q[0, 0, 0, 0] [1, 4, 8, 8] [1, 1, 1, 1] : tensor<1x4x8x16xf32> to tensor<1x4x8x8xf32>
  %hi = tensor.extract_slice %q[0, 0, 0, 8] [1, 4, 8, 8] [1, 1, 1, 1] : tensor<1x4x8x16xf32> to tensor<1x4x8x8xf32>
  %e = tensor.empty() : tensor<1x4x8x8xf32>
  %r = hip.rope(%ctx) ins(%lo, %cos, %sin : tensor<1x4x8x8xf32>, tensor<1x8x4xf32>, tensor<1x8x4xf32>) outs(%e : tensor<1x4x8x8xf32>)
      {interleaved = 0 : i64, num_heads = 4 : i64, rotary_embedding_dim = 8 : i64} : tensor<1x4x8x8xf32>
  %ec = tensor.empty() : tensor<1x4x8x16xf32>
  %y = hip.concat(%ctx) ins(%r, %hi : tensor<1x4x8x8xf32>, tensor<1x4x8x8xf32>) outs(%ec : tensor<1x4x8x16xf32>) {axis = 3 : i64} : tensor<1x4x8x16xf32>
  return %y, %r : tensor<1x4x8x16xf32>, tensor<1x4x8x8xf32>
}

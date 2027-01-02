// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --canonicalize --verify-each -o %t
// RUN: FileCheck %s < %t
// RUN: hip-mlir-opt %t --canonicalize --verify-each -o %t.again
// RUN: diff %t %t.again

// q * cos + rotate_pairs(q) * sin with q in [batch, seq, heads, head_dim].
// cos and sin come from several tensors: each repeats its angles through a
// broadcast unit axis, two of them make up the last axis, and two groups of
// tokens are stacked. hip.rope reads every second element of them.
// CHECK-LABEL: func.func @bsnh
// CHECK-SAME: %[[Q:[a-z0-9]+]]: tensor<1x8x4x16xf16>
// CHECK-DAG: %[[F:.*]] = tensor.collapse_shape %[[Q]] {{\[}}[0], [1], [2, 3]] : tensor<1x8x4x16xf16> into tensor<1x8x64xf16>
// CHECK-DAG: %[[C:.*]] = tensor.extract_slice %{{.*}}[0, 0, 0, 0] [1, 8, 1, 8] [1, 1, 1, 2] : tensor<1x8x1x16xf16> to tensor<1x8x1x8xf16>
// CHECK: hip.rope(%{{.*}}) ins(%[[F]], %{{.*}}, %{{.*}} : tensor<1x8x64xf16>, tensor<1x8x8xf16>, tensor<1x8x8xf16>) outs(%{{.*}} : tensor<1x8x64xf16>) {interleaved = 1 : i64, num_heads = 4 : i64, rotary_embedding_dim = 16 : i64}
// CHECK-NOT: hip.neg
// CHECK-NOT: hip.add
func.func @bsnh(%ctx: !hip.context, %fa0: tensor<3x4xf32>, %fa1: tensor<3x4xf32>,
                %fb0: tensor<5x4xf32>, %fb1: tensor<5x4xf32>,
                %q: tensor<1x8x4x16xf16>) -> tensor<1x8x4x16xf16> {
  %shape3 = arith.constant dense<[3, 4, 2]> : tensor<3xi64>
  %shape5 = arith.constant dense<[5, 4, 2]> : tensor<3xi64>
  %cosa0e = tensor.empty() : tensor<3x4xf32>
  %cosa0a = hip.cos(%ctx) ins(%fa0 : tensor<3x4xf32>) outs(%cosa0e : tensor<3x4xf32>) : tensor<3x4xf32>
  %cosa0u = tensor.expand_shape %cosa0a [[0], [1, 2]] output_shape [3, 4, 1] : tensor<3x4xf32> into tensor<3x4x1xf32>
  %cosa0ee = tensor.empty() : tensor<3x4x2xf32>
  %cosa0d = hip.expand(%ctx) ins(%cosa0u, %shape3 : tensor<3x4x1xf32>, tensor<3xi64>) outs(%cosa0ee : tensor<3x4x2xf32>) : tensor<3x4x2xf32>
  %cosa0c = tensor.collapse_shape %cosa0d [[0], [1, 2]] : tensor<3x4x2xf32> into tensor<3x8xf32>
  %cosa0ec = tensor.empty() : tensor<3x8xf16>
  %cosa0 = hip.cast(%ctx) ins(%cosa0c : tensor<3x8xf32>) outs(%cosa0ec : tensor<3x8xf16>) {to = 10 : i64} : tensor<3x8xf16>
  %cosa1e = tensor.empty() : tensor<3x4xf32>
  %cosa1a = hip.cos(%ctx) ins(%fa1 : tensor<3x4xf32>) outs(%cosa1e : tensor<3x4xf32>) : tensor<3x4xf32>
  %cosa1u = tensor.expand_shape %cosa1a [[0], [1, 2]] output_shape [3, 4, 1] : tensor<3x4xf32> into tensor<3x4x1xf32>
  %cosa1ee = tensor.empty() : tensor<3x4x2xf32>
  %cosa1d = hip.expand(%ctx) ins(%cosa1u, %shape3 : tensor<3x4x1xf32>, tensor<3xi64>) outs(%cosa1ee : tensor<3x4x2xf32>) : tensor<3x4x2xf32>
  %cosa1c = tensor.collapse_shape %cosa1d [[0], [1, 2]] : tensor<3x4x2xf32> into tensor<3x8xf32>
  %cosa1ec = tensor.empty() : tensor<3x8xf16>
  %cosa1 = hip.cast(%ctx) ins(%cosa1c : tensor<3x8xf32>) outs(%cosa1ec : tensor<3x8xf16>) {to = 10 : i64} : tensor<3x8xf16>
  %cosae = tensor.empty() : tensor<3x16xf16>
  %cosa = hip.concat(%ctx) ins(%cosa0, %cosa1 : tensor<3x8xf16>, tensor<3x8xf16>) outs(%cosae : tensor<3x16xf16>) {axis = 1 : i64} : tensor<3x16xf16>
  %cosb0e = tensor.empty() : tensor<5x4xf32>
  %cosb0a = hip.cos(%ctx) ins(%fb0 : tensor<5x4xf32>) outs(%cosb0e : tensor<5x4xf32>) : tensor<5x4xf32>
  %cosb0u = tensor.expand_shape %cosb0a [[0], [1, 2]] output_shape [5, 4, 1] : tensor<5x4xf32> into tensor<5x4x1xf32>
  %cosb0ee = tensor.empty() : tensor<5x4x2xf32>
  %cosb0d = hip.expand(%ctx) ins(%cosb0u, %shape5 : tensor<5x4x1xf32>, tensor<3xi64>) outs(%cosb0ee : tensor<5x4x2xf32>) : tensor<5x4x2xf32>
  %cosb0c = tensor.collapse_shape %cosb0d [[0], [1, 2]] : tensor<5x4x2xf32> into tensor<5x8xf32>
  %cosb0ec = tensor.empty() : tensor<5x8xf16>
  %cosb0 = hip.cast(%ctx) ins(%cosb0c : tensor<5x8xf32>) outs(%cosb0ec : tensor<5x8xf16>) {to = 10 : i64} : tensor<5x8xf16>
  %cosb1e = tensor.empty() : tensor<5x4xf32>
  %cosb1a = hip.cos(%ctx) ins(%fb1 : tensor<5x4xf32>) outs(%cosb1e : tensor<5x4xf32>) : tensor<5x4xf32>
  %cosb1u = tensor.expand_shape %cosb1a [[0], [1, 2]] output_shape [5, 4, 1] : tensor<5x4xf32> into tensor<5x4x1xf32>
  %cosb1ee = tensor.empty() : tensor<5x4x2xf32>
  %cosb1d = hip.expand(%ctx) ins(%cosb1u, %shape5 : tensor<5x4x1xf32>, tensor<3xi64>) outs(%cosb1ee : tensor<5x4x2xf32>) : tensor<5x4x2xf32>
  %cosb1c = tensor.collapse_shape %cosb1d [[0], [1, 2]] : tensor<5x4x2xf32> into tensor<5x8xf32>
  %cosb1ec = tensor.empty() : tensor<5x8xf16>
  %cosb1 = hip.cast(%ctx) ins(%cosb1c : tensor<5x8xf32>) outs(%cosb1ec : tensor<5x8xf16>) {to = 10 : i64} : tensor<5x8xf16>
  %cosbe = tensor.empty() : tensor<5x16xf16>
  %cosb = hip.concat(%ctx) ins(%cosb0, %cosb1 : tensor<5x8xf16>, tensor<5x8xf16>) outs(%cosbe : tensor<5x16xf16>) {axis = 1 : i64} : tensor<5x16xf16>
  %cos0 = tensor.empty() : tensor<8x16xf16>
  %cos1 = tensor.insert_slice %cosa into %cos0[0, 0] [3, 16] [1, 1] : tensor<3x16xf16> into tensor<8x16xf16>
  %cos2 = tensor.insert_slice %cosb into %cos1[3, 0] [5, 16] [1, 1] : tensor<5x16xf16> into tensor<8x16xf16>
  %cos = tensor.expand_shape %cos2 [[0, 1], [2, 3]] output_shape [1, 8, 1, 16] : tensor<8x16xf16> into tensor<1x8x1x16xf16>
  %sina0e = tensor.empty() : tensor<3x4xf32>
  %sina0a = hip.sin(%ctx) ins(%fa0 : tensor<3x4xf32>) outs(%sina0e : tensor<3x4xf32>) : tensor<3x4xf32>
  %sina0u = tensor.expand_shape %sina0a [[0], [1, 2]] output_shape [3, 4, 1] : tensor<3x4xf32> into tensor<3x4x1xf32>
  %sina0ee = tensor.empty() : tensor<3x4x2xf32>
  %sina0d = hip.expand(%ctx) ins(%sina0u, %shape3 : tensor<3x4x1xf32>, tensor<3xi64>) outs(%sina0ee : tensor<3x4x2xf32>) : tensor<3x4x2xf32>
  %sina0c = tensor.collapse_shape %sina0d [[0], [1, 2]] : tensor<3x4x2xf32> into tensor<3x8xf32>
  %sina0ec = tensor.empty() : tensor<3x8xf16>
  %sina0 = hip.cast(%ctx) ins(%sina0c : tensor<3x8xf32>) outs(%sina0ec : tensor<3x8xf16>) {to = 10 : i64} : tensor<3x8xf16>
  %sina1e = tensor.empty() : tensor<3x4xf32>
  %sina1a = hip.sin(%ctx) ins(%fa1 : tensor<3x4xf32>) outs(%sina1e : tensor<3x4xf32>) : tensor<3x4xf32>
  %sina1u = tensor.expand_shape %sina1a [[0], [1, 2]] output_shape [3, 4, 1] : tensor<3x4xf32> into tensor<3x4x1xf32>
  %sina1ee = tensor.empty() : tensor<3x4x2xf32>
  %sina1d = hip.expand(%ctx) ins(%sina1u, %shape3 : tensor<3x4x1xf32>, tensor<3xi64>) outs(%sina1ee : tensor<3x4x2xf32>) : tensor<3x4x2xf32>
  %sina1c = tensor.collapse_shape %sina1d [[0], [1, 2]] : tensor<3x4x2xf32> into tensor<3x8xf32>
  %sina1ec = tensor.empty() : tensor<3x8xf16>
  %sina1 = hip.cast(%ctx) ins(%sina1c : tensor<3x8xf32>) outs(%sina1ec : tensor<3x8xf16>) {to = 10 : i64} : tensor<3x8xf16>
  %sinae = tensor.empty() : tensor<3x16xf16>
  %sina = hip.concat(%ctx) ins(%sina0, %sina1 : tensor<3x8xf16>, tensor<3x8xf16>) outs(%sinae : tensor<3x16xf16>) {axis = 1 : i64} : tensor<3x16xf16>
  %sinb0e = tensor.empty() : tensor<5x4xf32>
  %sinb0a = hip.sin(%ctx) ins(%fb0 : tensor<5x4xf32>) outs(%sinb0e : tensor<5x4xf32>) : tensor<5x4xf32>
  %sinb0u = tensor.expand_shape %sinb0a [[0], [1, 2]] output_shape [5, 4, 1] : tensor<5x4xf32> into tensor<5x4x1xf32>
  %sinb0ee = tensor.empty() : tensor<5x4x2xf32>
  %sinb0d = hip.expand(%ctx) ins(%sinb0u, %shape5 : tensor<5x4x1xf32>, tensor<3xi64>) outs(%sinb0ee : tensor<5x4x2xf32>) : tensor<5x4x2xf32>
  %sinb0c = tensor.collapse_shape %sinb0d [[0], [1, 2]] : tensor<5x4x2xf32> into tensor<5x8xf32>
  %sinb0ec = tensor.empty() : tensor<5x8xf16>
  %sinb0 = hip.cast(%ctx) ins(%sinb0c : tensor<5x8xf32>) outs(%sinb0ec : tensor<5x8xf16>) {to = 10 : i64} : tensor<5x8xf16>
  %sinb1e = tensor.empty() : tensor<5x4xf32>
  %sinb1a = hip.sin(%ctx) ins(%fb1 : tensor<5x4xf32>) outs(%sinb1e : tensor<5x4xf32>) : tensor<5x4xf32>
  %sinb1u = tensor.expand_shape %sinb1a [[0], [1, 2]] output_shape [5, 4, 1] : tensor<5x4xf32> into tensor<5x4x1xf32>
  %sinb1ee = tensor.empty() : tensor<5x4x2xf32>
  %sinb1d = hip.expand(%ctx) ins(%sinb1u, %shape5 : tensor<5x4x1xf32>, tensor<3xi64>) outs(%sinb1ee : tensor<5x4x2xf32>) : tensor<5x4x2xf32>
  %sinb1c = tensor.collapse_shape %sinb1d [[0], [1, 2]] : tensor<5x4x2xf32> into tensor<5x8xf32>
  %sinb1ec = tensor.empty() : tensor<5x8xf16>
  %sinb1 = hip.cast(%ctx) ins(%sinb1c : tensor<5x8xf32>) outs(%sinb1ec : tensor<5x8xf16>) {to = 10 : i64} : tensor<5x8xf16>
  %sinbe = tensor.empty() : tensor<5x16xf16>
  %sinb = hip.concat(%ctx) ins(%sinb0, %sinb1 : tensor<5x8xf16>, tensor<5x8xf16>) outs(%sinbe : tensor<5x16xf16>) {axis = 1 : i64} : tensor<5x16xf16>
  %sin0 = tensor.empty() : tensor<8x16xf16>
  %sin1 = tensor.insert_slice %sina into %sin0[0, 0] [3, 16] [1, 1] : tensor<3x16xf16> into tensor<8x16xf16>
  %sin2 = tensor.insert_slice %sinb into %sin1[3, 0] [5, 16] [1, 1] : tensor<5x16xf16> into tensor<8x16xf16>
  %sin = tensor.expand_shape %sin2 [[0, 1], [2, 3]] output_shape [1, 8, 1, 16] : tensor<8x16xf16> into tensor<1x8x1x16xf16>
  %p = tensor.expand_shape %q [[0], [1], [2], [3, 4]] output_shape [1, 8, 4, 8, 2] : tensor<1x8x4x16xf16> into tensor<1x8x4x8x2xf16>
  %im = tensor.extract_slice %p[0, 0, 0, 0, 1] [1, 8, 4, 8, 1] [1, 1, 1, 1, 1] : tensor<1x8x4x8x2xf16> to tensor<1x8x4x8x1xf16>
  %re = tensor.extract_slice %p[0, 0, 0, 0, 0] [1, 8, 4, 8, 1] [1, 1, 1, 1, 1] : tensor<1x8x4x8x2xf16> to tensor<1x8x4x8x1xf16>
  %imf = tensor.collapse_shape %im [[0], [1], [2], [3, 4]] : tensor<1x8x4x8x1xf16> into tensor<1x8x4x8xf16>
  %en = tensor.empty() : tensor<1x8x4x8xf16>
  %n = hip.neg(%ctx) ins(%imf : tensor<1x8x4x8xf16>) outs(%en : tensor<1x8x4x8xf16>) : tensor<1x8x4x8xf16>
  %nu = tensor.expand_shape %n [[0], [1], [2], [3, 4]] output_shape [1, 8, 4, 8, 1] : tensor<1x8x4x8xf16> into tensor<1x8x4x8x1xf16>
  %er = tensor.empty() : tensor<1x8x4x8x2xf16>
  %r5 = hip.concat(%ctx) ins(%nu, %re : tensor<1x8x4x8x1xf16>, tensor<1x8x4x8x1xf16>) outs(%er : tensor<1x8x4x8x2xf16>) {axis = 4 : i64} : tensor<1x8x4x8x2xf16>
  %r = tensor.collapse_shape %r5 [[0], [1], [2], [3, 4]] : tensor<1x8x4x8x2xf16> into tensor<1x8x4x16xf16>
  %e1 = tensor.empty() : tensor<1x8x4x16xf16>
  %qc = hip.mul(%ctx) ins(%q, %cos : tensor<1x8x4x16xf16>, tensor<1x8x1x16xf16>) outs(%e1 : tensor<1x8x4x16xf16>) -> tensor<1x8x4x16xf16>
  %e4 = tensor.empty() : tensor<1x8x4x16xf16>
  %rs = hip.mul(%ctx) ins(%r, %sin : tensor<1x8x4x16xf16>, tensor<1x8x1x16xf16>) outs(%e4 : tensor<1x8x4x16xf16>) -> tensor<1x8x4x16xf16>
  %e5 = tensor.empty() : tensor<1x8x4x16xf16>
  %y = hip.add(%ctx) ins(%qc, %rs : tensor<1x8x4x16xf16>, tensor<1x8x4x16xf16>) outs(%e5 : tensor<1x8x4x16xf16>) -> tensor<1x8x4x16xf16>
  return %y : tensor<1x8x4x16xf16>
}

// q in [batch, heads, seq, head_dim].
// CHECK-LABEL: func.func @bnsh
// CHECK-SAME: %[[Q:[a-z0-9]+]]: tensor<1x4x8x16xf16>
// CHECK: hip.rope(%{{.*}}) ins(%[[Q]], %{{.*}}, %{{.*}} : tensor<1x4x8x16xf16>, tensor<1x8x8xf16>, tensor<1x8x8xf16>) outs(%{{.*}} : tensor<1x4x8x16xf16>) {interleaved = 1 : i64, num_heads = 4 : i64, rotary_embedding_dim = 16 : i64}
// CHECK-NOT: hip.add
func.func @bnsh(%ctx: !hip.context, %f: tensor<8x8xf32>,
                %q: tensor<1x4x8x16xf16>) -> tensor<1x4x8x16xf16> {
  %shape8 = arith.constant dense<[8, 8, 2]> : tensor<3xi64>
  %coste = tensor.empty() : tensor<8x8xf32>
  %costa = hip.cos(%ctx) ins(%f : tensor<8x8xf32>) outs(%coste : tensor<8x8xf32>) : tensor<8x8xf32>
  %costu = tensor.expand_shape %costa [[0], [1, 2]] output_shape [8, 8, 1] : tensor<8x8xf32> into tensor<8x8x1xf32>
  %costee = tensor.empty() : tensor<8x8x2xf32>
  %costd = hip.expand(%ctx) ins(%costu, %shape8 : tensor<8x8x1xf32>, tensor<3xi64>) outs(%costee : tensor<8x8x2xf32>) : tensor<8x8x2xf32>
  %costc = tensor.collapse_shape %costd [[0], [1, 2]] : tensor<8x8x2xf32> into tensor<8x16xf32>
  %costec = tensor.empty() : tensor<8x16xf16>
  %cost = hip.cast(%ctx) ins(%costc : tensor<8x16xf32>) outs(%costec : tensor<8x16xf16>) {to = 10 : i64} : tensor<8x16xf16>
  %sinte = tensor.empty() : tensor<8x8xf32>
  %sinta = hip.sin(%ctx) ins(%f : tensor<8x8xf32>) outs(%sinte : tensor<8x8xf32>) : tensor<8x8xf32>
  %sintu = tensor.expand_shape %sinta [[0], [1, 2]] output_shape [8, 8, 1] : tensor<8x8xf32> into tensor<8x8x1xf32>
  %sintee = tensor.empty() : tensor<8x8x2xf32>
  %sintd = hip.expand(%ctx) ins(%sintu, %shape8 : tensor<8x8x1xf32>, tensor<3xi64>) outs(%sintee : tensor<8x8x2xf32>) : tensor<8x8x2xf32>
  %sintc = tensor.collapse_shape %sintd [[0], [1, 2]] : tensor<8x8x2xf32> into tensor<8x16xf32>
  %sintec = tensor.empty() : tensor<8x16xf16>
  %sint = hip.cast(%ctx) ins(%sintc : tensor<8x16xf32>) outs(%sintec : tensor<8x16xf16>) {to = 10 : i64} : tensor<8x16xf16>
  %cos = tensor.expand_shape %cost [[0, 1, 2], [3]] output_shape [1, 1, 8, 16] : tensor<8x16xf16> into tensor<1x1x8x16xf16>
  %sin = tensor.expand_shape %sint [[0, 1, 2], [3]] output_shape [1, 1, 8, 16] : tensor<8x16xf16> into tensor<1x1x8x16xf16>
  %p = tensor.expand_shape %q [[0], [1], [2], [3, 4]] output_shape [1, 4, 8, 8, 2] : tensor<1x4x8x16xf16> into tensor<1x4x8x8x2xf16>
  %im = tensor.extract_slice %p[0, 0, 0, 0, 1] [1, 4, 8, 8, 1] [1, 1, 1, 1, 1] : tensor<1x4x8x8x2xf16> to tensor<1x4x8x8x1xf16>
  %re = tensor.extract_slice %p[0, 0, 0, 0, 0] [1, 4, 8, 8, 1] [1, 1, 1, 1, 1] : tensor<1x4x8x8x2xf16> to tensor<1x4x8x8x1xf16>
  %imf = tensor.collapse_shape %im [[0], [1], [2], [3, 4]] : tensor<1x4x8x8x1xf16> into tensor<1x4x8x8xf16>
  %en = tensor.empty() : tensor<1x4x8x8xf16>
  %n = hip.neg(%ctx) ins(%imf : tensor<1x4x8x8xf16>) outs(%en : tensor<1x4x8x8xf16>) : tensor<1x4x8x8xf16>
  %nu = tensor.expand_shape %n [[0], [1], [2], [3, 4]] output_shape [1, 4, 8, 8, 1] : tensor<1x4x8x8xf16> into tensor<1x4x8x8x1xf16>
  %er = tensor.empty() : tensor<1x4x8x8x2xf16>
  %r5 = hip.concat(%ctx) ins(%nu, %re : tensor<1x4x8x8x1xf16>, tensor<1x4x8x8x1xf16>) outs(%er : tensor<1x4x8x8x2xf16>) {axis = 4 : i64} : tensor<1x4x8x8x2xf16>
  %r = tensor.collapse_shape %r5 [[0], [1], [2], [3, 4]] : tensor<1x4x8x8x2xf16> into tensor<1x4x8x16xf16>
  %e1 = tensor.empty() : tensor<1x4x8x16xf16>
  %qc = hip.mul(%ctx) ins(%q, %cos : tensor<1x4x8x16xf16>, tensor<1x1x8x16xf16>) outs(%e1 : tensor<1x4x8x16xf16>) -> tensor<1x4x8x16xf16>
  %e4 = tensor.empty() : tensor<1x4x8x16xf16>
  %rs = hip.mul(%ctx) ins(%r, %sin : tensor<1x4x8x16xf16>, tensor<1x1x8x16xf16>) outs(%e4 : tensor<1x4x8x16xf16>) -> tensor<1x4x8x16xf16>
  %e5 = tensor.empty() : tensor<1x4x8x16xf16>
  %y = hip.add(%ctx) ins(%qc, %rs : tensor<1x4x8x16xf16>, tensor<1x4x8x16xf16>) outs(%e5 : tensor<1x4x8x16xf16>) -> tensor<1x4x8x16xf16>
  return %y : tensor<1x4x8x16xf16>
}

// Kept: the first of each pair is negated, a rotation the other way.
// CHECK-LABEL: func.func @other_rotation
// CHECK-NOT: hip.rope
// CHECK: hip.add
func.func @other_rotation(%ctx: !hip.context, %f: tensor<8x8xf32>,
                          %q: tensor<1x4x8x16xf16>) -> tensor<1x4x8x16xf16> {
  %shape8 = arith.constant dense<[8, 8, 2]> : tensor<3xi64>
  %coste = tensor.empty() : tensor<8x8xf32>
  %costa = hip.cos(%ctx) ins(%f : tensor<8x8xf32>) outs(%coste : tensor<8x8xf32>) : tensor<8x8xf32>
  %costu = tensor.expand_shape %costa [[0], [1, 2]] output_shape [8, 8, 1] : tensor<8x8xf32> into tensor<8x8x1xf32>
  %costee = tensor.empty() : tensor<8x8x2xf32>
  %costd = hip.expand(%ctx) ins(%costu, %shape8 : tensor<8x8x1xf32>, tensor<3xi64>) outs(%costee : tensor<8x8x2xf32>) : tensor<8x8x2xf32>
  %costc = tensor.collapse_shape %costd [[0], [1, 2]] : tensor<8x8x2xf32> into tensor<8x16xf32>
  %costec = tensor.empty() : tensor<8x16xf16>
  %cost = hip.cast(%ctx) ins(%costc : tensor<8x16xf32>) outs(%costec : tensor<8x16xf16>) {to = 10 : i64} : tensor<8x16xf16>
  %sinte = tensor.empty() : tensor<8x8xf32>
  %sinta = hip.sin(%ctx) ins(%f : tensor<8x8xf32>) outs(%sinte : tensor<8x8xf32>) : tensor<8x8xf32>
  %sintu = tensor.expand_shape %sinta [[0], [1, 2]] output_shape [8, 8, 1] : tensor<8x8xf32> into tensor<8x8x1xf32>
  %sintee = tensor.empty() : tensor<8x8x2xf32>
  %sintd = hip.expand(%ctx) ins(%sintu, %shape8 : tensor<8x8x1xf32>, tensor<3xi64>) outs(%sintee : tensor<8x8x2xf32>) : tensor<8x8x2xf32>
  %sintc = tensor.collapse_shape %sintd [[0], [1, 2]] : tensor<8x8x2xf32> into tensor<8x16xf32>
  %sintec = tensor.empty() : tensor<8x16xf16>
  %sint = hip.cast(%ctx) ins(%sintc : tensor<8x16xf32>) outs(%sintec : tensor<8x16xf16>) {to = 10 : i64} : tensor<8x16xf16>
  %cos = tensor.expand_shape %cost [[0, 1, 2], [3]] output_shape [1, 1, 8, 16] : tensor<8x16xf16> into tensor<1x1x8x16xf16>
  %sin = tensor.expand_shape %sint [[0, 1, 2], [3]] output_shape [1, 1, 8, 16] : tensor<8x16xf16> into tensor<1x1x8x16xf16>
  %p = tensor.expand_shape %q [[0], [1], [2], [3, 4]] output_shape [1, 4, 8, 8, 2] : tensor<1x4x8x16xf16> into tensor<1x4x8x8x2xf16>
  %im = tensor.extract_slice %p[0, 0, 0, 0, 0] [1, 4, 8, 8, 1] [1, 1, 1, 1, 1] : tensor<1x4x8x8x2xf16> to tensor<1x4x8x8x1xf16>
  %re = tensor.extract_slice %p[0, 0, 0, 0, 1] [1, 4, 8, 8, 1] [1, 1, 1, 1, 1] : tensor<1x4x8x8x2xf16> to tensor<1x4x8x8x1xf16>
  %imf = tensor.collapse_shape %im [[0], [1], [2], [3, 4]] : tensor<1x4x8x8x1xf16> into tensor<1x4x8x8xf16>
  %en = tensor.empty() : tensor<1x4x8x8xf16>
  %n = hip.neg(%ctx) ins(%imf : tensor<1x4x8x8xf16>) outs(%en : tensor<1x4x8x8xf16>) : tensor<1x4x8x8xf16>
  %nu = tensor.expand_shape %n [[0], [1], [2], [3, 4]] output_shape [1, 4, 8, 8, 1] : tensor<1x4x8x8xf16> into tensor<1x4x8x8x1xf16>
  %er = tensor.empty() : tensor<1x4x8x8x2xf16>
  %r5 = hip.concat(%ctx) ins(%nu, %re : tensor<1x4x8x8x1xf16>, tensor<1x4x8x8x1xf16>) outs(%er : tensor<1x4x8x8x2xf16>) {axis = 4 : i64} : tensor<1x4x8x8x2xf16>
  %r = tensor.collapse_shape %r5 [[0], [1], [2], [3, 4]] : tensor<1x4x8x8x2xf16> into tensor<1x4x8x16xf16>
  %e1 = tensor.empty() : tensor<1x4x8x16xf16>
  %qc = hip.mul(%ctx) ins(%q, %cos : tensor<1x4x8x16xf16>, tensor<1x1x8x16xf16>) outs(%e1 : tensor<1x4x8x16xf16>) -> tensor<1x4x8x16xf16>
  %e4 = tensor.empty() : tensor<1x4x8x16xf16>
  %rs = hip.mul(%ctx) ins(%r, %sin : tensor<1x4x8x16xf16>, tensor<1x1x8x16xf16>) outs(%e4 : tensor<1x4x8x16xf16>) -> tensor<1x4x8x16xf16>
  %e5 = tensor.empty() : tensor<1x4x8x16xf16>
  %y = hip.add(%ctx) ins(%qc, %rs : tensor<1x4x8x16xf16>, tensor<1x4x8x16xf16>) outs(%e5 : tensor<1x4x8x16xf16>) -> tensor<1x4x8x16xf16>
  return %y : tensor<1x4x8x16xf16>
}

// Kept: cos and sin repeat their halves, not their neighbours.
// CHECK-LABEL: func.func @halves_tables
// CHECK-NOT: hip.rope
// CHECK: hip.add
func.func @halves_tables(%ctx: !hip.context, %f: tensor<8x8xf32>,
                         %q: tensor<1x4x8x16xf16>) -> tensor<1x4x8x16xf16> {
  %eh = tensor.empty() : tensor<8x16xf32>
  %emb = hip.concat(%ctx) ins(%f, %f : tensor<8x8xf32>, tensor<8x8xf32>) outs(%eh : tensor<8x16xf32>) {axis = 1 : i64} : tensor<8x16xf32>
  %cose = tensor.empty() : tensor<8x16xf32>
  %cosw = hip.cos(%ctx) ins(%emb : tensor<8x16xf32>) outs(%cose : tensor<8x16xf32>) : tensor<8x16xf32>
  %cosec = tensor.empty() : tensor<8x16xf16>
  %cost = hip.cast(%ctx) ins(%cosw : tensor<8x16xf32>) outs(%cosec : tensor<8x16xf16>) {to = 10 : i64} : tensor<8x16xf16>
  %cos = tensor.expand_shape %cost [[0, 1, 2], [3]] output_shape [1, 1, 8, 16] : tensor<8x16xf16> into tensor<1x1x8x16xf16>
  %sine = tensor.empty() : tensor<8x16xf32>
  %sinw = hip.sin(%ctx) ins(%emb : tensor<8x16xf32>) outs(%sine : tensor<8x16xf32>) : tensor<8x16xf32>
  %sinec = tensor.empty() : tensor<8x16xf16>
  %sint = hip.cast(%ctx) ins(%sinw : tensor<8x16xf32>) outs(%sinec : tensor<8x16xf16>) {to = 10 : i64} : tensor<8x16xf16>
  %sin = tensor.expand_shape %sint [[0, 1, 2], [3]] output_shape [1, 1, 8, 16] : tensor<8x16xf16> into tensor<1x1x8x16xf16>
  %p = tensor.expand_shape %q [[0], [1], [2], [3, 4]] output_shape [1, 4, 8, 8, 2] : tensor<1x4x8x16xf16> into tensor<1x4x8x8x2xf16>
  %im = tensor.extract_slice %p[0, 0, 0, 0, 1] [1, 4, 8, 8, 1] [1, 1, 1, 1, 1] : tensor<1x4x8x8x2xf16> to tensor<1x4x8x8x1xf16>
  %re = tensor.extract_slice %p[0, 0, 0, 0, 0] [1, 4, 8, 8, 1] [1, 1, 1, 1, 1] : tensor<1x4x8x8x2xf16> to tensor<1x4x8x8x1xf16>
  %imf = tensor.collapse_shape %im [[0], [1], [2], [3, 4]] : tensor<1x4x8x8x1xf16> into tensor<1x4x8x8xf16>
  %en = tensor.empty() : tensor<1x4x8x8xf16>
  %n = hip.neg(%ctx) ins(%imf : tensor<1x4x8x8xf16>) outs(%en : tensor<1x4x8x8xf16>) : tensor<1x4x8x8xf16>
  %nu = tensor.expand_shape %n [[0], [1], [2], [3, 4]] output_shape [1, 4, 8, 8, 1] : tensor<1x4x8x8xf16> into tensor<1x4x8x8x1xf16>
  %er = tensor.empty() : tensor<1x4x8x8x2xf16>
  %r5 = hip.concat(%ctx) ins(%nu, %re : tensor<1x4x8x8x1xf16>, tensor<1x4x8x8x1xf16>) outs(%er : tensor<1x4x8x8x2xf16>) {axis = 4 : i64} : tensor<1x4x8x8x2xf16>
  %r = tensor.collapse_shape %r5 [[0], [1], [2], [3, 4]] : tensor<1x4x8x8x2xf16> into tensor<1x4x8x16xf16>
  %e1 = tensor.empty() : tensor<1x4x8x16xf16>
  %qc = hip.mul(%ctx) ins(%q, %cos : tensor<1x4x8x16xf16>, tensor<1x1x8x16xf16>) outs(%e1 : tensor<1x4x8x16xf16>) -> tensor<1x4x8x16xf16>
  %e4 = tensor.empty() : tensor<1x4x8x16xf16>
  %rs = hip.mul(%ctx) ins(%r, %sin : tensor<1x4x8x16xf16>, tensor<1x1x8x16xf16>) outs(%e4 : tensor<1x4x8x16xf16>) -> tensor<1x4x8x16xf16>
  %e5 = tensor.empty() : tensor<1x4x8x16xf16>
  %y = hip.add(%ctx) ins(%qc, %rs : tensor<1x4x8x16xf16>, tensor<1x4x8x16xf16>) outs(%e5 : tensor<1x4x8x16xf16>) -> tensor<1x4x8x16xf16>
  return %y : tensor<1x4x8x16xf16>
}

// Kept: nothing is known of how cos and sin are built.
// CHECK-LABEL: func.func @unknown_tables
// CHECK-NOT: hip.rope
// CHECK: hip.add
func.func @unknown_tables(%ctx: !hip.context, %cos: tensor<1x1x8x16xf16>,
                          %sin: tensor<1x1x8x16xf16>,
                          %q: tensor<1x4x8x16xf16>) -> tensor<1x4x8x16xf16> {
  %p = tensor.expand_shape %q [[0], [1], [2], [3, 4]] output_shape [1, 4, 8, 8, 2] : tensor<1x4x8x16xf16> into tensor<1x4x8x8x2xf16>
  %im = tensor.extract_slice %p[0, 0, 0, 0, 1] [1, 4, 8, 8, 1] [1, 1, 1, 1, 1] : tensor<1x4x8x8x2xf16> to tensor<1x4x8x8x1xf16>
  %re = tensor.extract_slice %p[0, 0, 0, 0, 0] [1, 4, 8, 8, 1] [1, 1, 1, 1, 1] : tensor<1x4x8x8x2xf16> to tensor<1x4x8x8x1xf16>
  %imf = tensor.collapse_shape %im [[0], [1], [2], [3, 4]] : tensor<1x4x8x8x1xf16> into tensor<1x4x8x8xf16>
  %en = tensor.empty() : tensor<1x4x8x8xf16>
  %n = hip.neg(%ctx) ins(%imf : tensor<1x4x8x8xf16>) outs(%en : tensor<1x4x8x8xf16>) : tensor<1x4x8x8xf16>
  %nu = tensor.expand_shape %n [[0], [1], [2], [3, 4]] output_shape [1, 4, 8, 8, 1] : tensor<1x4x8x8xf16> into tensor<1x4x8x8x1xf16>
  %er = tensor.empty() : tensor<1x4x8x8x2xf16>
  %r5 = hip.concat(%ctx) ins(%nu, %re : tensor<1x4x8x8x1xf16>, tensor<1x4x8x8x1xf16>) outs(%er : tensor<1x4x8x8x2xf16>) {axis = 4 : i64} : tensor<1x4x8x8x2xf16>
  %r = tensor.collapse_shape %r5 [[0], [1], [2], [3, 4]] : tensor<1x4x8x8x2xf16> into tensor<1x4x8x16xf16>
  %e1 = tensor.empty() : tensor<1x4x8x16xf16>
  %qc = hip.mul(%ctx) ins(%q, %cos : tensor<1x4x8x16xf16>, tensor<1x1x8x16xf16>) outs(%e1 : tensor<1x4x8x16xf16>) -> tensor<1x4x8x16xf16>
  %e4 = tensor.empty() : tensor<1x4x8x16xf16>
  %rs = hip.mul(%ctx) ins(%r, %sin : tensor<1x4x8x16xf16>, tensor<1x1x8x16xf16>) outs(%e4 : tensor<1x4x8x16xf16>) -> tensor<1x4x8x16xf16>
  %e5 = tensor.empty() : tensor<1x4x8x16xf16>
  %y = hip.add(%ctx) ins(%qc, %rs : tensor<1x4x8x16xf16>, tensor<1x4x8x16xf16>) outs(%e5 : tensor<1x4x8x16xf16>) -> tensor<1x4x8x16xf16>
  return %y : tensor<1x4x8x16xf16>
}

// Kept: the pieces of cos split a pair.
// CHECK-LABEL: func.func @odd_pieces
// CHECK-NOT: hip.rope
// CHECK: hip.add
func.func @odd_pieces(%ctx: !hip.context, %f: tensor<8x8xf32>, %one: tensor<8x1xf16>,
                      %rest: tensor<8x15xf16>,
                      %q: tensor<1x4x8x16xf16>) -> tensor<1x4x8x16xf16> {
  %shape8 = arith.constant dense<[8, 8, 2]> : tensor<3xi64>
  %sinte = tensor.empty() : tensor<8x8xf32>
  %sinta = hip.sin(%ctx) ins(%f : tensor<8x8xf32>) outs(%sinte : tensor<8x8xf32>) : tensor<8x8xf32>
  %sintu = tensor.expand_shape %sinta [[0], [1, 2]] output_shape [8, 8, 1] : tensor<8x8xf32> into tensor<8x8x1xf32>
  %sintee = tensor.empty() : tensor<8x8x2xf32>
  %sintd = hip.expand(%ctx) ins(%sintu, %shape8 : tensor<8x8x1xf32>, tensor<3xi64>) outs(%sintee : tensor<8x8x2xf32>) : tensor<8x8x2xf32>
  %sintc = tensor.collapse_shape %sintd [[0], [1, 2]] : tensor<8x8x2xf32> into tensor<8x16xf32>
  %sintec = tensor.empty() : tensor<8x16xf16>
  %sint = hip.cast(%ctx) ins(%sintc : tensor<8x16xf32>) outs(%sintec : tensor<8x16xf16>) {to = 10 : i64} : tensor<8x16xf16>
  %sin = tensor.expand_shape %sint [[0, 1, 2], [3]] output_shape [1, 1, 8, 16] : tensor<8x16xf16> into tensor<1x1x8x16xf16>
  %eo = tensor.empty() : tensor<8x16xf16>
  %o1 = tensor.insert_slice %one into %eo[0, 0] [8, 1] [1, 1] : tensor<8x1xf16> into tensor<8x16xf16>
  %o2 = tensor.insert_slice %rest into %o1[0, 1] [8, 15] [1, 1] : tensor<8x15xf16> into tensor<8x16xf16>
  %cos = tensor.expand_shape %o2 [[0, 1, 2], [3]] output_shape [1, 1, 8, 16] : tensor<8x16xf16> into tensor<1x1x8x16xf16>
  %p = tensor.expand_shape %q [[0], [1], [2], [3, 4]] output_shape [1, 4, 8, 8, 2] : tensor<1x4x8x16xf16> into tensor<1x4x8x8x2xf16>
  %im = tensor.extract_slice %p[0, 0, 0, 0, 1] [1, 4, 8, 8, 1] [1, 1, 1, 1, 1] : tensor<1x4x8x8x2xf16> to tensor<1x4x8x8x1xf16>
  %re = tensor.extract_slice %p[0, 0, 0, 0, 0] [1, 4, 8, 8, 1] [1, 1, 1, 1, 1] : tensor<1x4x8x8x2xf16> to tensor<1x4x8x8x1xf16>
  %imf = tensor.collapse_shape %im [[0], [1], [2], [3, 4]] : tensor<1x4x8x8x1xf16> into tensor<1x4x8x8xf16>
  %en = tensor.empty() : tensor<1x4x8x8xf16>
  %n = hip.neg(%ctx) ins(%imf : tensor<1x4x8x8xf16>) outs(%en : tensor<1x4x8x8xf16>) : tensor<1x4x8x8xf16>
  %nu = tensor.expand_shape %n [[0], [1], [2], [3, 4]] output_shape [1, 4, 8, 8, 1] : tensor<1x4x8x8xf16> into tensor<1x4x8x8x1xf16>
  %er = tensor.empty() : tensor<1x4x8x8x2xf16>
  %r5 = hip.concat(%ctx) ins(%nu, %re : tensor<1x4x8x8x1xf16>, tensor<1x4x8x8x1xf16>) outs(%er : tensor<1x4x8x8x2xf16>) {axis = 4 : i64} : tensor<1x4x8x8x2xf16>
  %r = tensor.collapse_shape %r5 [[0], [1], [2], [3, 4]] : tensor<1x4x8x8x2xf16> into tensor<1x4x8x16xf16>
  %e1 = tensor.empty() : tensor<1x4x8x16xf16>
  %qc = hip.mul(%ctx) ins(%q, %cos : tensor<1x4x8x16xf16>, tensor<1x1x8x16xf16>) outs(%e1 : tensor<1x4x8x16xf16>) -> tensor<1x4x8x16xf16>
  %e4 = tensor.empty() : tensor<1x4x8x16xf16>
  %rs = hip.mul(%ctx) ins(%r, %sin : tensor<1x4x8x16xf16>, tensor<1x1x8x16xf16>) outs(%e4 : tensor<1x4x8x16xf16>) -> tensor<1x4x8x16xf16>
  %e5 = tensor.empty() : tensor<1x4x8x16xf16>
  %y = hip.add(%ctx) ins(%qc, %rs : tensor<1x4x8x16xf16>, tensor<1x4x8x16xf16>) outs(%e5 : tensor<1x4x8x16xf16>) -> tensor<1x4x8x16xf16>
  return %y : tensor<1x4x8x16xf16>
}

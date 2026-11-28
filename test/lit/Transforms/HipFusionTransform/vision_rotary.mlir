// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// Qwen-VL style vision encoders apply RoPE to each [S,H,D] head tensor as
//
//   F = concat(f, f);  c = expand(cast(cos(F)));  s = expand(cast(sin(F)))
//   y = x * c + concat(-x[..., D/2:], x[..., :D/2]) * s
//
// hip-fusion-transform folds it into one hip.rope on a [1,S,H*D] view of x,
// with half-width cos / sin rows built from f.

// CHECK-LABEL: func.func @dynamic
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<?x2x8xf16>, %[[F:.*]]: tensor<?x4xf32>)
// CHECK-NOT: hip.neg
// CHECK-NOT: hip.mul
// CHECK-DAG: %[[COS:.*]] = hip.cos(%[[CTX]]) ins(%[[F]] : tensor<?x4xf32>)
// CHECK-DAG: %[[SIN:.*]] = hip.sin(%[[CTX]]) ins(%[[F]] : tensor<?x4xf32>)
// CHECK: %[[ROPE:.*]] = hip.rope(%[[CTX]]) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<1x?x16xf16>, tensor<1x?x4xf16>, tensor<1x?x4xf16>)
// CHECK-SAME: interleaved = 0 : i64, num_heads = 2 : i64, rotary_embedding_dim = 8 : i64
// CHECK: hip.transpose(%[[CTX]]) ins(%{{.*}} : tensor<?x2x8xf16>)
func.func @dynamic(%ctx: !hip.context, %x: tensor<?x2x8xf16>, %f: tensor<?x4xf32>) -> tensor<2x?x8xf16> {
  %c0 = arith.constant 0 : index
  %s = tensor.dim %x, %c0 : tensor<?x2x8xf16>
  %sf = tensor.dim %f, %c0 : tensor<?x4xf32>
  %lo = tensor.extract_slice %x[0, 0, 0] [%s, 2, 4] [1, 1, 1] : tensor<?x2x8xf16> to tensor<?x2x4xf16>
  %hi = tensor.extract_slice %x[0, 0, 4] [%s, 2, 4] [1, 1, 1] : tensor<?x2x8xf16> to tensor<?x2x4xf16>
  %e0 = tensor.empty(%s) : tensor<?x2x4xf16>
  %n = hip.neg(%ctx) ins(%hi : tensor<?x2x4xf16>) outs(%e0 : tensor<?x2x4xf16>) : tensor<?x2x4xf16>
  %e1 = tensor.empty(%s) : tensor<?x2x8xf16>
  %r0 = tensor.insert_slice %n into %e1[0, 0, 0] [%s, 2, 4] [1, 1, 1] : tensor<?x2x4xf16> into tensor<?x2x8xf16>
  %rx = tensor.insert_slice %lo into %r0[0, 0, 4] [%s, 2, 4] [1, 1, 1] : tensor<?x2x4xf16> into tensor<?x2x8xf16>
  %e2 = tensor.empty(%sf) : tensor<?x8xf32>
  %F0 = tensor.insert_slice %f into %e2[0, 0] [%sf, 4] [1, 1] : tensor<?x4xf32> into tensor<?x8xf32>
  %F = tensor.insert_slice %f into %F0[0, 4] [%sf, 4] [1, 1] : tensor<?x4xf32> into tensor<?x8xf32>
  %e3 = tensor.empty(%sf) : tensor<?x8xf32>
  %cos = hip.cos(%ctx) ins(%F : tensor<?x8xf32>) outs(%e3 : tensor<?x8xf32>) : tensor<?x8xf32>
  %e4 = tensor.empty(%sf) : tensor<?x8xf16>
  %cos16 = hip.cast(%ctx) ins(%cos : tensor<?x8xf32>) outs(%e4 : tensor<?x8xf16>) {to = 10 : i64} : tensor<?x8xf16>
  %c = tensor.expand_shape %cos16 [[0], [1, 2]] output_shape [%sf, 1, 8] : tensor<?x8xf16> into tensor<?x1x8xf16>
  %e5 = tensor.empty(%sf) : tensor<?x8xf32>
  %sin = hip.sin(%ctx) ins(%F : tensor<?x8xf32>) outs(%e5 : tensor<?x8xf32>) : tensor<?x8xf32>
  %e6 = tensor.empty(%sf) : tensor<?x8xf16>
  %sin16 = hip.cast(%ctx) ins(%sin : tensor<?x8xf32>) outs(%e6 : tensor<?x8xf16>) {to = 10 : i64} : tensor<?x8xf16>
  %sn = tensor.expand_shape %sin16 [[0], [1, 2]] output_shape [%sf, 1, 8] : tensor<?x8xf16> into tensor<?x1x8xf16>
  %e7 = tensor.empty(%s) : tensor<?x2x8xf16>
  %direct = hip.mul(%ctx) ins(%x, %c : tensor<?x2x8xf16>, tensor<?x1x8xf16>) outs(%e7 : tensor<?x2x8xf16>) -> tensor<?x2x8xf16>
  %e8 = tensor.empty(%s) : tensor<?x2x8xf16>
  %crossed = hip.mul(%ctx) ins(%rx, %sn : tensor<?x2x8xf16>, tensor<?x1x8xf16>) outs(%e8 : tensor<?x2x8xf16>) -> tensor<?x2x8xf16>
  %e9 = tensor.empty(%s) : tensor<?x2x8xf16>
  %y = hip.add(%ctx) ins(%direct, %crossed : tensor<?x2x8xf16>, tensor<?x2x8xf16>) outs(%e9 : tensor<?x2x8xf16>) -> tensor<?x2x8xf16>
  %e10 = tensor.empty(%s) : tensor<2x?x8xf16>
  %t = hip.transpose(%ctx) ins(%y : tensor<?x2x8xf16>) outs(%e10 : tensor<2x?x8xf16>) {perm = [1, 0, 2]} : tensor<2x?x8xf16>
  return %t : tensor<2x?x8xf16>
}

// -----

// cos and sin built from different angle rows: no single table, left alone.
// CHECK-LABEL: func.func @different_angles
// CHECK-NOT: hip.rope
// CHECK: hip.neg
func.func @different_angles(%ctx: !hip.context, %x: tensor<4x2x8xf16>, %f: tensor<4x4xf32>, %g: tensor<4x4xf32>) -> tensor<2x4x8xf16> {
  %lo = tensor.extract_slice %x[0, 0, 0] [4, 2, 4] [1, 1, 1] : tensor<4x2x8xf16> to tensor<4x2x4xf16>
  %hi = tensor.extract_slice %x[0, 0, 4] [4, 2, 4] [1, 1, 1] : tensor<4x2x8xf16> to tensor<4x2x4xf16>
  %e0 = tensor.empty() : tensor<4x2x4xf16>
  %n = hip.neg(%ctx) ins(%hi : tensor<4x2x4xf16>) outs(%e0 : tensor<4x2x4xf16>) : tensor<4x2x4xf16>
  %e1 = tensor.empty() : tensor<4x2x8xf16>
  %r0 = tensor.insert_slice %n into %e1[0, 0, 0] [4, 2, 4] [1, 1, 1] : tensor<4x2x4xf16> into tensor<4x2x8xf16>
  %rx = tensor.insert_slice %lo into %r0[0, 0, 4] [4, 2, 4] [1, 1, 1] : tensor<4x2x4xf16> into tensor<4x2x8xf16>
  %e2 = tensor.empty() : tensor<4x8xf32>
  %F0 = tensor.insert_slice %f into %e2[0, 0] [4, 4] [1, 1] : tensor<4x4xf32> into tensor<4x8xf32>
  %F = tensor.insert_slice %g into %F0[0, 4] [4, 4] [1, 1] : tensor<4x4xf32> into tensor<4x8xf32>
  %e3 = tensor.empty() : tensor<4x8xf32>
  %cos = hip.cos(%ctx) ins(%F : tensor<4x8xf32>) outs(%e3 : tensor<4x8xf32>) : tensor<4x8xf32>
  %e4 = tensor.empty() : tensor<4x8xf16>
  %cos16 = hip.cast(%ctx) ins(%cos : tensor<4x8xf32>) outs(%e4 : tensor<4x8xf16>) {to = 10 : i64} : tensor<4x8xf16>
  %c = tensor.expand_shape %cos16 [[0], [1, 2]] output_shape [4, 1, 8] : tensor<4x8xf16> into tensor<4x1x8xf16>
  %e5 = tensor.empty() : tensor<4x8xf32>
  %sin = hip.sin(%ctx) ins(%F : tensor<4x8xf32>) outs(%e5 : tensor<4x8xf32>) : tensor<4x8xf32>
  %e6 = tensor.empty() : tensor<4x8xf16>
  %sin16 = hip.cast(%ctx) ins(%sin : tensor<4x8xf32>) outs(%e6 : tensor<4x8xf16>) {to = 10 : i64} : tensor<4x8xf16>
  %sn = tensor.expand_shape %sin16 [[0], [1, 2]] output_shape [4, 1, 8] : tensor<4x8xf16> into tensor<4x1x8xf16>
  %e7 = tensor.empty() : tensor<4x2x8xf16>
  %direct = hip.mul(%ctx) ins(%x, %c : tensor<4x2x8xf16>, tensor<4x1x8xf16>) outs(%e7 : tensor<4x2x8xf16>) -> tensor<4x2x8xf16>
  %e8 = tensor.empty() : tensor<4x2x8xf16>
  %crossed = hip.mul(%ctx) ins(%rx, %sn : tensor<4x2x8xf16>, tensor<4x1x8xf16>) outs(%e8 : tensor<4x2x8xf16>) -> tensor<4x2x8xf16>
  %e9 = tensor.empty() : tensor<4x2x8xf16>
  %y = hip.add(%ctx) ins(%direct, %crossed : tensor<4x2x8xf16>, tensor<4x2x8xf16>) outs(%e9 : tensor<4x2x8xf16>) -> tensor<4x2x8xf16>
  %e10 = tensor.empty() : tensor<2x4x8xf16>
  %t = hip.transpose(%ctx) ins(%y : tensor<4x2x8xf16>) outs(%e10 : tensor<2x4x8xf16>) {perm = [1, 0, 2]} : tensor<2x4x8xf16>
  return %t : tensor<2x4x8xf16>
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// Vision encoders run frame-masked self-attention as transposes, two matmuls
// and a scaled, id-masked softmax. hip-fusion-transform turns the chain into
// one hip.multi_head_attention that carries the frame ids as its id mask.

// CHECK-LABEL: func.func @vision_dynamic
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[Q:.*]]: tensor<?x16x72xf16>, %[[K:.*]]: tensor<?x16x72xf16>, %[[V:.*]]: tensor<?x16x72xf16>, %[[IDS:.*]]: tensor<?xi64>)
// CHECK-NOT: hip.matmul
// CHECK-NOT: hip.scaled_masked_softmax
// CHECK-DAG: %[[QF:.*]] = tensor.collapse_shape %[[Q]] {{\[}}[0], [1, 2]] : tensor<?x16x72xf16> into tensor<?x1152xf16>
// CHECK-DAG: %[[Q3:.*]] = tensor.expand_shape %[[QF]] {{\[}}[0, 1], [2]] {{.*}} : tensor<?x1152xf16> into tensor<1x?x1152xf16>
// CHECK-DAG: %[[KF:.*]] = tensor.collapse_shape %[[K]] {{\[}}[0], [1, 2]]
// CHECK-DAG: %[[K3:.*]] = tensor.expand_shape %[[KF]]
// CHECK-DAG: %[[VF:.*]] = tensor.collapse_shape %[[V]] {{\[}}[0], [1, 2]]
// CHECK-DAG: %[[V3:.*]] = tensor.expand_shape %[[VF]]
// CHECK: %[[A:.*]] = hip.multi_head_attention(%[[CTX]]) ins(%[[Q3]], %[[K3]], %[[V3]] : tensor<1x?x1152xf16>, tensor<1x?x1152xf16>, tensor<1x?x1152xf16>) ids(%[[IDS]], %[[IDS]] : tensor<?xi64>, tensor<?xi64>) outs(%{{.*}} : tensor<1x?x1152xf16>)
// CHECK-SAME: num_heads = 16 : i64
// CHECK-SAME: scale = 0.117858887 : f32
// CHECK-NOT: unidirectional
// CHECK: %[[AF:.*]] = tensor.collapse_shape %[[A]] {{\[}}[0, 1], [2]] : tensor<1x?x1152xf16> into tensor<?x1152xf16>
// CHECK: %[[R:.*]] = tensor.expand_shape %[[AF]] {{\[}}[0], [1, 2]] {{.*}} : tensor<?x1152xf16> into tensor<?x16x72xf16>
// CHECK: return %[[R]]
func.func @vision_dynamic(%ctx: !hip.context, %q: tensor<?x16x72xf16>,
                          %k: tensor<?x16x72xf16>, %v: tensor<?x16x72xf16>,
                          %ids: tensor<?xi64>) -> tensor<?x16x72xf16> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %nq = tensor.dim %q, %c0 : tensor<?x16x72xf16>
  %e0 = tensor.empty(%nq) : tensor<16x?x72xf16>
  %qt = hip.transpose(%ctx) ins(%q : tensor<?x16x72xf16>) outs(%e0 : tensor<16x?x72xf16>) {perm = [1, 0, 2]} : tensor<16x?x72xf16>
  %nk = tensor.dim %k, %c0 : tensor<?x16x72xf16>
  %e1 = tensor.empty(%nk) : tensor<16x72x?xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<?x16x72xf16>) outs(%e1 : tensor<16x72x?xf16>) {perm = [1, 2, 0]} : tensor<16x72x?xf16>
  %d1 = tensor.dim %qt, %c1 : tensor<16x?x72xf16>
  %d2 = tensor.dim %kt, %c2 : tensor<16x72x?xf16>
  %e2 = tensor.empty(%d1, %d2) : tensor<16x?x?xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<16x?x72xf16>, tensor<16x72x?xf16>) outs(%e2 : tensor<16x?x?xf16>) : tensor<16x?x?xf16>
  %s1 = tensor.dim %s, %c1 : tensor<16x?x?xf16>
  %s2 = tensor.dim %s, %c2 : tensor<16x?x?xf16>
  %e3 = tensor.empty(%s1, %s2) : tensor<16x?x?xf16>
  %p = hip.scaled_masked_softmax(%ctx) ins(%s, %ids, %ids : tensor<16x?x?xf16>, tensor<?xi64>, tensor<?xi64>) outs(%e3 : tensor<16x?x?xf16>) {fill = 0xFF800000 : f32, scale = 0.117858887 : f32} : tensor<16x?x?xf16>
  %nv = tensor.dim %v, %c0 : tensor<?x16x72xf16>
  %e4 = tensor.empty(%nv) : tensor<16x?x72xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<?x16x72xf16>) outs(%e4 : tensor<16x?x72xf16>) {perm = [1, 0, 2]} : tensor<16x?x72xf16>
  %p1 = tensor.dim %p, %c1 : tensor<16x?x?xf16>
  %e5 = tensor.empty(%p1) : tensor<16x?x72xf16>
  %o = hip.matmul(%ctx) ins(%p, %vt : tensor<16x?x?xf16>, tensor<16x?x72xf16>) outs(%e5 : tensor<16x?x72xf16>) : tensor<16x?x72xf16>
  %o1 = tensor.dim %o, %c1 : tensor<16x?x72xf16>
  %e6 = tensor.empty(%o1) : tensor<?x16x72xf16>
  %r = hip.transpose(%ctx) ins(%o : tensor<16x?x72xf16>) outs(%e6 : tensor<?x16x72xf16>) {perm = [1, 0, 2]} : tensor<?x16x72xf16>
  return %r : tensor<?x16x72xf16>
}

// -----

// K read through a [1, 0, 2] transpose with transB = 1, starting from the
// unfused mul/where/softmax chain: both fusions apply in one run.
// CHECK-LABEL: func.func @trans_b_from_softmax_chain
// CHECK-NOT: hip.matmul
// CHECK-NOT: hip.miopen.softmax
// CHECK: hip.multi_head_attention(%{{.*}}) ins({{.*}} : tensor<1x8x64xf16>, tensor<1x8x64xf16>, tensor<1x8x64xf16>) ids(%[[IDS:.*]], %[[IDS]] : tensor<8xi64>, tensor<8xi64>) outs(%{{.*}} : tensor<1x8x64xf16>)
// CHECK-SAME: num_heads = 2 : i64
// CHECK-SAME: scale = 1.250000e-01 : f32
func.func @trans_b_from_softmax_chain(%ctx: !hip.context, %q: tensor<8x2x32xf16>,
                                      %k: tensor<8x2x32xf16>, %v: tensor<8x2x32xf16>,
                                      %ids: tensor<8xi64>) -> tensor<8x2x32xf16> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f16>} : tensor<f16>
  %fill = hip.constant {value = dense<0xFC00> : tensor<f16>} : tensor<f16>
  %e0 = tensor.empty() : tensor<2x8x32xf16>
  %qt = hip.transpose(%ctx) ins(%q : tensor<8x2x32xf16>) outs(%e0 : tensor<2x8x32xf16>) {perm = [1, 0, 2]} : tensor<2x8x32xf16>
  %e1 = tensor.empty() : tensor<2x8x32xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<8x2x32xf16>) outs(%e1 : tensor<2x8x32xf16>) {perm = [1, 0, 2]} : tensor<2x8x32xf16>
  %e2 = tensor.empty() : tensor<2x8x8xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<2x8x32xf16>, tensor<2x8x32xf16>) outs(%e2 : tensor<2x8x8xf16>) {transB = 1 : i64} : tensor<2x8x8xf16>
  %e3 = tensor.empty() : tensor<2x8x8xf16>
  %sc = hip.mul(%ctx) ins(%s, %scale : tensor<2x8x8xf16>, tensor<f16>) outs(%e3 : tensor<2x8x8xf16>) -> tensor<2x8x8xf16>
  %r = tensor.expand_shape %ids [[0, 1]] output_shape [8, 1] : tensor<8xi64> into tensor<8x1xi64>
  %c = tensor.expand_shape %ids [[0, 1]] output_shape [1, 8] : tensor<8xi64> into tensor<1x8xi64>
  %e4 = tensor.empty() : tensor<8x8xui8>
  %m = hip.equal(%ctx) ins(%r, %c : tensor<8x1xi64>, tensor<1x8xi64>) outs(%e4 : tensor<8x8xui8>) : tensor<8x8xui8>
  %e5 = tensor.empty() : tensor<2x8x8xf16>
  %w = hip.where(%ctx) ins(%m, %sc, %fill : tensor<8x8xui8>, tensor<2x8x8xf16>, tensor<f16>) outs(%e5 : tensor<2x8x8xf16>) : tensor<2x8x8xf16>
  %e6 = tensor.empty() : tensor<2x8x8xf16>
  %p = hip.miopen.softmax(%ctx) ins(%w : tensor<2x8x8xf16>) outs(%e6 : tensor<2x8x8xf16>) -> tensor<2x8x8xf16>
  %e7 = tensor.empty() : tensor<2x8x32xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<8x2x32xf16>) outs(%e7 : tensor<2x8x32xf16>) {perm = [1, 0, 2]} : tensor<2x8x32xf16>
  %e8 = tensor.empty() : tensor<2x8x32xf16>
  %o = hip.matmul(%ctx) ins(%p, %vt : tensor<2x8x8xf16>, tensor<2x8x32xf16>) outs(%e8 : tensor<2x8x32xf16>) : tensor<2x8x32xf16>
  %e9 = tensor.empty() : tensor<8x2x32xf16>
  %out = hip.transpose(%ctx) ins(%o : tensor<2x8x32xf16>) outs(%e9 : tensor<8x2x32xf16>) {perm = [1, 0, 2]} : tensor<8x2x32xf16>
  return %out : tensor<8x2x32xf16>
}

// -----

// Different row and column ids could leave a query with no key at all.
// CHECK-LABEL: func.func @decline_distinct_ids
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.scaled_masked_softmax
func.func @decline_distinct_ids(%ctx: !hip.context, %q: tensor<8x2x32xf16>,
                                %k: tensor<8x2x32xf16>, %v: tensor<8x2x32xf16>,
                                %rows: tensor<8xi64>, %cols: tensor<8xi64>) -> tensor<8x2x32xf16> {
  %e0 = tensor.empty() : tensor<2x8x32xf16>
  %qt = hip.transpose(%ctx) ins(%q : tensor<8x2x32xf16>) outs(%e0 : tensor<2x8x32xf16>) {perm = [1, 0, 2]} : tensor<2x8x32xf16>
  %e1 = tensor.empty() : tensor<2x32x8xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<8x2x32xf16>) outs(%e1 : tensor<2x32x8xf16>) {perm = [1, 2, 0]} : tensor<2x32x8xf16>
  %e2 = tensor.empty() : tensor<2x8x8xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<2x8x32xf16>, tensor<2x32x8xf16>) outs(%e2 : tensor<2x8x8xf16>) : tensor<2x8x8xf16>
  %e3 = tensor.empty() : tensor<2x8x8xf16>
  %p = hip.scaled_masked_softmax(%ctx) ins(%s, %rows, %cols : tensor<2x8x8xf16>, tensor<8xi64>, tensor<8xi64>) outs(%e3 : tensor<2x8x8xf16>) {fill = 0xFF800000 : f32, scale = 1.250000e-01 : f32} : tensor<2x8x8xf16>
  %e4 = tensor.empty() : tensor<2x8x32xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<8x2x32xf16>) outs(%e4 : tensor<2x8x32xf16>) {perm = [1, 0, 2]} : tensor<2x8x32xf16>
  %e5 = tensor.empty() : tensor<2x8x32xf16>
  %o = hip.matmul(%ctx) ins(%p, %vt : tensor<2x8x8xf16>, tensor<2x8x32xf16>) outs(%e5 : tensor<2x8x32xf16>) : tensor<2x8x32xf16>
  %e6 = tensor.empty() : tensor<8x2x32xf16>
  %r = hip.transpose(%ctx) ins(%o : tensor<2x8x32xf16>) outs(%e6 : tensor<8x2x32xf16>) {perm = [1, 0, 2]} : tensor<8x2x32xf16>
  return %r : tensor<8x2x32xf16>
}

// -----

// A finite fill above the f16 minimum keeps masked keys in the softmax.
// CHECK-LABEL: func.func @decline_soft_fill
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.scaled_masked_softmax
func.func @decline_soft_fill(%ctx: !hip.context, %q: tensor<8x2x32xf16>,
                             %k: tensor<8x2x32xf16>, %v: tensor<8x2x32xf16>,
                             %ids: tensor<8xi64>) -> tensor<8x2x32xf16> {
  %e0 = tensor.empty() : tensor<2x8x32xf16>
  %qt = hip.transpose(%ctx) ins(%q : tensor<8x2x32xf16>) outs(%e0 : tensor<2x8x32xf16>) {perm = [1, 0, 2]} : tensor<2x8x32xf16>
  %e1 = tensor.empty() : tensor<2x32x8xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<8x2x32xf16>) outs(%e1 : tensor<2x32x8xf16>) {perm = [1, 2, 0]} : tensor<2x32x8xf16>
  %e2 = tensor.empty() : tensor<2x8x8xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<2x8x32xf16>, tensor<2x32x8xf16>) outs(%e2 : tensor<2x8x8xf16>) : tensor<2x8x8xf16>
  %e3 = tensor.empty() : tensor<2x8x8xf16>
  %p = hip.scaled_masked_softmax(%ctx) ins(%s, %ids, %ids : tensor<2x8x8xf16>, tensor<8xi64>, tensor<8xi64>) outs(%e3 : tensor<2x8x8xf16>) {fill = -1.000000e+01 : f32, scale = 1.250000e-01 : f32} : tensor<2x8x8xf16>
  %e4 = tensor.empty() : tensor<2x8x32xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<8x2x32xf16>) outs(%e4 : tensor<2x8x32xf16>) {perm = [1, 0, 2]} : tensor<2x8x32xf16>
  %e5 = tensor.empty() : tensor<2x8x32xf16>
  %o = hip.matmul(%ctx) ins(%p, %vt : tensor<2x8x8xf16>, tensor<2x8x32xf16>) outs(%e5 : tensor<2x8x32xf16>) : tensor<2x8x32xf16>
  %e6 = tensor.empty() : tensor<8x2x32xf16>
  %r = hip.transpose(%ctx) ins(%o : tensor<2x8x32xf16>) outs(%e6 : tensor<8x2x32xf16>) {perm = [1, 0, 2]} : tensor<8x2x32xf16>
  return %r : tensor<8x2x32xf16>
}

// -----

// The probabilities have a second reader, so they must still be produced.
// CHECK-LABEL: func.func @decline_shared_probs
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.scaled_masked_softmax
func.func @decline_shared_probs(%ctx: !hip.context, %q: tensor<8x2x32xf16>,
                                %k: tensor<8x2x32xf16>, %v: tensor<8x2x32xf16>,
                                %ids: tensor<8xi64>) -> (tensor<8x2x32xf16>, tensor<2x8x8xf16>) {
  %e0 = tensor.empty() : tensor<2x8x32xf16>
  %qt = hip.transpose(%ctx) ins(%q : tensor<8x2x32xf16>) outs(%e0 : tensor<2x8x32xf16>) {perm = [1, 0, 2]} : tensor<2x8x32xf16>
  %e1 = tensor.empty() : tensor<2x32x8xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<8x2x32xf16>) outs(%e1 : tensor<2x32x8xf16>) {perm = [1, 2, 0]} : tensor<2x32x8xf16>
  %e2 = tensor.empty() : tensor<2x8x8xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<2x8x32xf16>, tensor<2x32x8xf16>) outs(%e2 : tensor<2x8x8xf16>) : tensor<2x8x8xf16>
  %e3 = tensor.empty() : tensor<2x8x8xf16>
  %p = hip.scaled_masked_softmax(%ctx) ins(%s, %ids, %ids : tensor<2x8x8xf16>, tensor<8xi64>, tensor<8xi64>) outs(%e3 : tensor<2x8x8xf16>) {fill = 0xFF800000 : f32, scale = 1.250000e-01 : f32} : tensor<2x8x8xf16>
  %e4 = tensor.empty() : tensor<2x8x32xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<8x2x32xf16>) outs(%e4 : tensor<2x8x32xf16>) {perm = [1, 0, 2]} : tensor<2x8x32xf16>
  %e5 = tensor.empty() : tensor<2x8x32xf16>
  %o = hip.matmul(%ctx) ins(%p, %vt : tensor<2x8x8xf16>, tensor<2x8x32xf16>) outs(%e5 : tensor<2x8x32xf16>) : tensor<2x8x32xf16>
  %e6 = tensor.empty() : tensor<8x2x32xf16>
  %r = hip.transpose(%ctx) ins(%o : tensor<2x8x32xf16>) outs(%e6 : tensor<8x2x32xf16>) {perm = [1, 0, 2]} : tensor<8x2x32xf16>
  return %r, %p : tensor<8x2x32xf16>, tensor<2x8x8xf16>
}

// -----

// f32 attention has no fused kernel.
// CHECK-LABEL: func.func @decline_f32
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.scaled_masked_softmax
func.func @decline_f32(%ctx: !hip.context, %q: tensor<8x2x32xf32>,
                       %k: tensor<8x2x32xf32>, %v: tensor<8x2x32xf32>,
                       %ids: tensor<8xi64>) -> tensor<8x2x32xf32> {
  %e0 = tensor.empty() : tensor<2x8x32xf32>
  %qt = hip.transpose(%ctx) ins(%q : tensor<8x2x32xf32>) outs(%e0 : tensor<2x8x32xf32>) {perm = [1, 0, 2]} : tensor<2x8x32xf32>
  %e1 = tensor.empty() : tensor<2x32x8xf32>
  %kt = hip.transpose(%ctx) ins(%k : tensor<8x2x32xf32>) outs(%e1 : tensor<2x32x8xf32>) {perm = [1, 2, 0]} : tensor<2x32x8xf32>
  %e2 = tensor.empty() : tensor<2x8x8xf32>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<2x8x32xf32>, tensor<2x32x8xf32>) outs(%e2 : tensor<2x8x8xf32>) : tensor<2x8x8xf32>
  %e3 = tensor.empty() : tensor<2x8x8xf32>
  %p = hip.scaled_masked_softmax(%ctx) ins(%s, %ids, %ids : tensor<2x8x8xf32>, tensor<8xi64>, tensor<8xi64>) outs(%e3 : tensor<2x8x8xf32>) {fill = 0xFF800000 : f32, scale = 1.250000e-01 : f32} : tensor<2x8x8xf32>
  %e4 = tensor.empty() : tensor<2x8x32xf32>
  %vt = hip.transpose(%ctx) ins(%v : tensor<8x2x32xf32>) outs(%e4 : tensor<2x8x32xf32>) {perm = [1, 0, 2]} : tensor<2x8x32xf32>
  %e5 = tensor.empty() : tensor<2x8x32xf32>
  %o = hip.matmul(%ctx) ins(%p, %vt : tensor<2x8x8xf32>, tensor<2x8x32xf32>) outs(%e5 : tensor<2x8x32xf32>) : tensor<2x8x32xf32>
  %e6 = tensor.empty() : tensor<8x2x32xf32>
  %r = hip.transpose(%ctx) ins(%o : tensor<2x8x32xf32>) outs(%e6 : tensor<8x2x32xf32>) {perm = [1, 0, 2]} : tensor<8x2x32xf32>
  return %r : tensor<8x2x32xf32>
}

// -----
// CHECK-LABEL: func.func @zero_scale
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.scaled_masked_softmax
func.func @zero_scale
// CHECK-NOT: hip.matmul
// CHECK-NOT: hip.miopen.softmax
// CHECK: hip.multi_head_attention(%{{.*}}) ins({{.*}} : tensor<1x8x64xf16>, tensor<1x8x64xf16>, tensor<1x8x64xf16>) ids(%[[IDS:.*]], %[[IDS]] : tensor<8xi64>, tensor<8xi64>) outs(%{{.*}} : tensor<1x8x64xf16>)
// CHECK-SAME: num_heads = 2 : i64
// CHECK-SAME: scale = 0.000000e+00 : f32
func.func @zero_scale(%ctx: !hip.context, %q: tensor<8x2x32xf16>,
                                      %k: tensor<8x2x32xf16>, %v: tensor<8x2x32xf16>,
                                      %ids: tensor<8xi64>) -> tensor<8x2x32xf16> {
  %scale = hip.constant {value = dense<0.000000e+00> : tensor<f16>} : tensor<f16>
  %fill = hip.constant {value = dense<0xFC00> : tensor<f16>} : tensor<f16>
  %e0 = tensor.empty() : tensor<2x8x32xf16>
  %qt = hip.transpose(%ctx) ins(%q : tensor<8x2x32xf16>) outs(%e0 : tensor<2x8x32xf16>) {perm = [1, 0, 2]} : tensor<2x8x32xf16>
  %e1 = tensor.empty() : tensor<2x8x32xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<8x2x32xf16>) outs(%e1 : tensor<2x8x32xf16>) {perm = [1, 0, 2]} : tensor<2x8x32xf16>
  %e2 = tensor.empty() : tensor<2x8x8xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<2x8x32xf16>, tensor<2x8x32xf16>) outs(%e2 : tensor<2x8x8xf16>) {transB = 1 : i64} : tensor<2x8x8xf16>
  %e3 = tensor.empty() : tensor<2x8x8xf16>
  %sc = hip.mul(%ctx) ins(%s, %scale : tensor<2x8x8xf16>, tensor<f16>) outs(%e3 : tensor<2x8x8xf16>) -> tensor<2x8x8xf16>
  %r = tensor.expand_shape %ids [[0, 1]] output_shape [8, 1] : tensor<8xi64> into tensor<8x1xi64>
  %c = tensor.expand_shape %ids [[0, 1]] output_shape [1, 8] : tensor<8xi64> into tensor<1x8xi64>
  %e4 = tensor.empty() : tensor<8x8xui8>
  %m = hip.equal(%ctx) ins(%r, %c : tensor<8x1xi64>, tensor<1x8xi64>) outs(%e4 : tensor<8x8xui8>) : tensor<8x8xui8>
  %e5 = tensor.empty() : tensor<2x8x8xf16>
  %w = hip.where(%ctx) ins(%m, %sc, %fill : tensor<8x8xui8>, tensor<2x8x8xf16>, tensor<f16>) outs(%e5 : tensor<2x8x8xf16>) : tensor<2x8x8xf16>
  %e6 = tensor.empty() : tensor<2x8x8xf16>
  %p = hip.miopen.softmax(%ctx) ins(%w : tensor<2x8x8xf16>) outs(%e6 : tensor<2x8x8xf16>) -> tensor<2x8x8xf16>
  %e7 = tensor.empty() : tensor<2x8x32xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<8x2x32xf16>) outs(%e7 : tensor<2x8x32xf16>) {perm = [1, 0, 2]} : tensor<2x8x32xf16>
  %e8 = tensor.empty() : tensor<2x8x32xf16>
  %o = hip.matmul(%ctx) ins(%p, %vt : tensor<2x8x8xf16>, tensor<2x8x32xf16>) outs(%e8 : tensor<2x8x32xf16>) : tensor<2x8x32xf16>
  %e9 = tensor.empty() : tensor<8x2x32xf16>
  %out = hip.transpose(%ctx) ins(%o : tensor<2x8x32xf16>) outs(%e9 : tensor<8x2x32xf16>) {perm = [1, 0, 2]} : tensor<8x2x32xf16>
  return %out : tensor<8x2x32xf16>
}


// -----
// CHECK-LABEL: func.func @finite_fill
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.scaled_masked_softmax
func.func @finite_fill
// CHECK-NOT: hip.matmul
// CHECK-NOT: hip.miopen.softmax
// CHECK: hip.multi_head_attention(%{{.*}}) ins({{.*}} : tensor<1x8x64xf16>, tensor<1x8x64xf16>, tensor<1x8x64xf16>) ids(%[[IDS:.*]], %[[IDS]] : tensor<8xi64>, tensor<8xi64>) outs(%{{.*}} : tensor<1x8x64xf16>)
// CHECK-SAME: num_heads = 2 : i64
// CHECK-SAME: scale = 1.250000e-01 : f32
func.func @finite_fill(%ctx: !hip.context, %q: tensor<8x2x32xf16>,
                                      %k: tensor<8x2x32xf16>, %v: tensor<8x2x32xf16>,
                                      %ids: tensor<8xi64>) -> tensor<8x2x32xf16> {
  %scale = hip.constant {value = dense<1.250000e-01> : tensor<f16>} : tensor<f16>
  %fill = hip.constant {value = dense<-6.550400e+04> : tensor<f16>} : tensor<f16>
  %e0 = tensor.empty() : tensor<2x8x32xf16>
  %qt = hip.transpose(%ctx) ins(%q : tensor<8x2x32xf16>) outs(%e0 : tensor<2x8x32xf16>) {perm = [1, 0, 2]} : tensor<2x8x32xf16>
  %e1 = tensor.empty() : tensor<2x8x32xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<8x2x32xf16>) outs(%e1 : tensor<2x8x32xf16>) {perm = [1, 0, 2]} : tensor<2x8x32xf16>
  %e2 = tensor.empty() : tensor<2x8x8xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<2x8x32xf16>, tensor<2x8x32xf16>) outs(%e2 : tensor<2x8x8xf16>) {transB = 1 : i64} : tensor<2x8x8xf16>
  %e3 = tensor.empty() : tensor<2x8x8xf16>
  %sc = hip.mul(%ctx) ins(%s, %scale : tensor<2x8x8xf16>, tensor<f16>) outs(%e3 : tensor<2x8x8xf16>) -> tensor<2x8x8xf16>
  %r = tensor.expand_shape %ids [[0, 1]] output_shape [8, 1] : tensor<8xi64> into tensor<8x1xi64>
  %c = tensor.expand_shape %ids [[0, 1]] output_shape [1, 8] : tensor<8xi64> into tensor<1x8xi64>
  %e4 = tensor.empty() : tensor<8x8xui8>
  %m = hip.equal(%ctx) ins(%r, %c : tensor<8x1xi64>, tensor<1x8xi64>) outs(%e4 : tensor<8x8xui8>) : tensor<8x8xui8>
  %e5 = tensor.empty() : tensor<2x8x8xf16>
  %w = hip.where(%ctx) ins(%m, %sc, %fill : tensor<8x8xui8>, tensor<2x8x8xf16>, tensor<f16>) outs(%e5 : tensor<2x8x8xf16>) : tensor<2x8x8xf16>
  %e6 = tensor.empty() : tensor<2x8x8xf16>
  %p = hip.miopen.softmax(%ctx) ins(%w : tensor<2x8x8xf16>) outs(%e6 : tensor<2x8x8xf16>) -> tensor<2x8x8xf16>
  %e7 = tensor.empty() : tensor<2x8x32xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<8x2x32xf16>) outs(%e7 : tensor<2x8x32xf16>) {perm = [1, 0, 2]} : tensor<2x8x32xf16>
  %e8 = tensor.empty() : tensor<2x8x32xf16>
  %o = hip.matmul(%ctx) ins(%p, %vt : tensor<2x8x8xf16>, tensor<2x8x32xf16>) outs(%e8 : tensor<2x8x32xf16>) : tensor<2x8x32xf16>
  %e9 = tensor.empty() : tensor<8x2x32xf16>
  %out = hip.transpose(%ctx) ins(%o : tensor<2x8x32xf16>) outs(%e9 : tensor<8x2x32xf16>) {perm = [1, 0, 2]} : tensor<8x2x32xf16>
  return %out : tensor<8x2x32xf16>
}


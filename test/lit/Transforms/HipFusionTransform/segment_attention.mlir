// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// Qwen-VL style vision encoders spell frame-masked self-attention as
//
//   qt = transpose(q, [1,0,2]); kt = transpose(k, [1,2,0]); vt = transpose(v, [1,0,2])
//   p  = scaled_masked_softmax(matmul(qt, kt), ids, ids)
//   o  = transpose(matmul(p, vt), [1,0,2])
//
// with q, k, v [S,H,D]. hip-fusion-transform folds it into one
// hip.segment_attention that reads q as is and k, v head-major, so only the
// k and v transposes survive (k retargeted to [1,0,2]).

// CHECK-LABEL: func.func @static
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[Q:.*]]: tensor<8x2x16xf16>, %[[K:.*]]: tensor<8x2x16xf16>, %[[V:.*]]: tensor<8x2x16xf16>, %[[IDS:.*]]: tensor<8xi64>)
// CHECK-NOT: hip.matmul
// CHECK-NOT: hip.scaled_masked_softmax
// CHECK-DAG: %[[VT:.*]] = hip.transpose(%[[CTX]]) ins(%[[V]] : {{.*}} {perm = [1, 0, 2]}
// CHECK-DAG: %[[KH:.*]] = hip.transpose(%[[CTX]]) ins(%[[K]] : {{.*}} {perm = [1, 0, 2]}
// CHECK: hip.segment_attention(%[[CTX]]) ins(%[[Q]], %[[KH]], %[[VT]], %[[IDS]], %[[IDS]] : tensor<8x2x16xf16>, tensor<2x8x16xf16>, tensor<2x8x16xf16>, tensor<8xi64>, tensor<8xi64>)
// CHECK-SAME: scale = 2.500000e-01 : f32
// CHECK-NOT: hip.matmul
func.func @static(%ctx: !hip.context, %q: tensor<8x2x16xf16>, %k: tensor<8x2x16xf16>,
                  %v: tensor<8x2x16xf16>, %ids: tensor<8xi64>) -> tensor<8x2x16xf16> {
  %e0 = tensor.empty() : tensor<2x8x16xf16>
  %qt = hip.transpose(%ctx) ins(%q : tensor<8x2x16xf16>) outs(%e0 : tensor<2x8x16xf16>) {perm = [1, 0, 2]} : tensor<2x8x16xf16>
  %e1 = tensor.empty() : tensor<2x16x8xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<8x2x16xf16>) outs(%e1 : tensor<2x16x8xf16>) {perm = [1, 2, 0]} : tensor<2x16x8xf16>
  %e2 = tensor.empty() : tensor<2x8x16xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<8x2x16xf16>) outs(%e2 : tensor<2x8x16xf16>) {perm = [1, 0, 2]} : tensor<2x8x16xf16>
  %e3 = tensor.empty() : tensor<2x8x8xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<2x8x16xf16>, tensor<2x16x8xf16>) outs(%e3 : tensor<2x8x8xf16>) : tensor<2x8x8xf16>
  %e4 = tensor.empty() : tensor<2x8x8xf16>
  %p = hip.scaled_masked_softmax(%ctx) ins(%s, %ids, %ids : tensor<2x8x8xf16>, tensor<8xi64>, tensor<8xi64>) outs(%e4 : tensor<2x8x8xf16>) {fill = -6.550400e+04 : f32, scale = 2.500000e-01 : f32} : tensor<2x8x8xf16>
  %e5 = tensor.empty() : tensor<2x8x16xf16>
  %c = hip.matmul(%ctx) ins(%p, %vt : tensor<2x8x8xf16>, tensor<2x8x16xf16>) outs(%e5 : tensor<2x8x16xf16>) : tensor<2x8x16xf16>
  %e6 = tensor.empty() : tensor<8x2x16xf16>
  %o = hip.transpose(%ctx) ins(%c : tensor<2x8x16xf16>) outs(%e6 : tensor<8x2x16xf16>) {perm = [1, 0, 2]} : tensor<8x2x16xf16>
  return %o : tensor<8x2x16xf16>
}

// -----

// A dynamic patch count: every intermediate buffer is sized by tensor.dim
// queries on the previous result. Those are re-pointed at q and k, so the
// chain still folds.
// CHECK-LABEL: func.func @dynamic
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[Q:.*]]: tensor<?x2x16xf16>, %[[K:.*]]: tensor<?x2x16xf16>, %[[V:.*]]: tensor<?x2x16xf16>, %[[IDS:.*]]: tensor<?xi64>)
// CHECK-NOT: hip.matmul
// CHECK-NOT: hip.scaled_masked_softmax
// CHECK: hip.segment_attention(%[[CTX]]) ins(%[[Q]], %{{.*}}, %{{.*}}, %[[IDS]], %[[IDS]] : tensor<?x2x16xf16>, tensor<2x?x16xf16>, tensor<2x?x16xf16>, tensor<?xi64>, tensor<?xi64>)
// CHECK-SAME: scale = 1.250000e-01 : f32
func.func @dynamic(%ctx: !hip.context, %q: tensor<?x2x16xf16>, %k: tensor<?x2x16xf16>,
                   %v: tensor<?x2x16xf16>, %ids: tensor<?xi64>) -> tensor<?x2x16xf16> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %dq = tensor.dim %q, %c0 : tensor<?x2x16xf16>
  %e0 = tensor.empty(%dq) : tensor<2x?x16xf16>
  %qt = hip.transpose(%ctx) ins(%q : tensor<?x2x16xf16>) outs(%e0 : tensor<2x?x16xf16>) {perm = [1, 0, 2]} : tensor<2x?x16xf16>
  %dk = tensor.dim %k, %c0 : tensor<?x2x16xf16>
  %e1 = tensor.empty(%dk) : tensor<2x16x?xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<?x2x16xf16>) outs(%e1 : tensor<2x16x?xf16>) {perm = [1, 2, 0]} : tensor<2x16x?xf16>
  %dv = tensor.dim %v, %c0 : tensor<?x2x16xf16>
  %e2 = tensor.empty(%dv) : tensor<2x?x16xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<?x2x16xf16>) outs(%e2 : tensor<2x?x16xf16>) {perm = [1, 0, 2]} : tensor<2x?x16xf16>
  %s1 = tensor.dim %qt, %c1 : tensor<2x?x16xf16>
  %s2 = tensor.dim %kt, %c2 : tensor<2x16x?xf16>
  %e3 = tensor.empty(%s1, %s2) : tensor<2x?x?xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<2x?x16xf16>, tensor<2x16x?xf16>) outs(%e3 : tensor<2x?x?xf16>) : tensor<2x?x?xf16>
  %p1 = tensor.dim %s, %c1 : tensor<2x?x?xf16>
  %p2 = tensor.dim %s, %c2 : tensor<2x?x?xf16>
  %e4 = tensor.empty(%p1, %p2) : tensor<2x?x?xf16>
  %p = hip.scaled_masked_softmax(%ctx) ins(%s, %ids, %ids : tensor<2x?x?xf16>, tensor<?xi64>, tensor<?xi64>) outs(%e4 : tensor<2x?x?xf16>) {fill = 0xFF800000 : f32, scale = 1.250000e-01 : f32} : tensor<2x?x?xf16>
  %c1d = tensor.dim %p, %c1 : tensor<2x?x?xf16>
  %e5 = tensor.empty(%c1d) : tensor<2x?x16xf16>
  %c = hip.matmul(%ctx) ins(%p, %vt : tensor<2x?x?xf16>, tensor<2x?x16xf16>) outs(%e5 : tensor<2x?x16xf16>) : tensor<2x?x16xf16>
  %od = tensor.dim %c, %c1 : tensor<2x?x16xf16>
  %e6 = tensor.empty(%od) : tensor<?x2x16xf16>
  %o = hip.transpose(%ctx) ins(%c : tensor<2x?x16xf16>) outs(%e6 : tensor<?x2x16xf16>) {perm = [1, 0, 2]} : tensor<?x2x16xf16>
  return %o : tensor<?x2x16xf16>
}

// -----

// Distinct row and column ids can mask a whole row, where the finite fill
// gives a uniform row but the kernel would give none: left alone.
// CHECK-LABEL: func.func @distinct_ids
// CHECK: hip.scaled_masked_softmax
// CHECK-NOT: hip.segment_attention
func.func @distinct_ids(%ctx: !hip.context, %q: tensor<8x2x16xf16>, %k: tensor<8x2x16xf16>,
                        %v: tensor<8x2x16xf16>, %rows: tensor<8xi64>, %cols: tensor<8xi64>) -> tensor<8x2x16xf16> {
  %e0 = tensor.empty() : tensor<2x8x16xf16>
  %qt = hip.transpose(%ctx) ins(%q : tensor<8x2x16xf16>) outs(%e0 : tensor<2x8x16xf16>) {perm = [1, 0, 2]} : tensor<2x8x16xf16>
  %e1 = tensor.empty() : tensor<2x16x8xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<8x2x16xf16>) outs(%e1 : tensor<2x16x8xf16>) {perm = [1, 2, 0]} : tensor<2x16x8xf16>
  %e2 = tensor.empty() : tensor<2x8x16xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<8x2x16xf16>) outs(%e2 : tensor<2x8x16xf16>) {perm = [1, 0, 2]} : tensor<2x8x16xf16>
  %e3 = tensor.empty() : tensor<2x8x8xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<2x8x16xf16>, tensor<2x16x8xf16>) outs(%e3 : tensor<2x8x8xf16>) : tensor<2x8x8xf16>
  %e4 = tensor.empty() : tensor<2x8x8xf16>
  %p = hip.scaled_masked_softmax(%ctx) ins(%s, %rows, %cols : tensor<2x8x8xf16>, tensor<8xi64>, tensor<8xi64>) outs(%e4 : tensor<2x8x8xf16>) {fill = -6.550400e+04 : f32, scale = 2.500000e-01 : f32} : tensor<2x8x8xf16>
  %e5 = tensor.empty() : tensor<2x8x16xf16>
  %c = hip.matmul(%ctx) ins(%p, %vt : tensor<2x8x8xf16>, tensor<2x8x16xf16>) outs(%e5 : tensor<2x8x16xf16>) : tensor<2x8x16xf16>
  %e6 = tensor.empty() : tensor<8x2x16xf16>
  %o = hip.transpose(%ctx) ins(%c : tensor<2x8x16xf16>) outs(%e6 : tensor<8x2x16xf16>) {perm = [1, 0, 2]} : tensor<8x2x16xf16>
  return %o : tensor<8x2x16xf16>
}

// -----

// A fill that does not underflow keeps weight on masked keys: left alone.
// CHECK-LABEL: func.func @fill_too_high
// CHECK: hip.scaled_masked_softmax
// CHECK-NOT: hip.segment_attention
func.func @fill_too_high(%ctx: !hip.context, %q: tensor<8x2x16xf16>, %k: tensor<8x2x16xf16>,
                         %v: tensor<8x2x16xf16>, %ids: tensor<8xi64>) -> tensor<8x2x16xf16> {
  %e0 = tensor.empty() : tensor<2x8x16xf16>
  %qt = hip.transpose(%ctx) ins(%q : tensor<8x2x16xf16>) outs(%e0 : tensor<2x8x16xf16>) {perm = [1, 0, 2]} : tensor<2x8x16xf16>
  %e1 = tensor.empty() : tensor<2x16x8xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<8x2x16xf16>) outs(%e1 : tensor<2x16x8xf16>) {perm = [1, 2, 0]} : tensor<2x16x8xf16>
  %e2 = tensor.empty() : tensor<2x8x16xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<8x2x16xf16>) outs(%e2 : tensor<2x8x16xf16>) {perm = [1, 0, 2]} : tensor<2x8x16xf16>
  %e3 = tensor.empty() : tensor<2x8x8xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<2x8x16xf16>, tensor<2x16x8xf16>) outs(%e3 : tensor<2x8x8xf16>) : tensor<2x8x8xf16>
  %e4 = tensor.empty() : tensor<2x8x8xf16>
  %p = hip.scaled_masked_softmax(%ctx) ins(%s, %ids, %ids : tensor<2x8x8xf16>, tensor<8xi64>, tensor<8xi64>) outs(%e4 : tensor<2x8x8xf16>) {fill = -1.000000e+00 : f32, scale = 2.500000e-01 : f32} : tensor<2x8x8xf16>
  %e5 = tensor.empty() : tensor<2x8x16xf16>
  %c = hip.matmul(%ctx) ins(%p, %vt : tensor<2x8x8xf16>, tensor<2x8x16xf16>) outs(%e5 : tensor<2x8x16xf16>) : tensor<2x8x16xf16>
  %e6 = tensor.empty() : tensor<8x2x16xf16>
  %o = hip.transpose(%ctx) ins(%c : tensor<2x8x16xf16>) outs(%e6 : tensor<8x2x16xf16>) {perm = [1, 0, 2]} : tensor<8x2x16xf16>
  return %o : tensor<8x2x16xf16>
}

// -----

// Head dims above 80 have no kernel instance: left alone.
// CHECK-LABEL: func.func @head_dim_too_wide
// CHECK: hip.scaled_masked_softmax
// CHECK-NOT: hip.segment_attention
func.func @head_dim_too_wide(%ctx: !hip.context, %q: tensor<8x2x96xf16>, %k: tensor<8x2x96xf16>,
                             %v: tensor<8x2x96xf16>, %ids: tensor<8xi64>) -> tensor<8x2x96xf16> {
  %e0 = tensor.empty() : tensor<2x8x96xf16>
  %qt = hip.transpose(%ctx) ins(%q : tensor<8x2x96xf16>) outs(%e0 : tensor<2x8x96xf16>) {perm = [1, 0, 2]} : tensor<2x8x96xf16>
  %e1 = tensor.empty() : tensor<2x96x8xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<8x2x96xf16>) outs(%e1 : tensor<2x96x8xf16>) {perm = [1, 2, 0]} : tensor<2x96x8xf16>
  %e2 = tensor.empty() : tensor<2x8x96xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<8x2x96xf16>) outs(%e2 : tensor<2x8x96xf16>) {perm = [1, 0, 2]} : tensor<2x8x96xf16>
  %e3 = tensor.empty() : tensor<2x8x8xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<2x8x96xf16>, tensor<2x96x8xf16>) outs(%e3 : tensor<2x8x8xf16>) : tensor<2x8x8xf16>
  %e4 = tensor.empty() : tensor<2x8x8xf16>
  %p = hip.scaled_masked_softmax(%ctx) ins(%s, %ids, %ids : tensor<2x8x8xf16>, tensor<8xi64>, tensor<8xi64>) outs(%e4 : tensor<2x8x8xf16>) {fill = -6.550400e+04 : f32, scale = 1.020620e-01 : f32} : tensor<2x8x8xf16>
  %e5 = tensor.empty() : tensor<2x8x96xf16>
  %c = hip.matmul(%ctx) ins(%p, %vt : tensor<2x8x8xf16>, tensor<2x8x96xf16>) outs(%e5 : tensor<2x8x96xf16>) : tensor<2x8x96xf16>
  %e6 = tensor.empty() : tensor<8x2x96xf16>
  %o = hip.transpose(%ctx) ins(%c : tensor<2x8x96xf16>) outs(%e6 : tensor<8x2x96xf16>) {perm = [1, 0, 2]} : tensor<8x2x96xf16>
  return %o : tensor<8x2x96xf16>
}

// -----

// The scores also leave the chain: left alone.
// CHECK-LABEL: func.func @scores_reused
// CHECK: hip.scaled_masked_softmax
// CHECK-NOT: hip.segment_attention
func.func @scores_reused(%ctx: !hip.context, %q: tensor<8x2x16xf16>, %k: tensor<8x2x16xf16>,
                         %v: tensor<8x2x16xf16>, %ids: tensor<8xi64>) -> (tensor<8x2x16xf16>, tensor<2x8x8xf16>) {
  %e0 = tensor.empty() : tensor<2x8x16xf16>
  %qt = hip.transpose(%ctx) ins(%q : tensor<8x2x16xf16>) outs(%e0 : tensor<2x8x16xf16>) {perm = [1, 0, 2]} : tensor<2x8x16xf16>
  %e1 = tensor.empty() : tensor<2x16x8xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<8x2x16xf16>) outs(%e1 : tensor<2x16x8xf16>) {perm = [1, 2, 0]} : tensor<2x16x8xf16>
  %e2 = tensor.empty() : tensor<2x8x16xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<8x2x16xf16>) outs(%e2 : tensor<2x8x16xf16>) {perm = [1, 0, 2]} : tensor<2x8x16xf16>
  %e3 = tensor.empty() : tensor<2x8x8xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<2x8x16xf16>, tensor<2x16x8xf16>) outs(%e3 : tensor<2x8x8xf16>) : tensor<2x8x8xf16>
  %e4 = tensor.empty() : tensor<2x8x8xf16>
  %p = hip.scaled_masked_softmax(%ctx) ins(%s, %ids, %ids : tensor<2x8x8xf16>, tensor<8xi64>, tensor<8xi64>) outs(%e4 : tensor<2x8x8xf16>) {fill = -6.550400e+04 : f32, scale = 2.500000e-01 : f32} : tensor<2x8x8xf16>
  %e5 = tensor.empty() : tensor<2x8x16xf16>
  %c = hip.matmul(%ctx) ins(%p, %vt : tensor<2x8x8xf16>, tensor<2x8x16xf16>) outs(%e5 : tensor<2x8x16xf16>) : tensor<2x8x16xf16>
  %e6 = tensor.empty() : tensor<8x2x16xf16>
  %o = hip.transpose(%ctx) ins(%c : tensor<2x8x16xf16>) outs(%e6 : tensor<8x2x16xf16>) {perm = [1, 0, 2]} : tensor<8x2x16xf16>
  return %o, %s : tensor<8x2x16xf16>, tensor<2x8x8xf16>
}

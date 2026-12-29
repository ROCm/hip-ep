// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// Scaled-dot-product attention as convert-onnx-to-hip leaves it:
//
//   s = matmul(transpose(q4) * cq, transpose(k4) * ck) * cs
//   o = matmul(softmax(s), transpose(v4))
//
// over [B, S, N, H] tensors q4, k4, v4. hip-fusion-transform turns it into one
// hip.multi_head_attention on [B, S, N*H] views of q4, k4 and v4, with the
// constant factors multiplied into its scale. The shapes below have B, S, N
// and H distinct where that keeps a misread layout from passing.

// Each projection reaches its transpose through the expand_shape that split
// its heads, the scale is split over Q and K, K^T is one [0, 2, 3, 1]
// transpose, and the output is transposed back to [B, Sq, N, H]: the op reads
// the projections themselves and that last transpose goes.
// CHECK-LABEL: func.func @split_scale
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[Q:.*]]: tensor<2x6x16xf16>, %[[K:.*]]: tensor<2x6x16xf16>, %[[V:.*]]: tensor<2x6x16xf16>)
// CHECK-NOT: hip.{{transpose|mul|matmul|miopen.softmax}}
// CHECK: %[[INIT:.*]] = tensor.empty() : tensor<2x6x16xf16>
// CHECK: %[[A:.*]] = hip.multi_head_attention(%[[CTX]]) ins(%[[Q]], %[[K]], %[[V]] : tensor<2x6x16xf16>, tensor<2x6x16xf16>, tensor<2x6x16xf16>) outs(%[[INIT]] : tensor<2x6x16xf16>) {num_heads = 2 : i64, scale = 2.500000e-01 : f32} : tensor<2x6x16xf16>
// CHECK: %[[O:.*]] = tensor.expand_shape %[[A]] {{\[}}[0], [1], [2, 3]] output_shape [2, 6, 2, 8] : tensor<2x6x16xf16> into tensor<2x6x2x8xf16>
// CHECK-NOT: hip.
// CHECK: return %[[O]] : tensor<2x6x2x8xf16>
func.func @split_scale(%ctx: !hip.context, %q: tensor<2x6x16xf16>,
                       %k: tensor<2x6x16xf16>, %v: tensor<2x6x16xf16>)
    -> tensor<2x6x2x8xf16> {
  %half = hip.constant {value = dense<5.000000e-01> : tensor<1xf16>} : tensor<1xf16>
  %q4 = tensor.expand_shape %q [[0], [1], [2, 3]] output_shape [2, 6, 2, 8]
      : tensor<2x6x16xf16> into tensor<2x6x2x8xf16>
  %e0 = tensor.empty() : tensor<2x2x6x8xf16>
  %qt = hip.transpose(%ctx) ins(%q4 : tensor<2x6x2x8xf16>)
      outs(%e0 : tensor<2x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<2x2x6x8xf16>
  %e1 = tensor.empty() : tensor<2x2x6x8xf16>
  %qs = hip.mul(%ctx) ins(%qt, %half : tensor<2x2x6x8xf16>, tensor<1xf16>)
      outs(%e1 : tensor<2x2x6x8xf16>) -> tensor<2x2x6x8xf16>
  %k4 = tensor.expand_shape %k [[0], [1], [2, 3]] output_shape [2, 6, 2, 8]
      : tensor<2x6x16xf16> into tensor<2x6x2x8xf16>
  %e2 = tensor.empty() : tensor<2x2x8x6xf16>
  %kt = hip.transpose(%ctx) ins(%k4 : tensor<2x6x2x8xf16>)
      outs(%e2 : tensor<2x2x8x6xf16>) {perm = [0, 2, 3, 1]} : tensor<2x2x8x6xf16>
  %e3 = tensor.empty() : tensor<2x2x8x6xf16>
  %ks = hip.mul(%ctx) ins(%kt, %half : tensor<2x2x8x6xf16>, tensor<1xf16>)
      outs(%e3 : tensor<2x2x8x6xf16>) -> tensor<2x2x8x6xf16>
  %v4 = tensor.expand_shape %v [[0], [1], [2, 3]] output_shape [2, 6, 2, 8]
      : tensor<2x6x16xf16> into tensor<2x6x2x8xf16>
  %e4 = tensor.empty() : tensor<2x2x6x8xf16>
  %vt = hip.transpose(%ctx) ins(%v4 : tensor<2x6x2x8xf16>)
      outs(%e4 : tensor<2x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<2x2x6x8xf16>
  %e5 = tensor.empty() : tensor<2x2x6x6xf16>
  %s = hip.matmul(%ctx) ins(%qs, %ks : tensor<2x2x6x8xf16>, tensor<2x2x8x6xf16>)
      outs(%e5 : tensor<2x2x6x6xf16>) : tensor<2x2x6x6xf16>
  %e6 = tensor.empty() : tensor<2x2x6x6xf16>
  %p = hip.miopen.softmax(%ctx) ins(%s : tensor<2x2x6x6xf16>)
      outs(%e6 : tensor<2x2x6x6xf16>) -> tensor<2x2x6x6xf16>
  %e7 = tensor.empty() : tensor<2x2x6x8xf16>
  %o = hip.matmul(%ctx) ins(%p, %vt : tensor<2x2x6x6xf16>, tensor<2x2x6x8xf16>)
      outs(%e7 : tensor<2x2x6x8xf16>) : tensor<2x2x6x8xf16>
  %e8 = tensor.empty() : tensor<2x6x2x8xf16>
  %ot = hip.transpose(%ctx) ins(%o : tensor<2x2x6x8xf16>)
      outs(%e8 : tensor<2x6x2x8xf16>) {perm = [0, 2, 1, 3]} : tensor<2x6x2x8xf16>
  return %ot : tensor<2x6x2x8xf16>
}

// -----

// Cross-attention with a hip.div on the scores and K^T as a [0, 2, 1, 3]
// transpose under the matmul's transB. The output stays [B, N, Sq, H], so the
// op's result is transposed to it.
// CHECK-LABEL: func.func @score_div
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[Q:.*]]: tensor<1x6x16xf16>, %[[K:.*]]: tensor<1x3x16xf16>, %[[V:.*]]: tensor<1x3x16xf16>)
// CHECK-NOT: hip.{{div|matmul|miopen.softmax}}
// CHECK: %[[A:.*]] = hip.multi_head_attention(%[[CTX]]) ins(%[[Q]], %[[K]], %[[V]] : tensor<1x6x16xf16>, tensor<1x3x16xf16>, tensor<1x3x16xf16>) outs(%{{.*}} : tensor<1x6x16xf16>) {num_heads = 2 : i64, scale = 2.500000e-01 : f32}
// CHECK: %[[X:.*]] = tensor.expand_shape %[[A]] {{\[}}[0], [1], [2, 3]] output_shape [1, 6, 2, 8]
// CHECK: %[[T:.*]] = hip.transpose(%[[CTX]]) ins(%[[X]] : tensor<1x6x2x8xf16>) outs(%{{.*}} : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]}
// CHECK-NOT: hip.{{div|matmul|miopen.softmax}}
// CHECK: return %[[T]] : tensor<1x2x6x8xf16>
func.func @score_div(%ctx: !hip.context, %q: tensor<1x6x16xf16>,
                     %k: tensor<1x3x16xf16>, %v: tensor<1x3x16xf16>)
    -> tensor<1x2x6x8xf16> {
  %four = hip.constant {value = dense<4.000000e+00> : tensor<f16>} : tensor<f16>
  %q4 = tensor.expand_shape %q [[0], [1], [2, 3]] output_shape [1, 6, 2, 8]
      : tensor<1x6x16xf16> into tensor<1x6x2x8xf16>
  %e0 = tensor.empty() : tensor<1x2x6x8xf16>
  %qt = hip.transpose(%ctx) ins(%q4 : tensor<1x6x2x8xf16>)
      outs(%e0 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %k4 = tensor.expand_shape %k [[0], [1], [2, 3]] output_shape [1, 3, 2, 8]
      : tensor<1x3x16xf16> into tensor<1x3x2x8xf16>
  %e1 = tensor.empty() : tensor<1x2x3x8xf16>
  %kt = hip.transpose(%ctx) ins(%k4 : tensor<1x3x2x8xf16>)
      outs(%e1 : tensor<1x2x3x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x3x8xf16>
  %v4 = tensor.expand_shape %v [[0], [1], [2, 3]] output_shape [1, 3, 2, 8]
      : tensor<1x3x16xf16> into tensor<1x3x2x8xf16>
  %e2 = tensor.empty() : tensor<1x2x3x8xf16>
  %vt = hip.transpose(%ctx) ins(%v4 : tensor<1x3x2x8xf16>)
      outs(%e2 : tensor<1x2x3x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x3x8xf16>
  %e3 = tensor.empty() : tensor<1x2x6x3xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<1x2x6x8xf16>, tensor<1x2x3x8xf16>)
      outs(%e3 : tensor<1x2x6x3xf16>) {transB = 1 : i64} : tensor<1x2x6x3xf16>
  %e4 = tensor.empty() : tensor<1x2x6x3xf16>
  %sd = hip.div(%ctx) ins(%s, %four : tensor<1x2x6x3xf16>, tensor<f16>)
      outs(%e4 : tensor<1x2x6x3xf16>) : tensor<1x2x6x3xf16>
  %e5 = tensor.empty() : tensor<1x2x6x3xf16>
  %p = hip.miopen.softmax(%ctx) ins(%sd : tensor<1x2x6x3xf16>)
      outs(%e5 : tensor<1x2x6x3xf16>) -> tensor<1x2x6x3xf16>
  %e6 = tensor.empty() : tensor<1x2x6x8xf16>
  %o = hip.matmul(%ctx) ins(%p, %vt : tensor<1x2x6x3xf16>, tensor<1x2x3x8xf16>)
      outs(%e6 : tensor<1x2x6x8xf16>) : tensor<1x2x6x8xf16>
  return %o : tensor<1x2x6x8xf16>
}

// -----

// The scores multiplied by hip.reciprocal(hip.sqrt(64)), and K^T as two
// transposes, [0, 2, 1, 3] then [0, 1, 3, 2], that compose to [0, 2, 3, 1].
// CHECK-LABEL: func.func @reciprocal_sqrt_scale
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[Q:.*]]: tensor<1x6x16xf16>, %[[K:.*]]: tensor<1x6x16xf16>, %[[V:.*]]: tensor<1x6x16xf16>)
// CHECK-NOT: hip.{{reciprocal|sqrt|transpose|mul|matmul|miopen.softmax}}
// CHECK: hip.multi_head_attention(%[[CTX]]) ins(%[[Q]], %[[K]], %[[V]] : tensor<1x6x16xf16>, tensor<1x6x16xf16>, tensor<1x6x16xf16>) outs(%{{.*}} : tensor<1x6x16xf16>) {num_heads = 2 : i64, scale = 1.250000e-01 : f32}
// CHECK-NOT: hip.{{reciprocal|sqrt|transpose|mul|matmul|miopen.softmax}}
// CHECK: return
func.func @reciprocal_sqrt_scale(%ctx: !hip.context, %q: tensor<1x6x16xf16>,
                                 %k: tensor<1x6x16xf16>, %v: tensor<1x6x16xf16>)
    -> tensor<1x6x2x8xf16> {
  %c64 = hip.constant {value = dense<6.400000e+01> : tensor<f16>} : tensor<f16>
  %er = tensor.empty() : tensor<f16>
  %root = hip.sqrt(%ctx) ins(%c64 : tensor<f16>) outs(%er : tensor<f16>) : tensor<f16>
  %ei = tensor.empty() : tensor<f16>
  %inv = hip.reciprocal(%ctx) ins(%root : tensor<f16>) outs(%ei : tensor<f16>) : tensor<f16>
  %q4 = tensor.expand_shape %q [[0], [1], [2, 3]] output_shape [1, 6, 2, 8]
      : tensor<1x6x16xf16> into tensor<1x6x2x8xf16>
  %e0 = tensor.empty() : tensor<1x2x6x8xf16>
  %qt = hip.transpose(%ctx) ins(%q4 : tensor<1x6x2x8xf16>)
      outs(%e0 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %k4 = tensor.expand_shape %k [[0], [1], [2, 3]] output_shape [1, 6, 2, 8]
      : tensor<1x6x16xf16> into tensor<1x6x2x8xf16>
  %e1 = tensor.empty() : tensor<1x2x6x8xf16>
  %kh = hip.transpose(%ctx) ins(%k4 : tensor<1x6x2x8xf16>)
      outs(%e1 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e2 = tensor.empty() : tensor<1x2x8x6xf16>
  %kt = hip.transpose(%ctx) ins(%kh : tensor<1x2x6x8xf16>)
      outs(%e2 : tensor<1x2x8x6xf16>) {perm = [0, 1, 3, 2]} : tensor<1x2x8x6xf16>
  %v4 = tensor.expand_shape %v [[0], [1], [2, 3]] output_shape [1, 6, 2, 8]
      : tensor<1x6x16xf16> into tensor<1x6x2x8xf16>
  %e3 = tensor.empty() : tensor<1x2x6x8xf16>
  %vt = hip.transpose(%ctx) ins(%v4 : tensor<1x6x2x8xf16>)
      outs(%e3 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e4 = tensor.empty() : tensor<1x2x6x6xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<1x2x6x8xf16>, tensor<1x2x8x6xf16>)
      outs(%e4 : tensor<1x2x6x6xf16>) : tensor<1x2x6x6xf16>
  %e5 = tensor.empty() : tensor<1x2x6x6xf16>
  %ss = hip.mul(%ctx) ins(%s, %inv : tensor<1x2x6x6xf16>, tensor<f16>)
      outs(%e5 : tensor<1x2x6x6xf16>) -> tensor<1x2x6x6xf16>
  %e6 = tensor.empty() : tensor<1x2x6x6xf16>
  %p = hip.miopen.softmax(%ctx) ins(%ss : tensor<1x2x6x6xf16>)
      outs(%e6 : tensor<1x2x6x6xf16>) -> tensor<1x2x6x6xf16>
  %e7 = tensor.empty() : tensor<1x2x6x8xf16>
  %o = hip.matmul(%ctx) ins(%p, %vt : tensor<1x2x6x6xf16>, tensor<1x2x6x8xf16>)
      outs(%e7 : tensor<1x2x6x8xf16>) : tensor<1x2x6x8xf16>
  %e8 = tensor.empty() : tensor<1x6x2x8xf16>
  %ot = hip.transpose(%ctx) ins(%o : tensor<1x2x6x8xf16>)
      outs(%e8 : tensor<1x6x2x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x6x2x8xf16>
  return %ot : tensor<1x6x2x8xf16>
}

// -----

// Scale factors spelled as other frontends emit them: a tensor.splat of an
// arith.constant on Q, an arith.constant tensor on K. The factor may also be
// the left operand.
// CHECK-LABEL: func.func @arith_and_splat_constants
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[Q:.*]]: tensor<1x6x16xf16>, %[[K:.*]]: tensor<1x6x16xf16>, %[[V:.*]]: tensor<1x6x16xf16>)
// CHECK: hip.multi_head_attention(%[[CTX]]) ins(%[[Q]], %[[K]], %[[V]] : tensor<1x6x16xf16>, tensor<1x6x16xf16>, tensor<1x6x16xf16>) outs(%{{.*}} : tensor<1x6x16xf16>) {num_heads = 2 : i64, scale = 2.500000e-01 : f32}
// CHECK-NOT: hip.{{transpose|mul|matmul|miopen.softmax}}
// CHECK: return
func.func @arith_and_splat_constants(%ctx: !hip.context, %q: tensor<1x6x16xf16>,
                                     %k: tensor<1x6x16xf16>,
                                     %v: tensor<1x6x16xf16>)
    -> tensor<1x6x2x8xf16> {
  %half = arith.constant 5.000000e-01 : f16
  %cq = tensor.splat %half : tensor<1xf16>
  %ck = arith.constant dense<5.000000e-01> : tensor<1xf16>
  %q4 = tensor.expand_shape %q [[0], [1], [2, 3]] output_shape [1, 6, 2, 8]
      : tensor<1x6x16xf16> into tensor<1x6x2x8xf16>
  %e0 = tensor.empty() : tensor<1x2x6x8xf16>
  %qt = hip.transpose(%ctx) ins(%q4 : tensor<1x6x2x8xf16>)
      outs(%e0 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e1 = tensor.empty() : tensor<1x2x6x8xf16>
  %qs = hip.mul(%ctx) ins(%qt, %cq : tensor<1x2x6x8xf16>, tensor<1xf16>)
      outs(%e1 : tensor<1x2x6x8xf16>) -> tensor<1x2x6x8xf16>
  %k4 = tensor.expand_shape %k [[0], [1], [2, 3]] output_shape [1, 6, 2, 8]
      : tensor<1x6x16xf16> into tensor<1x6x2x8xf16>
  %e2 = tensor.empty() : tensor<1x2x8x6xf16>
  %kt = hip.transpose(%ctx) ins(%k4 : tensor<1x6x2x8xf16>)
      outs(%e2 : tensor<1x2x8x6xf16>) {perm = [0, 2, 3, 1]} : tensor<1x2x8x6xf16>
  %e3 = tensor.empty() : tensor<1x2x8x6xf16>
  %ks = hip.mul(%ctx) ins(%ck, %kt : tensor<1xf16>, tensor<1x2x8x6xf16>)
      outs(%e3 : tensor<1x2x8x6xf16>) -> tensor<1x2x8x6xf16>
  %v4 = tensor.expand_shape %v [[0], [1], [2, 3]] output_shape [1, 6, 2, 8]
      : tensor<1x6x16xf16> into tensor<1x6x2x8xf16>
  %e4 = tensor.empty() : tensor<1x2x6x8xf16>
  %vt = hip.transpose(%ctx) ins(%v4 : tensor<1x6x2x8xf16>)
      outs(%e4 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e5 = tensor.empty() : tensor<1x2x6x6xf16>
  %s = hip.matmul(%ctx) ins(%qs, %ks : tensor<1x2x6x8xf16>, tensor<1x2x8x6xf16>)
      outs(%e5 : tensor<1x2x6x6xf16>) : tensor<1x2x6x6xf16>
  %e6 = tensor.empty() : tensor<1x2x6x6xf16>
  %p = hip.miopen.softmax(%ctx) ins(%s : tensor<1x2x6x6xf16>)
      outs(%e6 : tensor<1x2x6x6xf16>) -> tensor<1x2x6x6xf16>
  %e7 = tensor.empty() : tensor<1x2x6x8xf16>
  %o = hip.matmul(%ctx) ins(%p, %vt : tensor<1x2x6x6xf16>, tensor<1x2x6x8xf16>)
      outs(%e7 : tensor<1x2x6x8xf16>) : tensor<1x2x6x8xf16>
  %e8 = tensor.empty() : tensor<1x6x2x8xf16>
  %ot = hip.transpose(%ctx) ins(%o : tensor<1x2x6x8xf16>)
      outs(%e8 : tensor<1x6x2x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x6x2x8xf16>
  return %ot : tensor<1x6x2x8xf16>
}

// -----

// Q, K and V are [B, S, N, H] values with no expand_shape in front, so the
// rewrite views each as [B, S, N*H] with a collapse_shape. The declining cases
// below are this chain with one thing changed.
// CHECK-LABEL: func.func @no_expand_shape
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[Q:.*]]: tensor<1x6x2x8xf16>, %[[K:.*]]: tensor<1x6x2x8xf16>, %[[V:.*]]: tensor<1x6x2x8xf16>)
// CHECK-DAG: %[[Q3:.*]] = tensor.collapse_shape %[[Q]] {{\[}}[0], [1], [2, 3]] : tensor<1x6x2x8xf16> into tensor<1x6x16xf16>
// CHECK-DAG: %[[K3:.*]] = tensor.collapse_shape %[[K]] {{\[}}[0], [1], [2, 3]] : tensor<1x6x2x8xf16> into tensor<1x6x16xf16>
// CHECK-DAG: %[[V3:.*]] = tensor.collapse_shape %[[V]] {{\[}}[0], [1], [2, 3]] : tensor<1x6x2x8xf16> into tensor<1x6x16xf16>
// CHECK: hip.multi_head_attention(%[[CTX]]) ins(%[[Q3]], %[[K3]], %[[V3]] : tensor<1x6x16xf16>, tensor<1x6x16xf16>, tensor<1x6x16xf16>) outs(%{{.*}} : tensor<1x6x16xf16>) {num_heads = 2 : i64, scale = 1.250000e-01 : f32}
// CHECK-NOT: hip.{{mul|matmul|miopen.softmax}}
// CHECK: return
func.func @no_expand_shape(%ctx: !hip.context, %q: tensor<1x6x2x8xf16>,
                           %k: tensor<1x6x2x8xf16>, %v: tensor<1x6x2x8xf16>)
    -> tensor<1x2x6x8xf16> {
  %c = hip.constant {value = dense<1.250000e-01> : tensor<f16>} : tensor<f16>
  %e0 = tensor.empty() : tensor<1x2x6x8xf16>
  %qt = hip.transpose(%ctx) ins(%q : tensor<1x6x2x8xf16>)
      outs(%e0 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e1 = tensor.empty() : tensor<1x2x6x8xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<1x6x2x8xf16>)
      outs(%e1 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e2 = tensor.empty() : tensor<1x2x6x8xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<1x6x2x8xf16>)
      outs(%e2 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e3 = tensor.empty() : tensor<1x2x6x6xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<1x2x6x8xf16>, tensor<1x2x6x8xf16>)
      outs(%e3 : tensor<1x2x6x6xf16>) {transB = 1 : i64} : tensor<1x2x6x6xf16>
  %e4 = tensor.empty() : tensor<1x2x6x6xf16>
  %ss = hip.mul(%ctx) ins(%s, %c : tensor<1x2x6x6xf16>, tensor<f16>)
      outs(%e4 : tensor<1x2x6x6xf16>) -> tensor<1x2x6x6xf16>
  %e5 = tensor.empty() : tensor<1x2x6x6xf16>
  %p = hip.miopen.softmax(%ctx) ins(%ss : tensor<1x2x6x6xf16>)
      outs(%e5 : tensor<1x2x6x6xf16>) -> tensor<1x2x6x6xf16>
  %e6 = tensor.empty() : tensor<1x2x6x8xf16>
  %o = hip.matmul(%ctx) ins(%p, %vt : tensor<1x2x6x6xf16>, tensor<1x2x6x8xf16>)
      outs(%e6 : tensor<1x2x6x8xf16>) : tensor<1x2x6x8xf16>
  return %o : tensor<1x2x6x8xf16>
}

// -----

// An additive mask on the scores is not something the op is told about.
// CHECK-LABEL: func.func @additive_mask
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.multi_head_attention
func.func @additive_mask(%ctx: !hip.context, %q: tensor<1x6x2x8xf16>,
                         %k: tensor<1x6x2x8xf16>, %v: tensor<1x6x2x8xf16>,
                         %mask: tensor<1x1x6x6xf16>) -> tensor<1x2x6x8xf16> {
  %c = hip.constant {value = dense<1.250000e-01> : tensor<f16>} : tensor<f16>
  %e0 = tensor.empty() : tensor<1x2x6x8xf16>
  %qt = hip.transpose(%ctx) ins(%q : tensor<1x6x2x8xf16>)
      outs(%e0 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e1 = tensor.empty() : tensor<1x2x6x8xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<1x6x2x8xf16>)
      outs(%e1 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e2 = tensor.empty() : tensor<1x2x6x8xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<1x6x2x8xf16>)
      outs(%e2 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e3 = tensor.empty() : tensor<1x2x6x6xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<1x2x6x8xf16>, tensor<1x2x6x8xf16>)
      outs(%e3 : tensor<1x2x6x6xf16>) {transB = 1 : i64} : tensor<1x2x6x6xf16>
  %e4 = tensor.empty() : tensor<1x2x6x6xf16>
  %ss = hip.mul(%ctx) ins(%s, %c : tensor<1x2x6x6xf16>, tensor<f16>)
      outs(%e4 : tensor<1x2x6x6xf16>) -> tensor<1x2x6x6xf16>
  %e5 = tensor.empty() : tensor<1x2x6x6xf16>
  %sm = hip.add(%ctx) ins(%ss, %mask : tensor<1x2x6x6xf16>, tensor<1x1x6x6xf16>)
      outs(%e5 : tensor<1x2x6x6xf16>) -> tensor<1x2x6x6xf16>
  %e6 = tensor.empty() : tensor<1x2x6x6xf16>
  %p = hip.miopen.softmax(%ctx) ins(%sm : tensor<1x2x6x6xf16>)
      outs(%e6 : tensor<1x2x6x6xf16>) -> tensor<1x2x6x6xf16>
  %e7 = tensor.empty() : tensor<1x2x6x8xf16>
  %o = hip.matmul(%ctx) ins(%p, %vt : tensor<1x2x6x6xf16>, tensor<1x2x6x8xf16>)
      outs(%e7 : tensor<1x2x6x8xf16>) : tensor<1x2x6x8xf16>
  return %o : tensor<1x2x6x8xf16>
}

// -----

// The frame mask of scaled_masked_softmax.mlir in front of the softmax. Both
// patterns root at hip.miopen.softmax; this chain still becomes
// hip.scaled_masked_softmax and is not taken for attention.
// CHECK-LABEL: func.func @frame_mask
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.scaled_masked_softmax
// CHECK: hip.matmul
// CHECK-NOT: hip.multi_head_attention
func.func @frame_mask(%ctx: !hip.context, %q: tensor<1x6x2x8xf16>,
                      %k: tensor<1x6x2x8xf16>, %v: tensor<1x6x2x8xf16>,
                      %ids: tensor<6xi64>) -> tensor<1x2x6x8xf16> {
  %c = hip.constant {value = dense<1.250000e-01> : tensor<f16>} : tensor<f16>
  %fill = hip.constant {value = dense<-6.550400e+04> : tensor<f16>} : tensor<f16>
  %e0 = tensor.empty() : tensor<1x2x6x8xf16>
  %qt = hip.transpose(%ctx) ins(%q : tensor<1x6x2x8xf16>)
      outs(%e0 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e1 = tensor.empty() : tensor<1x2x6x8xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<1x6x2x8xf16>)
      outs(%e1 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e2 = tensor.empty() : tensor<1x2x6x8xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<1x6x2x8xf16>)
      outs(%e2 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e3 = tensor.empty() : tensor<1x2x6x6xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<1x2x6x8xf16>, tensor<1x2x6x8xf16>)
      outs(%e3 : tensor<1x2x6x6xf16>) {transB = 1 : i64} : tensor<1x2x6x6xf16>
  %e4 = tensor.empty() : tensor<1x2x6x6xf16>
  %ss = hip.mul(%ctx) ins(%s, %c : tensor<1x2x6x6xf16>, tensor<f16>)
      outs(%e4 : tensor<1x2x6x6xf16>) -> tensor<1x2x6x6xf16>
  %r = tensor.expand_shape %ids [[0, 1]] output_shape [6, 1] : tensor<6xi64> into tensor<6x1xi64>
  %cl = tensor.expand_shape %ids [[0, 1]] output_shape [1, 6] : tensor<6xi64> into tensor<1x6xi64>
  %em = tensor.empty() : tensor<6x6xui8>
  %m = hip.equal(%ctx) ins(%r, %cl : tensor<6x1xi64>, tensor<1x6xi64>)
      outs(%em : tensor<6x6xui8>) : tensor<6x6xui8>
  %e5 = tensor.empty() : tensor<1x2x6x6xf16>
  %w = hip.where(%ctx) ins(%m, %ss, %fill : tensor<6x6xui8>, tensor<1x2x6x6xf16>, tensor<f16>)
      outs(%e5 : tensor<1x2x6x6xf16>) : tensor<1x2x6x6xf16>
  %e6 = tensor.empty() : tensor<1x2x6x6xf16>
  %p = hip.miopen.softmax(%ctx) ins(%w : tensor<1x2x6x6xf16>)
      outs(%e6 : tensor<1x2x6x6xf16>) -> tensor<1x2x6x6xf16>
  %e7 = tensor.empty() : tensor<1x2x6x8xf16>
  %o = hip.matmul(%ctx) ins(%p, %vt : tensor<1x2x6x6xf16>, tensor<1x2x6x8xf16>)
      outs(%e7 : tensor<1x2x6x8xf16>) : tensor<1x2x6x8xf16>
  return %o : tensor<1x2x6x8xf16>
}

// -----

// A factor on V scales the output, which the op has no attribute for.
// CHECK-LABEL: func.func @scaled_value
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.multi_head_attention
func.func @scaled_value(%ctx: !hip.context, %q: tensor<1x6x2x8xf16>,
                        %k: tensor<1x6x2x8xf16>, %v: tensor<1x6x2x8xf16>)
    -> tensor<1x2x6x8xf16> {
  %c = hip.constant {value = dense<1.250000e-01> : tensor<f16>} : tensor<f16>
  %e0 = tensor.empty() : tensor<1x2x6x8xf16>
  %qt = hip.transpose(%ctx) ins(%q : tensor<1x6x2x8xf16>)
      outs(%e0 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e1 = tensor.empty() : tensor<1x2x6x8xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<1x6x2x8xf16>)
      outs(%e1 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e2 = tensor.empty() : tensor<1x2x6x8xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<1x6x2x8xf16>)
      outs(%e2 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e3 = tensor.empty() : tensor<1x2x6x8xf16>
  %vs = hip.mul(%ctx) ins(%vt, %c : tensor<1x2x6x8xf16>, tensor<f16>)
      outs(%e3 : tensor<1x2x6x8xf16>) -> tensor<1x2x6x8xf16>
  %e4 = tensor.empty() : tensor<1x2x6x6xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<1x2x6x8xf16>, tensor<1x2x6x8xf16>)
      outs(%e4 : tensor<1x2x6x6xf16>) {transB = 1 : i64} : tensor<1x2x6x6xf16>
  %e5 = tensor.empty() : tensor<1x2x6x6xf16>
  %p = hip.miopen.softmax(%ctx) ins(%s : tensor<1x2x6x6xf16>)
      outs(%e5 : tensor<1x2x6x6xf16>) -> tensor<1x2x6x6xf16>
  %e6 = tensor.empty() : tensor<1x2x6x8xf16>
  %o = hip.matmul(%ctx) ins(%p, %vs : tensor<1x2x6x6xf16>, tensor<1x2x6x8xf16>)
      outs(%e6 : tensor<1x2x6x8xf16>) : tensor<1x2x6x8xf16>
  return %o : tensor<1x2x6x8xf16>
}

// -----

// The probabilities have a second reader, so they must still be produced.
// CHECK-LABEL: func.func @probabilities_read_twice
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.multi_head_attention
func.func @probabilities_read_twice(%ctx: !hip.context, %q: tensor<1x6x2x8xf16>,
                                    %k: tensor<1x6x2x8xf16>,
                                    %v: tensor<1x6x2x8xf16>)
    -> (tensor<1x2x6x8xf16>, tensor<1x2x6x6xf16>) {
  %c = hip.constant {value = dense<1.250000e-01> : tensor<f16>} : tensor<f16>
  %e0 = tensor.empty() : tensor<1x2x6x8xf16>
  %qt = hip.transpose(%ctx) ins(%q : tensor<1x6x2x8xf16>)
      outs(%e0 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e1 = tensor.empty() : tensor<1x2x6x8xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<1x6x2x8xf16>)
      outs(%e1 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e2 = tensor.empty() : tensor<1x2x6x8xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<1x6x2x8xf16>)
      outs(%e2 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e3 = tensor.empty() : tensor<1x2x6x6xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<1x2x6x8xf16>, tensor<1x2x6x8xf16>)
      outs(%e3 : tensor<1x2x6x6xf16>) {transB = 1 : i64} : tensor<1x2x6x6xf16>
  %e4 = tensor.empty() : tensor<1x2x6x6xf16>
  %ss = hip.mul(%ctx) ins(%s, %c : tensor<1x2x6x6xf16>, tensor<f16>)
      outs(%e4 : tensor<1x2x6x6xf16>) -> tensor<1x2x6x6xf16>
  %e5 = tensor.empty() : tensor<1x2x6x6xf16>
  %p = hip.miopen.softmax(%ctx) ins(%ss : tensor<1x2x6x6xf16>)
      outs(%e5 : tensor<1x2x6x6xf16>) -> tensor<1x2x6x6xf16>
  %e6 = tensor.empty() : tensor<1x2x6x8xf16>
  %o = hip.matmul(%ctx) ins(%p, %vt : tensor<1x2x6x6xf16>, tensor<1x2x6x8xf16>)
      outs(%e6 : tensor<1x2x6x8xf16>) : tensor<1x2x6x8xf16>
  return %o, %p : tensor<1x2x6x8xf16>, tensor<1x2x6x6xf16>
}

// -----

// The flash path is f16 only.
// CHECK-LABEL: func.func @f32
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.multi_head_attention
func.func @f32(%ctx: !hip.context, %q: tensor<1x6x2x8xf32>,
               %k: tensor<1x6x2x8xf32>, %v: tensor<1x6x2x8xf32>)
    -> tensor<1x2x6x8xf32> {
  %c = hip.constant {value = dense<1.250000e-01> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : tensor<1x2x6x8xf32>
  %qt = hip.transpose(%ctx) ins(%q : tensor<1x6x2x8xf32>)
      outs(%e0 : tensor<1x2x6x8xf32>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf32>
  %e1 = tensor.empty() : tensor<1x2x6x8xf32>
  %kt = hip.transpose(%ctx) ins(%k : tensor<1x6x2x8xf32>)
      outs(%e1 : tensor<1x2x6x8xf32>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf32>
  %e2 = tensor.empty() : tensor<1x2x6x8xf32>
  %vt = hip.transpose(%ctx) ins(%v : tensor<1x6x2x8xf32>)
      outs(%e2 : tensor<1x2x6x8xf32>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf32>
  %e3 = tensor.empty() : tensor<1x2x6x6xf32>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<1x2x6x8xf32>, tensor<1x2x6x8xf32>)
      outs(%e3 : tensor<1x2x6x6xf32>) {transB = 1 : i64} : tensor<1x2x6x6xf32>
  %e4 = tensor.empty() : tensor<1x2x6x6xf32>
  %ss = hip.mul(%ctx) ins(%s, %c : tensor<1x2x6x6xf32>, tensor<f32>)
      outs(%e4 : tensor<1x2x6x6xf32>) -> tensor<1x2x6x6xf32>
  %e5 = tensor.empty() : tensor<1x2x6x6xf32>
  %p = hip.miopen.softmax(%ctx) ins(%ss : tensor<1x2x6x6xf32>)
      outs(%e5 : tensor<1x2x6x6xf32>) -> tensor<1x2x6x6xf32>
  %e6 = tensor.empty() : tensor<1x2x6x8xf32>
  %o = hip.matmul(%ctx) ins(%p, %vt : tensor<1x2x6x6xf32>, tensor<1x2x6x8xf32>)
      outs(%e6 : tensor<1x2x6x8xf32>) : tensor<1x2x6x8xf32>
  return %o : tensor<1x2x6x8xf32>
}

// -----

// A single query is decoding, which the flash path does not take.
// CHECK-LABEL: func.func @single_query
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.multi_head_attention
func.func @single_query(%ctx: !hip.context, %q: tensor<1x1x2x8xf16>,
                        %k: tensor<1x6x2x8xf16>, %v: tensor<1x6x2x8xf16>)
    -> tensor<1x2x1x8xf16> {
  %c = hip.constant {value = dense<1.250000e-01> : tensor<f16>} : tensor<f16>
  %e0 = tensor.empty() : tensor<1x2x1x8xf16>
  %qt = hip.transpose(%ctx) ins(%q : tensor<1x1x2x8xf16>)
      outs(%e0 : tensor<1x2x1x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x1x8xf16>
  %e1 = tensor.empty() : tensor<1x2x6x8xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<1x6x2x8xf16>)
      outs(%e1 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e2 = tensor.empty() : tensor<1x2x6x8xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<1x6x2x8xf16>)
      outs(%e2 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e3 = tensor.empty() : tensor<1x2x1x6xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<1x2x1x8xf16>, tensor<1x2x6x8xf16>)
      outs(%e3 : tensor<1x2x1x6xf16>) {transB = 1 : i64} : tensor<1x2x1x6xf16>
  %e4 = tensor.empty() : tensor<1x2x1x6xf16>
  %ss = hip.mul(%ctx) ins(%s, %c : tensor<1x2x1x6xf16>, tensor<f16>)
      outs(%e4 : tensor<1x2x1x6xf16>) -> tensor<1x2x1x6xf16>
  %e5 = tensor.empty() : tensor<1x2x1x6xf16>
  %p = hip.miopen.softmax(%ctx) ins(%ss : tensor<1x2x1x6xf16>)
      outs(%e5 : tensor<1x2x1x6xf16>) -> tensor<1x2x1x6xf16>
  %e6 = tensor.empty() : tensor<1x2x1x8xf16>
  %o = hip.matmul(%ctx) ins(%p, %vt : tensor<1x2x1x6xf16>, tensor<1x2x6x8xf16>)
      outs(%e6 : tensor<1x2x1x8xf16>) : tensor<1x2x1x8xf16>
  return %o : tensor<1x2x1x8xf16>
}

// -----

// The op needs a positive scale; a negative one stays a primitive chain.
// CHECK-LABEL: func.func @negative_scale
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.multi_head_attention
func.func @negative_scale(%ctx: !hip.context, %q: tensor<1x6x2x8xf16>,
                          %k: tensor<1x6x2x8xf16>, %v: tensor<1x6x2x8xf16>)
    -> tensor<1x2x6x8xf16> {
  %c = hip.constant {value = dense<-1.250000e-01> : tensor<f16>} : tensor<f16>
  %e0 = tensor.empty() : tensor<1x2x6x8xf16>
  %qt = hip.transpose(%ctx) ins(%q : tensor<1x6x2x8xf16>)
      outs(%e0 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e1 = tensor.empty() : tensor<1x2x6x8xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<1x6x2x8xf16>)
      outs(%e1 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e2 = tensor.empty() : tensor<1x2x6x8xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<1x6x2x8xf16>)
      outs(%e2 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e3 = tensor.empty() : tensor<1x2x6x6xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<1x2x6x8xf16>, tensor<1x2x6x8xf16>)
      outs(%e3 : tensor<1x2x6x6xf16>) {transB = 1 : i64} : tensor<1x2x6x6xf16>
  %e4 = tensor.empty() : tensor<1x2x6x6xf16>
  %ss = hip.mul(%ctx) ins(%s, %c : tensor<1x2x6x6xf16>, tensor<f16>)
      outs(%e4 : tensor<1x2x6x6xf16>) -> tensor<1x2x6x6xf16>
  %e5 = tensor.empty() : tensor<1x2x6x6xf16>
  %p = hip.miopen.softmax(%ctx) ins(%ss : tensor<1x2x6x6xf16>)
      outs(%e5 : tensor<1x2x6x6xf16>) -> tensor<1x2x6x6xf16>
  %e6 = tensor.empty() : tensor<1x2x6x8xf16>
  %o = hip.matmul(%ctx) ins(%p, %vt : tensor<1x2x6x6xf16>, tensor<1x2x6x8xf16>)
      outs(%e6 : tensor<1x2x6x8xf16>) : tensor<1x2x6x8xf16>
  return %o : tensor<1x2x6x8xf16>
}

// -----

// A head dim above 256, past every flash kernel.
// CHECK-LABEL: func.func @head_dim_over_bound
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.multi_head_attention
func.func @head_dim_over_bound(%ctx: !hip.context, %q: tensor<1x6x1x264xf16>,
                               %k: tensor<1x6x1x264xf16>,
                               %v: tensor<1x6x1x264xf16>)
    -> tensor<1x1x6x264xf16> {
  %c = hip.constant {value = dense<6.250000e-02> : tensor<f16>} : tensor<f16>
  %e0 = tensor.empty() : tensor<1x1x6x264xf16>
  %qt = hip.transpose(%ctx) ins(%q : tensor<1x6x1x264xf16>)
      outs(%e0 : tensor<1x1x6x264xf16>) {perm = [0, 2, 1, 3]} : tensor<1x1x6x264xf16>
  %e1 = tensor.empty() : tensor<1x1x6x264xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<1x6x1x264xf16>)
      outs(%e1 : tensor<1x1x6x264xf16>) {perm = [0, 2, 1, 3]} : tensor<1x1x6x264xf16>
  %e2 = tensor.empty() : tensor<1x1x6x264xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<1x6x1x264xf16>)
      outs(%e2 : tensor<1x1x6x264xf16>) {perm = [0, 2, 1, 3]} : tensor<1x1x6x264xf16>
  %e3 = tensor.empty() : tensor<1x1x6x6xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<1x1x6x264xf16>, tensor<1x1x6x264xf16>)
      outs(%e3 : tensor<1x1x6x6xf16>) {transB = 1 : i64} : tensor<1x1x6x6xf16>
  %e4 = tensor.empty() : tensor<1x1x6x6xf16>
  %ss = hip.mul(%ctx) ins(%s, %c : tensor<1x1x6x6xf16>, tensor<f16>)
      outs(%e4 : tensor<1x1x6x6xf16>) -> tensor<1x1x6x6xf16>
  %e5 = tensor.empty() : tensor<1x1x6x6xf16>
  %p = hip.miopen.softmax(%ctx) ins(%ss : tensor<1x1x6x6xf16>)
      outs(%e5 : tensor<1x1x6x6xf16>) -> tensor<1x1x6x6xf16>
  %e6 = tensor.empty() : tensor<1x1x6x264xf16>
  %o = hip.matmul(%ctx) ins(%p, %vt : tensor<1x1x6x6xf16>, tensor<1x1x6x264xf16>)
      outs(%e6 : tensor<1x1x6x264xf16>) : tensor<1x1x6x264xf16>
  return %o : tensor<1x1x6x264xf16>
}

// -----

// The widest head dim of the BSND kernel, which accumulates the output in
// fp32.
// CHECK-LABEL: func.func @head_dim_bsnd_bound
// CHECK-NOT: hip.miopen.softmax
// CHECK: hip.multi_head_attention(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<1x6x160xf16>, tensor<1x6x160xf16>, tensor<1x6x160xf16>)
// CHECK-NOT: hip.miopen.softmax
// CHECK: return
func.func @head_dim_bsnd_bound(%ctx: !hip.context,
                               %q: tensor<1x6x1x160xf16>,
                               %k: tensor<1x6x1x160xf16>,
                               %v: tensor<1x6x1x160xf16>)
    -> tensor<1x1x6x160xf16> {
  %c = hip.constant {value = dense<6.250000e-02> : tensor<f16>} : tensor<f16>
  %e0 = tensor.empty() : tensor<1x1x6x160xf16>
  %qt = hip.transpose(%ctx) ins(%q : tensor<1x6x1x160xf16>)
      outs(%e0 : tensor<1x1x6x160xf16>) {perm = [0, 2, 1, 3]} : tensor<1x1x6x160xf16>
  %e1 = tensor.empty() : tensor<1x1x6x160xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<1x6x1x160xf16>)
      outs(%e1 : tensor<1x1x6x160xf16>) {perm = [0, 2, 1, 3]} : tensor<1x1x6x160xf16>
  %e2 = tensor.empty() : tensor<1x1x6x160xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<1x6x1x160xf16>)
      outs(%e2 : tensor<1x1x6x160xf16>) {perm = [0, 2, 1, 3]} : tensor<1x1x6x160xf16>
  %e3 = tensor.empty() : tensor<1x1x6x6xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<1x1x6x160xf16>, tensor<1x1x6x160xf16>)
      outs(%e3 : tensor<1x1x6x6xf16>) {transB = 1 : i64} : tensor<1x1x6x6xf16>
  %e4 = tensor.empty() : tensor<1x1x6x6xf16>
  %ss = hip.mul(%ctx) ins(%s, %c : tensor<1x1x6x6xf16>, tensor<f16>)
      outs(%e4 : tensor<1x1x6x6xf16>) -> tensor<1x1x6x6xf16>
  %e5 = tensor.empty() : tensor<1x1x6x6xf16>
  %p = hip.miopen.softmax(%ctx) ins(%ss : tensor<1x1x6x6xf16>)
      outs(%e5 : tensor<1x1x6x6xf16>) -> tensor<1x1x6x6xf16>
  %e6 = tensor.empty() : tensor<1x1x6x160xf16>
  %o = hip.matmul(%ctx) ins(%p, %vt : tensor<1x1x6x6xf16>, tensor<1x1x6x160xf16>)
      outs(%e6 : tensor<1x1x6x160xf16>) : tensor<1x1x6x160xf16>
  return %o : tensor<1x1x6x160xf16>
}

// -----

// A head dim up to 128 that is not a multiple of 8 leaves the BSND kernel
// for the transposing one, which carries the unnormalized output in fp16
// without a mask and overflows over a long key range.
// CHECK-LABEL: func.func @head_dim_not_multiple_of_8
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.multi_head_attention
func.func @head_dim_not_multiple_of_8(%ctx: !hip.context,
                                      %q: tensor<1x6x1x36xf16>,
                                      %k: tensor<1x6x1x36xf16>,
                                      %v: tensor<1x6x1x36xf16>)
    -> tensor<1x1x6x36xf16> {
  %c = hip.constant {value = dense<6.250000e-02> : tensor<f16>} : tensor<f16>
  %e0 = tensor.empty() : tensor<1x1x6x36xf16>
  %qt = hip.transpose(%ctx) ins(%q : tensor<1x6x1x36xf16>)
      outs(%e0 : tensor<1x1x6x36xf16>) {perm = [0, 2, 1, 3]} : tensor<1x1x6x36xf16>
  %e1 = tensor.empty() : tensor<1x1x6x36xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<1x6x1x36xf16>)
      outs(%e1 : tensor<1x1x6x36xf16>) {perm = [0, 2, 1, 3]} : tensor<1x1x6x36xf16>
  %e2 = tensor.empty() : tensor<1x1x6x36xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<1x6x1x36xf16>)
      outs(%e2 : tensor<1x1x6x36xf16>) {perm = [0, 2, 1, 3]} : tensor<1x1x6x36xf16>
  %e3 = tensor.empty() : tensor<1x1x6x6xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<1x1x6x36xf16>, tensor<1x1x6x36xf16>)
      outs(%e3 : tensor<1x1x6x6xf16>) {transB = 1 : i64} : tensor<1x1x6x6xf16>
  %e4 = tensor.empty() : tensor<1x1x6x6xf16>
  %ss = hip.mul(%ctx) ins(%s, %c : tensor<1x1x6x6xf16>, tensor<f16>)
      outs(%e4 : tensor<1x1x6x6xf16>) -> tensor<1x1x6x6xf16>
  %e5 = tensor.empty() : tensor<1x1x6x6xf16>
  %p = hip.miopen.softmax(%ctx) ins(%ss : tensor<1x1x6x6xf16>)
      outs(%e5 : tensor<1x1x6x6xf16>) -> tensor<1x1x6x6xf16>
  %e6 = tensor.empty() : tensor<1x1x6x36xf16>
  %o = hip.matmul(%ctx) ins(%p, %vt : tensor<1x1x6x6xf16>, tensor<1x1x6x36xf16>)
      outs(%e6 : tensor<1x1x6x36xf16>) : tensor<1x1x6x36xf16>
  return %o : tensor<1x1x6x36xf16>
}

// -----

// A head dim from 241 to 256 reaches only the transposing kernel's
// 256-wide tile, with the same fp16 output.
// CHECK-LABEL: func.func @head_dim_transposing_kernel_only
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.multi_head_attention
func.func @head_dim_transposing_kernel_only(%ctx: !hip.context,
                                            %q: tensor<1x6x1x248xf16>,
                                            %k: tensor<1x6x1x248xf16>,
                                            %v: tensor<1x6x1x248xf16>)
    -> tensor<1x1x6x248xf16> {
  %c = hip.constant {value = dense<6.250000e-02> : tensor<f16>} : tensor<f16>
  %e0 = tensor.empty() : tensor<1x1x6x248xf16>
  %qt = hip.transpose(%ctx) ins(%q : tensor<1x6x1x248xf16>)
      outs(%e0 : tensor<1x1x6x248xf16>) {perm = [0, 2, 1, 3]} : tensor<1x1x6x248xf16>
  %e1 = tensor.empty() : tensor<1x1x6x248xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<1x6x1x248xf16>)
      outs(%e1 : tensor<1x1x6x248xf16>) {perm = [0, 2, 1, 3]} : tensor<1x1x6x248xf16>
  %e2 = tensor.empty() : tensor<1x1x6x248xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<1x6x1x248xf16>)
      outs(%e2 : tensor<1x1x6x248xf16>) {perm = [0, 2, 1, 3]} : tensor<1x1x6x248xf16>
  %e3 = tensor.empty() : tensor<1x1x6x6xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<1x1x6x248xf16>, tensor<1x1x6x248xf16>)
      outs(%e3 : tensor<1x1x6x6xf16>) {transB = 1 : i64} : tensor<1x1x6x6xf16>
  %e4 = tensor.empty() : tensor<1x1x6x6xf16>
  %ss = hip.mul(%ctx) ins(%s, %c : tensor<1x1x6x6xf16>, tensor<f16>)
      outs(%e4 : tensor<1x1x6x6xf16>) -> tensor<1x1x6x6xf16>
  %e5 = tensor.empty() : tensor<1x1x6x6xf16>
  %p = hip.miopen.softmax(%ctx) ins(%ss : tensor<1x1x6x6xf16>)
      outs(%e5 : tensor<1x1x6x6xf16>) -> tensor<1x1x6x6xf16>
  %e6 = tensor.empty() : tensor<1x1x6x248xf16>
  %o = hip.matmul(%ctx) ins(%p, %vt : tensor<1x1x6x6xf16>, tensor<1x1x6x248xf16>)
      outs(%e6 : tensor<1x1x6x248xf16>) : tensor<1x1x6x248xf16>
  return %o : tensor<1x1x6x248xf16>
}

// -----

// A scale computed at run time cannot become the op's attribute.
// CHECK-LABEL: func.func @runtime_scale
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.multi_head_attention
func.func @runtime_scale(%ctx: !hip.context, %q: tensor<1x6x2x8xf16>,
                         %k: tensor<1x6x2x8xf16>, %v: tensor<1x6x2x8xf16>,
                         %c: tensor<f16>) -> tensor<1x2x6x8xf16> {
  %e0 = tensor.empty() : tensor<1x2x6x8xf16>
  %qt = hip.transpose(%ctx) ins(%q : tensor<1x6x2x8xf16>)
      outs(%e0 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e1 = tensor.empty() : tensor<1x2x6x8xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<1x6x2x8xf16>)
      outs(%e1 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e2 = tensor.empty() : tensor<1x2x6x8xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<1x6x2x8xf16>)
      outs(%e2 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e3 = tensor.empty() : tensor<1x2x6x6xf16>
  %s = hip.matmul(%ctx) ins(%qt, %kt : tensor<1x2x6x8xf16>, tensor<1x2x6x8xf16>)
      outs(%e3 : tensor<1x2x6x6xf16>) {transB = 1 : i64} : tensor<1x2x6x6xf16>
  %e4 = tensor.empty() : tensor<1x2x6x6xf16>
  %ss = hip.mul(%ctx) ins(%s, %c : tensor<1x2x6x6xf16>, tensor<f16>)
      outs(%e4 : tensor<1x2x6x6xf16>) -> tensor<1x2x6x6xf16>
  %e5 = tensor.empty() : tensor<1x2x6x6xf16>
  %p = hip.miopen.softmax(%ctx) ins(%ss : tensor<1x2x6x6xf16>)
      outs(%e5 : tensor<1x2x6x6xf16>) -> tensor<1x2x6x6xf16>
  %e6 = tensor.empty() : tensor<1x2x6x8xf16>
  %o = hip.matmul(%ctx) ins(%p, %vt : tensor<1x2x6x6xf16>, tensor<1x2x6x8xf16>)
      outs(%e6 : tensor<1x2x6x8xf16>) : tensor<1x2x6x8xf16>
  return %o : tensor<1x2x6x8xf16>
}

// -----

// Q, K and V are [B, N, S, H] themselves, as a norm of Q and K or a concat of
// two streams leaves them. The op reads them in place, and nothing is
// transposed.
// CHECK-LABEL: func.func @heads_major
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[Q:.*]]: tensor<1x2x6x8xf16>, %[[K:.*]]: tensor<1x2x5x8xf16>, %[[V:.*]]: tensor<1x2x5x8xf16>)
// CHECK-NOT: hip.{{transpose|mul|matmul|miopen.softmax}}
// CHECK: %[[A:.*]] = hip.multi_head_attention(%[[CTX]]) ins(%[[Q]], %[[K]], %[[V]] : tensor<1x2x6x8xf16>, tensor<1x2x5x8xf16>, tensor<1x2x5x8xf16>) outs(%{{.*}} : tensor<1x6x16xf16>) {num_heads = 2 : i64, scale = 2.500000e-01 : f32} : tensor<1x6x16xf16>
// CHECK: %[[O:.*]] = tensor.expand_shape %[[A]] {{\[}}[0], [1], [2, 3]] output_shape [1, 6, 2, 8]
// CHECK-NOT: hip.
// CHECK: return %[[O]]
func.func @heads_major(%ctx: !hip.context, %q: tensor<1x2x6x8xf16>,
                       %k: tensor<1x2x5x8xf16>, %v: tensor<1x2x5x8xf16>)
    -> tensor<1x6x2x8xf16> {
  %half = hip.constant {value = dense<5.000000e-01> : tensor<1xf16>} : tensor<1xf16>
  %e0 = tensor.empty() : tensor<1x2x6x8xf16>
  %qs = hip.mul(%ctx) ins(%q, %half : tensor<1x2x6x8xf16>, tensor<1xf16>)
      outs(%e0 : tensor<1x2x6x8xf16>) -> tensor<1x2x6x8xf16>
  %e1 = tensor.empty() : tensor<1x2x8x5xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<1x2x5x8xf16>)
      outs(%e1 : tensor<1x2x8x5xf16>) {perm = [0, 1, 3, 2]} : tensor<1x2x8x5xf16>
  %e2 = tensor.empty() : tensor<1x2x8x5xf16>
  %ks = hip.mul(%ctx) ins(%kt, %half : tensor<1x2x8x5xf16>, tensor<1xf16>)
      outs(%e2 : tensor<1x2x8x5xf16>) -> tensor<1x2x8x5xf16>
  %es = tensor.empty() : tensor<1x2x6x5xf16>
  %s = hip.matmul(%ctx) ins(%qs, %ks : tensor<1x2x6x8xf16>, tensor<1x2x8x5xf16>)
      outs(%es : tensor<1x2x6x5xf16>) : tensor<1x2x6x5xf16>
  %ep = tensor.empty() : tensor<1x2x6x5xf16>
  %p = hip.miopen.softmax(%ctx) ins(%s : tensor<1x2x6x5xf16>)
      outs(%ep : tensor<1x2x6x5xf16>) -> tensor<1x2x6x5xf16>
  %eo = tensor.empty() : tensor<1x2x6x8xf16>
  %o = hip.matmul(%ctx) ins(%p, %v : tensor<1x2x6x5xf16>, tensor<1x2x5x8xf16>)
      outs(%eo : tensor<1x2x6x8xf16>) : tensor<1x2x6x8xf16>
  %et = tensor.empty() : tensor<1x6x2x8xf16>
  %ot = hip.transpose(%ctx) ins(%o : tensor<1x2x6x8xf16>)
      outs(%et : tensor<1x6x2x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x6x2x8xf16>
  return %ot : tensor<1x6x2x8xf16>
}

// -----

// Only Q and K are normalized per head. V comes from its projection, so it is
// transposed to the layout of the other two.
// CHECK-LABEL: func.func @heads_major_query_key
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[Q:.*]]: tensor<1x2x6x8xf16>, %[[K:.*]]: tensor<1x2x5x8xf16>, %[[V:.*]]: tensor<1x5x2x8xf16>)
// CHECK-NOT: hip.{{matmul|miopen.softmax}}
// CHECK: %[[VT:.*]] = hip.transpose(%[[CTX]]) ins(%[[V]] : tensor<1x5x2x8xf16>) outs(%{{.*}} : tensor<1x2x5x8xf16>) {perm = [0, 2, 1, 3]}
// CHECK-NOT: hip.transpose
// CHECK: hip.multi_head_attention(%[[CTX]]) ins(%[[Q]], %[[K]], %[[VT]] : {{.*}}) outs(%{{.*}} : tensor<1x6x16xf16>) {num_heads = 2 : i64, scale = 1.000000e+00 : f32}
// CHECK-NOT: hip.{{transpose|matmul|miopen.softmax}}
// CHECK: return
func.func @heads_major_query_key(%ctx: !hip.context, %q: tensor<1x2x6x8xf16>,
                                 %k: tensor<1x2x5x8xf16>,
                                 %v: tensor<1x5x2x8xf16>)
    -> tensor<1x6x2x8xf16> {
  %e0 = tensor.empty() : tensor<1x2x8x5xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<1x2x5x8xf16>)
      outs(%e0 : tensor<1x2x8x5xf16>) {perm = [0, 1, 3, 2]} : tensor<1x2x8x5xf16>
  %e1 = tensor.empty() : tensor<1x2x5x8xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<1x5x2x8xf16>)
      outs(%e1 : tensor<1x2x5x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x5x8xf16>
  %es = tensor.empty() : tensor<1x2x6x5xf16>
  %s = hip.matmul(%ctx) ins(%q, %kt : tensor<1x2x6x8xf16>, tensor<1x2x8x5xf16>)
      outs(%es : tensor<1x2x6x5xf16>) : tensor<1x2x6x5xf16>
  %ep = tensor.empty() : tensor<1x2x6x5xf16>
  %p = hip.miopen.softmax(%ctx) ins(%s : tensor<1x2x6x5xf16>)
      outs(%ep : tensor<1x2x6x5xf16>) -> tensor<1x2x6x5xf16>
  %eo = tensor.empty() : tensor<1x2x6x8xf16>
  %o = hip.matmul(%ctx) ins(%p, %vt : tensor<1x2x6x5xf16>, tensor<1x2x5x8xf16>)
      outs(%eo : tensor<1x2x6x8xf16>) : tensor<1x2x6x8xf16>
  %et = tensor.empty() : tensor<1x6x2x8xf16>
  %ot = hip.transpose(%ctx) ins(%o : tensor<1x2x6x8xf16>)
      outs(%et : tensor<1x6x2x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x6x2x8xf16>
  return %ot : tensor<1x6x2x8xf16>
}

// -----

// The factor of Q and K is computed in the graph. Q's hip.mul stays as it is;
// K's moves in front of its transpose, which goes, and the op's scale is 1.
// CHECK-LABEL: func.func @runtime_factor_heads_major
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[Q:.*]]: tensor<1x2x6x8xf16>, %[[K:.*]]: tensor<1x2x5x8xf16>, %[[V:.*]]: tensor<1x2x5x8xf16>, %[[C:.*]]: tensor<1xf16>)
// CHECK-NOT: hip.{{transpose|matmul|miopen.softmax}}
// CHECK-DAG: %[[QS:.*]] = hip.mul(%[[CTX]]) ins(%[[Q]], %[[C]] : tensor<1x2x6x8xf16>, tensor<1xf16>)
// CHECK-DAG: %[[KS:.*]] = hip.mul(%[[CTX]]) ins(%[[C]], %[[K]] : tensor<1xf16>, tensor<1x2x5x8xf16>) outs(%{{.*}} : tensor<1x2x5x8xf16>)
// CHECK: hip.multi_head_attention(%[[CTX]]) ins(%[[QS]], %[[KS]], %[[V]] : {{.*}}) outs(%{{.*}} : tensor<1x6x16xf16>) {num_heads = 2 : i64, scale = 1.000000e+00 : f32}
// CHECK-NOT: hip.{{transpose|mul|matmul|miopen.softmax}}
// CHECK: return
func.func @runtime_factor_heads_major(%ctx: !hip.context, %q: tensor<1x2x6x8xf16>,
                                      %k: tensor<1x2x5x8xf16>,
                                      %v: tensor<1x2x5x8xf16>,
                                      %c: tensor<1xf16>)
    -> tensor<1x6x2x8xf16> {
  %e0 = tensor.empty() : tensor<1x2x6x8xf16>
  %qs = hip.mul(%ctx) ins(%q, %c : tensor<1x2x6x8xf16>, tensor<1xf16>)
      outs(%e0 : tensor<1x2x6x8xf16>) -> tensor<1x2x6x8xf16>
  %e1 = tensor.empty() : tensor<1x2x8x5xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<1x2x5x8xf16>)
      outs(%e1 : tensor<1x2x8x5xf16>) {perm = [0, 1, 3, 2]} : tensor<1x2x8x5xf16>
  %e2 = tensor.empty() : tensor<1x2x8x5xf16>
  %ks = hip.mul(%ctx) ins(%c, %kt : tensor<1xf16>, tensor<1x2x8x5xf16>)
      outs(%e2 : tensor<1x2x8x5xf16>) -> tensor<1x2x8x5xf16>
  %es = tensor.empty() : tensor<1x2x6x5xf16>
  %s = hip.matmul(%ctx) ins(%qs, %ks : tensor<1x2x6x8xf16>, tensor<1x2x8x5xf16>)
      outs(%es : tensor<1x2x6x5xf16>) : tensor<1x2x6x5xf16>
  %ep = tensor.empty() : tensor<1x2x6x5xf16>
  %p = hip.miopen.softmax(%ctx) ins(%s : tensor<1x2x6x5xf16>)
      outs(%ep : tensor<1x2x6x5xf16>) -> tensor<1x2x6x5xf16>
  %eo = tensor.empty() : tensor<1x2x6x8xf16>
  %o = hip.matmul(%ctx) ins(%p, %v : tensor<1x2x6x5xf16>, tensor<1x2x5x8xf16>)
      outs(%eo : tensor<1x2x6x8xf16>) : tensor<1x2x6x8xf16>
  %et = tensor.empty() : tensor<1x6x2x8xf16>
  %ot = hip.transpose(%ctx) ins(%o : tensor<1x2x6x8xf16>)
      outs(%et : tensor<1x6x2x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x6x2x8xf16>
  return %ot : tensor<1x6x2x8xf16>
}

// -----

// The same factor over [B, S, N, H] projections: both hip.mul move in front of
// their transposes and the op reads [B, S, N*H] views.
// CHECK-LABEL: func.func @runtime_factor_seq_major
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[Q:.*]]: tensor<1x6x2x8xf16>, %[[K:.*]]: tensor<1x5x2x8xf16>, %[[V:.*]]: tensor<1x5x2x8xf16>, %[[C:.*]]: tensor<f16>)
// CHECK-NOT: hip.{{transpose|matmul|miopen.softmax}}
// CHECK-DAG: hip.mul(%[[CTX]]) ins(%[[Q]], %[[C]] : tensor<1x6x2x8xf16>, tensor<f16>)
// CHECK-DAG: hip.mul(%[[CTX]]) ins(%[[K]], %[[C]] : tensor<1x5x2x8xf16>, tensor<f16>)
// CHECK: hip.multi_head_attention(%[[CTX]]) ins({{.*}} : tensor<1x6x16xf16>, tensor<1x5x16xf16>, tensor<1x5x16xf16>) outs(%{{.*}} : tensor<1x6x16xf16>) {num_heads = 2 : i64, scale = 1.000000e+00 : f32}
// CHECK-NOT: hip.{{transpose|mul|matmul|miopen.softmax}}
// CHECK: return
func.func @runtime_factor_seq_major(%ctx: !hip.context, %q: tensor<1x6x2x8xf16>,
                                    %k: tensor<1x5x2x8xf16>,
                                    %v: tensor<1x5x2x8xf16>,
                                    %c: tensor<f16>)
    -> tensor<1x6x2x8xf16> {
  %e0 = tensor.empty() : tensor<1x2x6x8xf16>
  %qt = hip.transpose(%ctx) ins(%q : tensor<1x6x2x8xf16>)
      outs(%e0 : tensor<1x2x6x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x6x8xf16>
  %e1 = tensor.empty() : tensor<1x2x6x8xf16>
  %qs = hip.mul(%ctx) ins(%qt, %c : tensor<1x2x6x8xf16>, tensor<f16>)
      outs(%e1 : tensor<1x2x6x8xf16>) -> tensor<1x2x6x8xf16>
  %e2 = tensor.empty() : tensor<1x2x8x5xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<1x5x2x8xf16>)
      outs(%e2 : tensor<1x2x8x5xf16>) {perm = [0, 2, 3, 1]} : tensor<1x2x8x5xf16>
  %e3 = tensor.empty() : tensor<1x2x8x5xf16>
  %ks = hip.mul(%ctx) ins(%kt, %c : tensor<1x2x8x5xf16>, tensor<f16>)
      outs(%e3 : tensor<1x2x8x5xf16>) -> tensor<1x2x8x5xf16>
  %e4 = tensor.empty() : tensor<1x2x5x8xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<1x5x2x8xf16>)
      outs(%e4 : tensor<1x2x5x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x5x8xf16>
  %es = tensor.empty() : tensor<1x2x6x5xf16>
  %s = hip.matmul(%ctx) ins(%qs, %ks : tensor<1x2x6x8xf16>, tensor<1x2x8x5xf16>)
      outs(%es : tensor<1x2x6x5xf16>) : tensor<1x2x6x5xf16>
  %ep = tensor.empty() : tensor<1x2x6x5xf16>
  %p = hip.miopen.softmax(%ctx) ins(%s : tensor<1x2x6x5xf16>)
      outs(%ep : tensor<1x2x6x5xf16>) -> tensor<1x2x6x5xf16>
  %eo = tensor.empty() : tensor<1x2x6x8xf16>
  %o = hip.matmul(%ctx) ins(%p, %vt : tensor<1x2x6x5xf16>, tensor<1x2x5x8xf16>)
      outs(%eo : tensor<1x2x6x8xf16>) : tensor<1x2x6x8xf16>
  %et = tensor.empty() : tensor<1x6x2x8xf16>
  %ot = hip.transpose(%ctx) ins(%o : tensor<1x2x6x8xf16>)
      outs(%et : tensor<1x6x2x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x6x2x8xf16>
  return %ot : tensor<1x6x2x8xf16>
}

// -----

// The scaled K^T has another reader, which keeps it.
// CHECK-LABEL: func.func @shared_scaled_key
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[Q:.*]]: tensor<1x2x6x8xf16>, %[[K:.*]]: tensor<1x2x5x8xf16>, %[[V:.*]]: tensor<1x2x5x8xf16>, %[[C:.*]]: tensor<1xf16>)
// CHECK-DAG: %[[KT:.*]] = hip.transpose(%[[CTX]]) ins(%[[K]] : {{.*}}) outs({{.*}}) {perm = [0, 1, 3, 2]}
// CHECK-DAG: %[[SHARED:.*]] = hip.mul(%[[CTX]]) ins(%[[KT]], %[[C]] :
// CHECK-DAG: %[[KS:.*]] = hip.mul(%[[CTX]]) ins(%[[K]], %[[C]] :
// CHECK: hip.multi_head_attention(%[[CTX]]) ins(%[[Q]], %[[KS]], %[[V]] :
// CHECK-NOT: hip.miopen.softmax
// CHECK: return %{{.*}}, %[[SHARED]]
func.func @shared_scaled_key(%ctx: !hip.context, %q: tensor<1x2x6x8xf16>,
                             %k: tensor<1x2x5x8xf16>, %v: tensor<1x2x5x8xf16>,
                             %c: tensor<1xf16>)
    -> (tensor<1x6x2x8xf16>, tensor<1x2x8x5xf16>) {
  %e0 = tensor.empty() : tensor<1x2x8x5xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<1x2x5x8xf16>)
      outs(%e0 : tensor<1x2x8x5xf16>) {perm = [0, 1, 3, 2]} : tensor<1x2x8x5xf16>
  %e1 = tensor.empty() : tensor<1x2x8x5xf16>
  %ks = hip.mul(%ctx) ins(%kt, %c : tensor<1x2x8x5xf16>, tensor<1xf16>)
      outs(%e1 : tensor<1x2x8x5xf16>) -> tensor<1x2x8x5xf16>
  %es = tensor.empty() : tensor<1x2x6x5xf16>
  %s = hip.matmul(%ctx) ins(%q, %ks : tensor<1x2x6x8xf16>, tensor<1x2x8x5xf16>)
      outs(%es : tensor<1x2x6x5xf16>) : tensor<1x2x6x5xf16>
  %ep = tensor.empty() : tensor<1x2x6x5xf16>
  %p = hip.miopen.softmax(%ctx) ins(%s : tensor<1x2x6x5xf16>)
      outs(%ep : tensor<1x2x6x5xf16>) -> tensor<1x2x6x5xf16>
  %eo = tensor.empty() : tensor<1x2x6x8xf16>
  %o = hip.matmul(%ctx) ins(%p, %v : tensor<1x2x6x5xf16>, tensor<1x2x5x8xf16>)
      outs(%eo : tensor<1x2x6x8xf16>) : tensor<1x2x6x8xf16>
  %et = tensor.empty() : tensor<1x6x2x8xf16>
  %ot = hip.transpose(%ctx) ins(%o : tensor<1x2x6x8xf16>)
      outs(%et : tensor<1x6x2x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x6x2x8xf16>
  return %ot, %ks : tensor<1x6x2x8xf16>, tensor<1x2x8x5xf16>
}

// -----

// One factor per key does not commute with the transpose.
// CHECK-LABEL: func.func @per_key_factor
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.multi_head_attention
func.func @per_key_factor(%ctx: !hip.context, %q: tensor<1x2x6x8xf16>,
                          %k: tensor<1x2x5x8xf16>, %v: tensor<1x2x5x8xf16>,
                          %c: tensor<5xf16>)
    -> tensor<1x6x2x8xf16> {
  %e0 = tensor.empty() : tensor<1x2x8x5xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<1x2x5x8xf16>)
      outs(%e0 : tensor<1x2x8x5xf16>) {perm = [0, 1, 3, 2]} : tensor<1x2x8x5xf16>
  %e1 = tensor.empty() : tensor<1x2x8x5xf16>
  %ks = hip.mul(%ctx) ins(%kt, %c : tensor<1x2x8x5xf16>, tensor<5xf16>)
      outs(%e1 : tensor<1x2x8x5xf16>) -> tensor<1x2x8x5xf16>
  %es = tensor.empty() : tensor<1x2x6x5xf16>
  %s = hip.matmul(%ctx) ins(%q, %ks : tensor<1x2x6x8xf16>, tensor<1x2x8x5xf16>)
      outs(%es : tensor<1x2x6x5xf16>) : tensor<1x2x6x5xf16>
  %ep = tensor.empty() : tensor<1x2x6x5xf16>
  %p = hip.miopen.softmax(%ctx) ins(%s : tensor<1x2x6x5xf16>)
      outs(%ep : tensor<1x2x6x5xf16>) -> tensor<1x2x6x5xf16>
  %eo = tensor.empty() : tensor<1x2x6x8xf16>
  %o = hip.matmul(%ctx) ins(%p, %v : tensor<1x2x6x5xf16>, tensor<1x2x5x8xf16>)
      outs(%eo : tensor<1x2x6x8xf16>) : tensor<1x2x6x8xf16>
  %et = tensor.empty() : tensor<1x6x2x8xf16>
  %ot = hip.transpose(%ctx) ins(%o : tensor<1x2x6x8xf16>)
      outs(%et : tensor<1x6x2x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x6x2x8xf16>
  return %ot : tensor<1x6x2x8xf16>
}

// -----

// A factor on V scales the output, whether it is a constant or not.
// CHECK-LABEL: func.func @runtime_factor_on_value
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.multi_head_attention
func.func @runtime_factor_on_value(%ctx: !hip.context, %q: tensor<1x2x6x8xf16>,
                                   %k: tensor<1x2x5x8xf16>,
                                   %v: tensor<1x5x2x8xf16>,
                                   %c: tensor<1xf16>)
    -> tensor<1x6x2x8xf16> {
  %e0 = tensor.empty() : tensor<1x2x8x5xf16>
  %kt = hip.transpose(%ctx) ins(%k : tensor<1x2x5x8xf16>)
      outs(%e0 : tensor<1x2x8x5xf16>) {perm = [0, 1, 3, 2]} : tensor<1x2x8x5xf16>
  %e1 = tensor.empty() : tensor<1x2x5x8xf16>
  %vt = hip.transpose(%ctx) ins(%v : tensor<1x5x2x8xf16>)
      outs(%e1 : tensor<1x2x5x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x2x5x8xf16>
  %e2 = tensor.empty() : tensor<1x2x5x8xf16>
  %vs = hip.mul(%ctx) ins(%vt, %c : tensor<1x2x5x8xf16>, tensor<1xf16>)
      outs(%e2 : tensor<1x2x5x8xf16>) -> tensor<1x2x5x8xf16>
  %es = tensor.empty() : tensor<1x2x6x5xf16>
  %s = hip.matmul(%ctx) ins(%q, %kt : tensor<1x2x6x8xf16>, tensor<1x2x8x5xf16>)
      outs(%es : tensor<1x2x6x5xf16>) : tensor<1x2x6x5xf16>
  %ep = tensor.empty() : tensor<1x2x6x5xf16>
  %p = hip.miopen.softmax(%ctx) ins(%s : tensor<1x2x6x5xf16>)
      outs(%ep : tensor<1x2x6x5xf16>) -> tensor<1x2x6x5xf16>
  %eo = tensor.empty() : tensor<1x2x6x8xf16>
  %o = hip.matmul(%ctx) ins(%p, %vs : tensor<1x2x6x5xf16>, tensor<1x2x5x8xf16>)
      outs(%eo : tensor<1x2x6x8xf16>) : tensor<1x2x6x8xf16>
  %et = tensor.empty() : tensor<1x6x2x8xf16>
  %ot = hip.transpose(%ctx) ins(%o : tensor<1x2x6x8xf16>)
      outs(%et : tensor<1x6x2x8xf16>) {perm = [0, 2, 1, 3]} : tensor<1x6x2x8xf16>
  return %ot : tensor<1x6x2x8xf16>
}

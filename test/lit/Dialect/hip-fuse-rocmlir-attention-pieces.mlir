// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip-fuse-rocmlir-attention: which ops the pass wraps in one
// hip.rocmlir_attention. Each rule of describeAttention for an attention in
// pieces has a case that it takes and the nearest case that it must leave as
// the ops it found. The inputs of the region tell how the pass read the ops:
// Q, K, the tensors the scores read in their order, V.
// Generated cases; the kernels are in hip-fuse-rocmlir-attention-pieces-kernel.mlir.

// RUN: hip-mlir-opt --split-input-file --hip-fuse-rocmlir-attention %s \
// RUN:   | FileCheck %s

// plain: The plain form: two products and the softmax. Q, K and V are the
// inputs.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e5 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm6 : tensor<2x4x16x8xf16>
}

// -----

// f32: The same in f32.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf32>, tensor<2x4x8x16xf32>, tensor<2x4x16x8xf32>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf32>, %k: tensor<2x4x8x16xf32>, %v: tensor<2x4x16x8xf32>)
    -> tensor<2x4x16x8xf32> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf32>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf32>, tensor<2x4x8x16xf32>)
      outs(%e1 : tensor<2x4x16x16xf32>) : tensor<2x4x16x16xf32>
  %e3 = tensor.empty() : tensor<2x4x16x16xf32>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x16x16xf32>)
      outs(%e3 : tensor<2x4x16x16xf32>) -> tensor<2x4x16x16xf32>
  %e5 = tensor.empty() : tensor<2x4x16x8xf32>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x16x16xf32>, tensor<2x4x16x8xf32>)
      outs(%e5 : tensor<2x4x16x8xf32>) : tensor<2x4x16x8xf32>
  return %mm6 : tensor<2x4x16x8xf32>
}

// -----

// bf16: The same in bf16.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xbf16>, tensor<2x4x8x16xbf16>, tensor<2x4x16x8xbf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xbf16>, %k: tensor<2x4x8x16xbf16>, %v: tensor<2x4x16x8xbf16>)
    -> tensor<2x4x16x8xbf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xbf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xbf16>, tensor<2x4x8x16xbf16>)
      outs(%e1 : tensor<2x4x16x16xbf16>) : tensor<2x4x16x16xbf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xbf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x16x16xbf16>)
      outs(%e3 : tensor<2x4x16x16xbf16>) -> tensor<2x4x16x16xbf16>
  %e5 = tensor.empty() : tensor<2x4x16x8xbf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x16x16xbf16>, tensor<2x4x16x8xbf16>)
      outs(%e5 : tensor<2x4x16x8xbf16>) : tensor<2x4x16x8xbf16>
  return %mm6 : tensor<2x4x16x8xbf16>
}

// -----

// rank3: Rank-3 operands [G, S, H]: the batch and the heads are one
// dimension.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<8x16x8xf16>, tensor<8x8x16xf16>, tensor<8x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<8x16x8xf16>, %k: tensor<8x8x16xf16>, %v: tensor<8x16x8xf16>)
    -> tensor<8x16x8xf16> {
  %e1 = tensor.empty() : tensor<8x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<8x16x8xf16>, tensor<8x8x16xf16>)
      outs(%e1 : tensor<8x16x16xf16>) : tensor<8x16x16xf16>
  %e3 = tensor.empty() : tensor<8x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<8x16x16xf16>)
      outs(%e3 : tensor<8x16x16xf16>) -> tensor<8x16x16xf16>
  %e5 = tensor.empty() : tensor<8x16x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<8x16x16xf16>, tensor<8x16x8xf16>)
      outs(%e5 : tensor<8x16x8xf16>) : tensor<8x16x8xf16>
  return %mm6 : tensor<8x16x8xf16>
}

// -----

// rank5: Rank-5 operands are not a layout of the description: the ops stay.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x2x2x16x8xf16>, %k: tensor<2x2x2x8x16xf16>, %v: tensor<2x2x2x16x8xf16>)
    -> tensor<2x2x2x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x2x2x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x2x2x16x8xf16>, tensor<2x2x2x8x16xf16>)
      outs(%e1 : tensor<2x2x2x16x16xf16>) : tensor<2x2x2x16x16xf16>
  %e3 = tensor.empty() : tensor<2x2x2x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x2x2x16x16xf16>)
      outs(%e3 : tensor<2x2x2x16x16xf16>) -> tensor<2x2x2x16x16xf16>
  %e5 = tensor.empty() : tensor<2x2x2x16x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x2x2x16x16xf16>, tensor<2x2x2x16x8xf16>)
      outs(%e5 : tensor<2x2x2x16x8xf16>) : tensor<2x2x2x16x8xf16>
  return %mm6 : tensor<2x2x2x16x8xf16>
}

// -----

// k_rows: K given as [B, N, T, H] and transposed by the product (transB).

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x16x8xf16>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x16x8xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x16x8xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) {transB = 1 : i64} : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e5 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm6 : tensor<2x4x16x8xf16>
}

// -----

// q_transposed: A first product that transposes Q (transA) is not taken.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x8x16xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x8x16xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) {transA = 1 : i64} : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e5 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm6 : tensor<2x4x16x8xf16>
}

// -----

// probabilities_transposed: A second product that transposes the
// probabilities (transA) would sum over the queries: the ops stay.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e5 : tensor<2x4x16x8xf16>) {transA = 1 : i64} : tensor<2x4x16x8xf16>
  return %mm6 : tensor<2x4x16x8xf16>
}

// -----

// v_transposed: A second product that transposes V (transB) is not taken.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x8x16xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x16x16xf16>, tensor<2x4x8x16xf16>)
      outs(%e5 : tensor<2x4x16x8xf16>) {transB = 1 : i64} : tensor<2x4x16x8xf16>
  return %mm6 : tensor<2x4x16x8xf16>
}

// -----

// probabilities_right: The probabilities as the right operand of the second
// product are not an attention.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x8x16xf16>)
    -> tensor<2x4x8x16xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x8x16xf16>
  %mm6 = hip.matmul(%ctx) ins(%v, %p4 : tensor<2x4x8x16xf16>, tensor<2x4x16x16xf16>)
      outs(%e5 : tensor<2x4x8x16xf16>) : tensor<2x4x8x16xf16>
  return %mm6 : tensor<2x4x8x16xf16>
}

// -----

// scale_mul: A scalar constant times the scores is the scale; the constant
// moves into the region.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c3 = hip.constant {value = dense<3.535160e-01> : tensor<f16>} : tensor<f16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %m5 = hip.mul(%ctx) ins(%mm2, %c3 : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e4 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %p7 = hip.miopen.softmax(%ctx) ins(%m5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm9 : tensor<2x4x16x8xf16>
}

// -----

// scale_mul_left: The constant may be the left operand.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<3.535160e-01> : tensor<1x1x1x1xf16>} : tensor<1x1x1x1xf16>
  %e2 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm3 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %m5 = hip.mul(%ctx) ins(%c1, %mm3 : tensor<1x1x1x1xf16>, tensor<2x4x16x16xf16>)
      outs(%e4 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %p7 = hip.miopen.softmax(%ctx) ins(%m5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm9 : tensor<2x4x16x8xf16>
}

// -----

// scale_div: A division of the scores by a scalar constant is the scale too.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c3 = hip.constant {value = dense<2.828125e+00> : tensor<f16>} : tensor<f16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %d5 = hip.div(%ctx) ins(%mm2, %c3 : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e4 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %p7 = hip.miopen.softmax(%ctx) ins(%d5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm9 : tensor<2x4x16x8xf16>
}

// -----

// scale_reciprocal: A division by a constant arrives as a multiplication by
// its hip.reciprocal: both move into the region.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c3 = hip.constant {value = dense<8.0> : tensor<f16>} : tensor<f16>
  %e4 = tensor.empty() : tensor<f16>
  %r5 = hip.reciprocal(%ctx) ins(%c3 : tensor<f16>) outs(%e4 : tensor<f16>)
      : tensor<f16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %m7 = hip.mul(%ctx) ins(%mm2, %r5 : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x16xf16>
  %p9 = hip.miopen.softmax(%ctx) ins(%m7 : tensor<2x4x16x16xf16>)
      outs(%e8 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e10 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm11 = hip.matmul(%ctx) ins(%p9, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e10 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm11 : tensor<2x4x16x8xf16>
}

// -----

// scale_zero: A scale of 0 is refused: the scores would not depend on Q and
// K.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c3 = hip.constant {value = dense<0.0> : tensor<f16>} : tensor<f16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %m5 = hip.mul(%ctx) ins(%mm2, %c3 : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e4 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %p7 = hip.miopen.softmax(%ctx) ins(%m5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm9 : tensor<2x4x16x8xf16>
}

// -----

// scale_inf: A scale that is not finite is refused.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf32>, %k: tensor<2x4x8x16xf32>, %v: tensor<2x4x16x8xf32>)
    -> tensor<2x4x16x8xf32> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf32>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf32>, tensor<2x4x8x16xf32>)
      outs(%e1 : tensor<2x4x16x16xf32>) : tensor<2x4x16x16xf32>
  %c3 = hip.constant {value = dense<0x7F800000> : tensor<f32>} : tensor<f32>
  %e4 = tensor.empty() : tensor<2x4x16x16xf32>
  %m5 = hip.mul(%ctx) ins(%mm2, %c3 : tensor<2x4x16x16xf32>, tensor<f32>)
      outs(%e4 : tensor<2x4x16x16xf32>) -> tensor<2x4x16x16xf32>
  %e6 = tensor.empty() : tensor<2x4x16x16xf32>
  %p7 = hip.miopen.softmax(%ctx) ins(%m5 : tensor<2x4x16x16xf32>)
      outs(%e6 : tensor<2x4x16x16xf32>) -> tensor<2x4x16x16xf32>
  %e8 = tensor.empty() : tensor<2x4x16x8xf32>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf32>, tensor<2x4x16x8xf32>)
      outs(%e8 : tensor<2x4x16x8xf32>) : tensor<2x4x16x8xf32>
  return %mm9 : tensor<2x4x16x8xf32>
}

// -----

// scale_qk: A scalar constant on Q and on K, each read only by the product,
// joins the scale.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<5.945313e-01> : tensor<f16>} : tensor<f16>
  %e2 = tensor.empty() : tensor<2x4x16x8xf16>
  %m3 = hip.mul(%ctx) ins(%q, %c1 : tensor<2x4x16x8xf16>, tensor<f16>)
      outs(%e2 : tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16>
  %e4 = tensor.empty() : tensor<2x4x8x16xf16>
  %m5 = hip.mul(%ctx) ins(%k, %c1 : tensor<2x4x8x16xf16>, tensor<f16>)
      outs(%e4 : tensor<2x4x8x16xf16>) -> tensor<2x4x8x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm7 = hip.matmul(%ctx) ins(%m3, %m5 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x16xf16>
  %p9 = hip.miopen.softmax(%ctx) ins(%mm7 : tensor<2x4x16x16xf16>)
      outs(%e8 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e10 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm11 = hip.matmul(%ctx) ins(%p9, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e10 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm11 : tensor<2x4x16x8xf16>
}

// -----

// scale_q_other_reader: A scaled Q with a second reader stays outside: the
// region reads the scaled value.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> (tensor<2x4x16x8xf16>, tensor<2x4x16x8xf16>) {
  %c1 = hip.constant {value = dense<5.945313e-01> : tensor<f16>} : tensor<f16>
  %e2 = tensor.empty() : tensor<2x4x16x8xf16>
  %m3 = hip.mul(%ctx) ins(%q, %c1 : tensor<2x4x16x8xf16>, tensor<f16>)
      outs(%e2 : tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm5 = hip.matmul(%ctx) ins(%m3, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e4 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %p7 = hip.miopen.softmax(%ctx) ins(%mm5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm9, %m3 : tensor<2x4x16x8xf16>, tensor<2x4x16x8xf16>
}

// -----

// scale_per_head: A tensor that scales the scores (one factor for each head)
// is an input of the region.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<4x1x1xf16>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %logit_scale: tensor<4x1x1xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %m4 = hip.mul(%ctx) ins(%mm2, %logit_scale : tensor<2x4x16x16xf16>, tensor<4x1x1xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %p6 = hip.miopen.softmax(%ctx) ins(%m4 : tensor<2x4x16x16xf16>)
      outs(%e5 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm8 = hip.matmul(%ctx) ins(%p6, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e7 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm8 : tensor<2x4x16x8xf16>
}

// -----

// scale_after_term: A scale after an added tensor would scale that tensor
// too: the ops stay.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %bias: tensor<1x4x16x16xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %a4 = hip.add(%ctx) ins(%mm2, %bias : tensor<2x4x16x16xf16>, tensor<1x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %c5 = hip.constant {value = dense<3.535160e-01> : tensor<f16>} : tensor<f16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %m7 = hip.mul(%ctx) ins(%a4, %c5 : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x16xf16>
  %p9 = hip.miopen.softmax(%ctx) ins(%m7 : tensor<2x4x16x16xf16>)
      outs(%e8 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e10 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm11 = hip.matmul(%ctx) ins(%p9, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e10 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm11 : tensor<2x4x16x8xf16>
}

// -----

// mask_multiplied: A tensor multiplied into the scores after an added tensor
// (a multiplicative mask) is refused.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %bias: tensor<1x4x16x16xf16>, %m: tensor<2x1x1x16xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %a4 = hip.add(%ctx) ins(%mm2, %bias : tensor<2x4x16x16xf16>, tensor<1x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %m6 = hip.mul(%ctx) ins(%a4, %m : tensor<2x4x16x16xf16>, tensor<2x1x1x16xf16>)
      outs(%e5 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x16xf16>
  %p8 = hip.miopen.softmax(%ctx) ins(%m6 : tensor<2x4x16x16xf16>)
      outs(%e7 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e9 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm10 = hip.matmul(%ctx) ins(%p8, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e9 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm10 : tensor<2x4x16x8xf16>
}

// -----

// terms: A scale, then a position bias and a padding mask added to the
// scores: two score terms, in order, between K and V.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<1x4x16x16xf16>, tensor<2x1x1x16xf16>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %bias: tensor<1x4x16x16xf16>, %mask: tensor<2x1x1x16xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c3 = hip.constant {value = dense<3.535160e-01> : tensor<f16>} : tensor<f16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %m5 = hip.mul(%ctx) ins(%mm2, %c3 : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e4 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %a7 = hip.add(%ctx) ins(%m5, %bias : tensor<2x4x16x16xf16>, tensor<1x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x16xf16>
  %a9 = hip.add(%ctx) ins(%a7, %mask : tensor<2x4x16x16xf16>, tensor<2x1x1x16xf16>)
      outs(%e8 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e10 = tensor.empty() : tensor<2x4x16x16xf16>
  %p11 = hip.miopen.softmax(%ctx) ins(%a9 : tensor<2x4x16x16xf16>)
      outs(%e10 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e12 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm13 = hip.matmul(%ctx) ins(%p11, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e12 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm13 : tensor<2x4x16x8xf16>
}

// -----

// term_twice: One mask added twice is one input of the region, read by two
// score terms.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x1x1x16xf16>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %mask: tensor<2x1x1x16xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %a4 = hip.add(%ctx) ins(%mm2, %mask : tensor<2x4x16x16xf16>, tensor<2x1x1x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %a6 = hip.add(%ctx) ins(%a4, %mask : tensor<2x4x16x16xf16>, tensor<2x1x1x16xf16>)
      outs(%e5 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x16xf16>
  %p8 = hip.miopen.softmax(%ctx) ins(%a6 : tensor<2x4x16x16xf16>)
      outs(%e7 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e9 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm10 = hip.matmul(%ctx) ins(%p8, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e9 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm10 : tensor<2x4x16x8xf16>
}

// -----

// term_window: A window mask added to the scores viewed as [B/W, W, N, S, T]
// and viewed back.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<4x4x16x8xf16>, tensor<4x4x8x16xf16>, tensor<1x2x1x16x16xf16>, tensor<4x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<4x4x16x8xf16>, %k: tensor<4x4x8x16xf16>, %v: tensor<4x4x16x8xf16>, %window: tensor<1x2x1x16x16xf16>)
    -> tensor<4x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<4x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<4x4x16x8xf16>, tensor<4x4x8x16xf16>)
      outs(%e1 : tensor<4x4x16x16xf16>) : tensor<4x4x16x16xf16>
  %rs3 = tensor.expand_shape %mm2 [[0, 1], [2], [3], [4]] output_shape [2, 2, 4, 16, 16]
      : tensor<4x4x16x16xf16> into tensor<2x2x4x16x16xf16>
  %e4 = tensor.empty() : tensor<2x2x4x16x16xf16>
  %a5 = hip.add(%ctx) ins(%rs3, %window : tensor<2x2x4x16x16xf16>, tensor<1x2x1x16x16xf16>)
      outs(%e4 : tensor<2x2x4x16x16xf16>) -> tensor<2x2x4x16x16xf16>
  %rs6 = tensor.collapse_shape %a5 [[0, 1], [2], [3], [4]]
      : tensor<2x2x4x16x16xf16> into tensor<4x4x16x16xf16>
  %e7 = tensor.empty() : tensor<4x4x16x16xf16>
  %p8 = hip.miopen.softmax(%ctx) ins(%rs6 : tensor<4x4x16x16xf16>)
      outs(%e7 : tensor<4x4x16x16xf16>) -> tensor<4x4x16x16xf16>
  %e9 = tensor.empty() : tensor<4x4x16x8xf16>
  %mm10 = hip.matmul(%ctx) ins(%p8, %v : tensor<4x4x16x16xf16>, tensor<4x4x16x8xf16>)
      outs(%e9 : tensor<4x4x16x8xf16>) : tensor<4x4x16x8xf16>
  return %mm10 : tensor<4x4x16x8xf16>
}

// -----

// term_decomposed: A decomposed relative-position bias: two tensors added to
// the scores viewed as [G, h, w, h, w].

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x16x8xf16>, tensor<2x8x16xf16>, tensor<2x4x4x4x1xf16>, tensor<2x4x4x1x4xf16>, tensor<2x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x16x8xf16>, %k: tensor<2x8x16xf16>, %v: tensor<2x16x8xf16>, %rel_h: tensor<2x4x4x4x1xf16>, %rel_w: tensor<2x4x4x1x4xf16>)
    -> tensor<2x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x16x8xf16>, tensor<2x8x16xf16>)
      outs(%e1 : tensor<2x16x16xf16>) : tensor<2x16x16xf16>
  %rs3 = tensor.expand_shape %mm2 [[0], [1, 2], [3, 4]] output_shape [2, 4, 4, 4, 4]
      : tensor<2x16x16xf16> into tensor<2x4x4x4x4xf16>
  %e4 = tensor.empty() : tensor<2x4x4x4x4xf16>
  %a5 = hip.add(%ctx) ins(%rs3, %rel_h : tensor<2x4x4x4x4xf16>, tensor<2x4x4x4x1xf16>)
      outs(%e4 : tensor<2x4x4x4x4xf16>) -> tensor<2x4x4x4x4xf16>
  %e6 = tensor.empty() : tensor<2x4x4x4x4xf16>
  %a7 = hip.add(%ctx) ins(%a5, %rel_w : tensor<2x4x4x4x4xf16>, tensor<2x4x4x1x4xf16>)
      outs(%e6 : tensor<2x4x4x4x4xf16>) -> tensor<2x4x4x4x4xf16>
  %rs8 = tensor.collapse_shape %a7 [[0], [1, 2], [3, 4]]
      : tensor<2x4x4x4x4xf16> into tensor<2x16x16xf16>
  %e9 = tensor.empty() : tensor<2x16x16xf16>
  %p10 = hip.miopen.softmax(%ctx) ins(%rs8 : tensor<2x16x16xf16>)
      outs(%e9 : tensor<2x16x16xf16>) -> tensor<2x16x16xf16>
  %e11 = tensor.empty() : tensor<2x16x8xf16>
  %mm12 = hip.matmul(%ctx) ins(%p10, %v : tensor<2x16x16xf16>, tensor<2x16x8xf16>)
      outs(%e11 : tensor<2x16x8xf16>) : tensor<2x16x8xf16>
  return %mm12 : tensor<2x16x8xf16>
}

// -----

// term_grows: An addition that broadcasts the scores (scores of one batch
// entry, a tensor of two) repeats them: the ops stay.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x4x16x8xf16>, %k: tensor<1x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %bias: tensor<2x4x16x16xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<1x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<1x4x16x8xf16>, tensor<1x4x8x16xf16>)
      outs(%e1 : tensor<1x4x16x16xf16>) : tensor<1x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %a4 = hip.add(%ctx) ins(%mm2, %bias : tensor<1x4x16x16xf16>, tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %p6 = hip.miopen.softmax(%ctx) ins(%a4 : tensor<2x4x16x16xf16>)
      outs(%e5 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm8 = hip.matmul(%ctx) ins(%p6, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e7 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm8 : tensor<2x4x16x8xf16>
}

// -----

// causal_add: A constant causal mask added to the scores (0 on and below the
// diagonal, -10000 above): the constant moves into the region, which has no
// input for it.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c3 = hip.constant {value = dense<3.535160e-01> : tensor<f16>} : tensor<f16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %m5 = hip.mul(%ctx) ins(%mm2, %c3 : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e4 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %c6 = hip.constant {value = dense<[[[[0.0, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4], [0.0, 0.0, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4], [0.0, 0.0, 0.0, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4], [0.0, 0.0, 0.0, 0.0, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4], [0.0, 0.0, 0.0, 0.0, 0.0, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0e4, -1.0e4, -1.0e4, -1.0e4, -1.0e4], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0e4, -1.0e4, -1.0e4, -1.0e4], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0e4, -1.0e4, -1.0e4], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0e4, -1.0e4], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0e4], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]]]> : tensor<1x1x16x16xf16>} : tensor<1x1x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x16xf16>
  %a8 = hip.add(%ctx) ins(%m5, %c6 : tensor<2x4x16x16xf16>, tensor<1x1x16x16xf16>)
      outs(%e7 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e9 = tensor.empty() : tensor<2x4x16x16xf16>
  %p10 = hip.miopen.softmax(%ctx) ins(%a8 : tensor<2x4x16x16xf16>)
      outs(%e9 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e11 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm12 = hip.matmul(%ctx) ins(%p10, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e11 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm12 : tensor<2x4x16x8xf16>
}

// -----

// causal_weak_fill: A triangle of -100 does not mask a key: the constant
// stays outside and is a score term.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<1x1x16x16xf16>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c3 = hip.constant {value = dense<[[[[0.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0], [0.0, 0.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0], [0.0, 0.0, 0.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0], [0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0], [0.0, 0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -100.0, -100.0, -100.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -100.0, -100.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -100.0, -100.0, -100.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -100.0, -100.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -100.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]]]> : tensor<1x1x16x16xf16>} : tensor<1x1x16x16xf16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %a5 = hip.add(%ctx) ins(%mm2, %c3 : tensor<2x4x16x16xf16>, tensor<1x1x16x16xf16>)
      outs(%e4 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %p7 = hip.miopen.softmax(%ctx) ins(%a5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm9 : tensor<2x4x16x8xf16>
}

// -----

// causal_where: A hip.where that keeps the scores where a constant lower
// triangle is set and fills the rest with -10000.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<[[[[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]]]> : tensor<1x1x16x16xui8>} : tensor<1x1x16x16xui8>
  %e2 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm3 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c4 = hip.constant {value = dense<-1.0e4> : tensor<f16>} : tensor<f16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %w6 = hip.where(%ctx) ins(%c1, %mm3, %c4 :
      tensor<1x1x16x16xui8>, tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e5 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x16xf16>
  %p8 = hip.miopen.softmax(%ctx) ins(%w6 : tensor<2x4x16x16xf16>)
      outs(%e7 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e9 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm10 = hip.matmul(%ctx) ins(%p8, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e9 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm10 : tensor<2x4x16x8xf16>
}

// -----

// causal_where_upper: The same with the condition set for the later keys and
// the choices exchanged.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<[[[[0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]]]> : tensor<1x1x16x16xui8>} : tensor<1x1x16x16xui8>
  %c2 = hip.constant {value = dense<0xFC00> : tensor<f16>} : tensor<f16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm4 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %w6 = hip.where(%ctx) ins(%c1, %c2, %mm4 :
      tensor<1x1x16x16xui8>, tensor<f16>, tensor<2x4x16x16xf16>)
      outs(%e5 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x16xf16>
  %p8 = hip.miopen.softmax(%ctx) ins(%w6 : tensor<2x4x16x16xf16>)
      outs(%e7 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e9 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm10 = hip.matmul(%ctx) ins(%p8, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e9 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm10 : tensor<2x4x16x8xf16>
}

// -----

// scale_q_enlarges: A scalar constant that enlarges Q stays in front of the
// product, outside the region, whose Q is the scaled value. Behind the
// product it would scale a product that can underflow to zero (Q = K =
// 2^-75 and a scale of 2^75) where the graph has a score. A scale that
// shrinks moves into the region (scale_qk).

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[QS:.*]] = hip.mul(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<2x4x16x8xf16>, tensor<f16>)
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%[[QS]], %{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<2.0> : tensor<f16>} : tensor<f16>
  %e2 = tensor.empty() : tensor<2x4x16x8xf16>
  %m3 = hip.mul(%ctx) ins(%q, %c1 : tensor<2x4x16x8xf16>, tensor<f16>)
      outs(%e2 : tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm7 = hip.matmul(%ctx) ins(%m3, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x16xf16>
  %p9 = hip.miopen.softmax(%ctx) ins(%mm7 : tensor<2x4x16x16xf16>)
      outs(%e8 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e10 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm11 = hip.matmul(%ctx) ins(%p9, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e10 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm11 : tensor<2x4x16x8xf16>
}

// -----

// scale_chain: Two scalar scales that both shrink the scores are the one
// scale of the kernel.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %ca = hip.constant {value = dense<0.5> : tensor<f16>} : tensor<f16>
  %ea = tensor.empty() : tensor<2x4x16x16xf16>
  %sa = hip.mul(%ctx) ins(%mm2, %ca : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%ea : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %cb = hip.constant {value = dense<0.25> : tensor<f16>} : tensor<f16>
  %eb = tensor.empty() : tensor<2x4x16x16xf16>
  %sb = hip.mul(%ctx) ins(%sa, %cb : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%eb : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%sb : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e5 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm6 : tensor<2x4x16x8xf16>
}

// -----

// scale_down_up: Scalar scales that go down and up again (times 1/8, times
// 8) are not one factor: the graph rounds between them, where a step can
// underflow or overflow that their product does not. The ops stay.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %ca = hip.constant {value = dense<0.125> : tensor<f16>} : tensor<f16>
  %ea = tensor.empty() : tensor<2x4x16x16xf16>
  %sa = hip.mul(%ctx) ins(%mm2, %ca : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%ea : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %cb = hip.constant {value = dense<8.0> : tensor<f16>} : tensor<f16>
  %eb = tensor.empty() : tensor<2x4x16x16xf16>
  %sb = hip.mul(%ctx) ins(%sa, %cb : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%eb : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%sb : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e5 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm6 : tensor<2x4x16x8xf16>
}

// -----

// scale_per_head_then_shrink: A scalar behind the tensor scale stays behind
// it in the kernel, in the order of the graph.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<4x1x1xf16>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %logit_scale: tensor<4x1x1xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %m4 = hip.mul(%ctx) ins(%mm2, %logit_scale : tensor<2x4x16x16xf16>, tensor<4x1x1xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %cs = hip.constant {value = dense<0.5> : tensor<f16>} : tensor<f16>
  %es = tensor.empty() : tensor<2x4x16x16xf16>
  %ms = hip.mul(%ctx) ins(%m4, %cs : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%es : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %p6 = hip.miopen.softmax(%ctx) ins(%ms : tensor<2x4x16x16xf16>)
      outs(%e5 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm8 = hip.matmul(%ctx) ins(%p6, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e7 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm8 : tensor<2x4x16x8xf16>
}

// -----

// scale_per_head_then_enlarge: The same with a scalar that enlarges the
// scores. The order is the graph's, so (scores * 2^-100) * 2^100 stays
// finite for scores of 2^100, and (scores * 2^127) * 2^-50 stays above zero
// for scores of 2^-100.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<4x1x1xf16>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %logit_scale: tensor<4x1x1xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %m4 = hip.mul(%ctx) ins(%mm2, %logit_scale : tensor<2x4x16x16xf16>, tensor<4x1x1xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %cs = hip.constant {value = dense<2.0> : tensor<f16>} : tensor<f16>
  %es = tensor.empty() : tensor<2x4x16x16xf16>
  %ms = hip.mul(%ctx) ins(%m4, %cs : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%es : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %p6 = hip.miopen.softmax(%ctx) ins(%ms : tensor<2x4x16x16xf16>)
      outs(%e5 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm8 = hip.matmul(%ctx) ins(%p6, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e7 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm8 : tensor<2x4x16x8xf16>
}

// -----

// flags_key_viewed: Key flags behind a reshape of a [B, T] mask. The reshape
// is outside the region, whose input is its result.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x1x1x16xui8>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %mask: tensor<2x16xui8>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<0xFC00> : tensor<f16>} : tensor<f16>
  %pad = tensor.expand_shape %mask [[0], [1, 2, 3]] output_shape [2, 1, 1, 16]
      : tensor<2x16xui8> into tensor<2x1x1x16xui8>
  %e2 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm3 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %w5 = hip.where(%ctx) ins(%pad, %c1, %mm3 :
      tensor<2x1x1x16xui8>, tensor<f16>, tensor<2x4x16x16xf16>)
      outs(%e4 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %p7 = hip.miopen.softmax(%ctx) ins(%w5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm9 : tensor<2x4x16x8xf16>
}

// -----

// dynamic_init_from_a_call: The tensor.empty of the scores takes its size
// from a call that another op reads too. The region would take a copy of
// the call, and the original would stay for its other reader, so the call
// would run twice, also after the region is put back. The candidate is left
// before the IR changes: one call.

// CHECK-LABEL: func.func @main_graph
// CHECK: call @rows
// CHECK-NOT: call @rows
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.rocmlir_attention
// CHECK-NOT: call @rows
// CHECK: return
func.func private @rows() -> index
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x?x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> (tensor<2x4x?x8xf16>, index) {
  %s = call @rows() : () -> index
  %e1 = tensor.empty(%s) : tensor<2x4x?x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x?x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x?x16xf16>) : tensor<2x4x?x16xf16>
  %e3 = tensor.empty(%s) : tensor<2x4x?x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x?x16xf16>)
      outs(%e3 : tensor<2x4x?x16xf16>) -> tensor<2x4x?x16xf16>
  %e5 = tensor.empty(%s) : tensor<2x4x?x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x?x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e5 : tensor<2x4x?x8xf16>) : tensor<2x4x?x8xf16>
  return %mm6, %s : tensor<2x4x?x8xf16>, index
}

// -----

// scalar_softmax: Scores of one element, collapsed to a rank-0 tensor for
// the softmax and expanded again. A softmax of rank 0 has no dimension of
// keys: the ops stay.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x1x8xf32>, %k: tensor<1x8x1xf32>, %v: tensor<1x1x8xf32>)
    -> tensor<1x1x8xf32> {
  %e1 = tensor.empty() : tensor<1x1x1xf32>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<1x1x8xf32>, tensor<1x8x1xf32>)
      outs(%e1 : tensor<1x1x1xf32>) : tensor<1x1x1xf32>
  %c = tensor.collapse_shape %mm2 [] : tensor<1x1x1xf32> into tensor<f32>
  %e3 = tensor.empty() : tensor<f32>
  %p4 = hip.miopen.softmax(%ctx) ins(%c : tensor<f32>)
      outs(%e3 : tensor<f32>) -> tensor<f32>
  %x = tensor.expand_shape %p4 [] output_shape [1, 1, 1] : tensor<f32> into tensor<1x1x1xf32>
  %e5 = tensor.empty() : tensor<1x1x8xf32>
  %mm6 = hip.matmul(%ctx) ins(%x, %v : tensor<1x1x1xf32>, tensor<1x1x8xf32>)
      outs(%e5 : tensor<1x1x8xf32>) : tensor<1x1x8xf32>
  return %mm6 : tensor<1x1x8xf32>
}

// -----

// shared_dimension_graph: The scores are dynamic: their tensor.empty reads
// a dimension through 48 additions that each read the one before twice. The
// pass walks each producer once (a walk along every path would not end),
// and leaves a candidate with a dynamic tensor.empty: the ops stay.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x?x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x?x8xf16> {
  %c2 = arith.constant 2 : index
  %d0 = tensor.dim %q, %c2 : tensor<2x4x?x8xf16>
  %d1 = arith.addi %d0, %d0 : index
  %d2 = arith.addi %d1, %d1 : index
  %d3 = arith.addi %d2, %d2 : index
  %d4 = arith.addi %d3, %d3 : index
  %d5 = arith.addi %d4, %d4 : index
  %d6 = arith.addi %d5, %d5 : index
  %d7 = arith.addi %d6, %d6 : index
  %d8 = arith.addi %d7, %d7 : index
  %d9 = arith.addi %d8, %d8 : index
  %d10 = arith.addi %d9, %d9 : index
  %d11 = arith.addi %d10, %d10 : index
  %d12 = arith.addi %d11, %d11 : index
  %d13 = arith.addi %d12, %d12 : index
  %d14 = arith.addi %d13, %d13 : index
  %d15 = arith.addi %d14, %d14 : index
  %d16 = arith.addi %d15, %d15 : index
  %d17 = arith.addi %d16, %d16 : index
  %d18 = arith.addi %d17, %d17 : index
  %d19 = arith.addi %d18, %d18 : index
  %d20 = arith.addi %d19, %d19 : index
  %d21 = arith.addi %d20, %d20 : index
  %d22 = arith.addi %d21, %d21 : index
  %d23 = arith.addi %d22, %d22 : index
  %d24 = arith.addi %d23, %d23 : index
  %d25 = arith.addi %d24, %d24 : index
  %d26 = arith.addi %d25, %d25 : index
  %d27 = arith.addi %d26, %d26 : index
  %d28 = arith.addi %d27, %d27 : index
  %d29 = arith.addi %d28, %d28 : index
  %d30 = arith.addi %d29, %d29 : index
  %d31 = arith.addi %d30, %d30 : index
  %d32 = arith.addi %d31, %d31 : index
  %d33 = arith.addi %d32, %d32 : index
  %d34 = arith.addi %d33, %d33 : index
  %d35 = arith.addi %d34, %d34 : index
  %d36 = arith.addi %d35, %d35 : index
  %d37 = arith.addi %d36, %d36 : index
  %d38 = arith.addi %d37, %d37 : index
  %d39 = arith.addi %d38, %d38 : index
  %d40 = arith.addi %d39, %d39 : index
  %d41 = arith.addi %d40, %d40 : index
  %d42 = arith.addi %d41, %d41 : index
  %d43 = arith.addi %d42, %d42 : index
  %d44 = arith.addi %d43, %d43 : index
  %d45 = arith.addi %d44, %d44 : index
  %d46 = arith.addi %d45, %d45 : index
  %d47 = arith.addi %d46, %d46 : index
  %d48 = arith.addi %d47, %d47 : index
  %n = arith.subi %d48, %d48 : index
  %s = arith.addi %n, %d0 : index
  %e1 = tensor.empty(%s) : tensor<2x4x?x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x?x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x?x16xf16>) : tensor<2x4x?x16xf16>
  %e3 = tensor.empty(%s) : tensor<2x4x?x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x?x16xf16>)
      outs(%e3 : tensor<2x4x?x16xf16>) -> tensor<2x4x?x16xf16>
  %e5 = tensor.empty(%s) : tensor<2x4x?x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x?x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e5 : tensor<2x4x?x8xf16>) : tensor<2x4x?x8xf16>
  return %mm6 : tensor<2x4x?x8xf16>
}

// -----

// flags_key: A hip.where that fills the scores of padded keys with -inf: the
// condition [B, 1, 1, T] holds run-time flags, an input of the region. The
// kernel keeps the selection, so the fill value replaces a score whatever
// the product gave.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x1x1x16xui8>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %pad: tensor<2x1x1x16xui8>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<0xFC00> : tensor<f16>} : tensor<f16>
  %e2 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm3 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %w5 = hip.where(%ctx) ins(%pad, %c1, %mm3 :
      tensor<2x1x1x16xui8>, tensor<f16>, tensor<2x4x16x16xf16>)
      outs(%e4 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %p7 = hip.miopen.softmax(%ctx) ins(%w5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm9 : tensor<2x4x16x8xf16>
}

// -----

// flags_query_key: A condition [B, 1, S, T] that keeps the scores where it is
// set: flags for each query and key.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x1x16x16xui8>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %keep: tensor<2x1x16x16xui8>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c3 = hip.constant {value = dense<0xFC00> : tensor<f16>} : tensor<f16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %w5 = hip.where(%ctx) ins(%keep, %mm2, %c3 :
      tensor<2x1x16x16xui8>, tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e4 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %p7 = hip.miopen.softmax(%ctx) ins(%w5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm9 : tensor<2x4x16x8xf16>
}

// -----

// flags_finite_fill: Run-time flags with a finite fill, here the lowest
// value: the selection gives the fill value itself, so any fill value is
// taken.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x1x1x16xui8>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %pad: tensor<2x1x1x16xui8>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<0xFBFF> : tensor<f16>} : tensor<f16>
  %e2 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm3 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %w5 = hip.where(%ctx) ins(%pad, %c1, %mm3 :
      tensor<2x1x1x16xui8>, tensor<f16>, tensor<2x4x16x16xf16>)
      outs(%e4 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %p7 = hip.miopen.softmax(%ctx) ins(%w5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm9 : tensor<2x4x16x8xf16>
}

// -----

// flags_weak_fill: A fill value of -100 does not mask a key; it is the value
// that the selection gives all the same.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x1x1x16xui8>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %pad: tensor<2x1x1x16xui8>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<-100.0> : tensor<f16>} : tensor<f16>
  %e2 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm3 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %w5 = hip.where(%ctx) ins(%pad, %c1, %mm3 :
      tensor<2x1x1x16xui8>, tensor<f16>, tensor<2x4x16x16xf16>)
      outs(%e4 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %p7 = hip.miopen.softmax(%ctx) ins(%w5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm9 : tensor<2x4x16x8xf16>
}

// -----

// flags_per_head: The flags broadcast to the scores as any term does, here
// with a flag for each head.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x4x1x16xui8>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %pad: tensor<2x4x1x16xui8>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<0xFC00> : tensor<f16>} : tensor<f16>
  %e2 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm3 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %w5 = hip.where(%ctx) ins(%pad, %c1, %mm3 :
      tensor<2x4x1x16xui8>, tensor<f16>, tensor<2x4x16x16xf16>)
      outs(%e4 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %p7 = hip.miopen.softmax(%ctx) ins(%w5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm9 : tensor<2x4x16x8xf16>
}

// -----

// flags_positive_fill: A fill value of +inf is no score a softmax reads: the
// ops stay.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %pad: tensor<2x1x1x16xui8>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<0x7C00> : tensor<f16>} : tensor<f16>
  %e2 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm3 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %w5 = hip.where(%ctx) ins(%pad, %c1, %mm3 :
      tensor<2x1x1x16xui8>, tensor<f16>, tensor<2x4x16x16xf16>)
      outs(%e4 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf16>
  %p7 = hip.miopen.softmax(%ctx) ins(%w5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e8 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm9 = hip.matmul(%ctx) ins(%p7, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e8 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm9 : tensor<2x4x16x8xf16>
}

// -----

// causal_where_weak_fill: A constant triangle is the causal mask of the
// kernel, which drops keys, only with a fill value that masks. With -100 the
// triangle stays outside the region and is its input: flags of a selection.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<1x1x16x16xui8>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<[[[[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]]]> : tensor<1x1x16x16xui8>} : tensor<1x1x16x16xui8>
  %e2 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm3 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c4 = hip.constant {value = dense<-100.0> : tensor<f16>} : tensor<f16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %w6 = hip.where(%ctx) ins(%c1, %mm3, %c4 :
      tensor<1x1x16x16xui8>, tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e5 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x16xf16>
  %p8 = hip.miopen.softmax(%ctx) ins(%w6 : tensor<2x4x16x16xf16>)
      outs(%e7 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e9 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm10 = hip.matmul(%ctx) ins(%p8, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e9 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm10 : tensor<2x4x16x8xf16>
}

// -----

// causal_then_weak_flags: A causal mask, then run-time flags whose fill
// value 0 does not mask. A flagged key behind the query has a score again in
// the graph, and the kernel applies its causal mask after every other op, so
// the triangle is not the causal mask of the kernel here. It is an input,
// read as flags in its place, in front of the run-time flags.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<1x1x16x16xui8>, tensor<2x1x1x16xui8>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %pad: tensor<2x1x1x16xui8>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<[[[[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]]]> : tensor<1x1x16x16xui8>} : tensor<1x1x16x16xui8>
  %e2 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm3 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e2 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c4 = hip.constant {value = dense<0xFC00> : tensor<f16>} : tensor<f16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %w6 = hip.where(%ctx) ins(%c1, %mm3, %c4 :
      tensor<1x1x16x16xui8>, tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e5 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %cf = hip.constant {value = dense<0.0> : tensor<f16>} : tensor<f16>
  %ef = tensor.empty() : tensor<2x4x16x16xf16>
  %wf = hip.where(%ctx) ins(%pad, %cf, %w6 :
      tensor<2x1x1x16xui8>, tensor<f16>, tensor<2x4x16x16xf16>)
      outs(%ef : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x16xf16>
  %p8 = hip.miopen.softmax(%ctx) ins(%wf : tensor<2x4x16x16xf16>)
      outs(%e7 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e9 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm10 = hip.matmul(%ctx) ins(%p8, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e9 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm10 : tensor<2x4x16x8xf16>
}

// -----

// where_added: A mask that a hip.where computes outside the scores and that
// is added to them is a score term; the hip.where stays outside.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x1x1x16xf16>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %pad: tensor<2x1x1x16xui8>)
    -> tensor<2x4x16x8xf16> {
  %c1 = hip.constant {value = dense<-1.0e4> : tensor<f16>} : tensor<f16>
  %c2 = hip.constant {value = dense<0.0> : tensor<f16>} : tensor<f16>
  %e3 = tensor.empty() : tensor<2x1x1x16xf16>
  %w4 = hip.where(%ctx) ins(%pad, %c1, %c2 :
      tensor<2x1x1x16xui8>, tensor<f16>, tensor<f16>)
      outs(%e3 : tensor<2x1x1x16xf16>) : tensor<2x1x1x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm6 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e5 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x16xf16>
  %a8 = hip.add(%ctx) ins(%mm6, %w4 : tensor<2x4x16x16xf16>, tensor<2x1x1x16xf16>)
      outs(%e7 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e9 = tensor.empty() : tensor<2x4x16x16xf16>
  %p10 = hip.miopen.softmax(%ctx) ins(%a8 : tensor<2x4x16x16xf16>)
      outs(%e9 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e11 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm12 = hip.matmul(%ctx) ins(%p10, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e11 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm12 : tensor<2x4x16x8xf16>
}

// -----

// cast_pair: Half-precision scores cast to f32 for the softmax and the
// probabilities cast back: one half-precision attention.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<2x1x1x16xf32>, tensor<2x4x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %mask: tensor<2x1x1x16xf32>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %c3 = hip.constant {value = dense<3.535160e-01> : tensor<f16>} : tensor<f16>
  %e4 = tensor.empty() : tensor<2x4x16x16xf16>
  %m5 = hip.mul(%ctx) ins(%mm2, %c3 : tensor<2x4x16x16xf16>, tensor<f16>)
      outs(%e4 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e6 = tensor.empty() : tensor<2x4x16x16xf32>
  %x7 = hip.cast(%ctx) ins(%m5 : tensor<2x4x16x16xf16>)
      outs(%e6 : tensor<2x4x16x16xf32>) {to = 1 : i64} : tensor<2x4x16x16xf32>
  %e8 = tensor.empty() : tensor<2x4x16x16xf32>
  %a9 = hip.add(%ctx) ins(%x7, %mask : tensor<2x4x16x16xf32>, tensor<2x1x1x16xf32>)
      outs(%e8 : tensor<2x4x16x16xf32>) -> tensor<2x4x16x16xf32>
  %e10 = tensor.empty() : tensor<2x4x16x16xf32>
  %p11 = hip.miopen.softmax(%ctx) ins(%a9 : tensor<2x4x16x16xf32>)
      outs(%e10 : tensor<2x4x16x16xf32>) -> tensor<2x4x16x16xf32>
  %e12 = tensor.empty() : tensor<2x4x16x16xf16>
  %x13 = hip.cast(%ctx) ins(%p11 : tensor<2x4x16x16xf32>)
      outs(%e12 : tensor<2x4x16x16xf16>) {to = 10 : i64} : tensor<2x4x16x16xf16>
  %e14 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm15 = hip.matmul(%ctx) ins(%x13, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e14 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm15 : tensor<2x4x16x8xf16>
}

// -----

// cast_unpaired: Scores cast to f32 and a product with an f32 V: Q and V
// differ in type, the ops stay.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf32>)
    -> tensor<2x4x16x8xf32> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf32>
  %x4 = hip.cast(%ctx) ins(%mm2 : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf32>) {to = 1 : i64} : tensor<2x4x16x16xf32>
  %e5 = tensor.empty() : tensor<2x4x16x16xf32>
  %p6 = hip.miopen.softmax(%ctx) ins(%x4 : tensor<2x4x16x16xf32>)
      outs(%e5 : tensor<2x4x16x16xf32>) -> tensor<2x4x16x16xf32>
  %e7 = tensor.empty() : tensor<2x4x16x8xf32>
  %mm8 = hip.matmul(%ctx) ins(%p6, %v : tensor<2x4x16x16xf32>, tensor<2x4x16x8xf32>)
      outs(%e7 : tensor<2x4x16x8xf32>) : tensor<2x4x16x8xf32>
  return %mm8 : tensor<2x4x16x8xf32>
}

// -----

// cast_narrowing: f32 scores cast to f16 for the softmax would lose precision
// the graph does not have elsewhere: the ops stay.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf32>, %k: tensor<2x4x8x16xf32>, %v: tensor<2x4x16x8xf32>)
    -> tensor<2x4x16x8xf32> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf32>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf32>, tensor<2x4x8x16xf32>)
      outs(%e1 : tensor<2x4x16x16xf32>) : tensor<2x4x16x16xf32>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %x4 = hip.cast(%ctx) ins(%mm2 : tensor<2x4x16x16xf32>)
      outs(%e3 : tensor<2x4x16x16xf16>) {to = 10 : i64} : tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %p6 = hip.miopen.softmax(%ctx) ins(%x4 : tensor<2x4x16x16xf16>)
      outs(%e5 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x16xf32>
  %x8 = hip.cast(%ctx) ins(%p6 : tensor<2x4x16x16xf16>)
      outs(%e7 : tensor<2x4x16x16xf32>) {to = 1 : i64} : tensor<2x4x16x16xf32>
  %e9 = tensor.empty() : tensor<2x4x16x8xf32>
  %mm10 = hip.matmul(%ctx) ins(%x8, %v : tensor<2x4x16x16xf32>, tensor<2x4x16x8xf32>)
      outs(%e9 : tensor<2x4x16x8xf32>) : tensor<2x4x16x8xf32>
  return %mm10 : tensor<2x4x16x8xf32>
}

// -----

// probabilities_read: Probabilities with a second reader (a graph output)
// must exist as a tensor: the ops stay.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> (tensor<2x4x16x8xf16>, tensor<2x4x16x16xf16>) {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e5 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm6, %p4 : tensor<2x4x16x8xf16>, tensor<2x4x16x16xf16>
}

// -----

// scores_read: Scores with a second reader: the ops stay.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> (tensor<2x4x16x8xf16>, tensor<2x4x16x16xf16>) {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e5 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm6, %mm2 : tensor<2x4x16x8xf16>, tensor<2x4x16x16xf16>
}

// -----

// probabilities_op: An op on the probabilities other than the cast back (a
// dropout mask, say) is not taken.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %drop: tensor<2x4x16x16xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %m6 = hip.mul(%ctx) ins(%p4, %drop : tensor<2x4x16x16xf16>, tensor<2x4x16x16xf16>)
      outs(%e5 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm8 = hip.matmul(%ctx) ins(%m6, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e7 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm8 : tensor<2x4x16x8xf16>
}

// -----

// softmax_other_axis: A softmax over the queries reaches HIP between two
// transposes: the ops stay.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %tr4 = hip.transpose(%ctx) ins(%mm2 : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) {perm = [0, 1, 3, 2]} : tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x16xf16>
  %p6 = hip.miopen.softmax(%ctx) ins(%tr4 : tensor<2x4x16x16xf16>)
      outs(%e5 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x16xf16>
  %tr8 = hip.transpose(%ctx) ins(%p6 : tensor<2x4x16x16xf16>)
      outs(%e7 : tensor<2x4x16x16xf16>) {perm = [0, 1, 3, 2]} : tensor<2x4x16x16xf16>
  %e9 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm10 = hip.matmul(%ctx) ins(%tr8, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e9 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm10 : tensor<2x4x16x8xf16>
}

// -----

// softmax_regrouped: A reshape that changes the last dimension of the scores
// makes a softmax row half a row of keys: the ops stay.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %rs3 = tensor.expand_shape %mm2 [[0], [1], [2], [3, 4]] output_shape [2, 4, 16, 2, 8]
      : tensor<2x4x16x16xf16> into tensor<2x4x16x2x8xf16>
  %e4 = tensor.empty() : tensor<2x4x16x2x8xf16>
  %p5 = hip.miopen.softmax(%ctx) ins(%rs3 : tensor<2x4x16x2x8xf16>)
      outs(%e4 : tensor<2x4x16x2x8xf16>) -> tensor<2x4x16x2x8xf16>
  %rs6 = tensor.collapse_shape %p5 [[0], [1], [2], [3, 4]]
      : tensor<2x4x16x2x8xf16> into tensor<2x4x16x16xf16>
  %e7 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm8 = hip.matmul(%ctx) ins(%rs6, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e7 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm8 : tensor<2x4x16x8xf16>
}

// -----

// heads_folded: Heads folded into the batch between the products: the second
// product reads [B*N, S, T] and V [B*N, T, Hv].

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.matmul
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%{{[^:]*}} : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>, tensor<8x16x8xf16>)
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<8x16x8xf16>)
    -> tensor<8x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %rs3 = tensor.collapse_shape %mm2 [[0, 1], [2], [3]]
      : tensor<2x4x16x16xf16> into tensor<8x16x16xf16>
  %e4 = tensor.empty() : tensor<8x16x16xf16>
  %p5 = hip.miopen.softmax(%ctx) ins(%rs3 : tensor<8x16x16xf16>)
      outs(%e4 : tensor<8x16x16xf16>) -> tensor<8x16x16xf16>
  %e6 = tensor.empty() : tensor<8x16x8xf16>
  %mm7 = hip.matmul(%ctx) ins(%p5, %v : tensor<8x16x16xf16>, tensor<8x16x8xf16>)
      outs(%e6 : tensor<8x16x8xf16>) : tensor<8x16x8xf16>
  return %mm7 : tensor<8x16x8xf16>
}

// -----

// rows_regrouped: A reshape of the probabilities that regroups the rows ([B,
// N, S, T] to [B, N/2, 2*S, T]) gives the second product other rows: the ops
// stay.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x2x16x8xf16>)
    -> tensor<2x2x32x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %rs5 = tensor.collapse_shape %p4 [[0], [1, 2], [3]]
      : tensor<2x4x16x16xf16> into tensor<2x64x16xf16>
  %rs6 = tensor.expand_shape %rs5 [[0], [1, 2], [3]] output_shape [2, 2, 32, 16]
      : tensor<2x64x16xf16> into tensor<2x2x32x16xf16>
  %e7 = tensor.empty() : tensor<2x2x32x8xf16>
  %mm8 = hip.matmul(%ctx) ins(%rs6, %v : tensor<2x2x32x16xf16>, tensor<2x2x16x8xf16>)
      outs(%e7 : tensor<2x2x32x8xf16>) : tensor<2x2x32x8xf16>
  return %mm8 : tensor<2x2x32x8xf16>
}

// -----

// k_shared: A K shared by the batch entries ([1, N, H, T] against Q [B, N, S,
// H]) is not one key set for each group: the ops stay.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<1x4x8x16xf16>, %v: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<1x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e5 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm6 : tensor<2x4x16x8xf16>
}

// -----

// v_shared: A V shared by the batch entries: the ops stay.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<1x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x16x16xf16>, tensor<1x4x16x8xf16>)
      outs(%e5 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm6 : tensor<2x4x16x8xf16>
}

// -----

// dynamic: A dynamic batch: the ops stay.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<?x4x16x8xf16>,
                      %k: tensor<?x4x8x16xf16>, %v: tensor<?x4x16x8xf16>)
    -> tensor<?x4x16x8xf16> {
  %c0 = arith.constant 0 : index
  %d = tensor.dim %q, %c0 : tensor<?x4x16x8xf16>
  %e0 = tensor.empty(%d) : tensor<?x4x16x16xf16>
  %s = hip.matmul(%ctx) ins(%q, %k : tensor<?x4x16x8xf16>, tensor<?x4x8x16xf16>)
      outs(%e0 : tensor<?x4x16x16xf16>) : tensor<?x4x16x16xf16>
  %e1 = tensor.empty(%d) : tensor<?x4x16x16xf16>
  %p = hip.miopen.softmax(%ctx) ins(%s : tensor<?x4x16x16xf16>)
      outs(%e1 : tensor<?x4x16x16xf16>) -> tensor<?x4x16x16xf16>
  %e2 = tensor.empty(%d) : tensor<?x4x16x8xf16>
  %y = hip.matmul(%ctx) ins(%p, %v : tensor<?x4x16x16xf16>, tensor<?x4x16x8xf16>)
      outs(%e2 : tensor<?x4x16x8xf16>) : tensor<?x4x16x8xf16>
  return %y : tensor<?x4x16x8xf16>
}

// -----

// two_blocks: Two attentions in a row: two regions, the second reads the
// first.

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[A:.*]] = hip.rocmlir_attention
// CHECK: hip.rocmlir_attention(%{{.*}}) ins(%[[A]],
// CHECK-NOT: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>, %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>, %k2: tensor<2x4x8x16xf16>, %v2: tensor<2x4x16x8xf16>)
    -> tensor<2x4x16x8xf16> {
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm2 = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e3 = tensor.empty() : tensor<2x4x16x16xf16>
  %p4 = hip.miopen.softmax(%ctx) ins(%mm2 : tensor<2x4x16x16xf16>)
      outs(%e3 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e5 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm6 = hip.matmul(%ctx) ins(%p4, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e5 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  %e7 = tensor.empty() : tensor<2x4x16x16xf16>
  %mm8 = hip.matmul(%ctx) ins(%mm6, %k2 : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e7 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e9 = tensor.empty() : tensor<2x4x16x16xf16>
  %p10 = hip.miopen.softmax(%ctx) ins(%mm8 : tensor<2x4x16x16xf16>)
      outs(%e9 : tensor<2x4x16x16xf16>) -> tensor<2x4x16x16xf16>
  %e11 = tensor.empty() : tensor<2x4x16x8xf16>
  %mm12 = hip.matmul(%ctx) ins(%p10, %v2 : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e11 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %mm12 : tensor<2x4x16x8xf16>
}

// -----

// softmax_non_last_axis: A direct non-last-axis softmax normalizes queries,
// not keys, even though the last dimension is seqNew: must stay unfused.

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir_attention
// CHECK: hip.miopen.softmax
// CHECK-SAME: axis = 2 : i64
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>,
    %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> {
  %e0 = tensor.empty() : tensor<2x4x16x16xf16>
  %s = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e0 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %p = hip.miopen.softmax(%ctx) ins(%s : tensor<2x4x16x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) {axis = 2 : i64} -> tensor<2x4x16x16xf16>
  %e2 = tensor.empty() : tensor<2x4x16x8xf16>
  %y = hip.matmul(%ctx) ins(%p, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e2 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %y : tensor<2x4x16x8xf16>
}

// -----

// softmax_explicit_last_axis: Explicit last-axis index still fuses.

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.rocmlir_attention
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<2x4x16x8xf16>,
    %k: tensor<2x4x8x16xf16>, %v: tensor<2x4x16x8xf16>) -> tensor<2x4x16x8xf16> {
  %e0 = tensor.empty() : tensor<2x4x16x16xf16>
  %s = hip.matmul(%ctx) ins(%q, %k : tensor<2x4x16x8xf16>, tensor<2x4x8x16xf16>)
      outs(%e0 : tensor<2x4x16x16xf16>) : tensor<2x4x16x16xf16>
  %e1 = tensor.empty() : tensor<2x4x16x16xf16>
  %p = hip.miopen.softmax(%ctx) ins(%s : tensor<2x4x16x16xf16>)
      outs(%e1 : tensor<2x4x16x16xf16>) {axis = 3 : i64} -> tensor<2x4x16x16xf16>
  %e2 = tensor.empty() : tensor<2x4x16x8xf16>
  %y = hip.matmul(%ctx) ins(%p, %v : tensor<2x4x16x16xf16>, tensor<2x4x16x8xf16>)
      outs(%e2 : tensor<2x4x16x8xf16>) : tensor<2x4x16x8xf16>
  return %y : tensor<2x4x16x8xf16>
}

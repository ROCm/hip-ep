// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// What the kernel of an attention anchor takes from around the operation. It
// plans like a convolution or matmul anchor: it reads the views on its
// operands in place, takes the pointwise ops that only it reads on the query,
// key and value as a prologue, and takes the views and pointwise ops on its
// result as an epilogue. A matmul before or after it is an anchor of its own,
// and the two share the ops between them as any two anchors do. The second
// hip-mlir-opt re-verifies the outlined kernels.

// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-fusion %s \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s

// Views on the query, key and value: a transpose, a reshape and a slice. The
// kernel arguments are the tensors the views read, in operand order.

// CHECK-LABEL: func.func @mlir_transpose_extract_slice_multi_head_attention_0(
// CHECK-SAME: %[[X:[a-z0-9]+]]: tensor<8x2x32xf16>, %[[K0:[a-z0-9]+]]: tensor<2x8x4x8xf16>, %[[V0:[a-z0-9]+]]: tensor<2x8x64xf16>) -> tensor<2x8x32xf16>
// CHECK: %[[Q:.*]] = hip.transpose(%{{.*}}) ins(%[[X]] :
// CHECK: %[[K:.*]] = tensor.collapse_shape %[[K0]]
// CHECK: %[[V:.*]] = tensor.extract_slice %[[V0]][0, 0, 32] [2, 8, 32] [1, 1, 1]
// CHECK: %[[R:.*]] = hip.multi_head_attention(%{{.*}}) ins(%[[Q]], %[[K]], %[[V]] :
// CHECK-NEXT: return %[[R]]
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.transpose
// CHECK-NOT: tensor.collapse_shape
// CHECK-NOT: tensor.extract_slice
// CHECK: %[[D:.*]] = hip.rocmlir(%{{.*}}) @mlir_transpose_extract_slice_multi_head_attention_0 ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<8x2x32xf16>, tensor<2x8x4x8xf16>, tensor<2x8x64xf16>)
// CHECK-NEXT: return %[[D]]

func.func @main_graph(%ctx: !hip.context, %x: tensor<8x2x32xf16>,
      %k0: tensor<2x8x4x8xf16>, %v0: tensor<2x8x64xf16>) -> tensor<2x8x32xf16> {
  %et = tensor.empty() : tensor<2x8x32xf16>
  %q = hip.transpose(%ctx) ins(%x : tensor<8x2x32xf16>) outs(%et
      : tensor<2x8x32xf16>) {perm = [1, 0, 2]} : tensor<2x8x32xf16>
  %k = tensor.collapse_shape %k0 [[0], [1], [2, 3]]
      : tensor<2x8x4x8xf16> into tensor<2x8x32xf16>
  %v = tensor.extract_slice %v0[0, 0, 32] [2, 8, 32] [1, 1, 1]
      : tensor<2x8x64xf16> to tensor<2x8x32xf16>
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v : tensor<2x8x32xf16>, tensor<2x8x32xf16>,
      tensor<2x8x32xf16>)
      outs(%e : tensor<2x8x32xf16>) {num_heads = 4 : i64} : tensor<2x8x32xf16>
  return %a : tensor<2x8x32xf16>
}

// -----

// Pointwise ops on the query, key and value: a unary op on Q and on V, and
// an add of two tensors on K, which the kernel loads both.

// CHECK-LABEL: func.func @mlir_neg_add_sigmoid_multi_head_attention_0(
// CHECK-SAME: %[[Q0:[a-z0-9]+]]: tensor<2x8x32xf16>, %[[K0:[a-z0-9]+]]: tensor<2x8x32xf16>, %[[K1:[a-z0-9]+]]: tensor<2x8x32xf16>, %[[V0:[a-z0-9]+]]: tensor<2x8x32xf16>) -> tensor<2x8x32xf16>
// CHECK: %[[Q:.*]] = hip.neg(%{{.*}}) ins(%[[Q0]] :
// CHECK: %[[K:.*]] = hip.add(%{{.*}}) ins(%[[K0]], %[[K1]] :
// CHECK: %[[V:.*]] = hip.sigmoid(%{{.*}}) ins(%[[V0]] :
// CHECK: %[[R:.*]] = hip.multi_head_attention(%{{.*}}) ins(%[[Q]], %[[K]], %[[V]] :
// CHECK-NEXT: return %[[R]]
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.neg
// CHECK-NOT: hip.add
// CHECK-NOT: hip.sigmoid
// CHECK: hip.rocmlir(%{{.*}}) @mlir_neg_add_sigmoid_multi_head_attention_0

func.func @main_graph(%ctx: !hip.context, %q0: tensor<2x8x32xf16>,
      %k0: tensor<2x8x32xf16>, %k1: tensor<2x8x32xf16>,
      %v0: tensor<2x8x32xf16>) -> tensor<2x8x32xf16> {
  %e1 = tensor.empty() : tensor<2x8x32xf16>
  %q = hip.neg(%ctx) ins(%q0 : tensor<2x8x32xf16>) outs(%e1
      : tensor<2x8x32xf16>) : tensor<2x8x32xf16>
  %e2 = tensor.empty() : tensor<2x8x32xf16>
  %k = hip.add(%ctx) ins(%k0, %k1 : tensor<2x8x32xf16>,
      tensor<2x8x32xf16>) outs(%e2 : tensor<2x8x32xf16>) -> tensor<2x8x32xf16>
  %e3 = tensor.empty() : tensor<2x8x32xf16>
  %v = hip.sigmoid(%ctx) ins(%v0 : tensor<2x8x32xf16>) outs(%e3
      : tensor<2x8x32xf16>) : tensor<2x8x32xf16>
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v : tensor<2x8x32xf16>, tensor<2x8x32xf16>,
      tensor<2x8x32xf16>)
      outs(%e : tensor<2x8x32xf16>) {num_heads = 4 : i64} : tensor<2x8x32xf16>
  return %a : tensor<2x8x32xf16>
}

// -----

// A cast into the element type of the operation is a pointwise prologue.

// CHECK-LABEL: func.func @mlir_cast_multi_head_attention_0(
// CHECK-SAME: %[[Q0:[a-z0-9]+]]: tensor<2x8x32xf32>,
// CHECK: %[[Q:.*]] = hip.cast(%{{.*}}) ins(%[[Q0]] :
// CHECK: hip.multi_head_attention(%{{.*}}) ins(%[[Q]],
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.cast
// CHECK: hip.rocmlir(%{{.*}}) @mlir_cast_multi_head_attention_0

func.func @main_graph(%ctx: !hip.context, %q0: tensor<2x8x32xf32>,
      %k: tensor<2x8x32xf16>, %v: tensor<2x8x32xf16>) -> tensor<2x8x32xf16> {
  %e1 = tensor.empty() : tensor<2x8x32xf16>
  %q = hip.cast(%ctx) ins(%q0 : tensor<2x8x32xf32>) outs(%e1
      : tensor<2x8x32xf16>) {to = 10 : i64} : tensor<2x8x32xf16>
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v : tensor<2x8x32xf16>, tensor<2x8x32xf16>,
      tensor<2x8x32xf16>)
      outs(%e : tensor<2x8x32xf16>) {num_heads = 4 : i64} : tensor<2x8x32xf16>
  return %a : tensor<2x8x32xf16>
}

// -----

// The projection bias, the key padding mask and the attention bias are read
// through views: here a reshape of the bias, a transpose of the i32 mask
// flags, and a transpose and a reshape of the attention bias.

// CHECK-LABEL: func.func @mlir_transpose_transpose_multi_head_attention_0(
// CHECK-SAME: %{{[a-z0-9]+}}: tensor<2x8x32xf16>, %{{[a-z0-9]+}}: tensor<2x8x32xf16>, %{{[a-z0-9]+}}: tensor<2x8x32xf16>, %[[B0:[a-z0-9]+]]: tensor<3x32xf16>, %[[M0:[a-z0-9]+]]: tensor<8x2xi32>, %[[A0:[a-z0-9]+]]: tensor<8x8x4xf16>) -> tensor<2x8x32xf16>
// CHECK-DAG: %[[B:.*]] = tensor.collapse_shape %[[B0]]
// CHECK-DAG: %[[M:.*]] = hip.transpose(%{{.*}}) ins(%[[M0]] :
// CHECK-DAG: %[[AT:.*]] = hip.transpose(%{{.*}}) ins(%[[A0]] :
// CHECK-DAG: %[[A:.*]] = tensor.expand_shape %[[AT]]
// CHECK: hip.multi_head_attention(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}}, %[[B]], %[[M]], %[[A]] :
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.transpose
// CHECK-NOT: tensor.collapse_shape
// CHECK-NOT: tensor.expand_shape
// CHECK: hip.rocmlir(%{{.*}}) @mlir_transpose_transpose_multi_head_attention_0

func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xf16>,
      %k: tensor<2x8x32xf16>, %v: tensor<2x8x32xf16>, %b0: tensor<3x32xf16>,
      %m0: tensor<8x2xi32>, %a0: tensor<8x8x4xf16>) -> tensor<2x8x32xf16> {
  %b = tensor.collapse_shape %b0 [[0, 1]] : tensor<3x32xf16> into tensor<96xf16>
  %em = tensor.empty() : tensor<2x8xi32>
  %m = hip.transpose(%ctx) ins(%m0 : tensor<8x2xi32>) outs(%em
      : tensor<2x8xi32>) {perm = [1, 0]} : tensor<2x8xi32>
  %et = tensor.empty() : tensor<4x8x8xf16>
  %at = hip.transpose(%ctx) ins(%a0 : tensor<8x8x4xf16>) outs(%et
      : tensor<4x8x8xf16>) {perm = [2, 0, 1]} : tensor<4x8x8xf16>
  %ab = tensor.expand_shape %at [[0, 1], [2], [3]] output_shape [1, 4, 8, 8]
      : tensor<4x8x8xf16> into tensor<1x4x8x8xf16>
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v, %b, %m, %ab : tensor<2x8x32xf16>, tensor<2x8x32xf16>,
      tensor<2x8x32xf16>, tensor<96xf16>, tensor<2x8xi32>, tensor<1x4x8x8xf16>)
      outs(%e : tensor<2x8x32xf16>) {num_heads = 4 : i64} : tensor<2x8x32xf16>
  return %a : tensor<2x8x32xf16>
}

// -----

// A pointwise op on a side input stays outside the kernel: only the query,
// key and value take a pointwise prologue.

// CHECK-LABEL: func.func @mlir_multi_head_attention_0(
// CHECK-NOT: hip.neg
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[B:.*]] = hip.neg(
// CHECK: hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_0 ins(%{{.*}}, %{{.*}}, %{{.*}}, %[[B]] :

func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xf16>,
      %k: tensor<2x8x32xf16>, %v: tensor<2x8x32xf16>,
      %b0: tensor<1x4x8x8xf16>) -> tensor<2x8x32xf16> {
  %eb = tensor.empty() : tensor<1x4x8x8xf16>
  %b = hip.neg(%ctx) ins(%b0 : tensor<1x4x8x8xf16>) outs(%eb
      : tensor<1x4x8x8xf16>) : tensor<1x4x8x8xf16>
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = "hip.multi_head_attention"(%ctx, %q, %k, %v, %b, %e) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0,
      1, 0, 0, 0>,
      num_heads = 4 : i64} : (!hip.context, tensor<2x8x32xf16>,
      tensor<2x8x32xf16>, tensor<2x8x32xf16>, tensor<1x4x8x8xf16>,
      tensor<2x8x32xf16>) -> tensor<2x8x32xf16>
  return %a : tensor<2x8x32xf16>
}

// -----

// A view with another reader stays outside the kernel: it runs anyway.

// CHECK-LABEL: func.func @mlir_multi_head_attention_0(
// CHECK-NOT: hip.transpose
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[Q:.*]] = hip.transpose(
// CHECK: %[[A:.*]] = hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_0 ins(%[[Q]],
// CHECK: return %[[A]], %[[Q]]

func.func @main_graph(%ctx: !hip.context, %x: tensor<8x2x32xf16>,
      %k: tensor<2x8x32xf16>, %v: tensor<2x8x32xf16>) -> (tensor<2x8x32xf16>,
      tensor<2x8x32xf16>) {
  %et = tensor.empty() : tensor<2x8x32xf16>
  %q = hip.transpose(%ctx) ins(%x : tensor<8x2x32xf16>) outs(%et
      : tensor<2x8x32xf16>) {perm = [1, 0, 2]} : tensor<2x8x32xf16>
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<2x8x32xf16>,
      tensor<2x8x32xf16>, tensor<2x8x32xf16>)
      outs(%e : tensor<2x8x32xf16>) {num_heads = 4 : i64} : tensor<2x8x32xf16>
  return %a, %q : tensor<2x8x32xf16>, tensor<2x8x32xf16>
}

// -----

// The prologue load budget. The kernel loads each key and value once for
// each tile of 128 queries, 16 times here. The add of two full-size tensors
// on the key would repeat two loads on each of them, so it stays outside; the
// one-input op on the value joins.

// CHECK-LABEL: func.func @mlir_sigmoid_multi_head_attention_0(
// CHECK-NOT: hip.add
// CHECK: %[[V:.*]] = hip.sigmoid(
// CHECK: hip.multi_head_attention(%{{.*}}) ins(%{{.*}}, %{{.*}}, %[[V]] :
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[K:.*]] = hip.add(
// CHECK: hip.rocmlir(%{{.*}}) @mlir_sigmoid_multi_head_attention_0 ins(%{{.*}}, %[[K]],

func.func @main_graph(%ctx: !hip.context, %q: tensor<1x2048x32xf16>,
      %k0: tensor<1x2048x32xf16>, %k1: tensor<1x2048x32xf16>,
      %v0: tensor<1x2048x32xf16>) -> tensor<1x2048x32xf16> {
  %e2 = tensor.empty() : tensor<1x2048x32xf16>
  %k = hip.add(%ctx) ins(%k0, %k1 : tensor<1x2048x32xf16>,
      tensor<1x2048x32xf16>) outs(%e2 : tensor<1x2048x32xf16>)
      -> tensor<1x2048x32xf16>
  %e3 = tensor.empty() : tensor<1x2048x32xf16>
  %v = hip.sigmoid(%ctx) ins(%v0 : tensor<1x2048x32xf16>) outs(%e3
      : tensor<1x2048x32xf16>) : tensor<1x2048x32xf16>
  %e = tensor.empty() : tensor<1x2048x32xf16>
  %a = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x2048x32xf16>,
      tensor<1x2048x32xf16>, tensor<1x2048x32xf16>)
      outs(%e : tensor<1x2048x32xf16>) {num_heads = 4 : i64}
      : tensor<1x2048x32xf16>
  return %a : tensor<1x2048x32xf16>
}

// -----

// A view on the result: the kernel stores through the inverted transpose.

// CHECK-LABEL: func.func @mlir_multi_head_attention_transpose_0(
// CHECK: %[[A:.*]] = hip.multi_head_attention(
// CHECK: %[[R:.*]] = hip.transpose(%{{.*}}) ins(%[[A]] :
// CHECK-NEXT: return %[[R]]
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.transpose
// CHECK: hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_transpose_0

func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xf16>,
      %k: tensor<2x8x32xf16>, %v: tensor<2x8x32xf16>) -> tensor<8x2x32xf16> {
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v : tensor<2x8x32xf16>, tensor<2x8x32xf16>,
      tensor<2x8x32xf16>)
      outs(%e : tensor<2x8x32xf16>) {num_heads = 4 : i64} : tensor<2x8x32xf16>
  %et = tensor.empty() : tensor<8x2x32xf16>
  %r = hip.transpose(%ctx) ins(%a : tensor<2x8x32xf16>) outs(%et
      : tensor<8x2x32xf16>) {perm = [1, 0, 2]} : tensor<8x2x32xf16>
  return %r : tensor<8x2x32xf16>
}

// -----

// A residual add of the result and another tensor, which is a kernel
// argument after the operands of the operation.

// CHECK-LABEL: func.func @mlir_multi_head_attention_add_0(
// CHECK-SAME: %{{[a-z0-9]+}}: tensor<2x8x32xf16>, %{{[a-z0-9]+}}: tensor<2x8x32xf16>, %{{[a-z0-9]+}}: tensor<2x8x32xf16>, %[[X:[a-z0-9]+]]: tensor<2x8x32xf16>) -> tensor<2x8x32xf16>
// CHECK: %[[A:.*]] = hip.multi_head_attention(
// CHECK: %[[R:.*]] = hip.add(%{{.*}}) ins(%[[A]], %[[X]] :
// CHECK-NEXT: return %[[R]]
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.add
// CHECK: hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_add_0

func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xf16>,
      %k: tensor<2x8x32xf16>, %v: tensor<2x8x32xf16>,
      %x: tensor<2x8x32xf16>) -> tensor<2x8x32xf16> {
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v : tensor<2x8x32xf16>, tensor<2x8x32xf16>,
      tensor<2x8x32xf16>)
      outs(%e : tensor<2x8x32xf16>) {num_heads = 4 : i64} : tensor<2x8x32xf16>
  %e1 = tensor.empty() : tensor<2x8x32xf16>
  %r = hip.add(%ctx) ins(%a, %x : tensor<2x8x32xf16>, tensor<2x8x32xf16>)
      outs(%e1 : tensor<2x8x32xf16>) -> tensor<2x8x32xf16>
  return %r : tensor<2x8x32xf16>
}

// -----

// An add of a bias that broadcasts to the result.

// CHECK-LABEL: func.func @mlir_multi_head_attention_add_0(
// CHECK-SAME: %[[X:[a-z0-9]+]]: tensor<32xf16>) -> tensor<2x8x32xf16>
// CHECK: %[[A:.*]] = hip.multi_head_attention(
// CHECK: hip.add(%{{.*}}) ins(%[[A]], %[[X]] :
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.add

func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xf16>,
      %k: tensor<2x8x32xf16>, %v: tensor<2x8x32xf16>, %x: tensor<32xf16>)
      -> tensor<2x8x32xf16> {
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v : tensor<2x8x32xf16>, tensor<2x8x32xf16>,
      tensor<2x8x32xf16>)
      outs(%e : tensor<2x8x32xf16>) {num_heads = 4 : i64} : tensor<2x8x32xf16>
  %e1 = tensor.empty() : tensor<2x8x32xf16>
  %r = hip.add(%ctx) ins(%a, %x : tensor<2x8x32xf16>, tensor<32xf16>)
      outs(%e1 : tensor<2x8x32xf16>) -> tensor<2x8x32xf16>
  return %r : tensor<2x8x32xf16>
}

// -----

// An activation that reads the result twice: x * sigmoid(x).

// CHECK-LABEL: func.func @mlir_multi_head_attention_sigmoid_mul_0(
// CHECK: %[[A:.*]] = hip.multi_head_attention(
// CHECK: %[[S:.*]] = hip.sigmoid(%{{.*}}) ins(%[[A]] :
// CHECK: %[[R:.*]] = hip.mul(%{{.*}}) ins(%[[S]], %[[A]] :
// CHECK-NEXT: return %[[R]]
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.sigmoid
// CHECK-NOT: hip.mul

func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xf16>,
      %k: tensor<2x8x32xf16>, %v: tensor<2x8x32xf16>) -> tensor<2x8x32xf16> {
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v : tensor<2x8x32xf16>, tensor<2x8x32xf16>,
      tensor<2x8x32xf16>)
      outs(%e : tensor<2x8x32xf16>) {num_heads = 4 : i64} : tensor<2x8x32xf16>
  %e1 = tensor.empty() : tensor<2x8x32xf16>
  %s = hip.sigmoid(%ctx) ins(%a : tensor<2x8x32xf16>) outs(%e1
      : tensor<2x8x32xf16>) : tensor<2x8x32xf16>
  %e2 = tensor.empty() : tensor<2x8x32xf16>
  %r = hip.mul(%ctx) ins(%s, %a : tensor<2x8x32xf16>, tensor<2x8x32xf16>)
      outs(%e2 : tensor<2x8x32xf16>) -> tensor<2x8x32xf16>
  return %r : tensor<2x8x32xf16>
}

// -----

// A cast of the result to another float type: the kernel stores f32.

// CHECK-LABEL: func.func @mlir_multi_head_attention_cast_0(
// CHECK-SAME: -> tensor<2x8x32xf32>
// CHECK: %[[A:.*]] = hip.multi_head_attention(
// CHECK: %[[R:.*]] = hip.cast(%{{.*}}) ins(%[[A]] :
// CHECK-NEXT: return %[[R]]
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.cast

func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xf16>,
      %k: tensor<2x8x32xf16>, %v: tensor<2x8x32xf16>) -> tensor<2x8x32xf32> {
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v : tensor<2x8x32xf16>, tensor<2x8x32xf16>,
      tensor<2x8x32xf16>)
      outs(%e : tensor<2x8x32xf16>) {num_heads = 4 : i64} : tensor<2x8x32xf16>
  %e1 = tensor.empty() : tensor<2x8x32xf32>
  %r = hip.cast(%ctx) ins(%a : tensor<2x8x32xf16>) outs(%e1
      : tensor<2x8x32xf32>) {to = 1 : i64} : tensor<2x8x32xf32>
  return %r : tensor<2x8x32xf32>
}

// -----

// A view and then pointwise ops on the result. The kernel takes all three;
// hip-hoist-pointwise-over-views first moves the unary op in front of the
// view, onto the result of the anchor.

// CHECK-LABEL: func.func @mlir_multi_head_attention_neg_transpose_add_0(
// CHECK: %[[A:.*]] = hip.multi_head_attention(
// CHECK: %[[N:.*]] = hip.neg(%{{.*}}) ins(%[[A]] :
// CHECK: %[[T:.*]] = hip.transpose(%{{.*}}) ins(%[[N]] :
// CHECK: %[[R:.*]] = hip.add(%{{.*}}) ins(%[[T]],
// CHECK-NEXT: return %[[R]]
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.transpose
// CHECK-NOT: hip.neg
// CHECK-NOT: hip.add

func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xf16>,
      %k: tensor<2x8x32xf16>, %v: tensor<2x8x32xf16>,
      %x: tensor<8x2x32xf16>) -> tensor<8x2x32xf16> {
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v : tensor<2x8x32xf16>, tensor<2x8x32xf16>,
      tensor<2x8x32xf16>)
      outs(%e : tensor<2x8x32xf16>) {num_heads = 4 : i64} : tensor<2x8x32xf16>
  %et = tensor.empty() : tensor<8x2x32xf16>
  %t = hip.transpose(%ctx) ins(%a : tensor<2x8x32xf16>) outs(%et
      : tensor<8x2x32xf16>) {perm = [1, 0, 2]} : tensor<8x2x32xf16>
  %e1 = tensor.empty() : tensor<8x2x32xf16>
  %n = hip.neg(%ctx) ins(%t : tensor<8x2x32xf16>) outs(%e1
      : tensor<8x2x32xf16>) : tensor<8x2x32xf16>
  %e2 = tensor.empty() : tensor<8x2x32xf16>
  %r = hip.add(%ctx) ins(%n, %x : tensor<8x2x32xf16>, tensor<8x2x32xf16>)
      outs(%e2 : tensor<8x2x32xf16>) -> tensor<8x2x32xf16>
  return %r : tensor<8x2x32xf16>
}

// -----

// The result of the operation has a reader outside the kernel besides the
// epilogue: it is one more kernel result.

// CHECK-LABEL: func.func @mlir_multi_head_attention_neg_add_0(
// CHECK-SAME: -> (tensor<2x8x32xf16>, tensor<2x8x32xf16>)
// CHECK: %[[A:.*]] = hip.multi_head_attention(
// CHECK: %[[N:.*]] = hip.neg(%{{.*}}) ins(%[[A]] :
// CHECK: %[[R:.*]] = hip.add(%{{.*}}) ins(%[[N]],
// CHECK-NEXT: return %[[A]], %[[R]]
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[D:.*]]:2 = hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_neg_add_0
// CHECK-NEXT: return %[[D]]#0, %[[D]]#1

func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xf16>,
      %k: tensor<2x8x32xf16>, %v: tensor<2x8x32xf16>,
      %x: tensor<2x8x32xf16>) -> (tensor<2x8x32xf16>, tensor<2x8x32xf16>) {
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = hip.multi_head_attention(%ctx)
      ins(%q, %k, %v : tensor<2x8x32xf16>, tensor<2x8x32xf16>,
      tensor<2x8x32xf16>)
      outs(%e : tensor<2x8x32xf16>) {num_heads = 4 : i64} : tensor<2x8x32xf16>
  %e1 = tensor.empty() : tensor<2x8x32xf16>
  %n = hip.neg(%ctx) ins(%a : tensor<2x8x32xf16>) outs(%e1
      : tensor<2x8x32xf16>) : tensor<2x8x32xf16>
  %e2 = tensor.empty() : tensor<2x8x32xf16>
  %r = hip.add(%ctx) ins(%n, %x : tensor<2x8x32xf16>, tensor<2x8x32xf16>)
      outs(%e2 : tensor<2x8x32xf16>) -> tensor<2x8x32xf16>
  return %a, %r : tensor<2x8x32xf16>, tensor<2x8x32xf16>
}

// -----

// A slice of the result is not an epilogue: the kernel would compute the
// part the slice drops.

// CHECK-LABEL: func.func @mlir_multi_head_attention_0(
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: hip.neg
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[A:.*]] = hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_0
// CHECK: %[[S:.*]] = tensor.extract_slice %[[A]]
// CHECK: hip.neg(%{{.*}}) ins(%[[S]] :

func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xf16>,
      %k: tensor<2x8x32xf16>, %v: tensor<2x8x32xf16>) -> tensor<2x4x32xf16> {
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<2x8x32xf16>,
      tensor<2x8x32xf16>, tensor<2x8x32xf16>)
      outs(%e : tensor<2x8x32xf16>) {num_heads = 4 : i64} : tensor<2x8x32xf16>
  %s = tensor.extract_slice %a[0, 0, 0] [2, 4, 32] [1, 1, 1]
      : tensor<2x8x32xf16> to tensor<2x4x32xf16>
  %e1 = tensor.empty() : tensor<2x4x32xf16>
  %r = hip.neg(%ctx) ins(%s : tensor<2x4x32xf16>) outs(%e1
      : tensor<2x4x32xf16>) : tensor<2x4x32xf16>
  return %r : tensor<2x4x32xf16>
}

// -----

// An op that broadcasts the result is not an epilogue: rocMLIR cannot
// invert a broadcast of a kernel value.

// CHECK-LABEL: func.func @mlir_multi_head_attention_0(
// CHECK-NOT: hip.add
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[A:.*]] = hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_0
// CHECK: hip.add(%{{.*}}) ins(%[[A]],

func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xf16>,
      %k: tensor<2x8x32xf16>, %v: tensor<2x8x32xf16>,
      %x: tensor<3x2x8x32xf16>) -> tensor<3x2x8x32xf16> {
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<2x8x32xf16>,
      tensor<2x8x32xf16>, tensor<2x8x32xf16>)
      outs(%e : tensor<2x8x32xf16>) {num_heads = 4 : i64} : tensor<2x8x32xf16>
  %e1 = tensor.empty() : tensor<3x2x8x32xf16>
  %r = hip.add(%ctx) ins(%a, %x : tensor<2x8x32xf16>,
      tensor<3x2x8x32xf16>) outs(%e1 : tensor<3x2x8x32xf16>)
      -> tensor<3x2x8x32xf16>
  return %r : tensor<3x2x8x32xf16>
}

// -----

// The block that ONNX Runtime's attention fusion leaves: Q, K and V are
// matmuls of one activation, the operation holds their biases and the key
// lengths, and its result goes to the output projection, a bias add and the
// residual add. Each matmul is an anchor of its own. The attention kernel
// holds the operation alone, and the output projection takes both adds.

// CHECK-LABEL: func.func @mlir_matmul_{{[0-9]+}}(
// CHECK-LABEL: func.func @mlir_multi_head_attention_{{[0-9]+}}(
// CHECK-NEXT: ub.poison
// CHECK-NEXT: tensor.empty
// CHECK-NEXT: hip.multi_head_attention
// CHECK-NEXT: return
// CHECK-LABEL: func.func @mlir_matmul_add_add_{{[0-9]+}}(
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[Q:.*]] = hip.rocmlir(%{{.*}}) @mlir_matmul_
// CHECK: %[[K:.*]] = hip.rocmlir(%{{.*}}) @mlir_matmul_
// CHECK: %[[V:.*]] = hip.rocmlir(%{{.*}}) @mlir_matmul_
// CHECK: %[[A:.*]] = hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_{{[0-9]+}} ins(%[[Q]], %[[K]], %[[V]],
// CHECK: %[[R:.*]] = hip.rocmlir(%{{.*}}) @mlir_matmul_add_add_{{[0-9]+}} ins(%[[A]],
// CHECK-NEXT: return %[[R]]

func.func @main_graph(%ctx: !hip.context, %x: tensor<2x8x32xf16>,
      %wq: tensor<32x32xf16>, %wk: tensor<32x32xf16>, %wv: tensor<32x32xf16>,
      %wo: tensor<32x32xf16>, %bias: tensor<96xf16>, %len: tensor<2xi32>,
      %bo: tensor<32xf16>) -> tensor<2x8x32xf16> {
  %em0 = tensor.empty() : tensor<2x8x32xf16>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<2x8x32xf16>,
      tensor<32x32xf16>) outs(%em0 : tensor<2x8x32xf16>) : tensor<2x8x32xf16>
  %em1 = tensor.empty() : tensor<2x8x32xf16>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<2x8x32xf16>,
      tensor<32x32xf16>) outs(%em1 : tensor<2x8x32xf16>) : tensor<2x8x32xf16>
  %em2 = tensor.empty() : tensor<2x8x32xf16>
  %v = hip.matmul(%ctx) ins(%x, %wv : tensor<2x8x32xf16>,
      tensor<32x32xf16>) outs(%em2 : tensor<2x8x32xf16>) : tensor<2x8x32xf16>
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = hip.multi_head_attention(%ctx) ins(%q, %k, %v, %bias, %len
      : tensor<2x8x32xf16>, tensor<2x8x32xf16>, tensor<2x8x32xf16>,
      tensor<96xf16>, tensor<2xi32>)
      outs(%e : tensor<2x8x32xf16>) {num_heads = 4 : i64,
      mask_filter_value = -3.40282347E+38 : f32} : tensor<2x8x32xf16>
  %em3 = tensor.empty() : tensor<2x8x32xf16>
  %m3 = hip.matmul(%ctx) ins(%a, %wo : tensor<2x8x32xf16>,
      tensor<32x32xf16>) outs(%em3 : tensor<2x8x32xf16>) : tensor<2x8x32xf16>
  %ea3 = tensor.empty() : tensor<2x8x32xf16>
  %o = hip.add(%ctx) ins(%m3, %bo : tensor<2x8x32xf16>, tensor<32xf16>)
      outs(%ea3 : tensor<2x8x32xf16>) -> tensor<2x8x32xf16>
  %er = tensor.empty() : tensor<2x8x32xf16>
  %r = hip.add(%ctx) ins(%o, %x : tensor<2x8x32xf16>, tensor<2x8x32xf16>)
      outs(%er : tensor<2x8x32xf16>) -> tensor<2x8x32xf16>
  return %r : tensor<2x8x32xf16>
}

// -----

// Projection matmul + add on each side. An add between two anchors goes to
// the epilogue of the anchor that produces its input, which computes it once:
// each projection takes its bias add, and the attention kernel holds the
// operation alone.

// CHECK-LABEL: func.func @mlir_matmul_add_{{[0-9]+}}(
// CHECK-LABEL: func.func @mlir_multi_head_attention_{{[0-9]+}}(
// CHECK-NEXT: ub.poison
// CHECK-NEXT: tensor.empty
// CHECK-NEXT: hip.multi_head_attention
// CHECK-NEXT: return
// CHECK-LABEL: func.func @mlir_matmul_add_add_{{[0-9]+}}(
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.add
// CHECK: %[[Q:.*]] = hip.rocmlir(%{{.*}}) @mlir_matmul_add_
// CHECK: %[[K:.*]] = hip.rocmlir(%{{.*}}) @mlir_matmul_add_
// CHECK: %[[V:.*]] = hip.rocmlir(%{{.*}}) @mlir_matmul_add_
// CHECK: %[[A:.*]] = hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_{{[0-9]+}} ins(%[[Q]], %[[K]], %[[V]] :
// CHECK: %[[R:.*]] = hip.rocmlir(%{{.*}}) @mlir_matmul_add_add_{{[0-9]+}} ins(%[[A]],
// CHECK-NEXT: return %[[R]]

func.func @main_graph(%ctx: !hip.context, %x: tensor<2x8x32xf16>,
      %wq: tensor<32x32xf16>, %wk: tensor<32x32xf16>, %wv: tensor<32x32xf16>,
      %wo: tensor<32x32xf16>, %bq: tensor<32xf16>, %bk: tensor<32xf16>,
      %bv: tensor<32xf16>, %bo: tensor<32xf16>) -> tensor<2x8x32xf16> {
  %em0 = tensor.empty() : tensor<2x8x32xf16>
  %m0 = hip.matmul(%ctx) ins(%x, %wq : tensor<2x8x32xf16>,
      tensor<32x32xf16>) outs(%em0 : tensor<2x8x32xf16>) : tensor<2x8x32xf16>
  %ea0 = tensor.empty() : tensor<2x8x32xf16>
  %q = hip.add(%ctx) ins(%m0, %bq : tensor<2x8x32xf16>, tensor<32xf16>)
      outs(%ea0 : tensor<2x8x32xf16>) -> tensor<2x8x32xf16>
  %em1 = tensor.empty() : tensor<2x8x32xf16>
  %m1 = hip.matmul(%ctx) ins(%x, %wk : tensor<2x8x32xf16>,
      tensor<32x32xf16>) outs(%em1 : tensor<2x8x32xf16>) : tensor<2x8x32xf16>
  %ea1 = tensor.empty() : tensor<2x8x32xf16>
  %k = hip.add(%ctx) ins(%m1, %bk : tensor<2x8x32xf16>, tensor<32xf16>)
      outs(%ea1 : tensor<2x8x32xf16>) -> tensor<2x8x32xf16>
  %em2 = tensor.empty() : tensor<2x8x32xf16>
  %m2 = hip.matmul(%ctx) ins(%x, %wv : tensor<2x8x32xf16>,
      tensor<32x32xf16>) outs(%em2 : tensor<2x8x32xf16>) : tensor<2x8x32xf16>
  %ea2 = tensor.empty() : tensor<2x8x32xf16>
  %v = hip.add(%ctx) ins(%m2, %bv : tensor<2x8x32xf16>, tensor<32xf16>)
      outs(%ea2 : tensor<2x8x32xf16>) -> tensor<2x8x32xf16>
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<2x8x32xf16>,
      tensor<2x8x32xf16>, tensor<2x8x32xf16>)
      outs(%e : tensor<2x8x32xf16>) {num_heads = 4 : i64} : tensor<2x8x32xf16>
  %em3 = tensor.empty() : tensor<2x8x32xf16>
  %m3 = hip.matmul(%ctx) ins(%a, %wo : tensor<2x8x32xf16>,
      tensor<32x32xf16>) outs(%em3 : tensor<2x8x32xf16>) : tensor<2x8x32xf16>
  %ea3 = tensor.empty() : tensor<2x8x32xf16>
  %o = hip.add(%ctx) ins(%m3, %bo : tensor<2x8x32xf16>, tensor<32xf16>)
      outs(%ea3 : tensor<2x8x32xf16>) -> tensor<2x8x32xf16>
  %er = tensor.empty() : tensor<2x8x32xf16>
  %r = hip.add(%ctx) ins(%o, %x : tensor<2x8x32xf16>, tensor<2x8x32xf16>)
      outs(%er : tensor<2x8x32xf16>) -> tensor<2x8x32xf16>
  return %r : tensor<2x8x32xf16>
}

// -----

// The same block on [S, B, D] activations, with a transpose between each
// projection and the operation. The transpose after a bias add is in the
// module of that add, which the projection takes whole as its epilogue. The
// transpose of the attention result is outside any module: the output
// projection claims it as an input view before the attention kernel plans
// its epilogue.

// CHECK-LABEL: func.func @mlir_matmul_add_transpose_{{[0-9]+}}(
// CHECK-LABEL: func.func @mlir_multi_head_attention_{{[0-9]+}}(
// CHECK-NEXT: ub.poison
// CHECK-NEXT: tensor.empty
// CHECK-NEXT: hip.multi_head_attention
// CHECK-NEXT: return
// CHECK-LABEL: func.func @mlir_transpose_matmul_add_add_{{[0-9]+}}(
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.transpose
// CHECK: %[[A:.*]] = hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_
// CHECK: hip.rocmlir(%{{.*}}) @mlir_transpose_matmul_add_add_{{[0-9]+}} ins(%[[A]],

func.func @main_graph(%ctx: !hip.context, %x: tensor<8x2x32xf16>,
      %wq: tensor<32x32xf16>, %wk: tensor<32x32xf16>, %wv: tensor<32x32xf16>,
      %wo: tensor<32x32xf16>, %bq: tensor<32xf16>, %bk: tensor<32xf16>,
      %bv: tensor<32xf16>, %bo: tensor<32xf16>) -> tensor<8x2x32xf16> {
  %em0 = tensor.empty() : tensor<8x2x32xf16>
  %m0 = hip.matmul(%ctx) ins(%x, %wq : tensor<8x2x32xf16>,
      tensor<32x32xf16>) outs(%em0 : tensor<8x2x32xf16>) : tensor<8x2x32xf16>
  %ea0 = tensor.empty() : tensor<8x2x32xf16>
  %q0 = hip.add(%ctx) ins(%m0, %bq : tensor<8x2x32xf16>, tensor<32xf16>)
      outs(%ea0 : tensor<8x2x32xf16>) -> tensor<8x2x32xf16>
  %et0 = tensor.empty() : tensor<2x8x32xf16>
  %q = hip.transpose(%ctx) ins(%q0 : tensor<8x2x32xf16>) outs(%et0
      : tensor<2x8x32xf16>) {perm = [1, 0, 2]} : tensor<2x8x32xf16>
  %em1 = tensor.empty() : tensor<8x2x32xf16>
  %m1 = hip.matmul(%ctx) ins(%x, %wk : tensor<8x2x32xf16>,
      tensor<32x32xf16>) outs(%em1 : tensor<8x2x32xf16>) : tensor<8x2x32xf16>
  %ea1 = tensor.empty() : tensor<8x2x32xf16>
  %k0 = hip.add(%ctx) ins(%m1, %bk : tensor<8x2x32xf16>, tensor<32xf16>)
      outs(%ea1 : tensor<8x2x32xf16>) -> tensor<8x2x32xf16>
  %et1 = tensor.empty() : tensor<2x8x32xf16>
  %k = hip.transpose(%ctx) ins(%k0 : tensor<8x2x32xf16>) outs(%et1
      : tensor<2x8x32xf16>) {perm = [1, 0, 2]} : tensor<2x8x32xf16>
  %em2 = tensor.empty() : tensor<8x2x32xf16>
  %m2 = hip.matmul(%ctx) ins(%x, %wv : tensor<8x2x32xf16>,
      tensor<32x32xf16>) outs(%em2 : tensor<8x2x32xf16>) : tensor<8x2x32xf16>
  %ea2 = tensor.empty() : tensor<8x2x32xf16>
  %v0 = hip.add(%ctx) ins(%m2, %bv : tensor<8x2x32xf16>, tensor<32xf16>)
      outs(%ea2 : tensor<8x2x32xf16>) -> tensor<8x2x32xf16>
  %et2 = tensor.empty() : tensor<2x8x32xf16>
  %v = hip.transpose(%ctx) ins(%v0 : tensor<8x2x32xf16>) outs(%et2
      : tensor<2x8x32xf16>) {perm = [1, 0, 2]} : tensor<2x8x32xf16>
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<2x8x32xf16>,
      tensor<2x8x32xf16>, tensor<2x8x32xf16>)
      outs(%e : tensor<2x8x32xf16>) {num_heads = 4 : i64} : tensor<2x8x32xf16>
  %et3 = tensor.empty() : tensor<8x2x32xf16>
  %at = hip.transpose(%ctx) ins(%a : tensor<2x8x32xf16>) outs(%et3
      : tensor<8x2x32xf16>) {perm = [1, 0, 2]} : tensor<8x2x32xf16>
  %em3 = tensor.empty() : tensor<8x2x32xf16>
  %m3 = hip.matmul(%ctx) ins(%at, %wo : tensor<8x2x32xf16>,
      tensor<32x32xf16>) outs(%em3 : tensor<8x2x32xf16>) : tensor<8x2x32xf16>
  %ea3 = tensor.empty() : tensor<8x2x32xf16>
  %o = hip.add(%ctx) ins(%m3, %bo : tensor<8x2x32xf16>, tensor<32xf16>)
      outs(%ea3 : tensor<8x2x32xf16>) -> tensor<8x2x32xf16>
  %er = tensor.empty() : tensor<8x2x32xf16>
  %r = hip.add(%ctx) ins(%o, %x : tensor<8x2x32xf16>, tensor<8x2x32xf16>)
      outs(%er : tensor<8x2x32xf16>) -> tensor<8x2x32xf16>
  return %r : tensor<8x2x32xf16>
}

// -----

// A matmul that reads the attention result directly, with no op between: two
// kernels, and the pointwise op before the operation is its prologue.

// CHECK-LABEL: func.func @mlir_neg_transpose_multi_head_attention_{{[0-9]+}}(
// CHECK-LABEL: func.func @mlir_matmul_{{[0-9]+}}(
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[A:.*]] = hip.rocmlir(%{{.*}}) @mlir_neg_transpose_multi_head_attention_
// CHECK: hip.rocmlir(%{{.*}}) @mlir_matmul_{{[0-9]+}} ins(%[[A]],

func.func @main_graph(%ctx: !hip.context, %x: tensor<8x2x32xf16>,
      %k: tensor<2x6x32xf16>, %v: tensor<2x6x32xf16>, %w: tensor<32x16xf16>)
      -> tensor<2x8x16xf16> {
  %en = tensor.empty() : tensor<8x2x32xf16>
  %n = hip.neg(%ctx) ins(%x : tensor<8x2x32xf16>) outs(%en
      : tensor<8x2x32xf16>) : tensor<8x2x32xf16>
  %et = tensor.empty() : tensor<2x8x32xf16>
  %q = hip.transpose(%ctx) ins(%n : tensor<8x2x32xf16>) outs(%et
      : tensor<2x8x32xf16>) {perm = [1, 0, 2]} : tensor<2x8x32xf16>
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<2x8x32xf16>,
      tensor<2x6x32xf16>, tensor<2x6x32xf16>)
      outs(%e : tensor<2x8x32xf16>) {num_heads = 4 : i64} : tensor<2x8x32xf16>
  %em = tensor.empty() : tensor<2x8x16xf16>
  %r = hip.matmul(%ctx) ins(%a, %w : tensor<2x8x32xf16>,
      tensor<32x16xf16>) outs(%em : tensor<2x8x16xf16>) : tensor<2x8x16xf16>
  return %r : tensor<2x8x16xf16>
}

// -----

// The same for an attention that arrives as separate ops (matmul, softmax,
// matmul): a static crop of its result stays outside the attention kernel.

// CHECK-LABEL: func.func @mlir_attention_0(
// CHECK-NOT: tensor.extract_slice
// CHECK: return
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[A:.*]] = hip.rocmlir(%{{.*}}) @mlir_attention_0
// CHECK-SAME: : tensor<2x8x32xf16>
// CHECK: %[[S:.*]] = tensor.extract_slice %[[A]][0, 1, 0] [2, 7, 32] [1, 1, 1]
// CHECK: return %[[S]]

func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xf16>,
      %kt: tensor<2x32x8xf16>, %v: tensor<2x8x32xf16>) -> tensor<2x7x32xf16> {
  %e1 = tensor.empty() : tensor<2x8x8xf16>
  %s = hip.matmul(%ctx) ins(%q, %kt : tensor<2x8x32xf16>, tensor<2x32x8xf16>)
      outs(%e1 : tensor<2x8x8xf16>) : tensor<2x8x8xf16>
  %e3 = tensor.empty() : tensor<2x8x8xf16>
  %p = hip.miopen.softmax(%ctx) ins(%s : tensor<2x8x8xf16>)
      outs(%e3 : tensor<2x8x8xf16>) -> tensor<2x8x8xf16>
  %e4 = tensor.empty() : tensor<2x8x32xf16>
  %r = hip.matmul(%ctx) ins(%p, %v : tensor<2x8x8xf16>, tensor<2x8x32xf16>)
      outs(%e4 : tensor<2x8x32xf16>) : tensor<2x8x32xf16>
  %c = tensor.extract_slice %r[0, 1, 0] [2, 7, 32] [1, 1, 1]
      : tensor<2x8x32xf16> to tensor<2x7x32xf16>
  return %c : tensor<2x7x32xf16>
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// An attention anchor is an anchor for the passes that prepare the graph for
// the anchor fusion, as a matmul is. hip-fuse-rocmlir-attention chooses the
// attention anchors first; after it
//   - hip-rocmlir-merge-sibling-anchors merges the Q, K and V projections of one
//     activation in front of an attention, and the attention kernel reads its
//     operands as slices of the merged result (views of one kernel argument);
//   - hip-rocmlir-pre-fusion turns a constant-index gather that an attention
//     reads into a slice, which the kernel reads in place;
//   - hip-hoist-pointwise-over-views moves a pointwise op onto the result of
//     an attention, where the kernel takes it as its epilogue.
// An attention that is no anchor (an unsupported form, or attention=false)
// is a HIP-op reader, which would copy each slice: its projections stay.

// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-fusion %s \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s
// RUN: hip-mlir-opt --split-input-file \
// RUN:   --hip-rocmlir-fusion="attention=false" %s \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s --check-prefix=OFF
// RUN: hip-mlir-opt --split-input-file --hip-fuse-rocmlir-attention \
// RUN:   --hip-rocmlir-merge-sibling-anchors %s | FileCheck %s --check-prefix=MERGE

// Three matmuls of one activation in front of a hip.multi_head_attention:
// one matmul kernel, and the attention kernel slices its one argument.

// MERGE-LABEL: func.func @main_graph
// MERGE: %[[W:.*]] = hip.constant {{.*}} : tensor<4x12xf16>
// MERGE: %[[M:.*]] = hip.matmul(%{{.*}}) ins(%{{.*}}, %[[W]] : tensor<2x8x4xf16>, tensor<4x12xf16>)
// MERGE-NOT: hip.matmul
// MERGE: %[[Q:.*]] = tensor.extract_slice %[[M]][0, 0, 0] [2, 8, 4] [1, 1, 1]
// MERGE: %[[K:.*]] = tensor.extract_slice %[[M]][0, 0, 4] [2, 8, 4] [1, 1, 1]
// MERGE: %[[V:.*]] = tensor.extract_slice %[[M]][0, 0, 8] [2, 8, 4] [1, 1, 1]
// MERGE: hip.multi_head_attention(%{{.*}}) ins(%[[Q]], %[[K]], %[[V]],
// MERGE-SAME: hip.rocmlir_anchor

// CHECK-LABEL: func.func @mlir_matmul_{{[0-9]+}}(
// CHECK-SAME: -> tensor<2x8x12xf16>
// CHECK-LABEL: func.func @mlir_extract_slice_extract_slice_extract_slice_multi_head_attention_0(
// CHECK-SAME: %[[X:[a-z0-9]+]]: tensor<2x8x12xf16>, %{{[a-z0-9]+}}: tensor<12xf16>, %{{[a-z0-9]+}}: tensor<2xi32>) -> tensor<2x8x4xf16>
// CHECK: %[[Q:.*]] = tensor.extract_slice %[[X]][0, 0, 0] [2, 8, 4] [1, 1, 1]
// CHECK: %[[K:.*]] = tensor.extract_slice %[[X]][0, 0, 4] [2, 8, 4] [1, 1, 1]
// CHECK: %[[V:.*]] = tensor.extract_slice %[[X]][0, 0, 8] [2, 8, 4] [1, 1, 1]
// CHECK: hip.multi_head_attention(%{{.*}}) ins(%[[Q]], %[[K]], %[[V]],
// CHECK-NOT: hip.rocmlir_anchor
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: tensor.extract_slice
// CHECK: %[[P:.*]] = hip.rocmlir(%{{.*}}) @mlir_matmul_
// CHECK-NOT: hip.rocmlir(%{{.*}}) @mlir_matmul_
// CHECK: %[[A:.*]] = hip.rocmlir(%{{.*}}) @mlir_extract_slice_extract_slice_extract_slice_multi_head_attention_0 ins(%[[P]],
// CHECK-NEXT: return %[[A]]

// Without attention kernels the operation is a HIP op: three projections.
// OFF-LABEL: func.func @main_graph
// OFF-NOT: tensor.extract_slice
// OFF: %[[Q:.*]] = hip.rocmlir(%{{.*}}) @mlir_matmul_
// OFF: %[[K:.*]] = hip.rocmlir(%{{.*}}) @mlir_matmul_
// OFF: %[[V:.*]] = hip.rocmlir(%{{.*}}) @mlir_matmul_
// OFF: hip.multi_head_attention(%{{.*}}) ins(%[[Q]], %[[K]], %[[V]],

func.func @main_graph(%ctx: !hip.context, %x: tensor<2x8x4xf16>,
      %bias: tensor<12xf16>, %len: tensor<2xi32>) -> tensor<2x8x4xf16> {
  %wq = hip.constant {value = dense<0.25> : tensor<4x4xf16>} : tensor<4x4xf16>
  %wk = hip.constant {value = dense<0.5> : tensor<4x4xf16>} : tensor<4x4xf16>
  %wv = hip.constant {value = dense<0.75> : tensor<4x4xf16>} : tensor<4x4xf16>
  %em0 = tensor.empty() : tensor<2x8x4xf16>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<2x8x4xf16>, tensor<4x4xf16>)
      outs(%em0 : tensor<2x8x4xf16>) : tensor<2x8x4xf16>
  %em1 = tensor.empty() : tensor<2x8x4xf16>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<2x8x4xf16>, tensor<4x4xf16>)
      outs(%em1 : tensor<2x8x4xf16>) : tensor<2x8x4xf16>
  %em2 = tensor.empty() : tensor<2x8x4xf16>
  %v = hip.matmul(%ctx) ins(%x, %wv : tensor<2x8x4xf16>, tensor<4x4xf16>)
      outs(%em2 : tensor<2x8x4xf16>) : tensor<2x8x4xf16>
  %e = tensor.empty() : tensor<2x8x4xf16>
  %a = hip.multi_head_attention(%ctx) ins(%q, %k, %v, %bias, %len
      : tensor<2x8x4xf16>, tensor<2x8x4xf16>, tensor<2x8x4xf16>,
      tensor<12xf16>, tensor<2xi32>)
      outs(%e : tensor<2x8x4xf16>) {num_heads = 2 : i64,
      mask_filter_value = -3.40282347E+38 : f32} : tensor<2x8x4xf16>
  return %a : tensor<2x8x4xf16>
}

// -----

// The form of an encoder block: each projection is a gemm on [B*S, D] with
// its bias, followed by a reshape. The merged gemm holds the three biases,
// and the attention kernel reads slice and reshape as views.

// MERGE-LABEL: func.func @main_graph
// MERGE: %[[B:.*]] = hip.constant {value = dense<[1.000000e+00, 1.000000e+00, 1.000000e+00, 1.000000e+00, 2.000000e+00, 2.000000e+00, 2.000000e+00, 2.000000e+00, 3.000000e+00, 3.000000e+00, 3.000000e+00, 3.000000e+00]> : tensor<12xf16>}
// MERGE: hip.gemm(%{{.*}}) ins(%{{.*}}, %{{.*}}, %[[B]] : tensor<16x4xf16>, tensor<4x12xf16>, tensor<12xf16>)
// MERGE-NOT: hip.gemm

// CHECK-LABEL: func.func @mlir_gemm_{{[0-9]+}}(
// CHECK-SAME: -> tensor<16x12xf16>
// CHECK-LABEL: func.func @mlir_extract_slice_extract_slice_extract_slice_multi_head_attention_0(
// CHECK-SAME: %[[X:[a-z0-9]+]]: tensor<16x12xf16>) -> tensor<2x8x4xf16>
// CHECK: %[[Q0:.*]] = tensor.extract_slice %[[X]][0, 0] [16, 4] [1, 1]
// CHECK: %[[K0:.*]] = tensor.extract_slice %[[X]][0, 4] [16, 4] [1, 1]
// CHECK: %[[V0:.*]] = tensor.extract_slice %[[X]][0, 8] [16, 4] [1, 1]
// CHECK-DAG: %[[Q:.*]] = tensor.expand_shape %[[Q0]]
// CHECK-DAG: %[[K:.*]] = tensor.expand_shape %[[K0]]
// CHECK-DAG: %[[V:.*]] = tensor.expand_shape %[[V0]]
// CHECK: hip.multi_head_attention(%{{.*}}) ins(%[[Q]], %[[K]], %[[V]] :
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: tensor.expand_shape
// CHECK: %[[P:.*]] = hip.rocmlir(%{{.*}}) @mlir_gemm_
// CHECK-NOT: hip.rocmlir(%{{.*}}) @mlir_gemm_
// CHECK: hip.rocmlir(%{{.*}}) @mlir_extract_slice_extract_slice_extract_slice_multi_head_attention_0 ins(%[[P]] :

// OFF-LABEL: func.func @main_graph
// OFF-NOT: tensor.extract_slice
// OFF: hip.rocmlir(%{{.*}}) @mlir_gemm_
// OFF: hip.rocmlir(%{{.*}}) @mlir_gemm_
// OFF: hip.rocmlir(%{{.*}}) @mlir_gemm_
// OFF: hip.multi_head_attention

func.func @main_graph(%ctx: !hip.context, %x: tensor<16x4xf16>)
    -> tensor<2x8x4xf16> {
  %wq = hip.constant {value = dense<0.25> : tensor<4x4xf16>} : tensor<4x4xf16>
  %wk = hip.constant {value = dense<0.5> : tensor<4x4xf16>} : tensor<4x4xf16>
  %wv = hip.constant {value = dense<0.75> : tensor<4x4xf16>} : tensor<4x4xf16>
  %bq = hip.constant {value = dense<1.0> : tensor<4xf16>} : tensor<4xf16>
  %bk = hip.constant {value = dense<2.0> : tensor<4xf16>} : tensor<4xf16>
  %bv = hip.constant {value = dense<3.0> : tensor<4xf16>} : tensor<4xf16>
  %em0 = tensor.empty() : tensor<16x4xf16>
  %q0 = hip.gemm(%ctx) ins(%x, %wq, %bq : tensor<16x4xf16>, tensor<4x4xf16>,
      tensor<4xf16>) outs(%em0 : tensor<16x4xf16>) : tensor<16x4xf16>
  %q = tensor.expand_shape %q0 [[0, 1], [2]] output_shape [2, 8, 4]
      : tensor<16x4xf16> into tensor<2x8x4xf16>
  %em1 = tensor.empty() : tensor<16x4xf16>
  %k0 = hip.gemm(%ctx) ins(%x, %wk, %bk : tensor<16x4xf16>, tensor<4x4xf16>,
      tensor<4xf16>) outs(%em1 : tensor<16x4xf16>) : tensor<16x4xf16>
  %k = tensor.expand_shape %k0 [[0, 1], [2]] output_shape [2, 8, 4]
      : tensor<16x4xf16> into tensor<2x8x4xf16>
  %em2 = tensor.empty() : tensor<16x4xf16>
  %v0 = hip.gemm(%ctx) ins(%x, %wv, %bv : tensor<16x4xf16>, tensor<4x4xf16>,
      tensor<4xf16>) outs(%em2 : tensor<16x4xf16>) : tensor<16x4xf16>
  %v = tensor.expand_shape %v0 [[0, 1], [2]] output_shape [2, 8, 4]
      : tensor<16x4xf16> into tensor<2x8x4xf16>
  %e = tensor.empty() : tensor<2x8x4xf16>
  %a = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<2x8x4xf16>,
      tensor<2x8x4xf16>, tensor<2x8x4xf16>)
      outs(%e : tensor<2x8x4xf16>) {num_heads = 2 : i64} : tensor<2x8x4xf16>
  return %a : tensor<2x8x4xf16>
}

// -----

// The encoder block with a scalar scale on the Q projection. The scale is
// folded into Q's columns of the merged weights and bias (0.25 * 0.5 and
// 1 * 0.5), so the attention kernel reads plain slices: no multiply is left
// to recompute on each reload of Q.

// MERGE-LABEL: func.func @main_graph
// MERGE: %[[W:.*]] = hip.constant {value = dense<{{\[\[}}1.250000e-01, 1.250000e-01, 1.250000e-01, 1.250000e-01, 5.000000e-01,
// MERGE-SAME: tensor<4x12xf16>
// MERGE: %[[B:.*]] = hip.constant {value = dense<[5.000000e-01, 5.000000e-01, 5.000000e-01, 5.000000e-01, 2.000000e+00, 2.000000e+00, 2.000000e+00, 2.000000e+00, 3.000000e+00, 3.000000e+00, 3.000000e+00, 3.000000e+00]> : tensor<12xf16>}
// MERGE: hip.gemm(%{{.*}}) ins(%{{.*}}, %[[W]], %[[B]] : tensor<16x4xf16>, tensor<4x12xf16>, tensor<12xf16>)
// MERGE-NOT: hip.gemm
// MERGE-NOT: hip.mul
// MERGE: hip.multi_head_attention

// CHECK-LABEL: func.func @mlir_gemm_{{[0-9]+}}(
// CHECK-SAME: -> tensor<16x12xf16>
// CHECK-LABEL: func.func @mlir_extract_slice_extract_slice_extract_slice_multi_head_attention_0(
// CHECK-SAME: %[[X:[a-z0-9]+]]: tensor<16x12xf16>) -> tensor<2x8x4xf16>
// CHECK-NOT: hip.mul
// CHECK: hip.multi_head_attention
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.mul
// CHECK: %[[P:.*]] = hip.rocmlir(%{{.*}}) @mlir_gemm_
// CHECK-NOT: hip.rocmlir(%{{.*}}) @mlir_gemm_
// CHECK: hip.rocmlir(%{{.*}}) @mlir_extract_slice_extract_slice_extract_slice_multi_head_attention_0 ins(%[[P]] :

func.func @main_graph(%ctx: !hip.context, %x: tensor<16x4xf16>)
    -> tensor<2x8x4xf16> {
  %wq = hip.constant {value = dense<0.25> : tensor<4x4xf16>} : tensor<4x4xf16>
  %wk = hip.constant {value = dense<0.5> : tensor<4x4xf16>} : tensor<4x4xf16>
  %wv = hip.constant {value = dense<0.75> : tensor<4x4xf16>} : tensor<4x4xf16>
  %bq = hip.constant {value = dense<1.0> : tensor<4xf16>} : tensor<4xf16>
  %bk = hip.constant {value = dense<2.0> : tensor<4xf16>} : tensor<4xf16>
  %bv = hip.constant {value = dense<3.0> : tensor<4xf16>} : tensor<4xf16>
  %scale = hip.constant {value = dense<0.5> : tensor<f16>} : tensor<f16>
  %em0 = tensor.empty() : tensor<16x4xf16>
  %q0 = hip.gemm(%ctx) ins(%x, %wq, %bq : tensor<16x4xf16>, tensor<4x4xf16>,
      tensor<4xf16>) outs(%em0 : tensor<16x4xf16>) : tensor<16x4xf16>
  %es = tensor.empty() : tensor<16x4xf16>
  %qs = hip.mul(%ctx) ins(%q0, %scale : tensor<16x4xf16>, tensor<f16>)
      outs(%es : tensor<16x4xf16>) -> tensor<16x4xf16>
  %q = tensor.expand_shape %qs [[0, 1], [2]] output_shape [2, 8, 4]
      : tensor<16x4xf16> into tensor<2x8x4xf16>
  %em1 = tensor.empty() : tensor<16x4xf16>
  %k0 = hip.gemm(%ctx) ins(%x, %wk, %bk : tensor<16x4xf16>, tensor<4x4xf16>,
      tensor<4xf16>) outs(%em1 : tensor<16x4xf16>) : tensor<16x4xf16>
  %k = tensor.expand_shape %k0 [[0, 1], [2]] output_shape [2, 8, 4]
      : tensor<16x4xf16> into tensor<2x8x4xf16>
  %em2 = tensor.empty() : tensor<16x4xf16>
  %v0 = hip.gemm(%ctx) ins(%x, %wv, %bv : tensor<16x4xf16>, tensor<4x4xf16>,
      tensor<4xf16>) outs(%em2 : tensor<16x4xf16>) : tensor<16x4xf16>
  %v = tensor.expand_shape %v0 [[0, 1], [2]] output_shape [2, 8, 4]
      : tensor<16x4xf16> into tensor<2x8x4xf16>
  %e = tensor.empty() : tensor<2x8x4xf16>
  %a = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<2x8x4xf16>,
      tensor<2x8x4xf16>, tensor<2x8x4xf16>)
      outs(%e : tensor<2x8x4xf16>) {num_heads = 2 : i64} : tensor<2x8x4xf16>
  return %a : tensor<2x8x4xf16>
}

// -----

// The f32 block as an ONNX import gives it: each 3-D projection is a 2-D gemm
// and a reshape, the scale of Q reads the reshape, and the division of K by
// a constant is a multiply by its hip.reciprocal. Both fold into the merged
// weights and biases (Q: 0.25 * 0.5 and 1 * 0.5; K: 0.5 / 2 and 2 / 2), and
// the attention kernel holds no pointwise op.

// MERGE-LABEL: func.func @main_graph
// MERGE: %[[W:.*]] = hip.constant {value = dense<{{\[\[}}1.250000e-01, 1.250000e-01, 1.250000e-01, 1.250000e-01, 2.500000e-01, 2.500000e-01, 2.500000e-01, 2.500000e-01, 7.500000e-01,
// MERGE-SAME: tensor<4x12xf32>
// MERGE: %[[B:.*]] = hip.constant {value = dense<[5.000000e-01, 5.000000e-01, 5.000000e-01, 5.000000e-01, 1.000000e+00, 1.000000e+00, 1.000000e+00, 1.000000e+00, 3.000000e+00, 3.000000e+00, 3.000000e+00, 3.000000e+00]> : tensor<12xf32>}
// MERGE: hip.gemm(%{{.*}}) ins(%{{.*}}, %[[W]], %[[B]] : tensor<16x4xf32>, tensor<4x12xf32>, tensor<12xf32>)
// MERGE-NOT: hip.gemm
// MERGE-NOT: hip.reciprocal
// MERGE-NOT: hip.mul(
// MERGE: hip.multi_head_attention

// CHECK-LABEL: func.func @mlir_gemm_{{[0-9]+}}(
// CHECK-SAME: -> tensor<16x12xf32>
// CHECK-LABEL: func.func @mlir_extract_slice_extract_slice_extract_slice_multi_head_attention_0(
// CHECK-SAME: %{{[a-z0-9]+}}: tensor<16x12xf32>) -> tensor<2x8x4xf32>
// CHECK-NOT: hip.mul(
// CHECK-NOT: hip.reciprocal
// CHECK: hip.multi_head_attention
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.reciprocal
// CHECK-NOT: hip.mul(
// CHECK: %[[P:.*]] = hip.rocmlir(%{{.*}}) @mlir_gemm_
// CHECK-NOT: hip.rocmlir(%{{.*}}) @mlir_gemm_
// CHECK: hip.rocmlir(%{{.*}}) @mlir_extract_slice_extract_slice_extract_slice_multi_head_attention_0 ins(%[[P]] :

func.func @main_graph(%ctx: !hip.context, %x: tensor<2x8x4xf32>)
    -> tensor<2x8x4xf32> {
  %wq = hip.constant {value = dense<0.25> : tensor<4x4xf32>} : tensor<4x4xf32>
  %wk = hip.constant {value = dense<0.5> : tensor<4x4xf32>} : tensor<4x4xf32>
  %wv = hip.constant {value = dense<0.75> : tensor<4x4xf32>} : tensor<4x4xf32>
  %bq = hip.constant {value = dense<1.0> : tensor<4xf32>} : tensor<4xf32>
  %bk = hip.constant {value = dense<2.0> : tensor<4xf32>} : tensor<4xf32>
  %bv = hip.constant {value = dense<3.0> : tensor<4xf32>} : tensor<4xf32>
  %scale = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %divisor = hip.constant {value = dense<2.0> : tensor<f32>} : tensor<f32>
  %xq = tensor.collapse_shape %x [[0, 1], [2]] : tensor<2x8x4xf32> into tensor<16x4xf32>
  %em0 = tensor.empty() : tensor<16x4xf32>
  %q0 = hip.gemm(%ctx) ins(%xq, %wq, %bq : tensor<16x4xf32>, tensor<4x4xf32>,
      tensor<4xf32>) outs(%em0 : tensor<16x4xf32>) : tensor<16x4xf32>
  %q1 = tensor.expand_shape %q0 [[0, 1], [2]] output_shape [2, 8, 4]
      : tensor<16x4xf32> into tensor<2x8x4xf32>
  %es = tensor.empty() : tensor<2x8x4xf32>
  %q = hip.mul(%ctx) ins(%q1, %scale : tensor<2x8x4xf32>, tensor<f32>)
      outs(%es : tensor<2x8x4xf32>) -> tensor<2x8x4xf32>
  %xk = tensor.collapse_shape %x [[0, 1], [2]] : tensor<2x8x4xf32> into tensor<16x4xf32>
  %em1 = tensor.empty() : tensor<16x4xf32>
  %k0 = hip.gemm(%ctx) ins(%xk, %wk, %bk : tensor<16x4xf32>, tensor<4x4xf32>,
      tensor<4xf32>) outs(%em1 : tensor<16x4xf32>) : tensor<16x4xf32>
  %k1 = tensor.expand_shape %k0 [[0, 1], [2]] output_shape [2, 8, 4]
      : tensor<16x4xf32> into tensor<2x8x4xf32>
  %er = tensor.empty() : tensor<f32>
  %r = hip.reciprocal(%ctx) ins(%divisor : tensor<f32>) outs(%er : tensor<f32>)
      : tensor<f32>
  %ed = tensor.empty() : tensor<2x8x4xf32>
  %k = hip.mul(%ctx) ins(%k1, %r : tensor<2x8x4xf32>, tensor<f32>)
      outs(%ed : tensor<2x8x4xf32>) -> tensor<2x8x4xf32>
  %xv = tensor.collapse_shape %x [[0, 1], [2]] : tensor<2x8x4xf32> into tensor<16x4xf32>
  %em2 = tensor.empty() : tensor<16x4xf32>
  %v0 = hip.gemm(%ctx) ins(%xv, %wv, %bv : tensor<16x4xf32>, tensor<4x4xf32>,
      tensor<4xf32>) outs(%em2 : tensor<16x4xf32>) : tensor<16x4xf32>
  %v = tensor.expand_shape %v0 [[0, 1], [2]] output_shape [2, 8, 4]
      : tensor<16x4xf32> into tensor<2x8x4xf32>
  %e = tensor.empty() : tensor<2x8x4xf32>
  %a = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<2x8x4xf32>,
      tensor<2x8x4xf32>, tensor<2x8x4xf32>)
      outs(%e : tensor<2x8x4xf32>) {num_heads = 2 : i64} : tensor<2x8x4xf32>
  return %a : tensor<2x8x4xf32>
}

// -----

// The same projections in front of an attention that arrives as separate
// ops. The attention kernel reads the slices, and the views that split the
// heads, of the merged result.

// MERGE-LABEL: func.func @main_graph
// MERGE: %[[M:.*]] = hip.gemm(%{{.*}}) ins(%{{.*}} : tensor<16x4xf16>, tensor<4x12xf16>, tensor<12xf16>)
// MERGE-NOT: hip.gemm
// MERGE: tensor.extract_slice %[[M]][0, 0] [16, 4] [1, 1]
// MERGE: tensor.extract_slice %[[M]][0, 4] [16, 4] [1, 1]
// MERGE: tensor.extract_slice %[[M]][0, 8] [16, 4] [1, 1]
// MERGE: hip.rocmlir_attention

// CHECK-LABEL: func.func @mlir_gemm_{{[0-9]+}}(
// CHECK-SAME: -> tensor<16x12xf16>
// CHECK-LABEL: func.func @mlir_extract_slice_extract_slice_extract_slice_transpose_transpose_transpose_attention_0(
// CHECK-SAME: %[[X:[a-z0-9]+]]: tensor<16x12xf16>) -> tensor<2x2x8x2xf16>
// CHECK-DAG: tensor.extract_slice %[[X]][0, 0] [16, 4] [1, 1]
// CHECK-DAG: tensor.extract_slice %[[X]][0, 4] [16, 4] [1, 1]
// CHECK-DAG: tensor.extract_slice %[[X]][0, 8] [16, 4] [1, 1]
// CHECK: hip.rocmlir_attention
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: hip.transpose
// CHECK: %[[P:.*]] = hip.rocmlir(%{{.*}}) @mlir_gemm_
// CHECK-NOT: hip.rocmlir(%{{.*}}) @mlir_gemm_
// CHECK: hip.rocmlir(%{{.*}}) @mlir_extract_slice_extract_slice_extract_slice_transpose_transpose_transpose_attention_0 ins(%[[P]] :

func.func @main_graph(%ctx: !hip.context, %x: tensor<16x4xf16>)
    -> tensor<2x2x8x2xf16> {
  %wq = hip.constant {value = dense<0.25> : tensor<4x4xf16>} : tensor<4x4xf16>
  %wk = hip.constant {value = dense<0.5> : tensor<4x4xf16>} : tensor<4x4xf16>
  %wv = hip.constant {value = dense<0.75> : tensor<4x4xf16>} : tensor<4x4xf16>
  %bq = hip.constant {value = dense<1.0> : tensor<4xf16>} : tensor<4xf16>
  %bk = hip.constant {value = dense<2.0> : tensor<4xf16>} : tensor<4xf16>
  %bv = hip.constant {value = dense<3.0> : tensor<4xf16>} : tensor<4xf16>
  %em0 = tensor.empty() : tensor<16x4xf16>
  %q0 = hip.gemm(%ctx) ins(%x, %wq, %bq : tensor<16x4xf16>, tensor<4x4xf16>,
      tensor<4xf16>) outs(%em0 : tensor<16x4xf16>) : tensor<16x4xf16>
  %q1 = tensor.expand_shape %q0 [[0, 1], [2, 3]] output_shape [2, 8, 2, 2]
      : tensor<16x4xf16> into tensor<2x8x2x2xf16>
  %et0 = tensor.empty() : tensor<2x2x8x2xf16>
  %q = hip.transpose(%ctx) ins(%q1 : tensor<2x8x2x2xf16>)
      outs(%et0 : tensor<2x2x8x2xf16>) {perm = [0, 2, 1, 3]} : tensor<2x2x8x2xf16>
  %em1 = tensor.empty() : tensor<16x4xf16>
  %k0 = hip.gemm(%ctx) ins(%x, %wk, %bk : tensor<16x4xf16>, tensor<4x4xf16>,
      tensor<4xf16>) outs(%em1 : tensor<16x4xf16>) : tensor<16x4xf16>
  %k1 = tensor.expand_shape %k0 [[0, 1], [2, 3]] output_shape [2, 8, 2, 2]
      : tensor<16x4xf16> into tensor<2x8x2x2xf16>
  %et1 = tensor.empty() : tensor<2x2x2x8xf16>
  %k = hip.transpose(%ctx) ins(%k1 : tensor<2x8x2x2xf16>)
      outs(%et1 : tensor<2x2x2x8xf16>) {perm = [0, 2, 3, 1]} : tensor<2x2x2x8xf16>
  %em2 = tensor.empty() : tensor<16x4xf16>
  %v0 = hip.gemm(%ctx) ins(%x, %wv, %bv : tensor<16x4xf16>, tensor<4x4xf16>,
      tensor<4xf16>) outs(%em2 : tensor<16x4xf16>) : tensor<16x4xf16>
  %v1 = tensor.expand_shape %v0 [[0, 1], [2, 3]] output_shape [2, 8, 2, 2]
      : tensor<16x4xf16> into tensor<2x8x2x2xf16>
  %et2 = tensor.empty() : tensor<2x2x8x2xf16>
  %v = hip.transpose(%ctx) ins(%v1 : tensor<2x8x2x2xf16>)
      outs(%et2 : tensor<2x2x8x2xf16>) {perm = [0, 2, 1, 3]} : tensor<2x2x8x2xf16>
  %e1 = tensor.empty() : tensor<2x2x8x8xf16>
  %s = hip.matmul(%ctx) ins(%q, %k : tensor<2x2x8x2xf16>, tensor<2x2x2x8xf16>)
      outs(%e1 : tensor<2x2x8x8xf16>) : tensor<2x2x8x8xf16>
  %c = hip.constant {value = dense<0.5> : tensor<f16>} : tensor<f16>
  %e2 = tensor.empty() : tensor<2x2x8x8xf16>
  %m = hip.mul(%ctx) ins(%s, %c : tensor<2x2x8x8xf16>, tensor<f16>)
      outs(%e2 : tensor<2x2x8x8xf16>) -> tensor<2x2x8x8xf16>
  %e3 = tensor.empty() : tensor<2x2x8x8xf16>
  %p = hip.miopen.softmax(%ctx) ins(%m : tensor<2x2x8x8xf16>)
      outs(%e3 : tensor<2x2x8x8xf16>) -> tensor<2x2x8x8xf16>
  %e4 = tensor.empty() : tensor<2x2x8x2xf16>
  %r = hip.matmul(%ctx) ins(%p, %v : tensor<2x2x8x8xf16>, tensor<2x2x8x2xf16>)
      outs(%e4 : tensor<2x2x8x2xf16>) : tensor<2x2x8x2xf16>
  return %r : tensor<2x2x8x2xf16>
}

// -----

// Q, K and V as constant-index gathers of one packed tensor. Each gather
// becomes a slice that the attention kernel reads in place: no gather and no
// copy is left in main_graph.

// MERGE-LABEL: func.func @main_graph
// MERGE: hip.gather

// CHECK-LABEL: func.func @mlir_extract_slice_extract_slice_transpose_extract_slice_attention_0(
// CHECK-SAME: %[[X:[a-z0-9]+]]: tensor<3x2x2x8x2xf16>) -> tensor<2x2x8x2xf16>
// CHECK-DAG: tensor.extract_slice %[[X]][0, 0, 0, 0, 0] [1, 2, 2, 8, 2] [1, 1, 1, 1, 1]
// CHECK-DAG: tensor.extract_slice %[[X]][1, 0, 0, 0, 0] [1, 2, 2, 8, 2] [1, 1, 1, 1, 1]
// CHECK-DAG: tensor.extract_slice %[[X]][2, 0, 0, 0, 0] [1, 2, 2, 8, 2] [1, 1, 1, 1, 1]
// CHECK: hip.rocmlir_attention
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.gather
// CHECK-NOT: tensor.extract_slice
// CHECK: hip.rocmlir(%{{.*}}) @mlir_extract_slice_extract_slice_transpose_extract_slice_attention_0 ins(%{{.*}} : tensor<3x2x2x8x2xf16>)

func.func @main_graph(%ctx: !hip.context, %x: tensor<3x2x2x8x2xf16>)
    -> tensor<2x2x8x2xf16> {
  %i0 = hip.constant {value = dense<0> : tensor<i64>} : tensor<i64>
  %i1 = hip.constant {value = dense<1> : tensor<i64>} : tensor<i64>
  %i2 = hip.constant {value = dense<2> : tensor<i64>} : tensor<i64>
  %eg0 = tensor.empty() : tensor<2x2x8x2xf16>
  %q = hip.gather(%ctx) ins(%x, %i0 : tensor<3x2x2x8x2xf16>, tensor<i64>)
      outs(%eg0 : tensor<2x2x8x2xf16>) {axis = 0 : i64} : tensor<2x2x8x2xf16>
  %eg1 = tensor.empty() : tensor<2x2x8x2xf16>
  %k0 = hip.gather(%ctx) ins(%x, %i1 : tensor<3x2x2x8x2xf16>, tensor<i64>)
      outs(%eg1 : tensor<2x2x8x2xf16>) {axis = 0 : i64} : tensor<2x2x8x2xf16>
  %et1 = tensor.empty() : tensor<2x2x2x8xf16>
  %k = hip.transpose(%ctx) ins(%k0 : tensor<2x2x8x2xf16>)
      outs(%et1 : tensor<2x2x2x8xf16>) {perm = [0, 1, 3, 2]} : tensor<2x2x2x8xf16>
  %eg2 = tensor.empty() : tensor<2x2x8x2xf16>
  %v = hip.gather(%ctx) ins(%x, %i2 : tensor<3x2x2x8x2xf16>, tensor<i64>)
      outs(%eg2 : tensor<2x2x8x2xf16>) {axis = 0 : i64} : tensor<2x2x8x2xf16>
  %e1 = tensor.empty() : tensor<2x2x8x8xf16>
  %s = hip.matmul(%ctx) ins(%q, %k : tensor<2x2x8x2xf16>, tensor<2x2x2x8xf16>)
      outs(%e1 : tensor<2x2x8x8xf16>) : tensor<2x2x8x8xf16>
  %c = hip.constant {value = dense<0.5> : tensor<f16>} : tensor<f16>
  %e2 = tensor.empty() : tensor<2x2x8x8xf16>
  %m = hip.mul(%ctx) ins(%s, %c : tensor<2x2x8x8xf16>, tensor<f16>)
      outs(%e2 : tensor<2x2x8x8xf16>) -> tensor<2x2x8x8xf16>
  %e3 = tensor.empty() : tensor<2x2x8x8xf16>
  %p = hip.miopen.softmax(%ctx) ins(%m : tensor<2x2x8x8xf16>)
      outs(%e3 : tensor<2x2x8x8xf16>) -> tensor<2x2x8x8xf16>
  %e4 = tensor.empty() : tensor<2x2x8x2xf16>
  %r = hip.matmul(%ctx) ins(%p, %v : tensor<2x2x8x8xf16>, tensor<2x2x8x2xf16>)
      outs(%e4 : tensor<2x2x8x2xf16>) : tensor<2x2x8x2xf16>
  return %r : tensor<2x2x8x2xf16>
}

// -----

// A pointwise op behind a crop of the attention result moves onto the
// result, into the epilogue of the attention kernel; the crop stays outside.

// MERGE-LABEL: func.func @main_graph
// MERGE: hip.multi_head_attention
// MERGE-SAME: hip.rocmlir_anchor

// CHECK-LABEL: func.func @mlir_multi_head_attention_sigmoid_0(
// CHECK: %[[A:.*]] = hip.multi_head_attention(
// CHECK: %[[S:.*]] = hip.sigmoid(%{{.*}}) ins(%[[A]] : tensor<2x8x32xf16>)
// CHECK: return %[[S]]
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.sigmoid
// CHECK: %[[D:.*]] = hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_sigmoid_0
// CHECK: %[[R:.*]] = tensor.extract_slice %[[D]][0, 1, 0] [2, 7, 32] [1, 1, 1]
// CHECK: return %[[R]]

func.func @main_graph(%ctx: !hip.context, %q: tensor<2x8x32xf16>,
      %k: tensor<2x8x32xf16>, %v: tensor<2x8x32xf16>) -> tensor<2x7x32xf16> {
  %e = tensor.empty() : tensor<2x8x32xf16>
  %a = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<2x8x32xf16>,
      tensor<2x8x32xf16>, tensor<2x8x32xf16>)
      outs(%e : tensor<2x8x32xf16>) {num_heads = 4 : i64} : tensor<2x8x32xf16>
  %s = tensor.extract_slice %a[0, 1, 0] [2, 7, 32] [1, 1, 1]
      : tensor<2x8x32xf16> to tensor<2x7x32xf16>
  %er = tensor.empty() : tensor<2x7x32xf16>
  %r = hip.sigmoid(%ctx) ins(%s : tensor<2x7x32xf16>)
      outs(%er : tensor<2x7x32xf16>) : tensor<2x7x32xf16>
  return %r : tensor<2x7x32xf16>
}

// -----

// Must not merge: the operation has a key padding mask of lengths and
// offsets, which no attention kernel takes. It stays a HIP op, which would
// copy each slice, so the three projections stay.

// MERGE-LABEL: func.func @main_graph
// MERGE-NOT: tensor.extract_slice
// MERGE: hip.matmul
// MERGE: hip.matmul
// MERGE: hip.matmul
// MERGE: hip.multi_head_attention
// MERGE-NOT: hip.rocmlir_anchor

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: tensor.extract_slice
// CHECK: %[[Q:.*]] = hip.rocmlir(%{{.*}}) @mlir_matmul_
// CHECK: %[[K:.*]] = hip.rocmlir(%{{.*}}) @mlir_matmul_
// CHECK: %[[V:.*]] = hip.rocmlir(%{{.*}}) @mlir_matmul_
// CHECK: hip.multi_head_attention(%{{.*}}) ins(%[[Q]], %[[K]], %[[V]],

func.func @main_graph(%ctx: !hip.context, %x: tensor<2x8x4xf16>,
      %bias: tensor<12xf16>, %len: tensor<8xi32>) -> tensor<2x8x4xf16> {
  %wq = hip.constant {value = dense<0.25> : tensor<4x4xf16>} : tensor<4x4xf16>
  %wk = hip.constant {value = dense<0.5> : tensor<4x4xf16>} : tensor<4x4xf16>
  %wv = hip.constant {value = dense<0.75> : tensor<4x4xf16>} : tensor<4x4xf16>
  %em0 = tensor.empty() : tensor<2x8x4xf16>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<2x8x4xf16>, tensor<4x4xf16>)
      outs(%em0 : tensor<2x8x4xf16>) : tensor<2x8x4xf16>
  %em1 = tensor.empty() : tensor<2x8x4xf16>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<2x8x4xf16>, tensor<4x4xf16>)
      outs(%em1 : tensor<2x8x4xf16>) : tensor<2x8x4xf16>
  %em2 = tensor.empty() : tensor<2x8x4xf16>
  %v = hip.matmul(%ctx) ins(%x, %wv : tensor<2x8x4xf16>, tensor<4x4xf16>)
      outs(%em2 : tensor<2x8x4xf16>) : tensor<2x8x4xf16>
  %e = tensor.empty() : tensor<2x8x4xf16>
  %a = hip.multi_head_attention(%ctx) ins(%q, %k, %v, %bias, %len
      : tensor<2x8x4xf16>, tensor<2x8x4xf16>, tensor<2x8x4xf16>,
      tensor<12xf16>, tensor<8xi32>)
      outs(%e : tensor<2x8x4xf16>) {num_heads = 2 : i64,
      mask_filter_value = -3.40282347E+38 : f32} : tensor<2x8x4xf16>
  return %a : tensor<2x8x4xf16>
}

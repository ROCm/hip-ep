// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// An f16 prefill that the prefill threshold splits is meant to end as one
// rocMLIR attention kernel, so the scores stay on chip. They stay in f32
// because the split casts them to f32 right after the first matmul, which
// rocMLIR folds against its narrowing of the accumulator. This runs the
// split and then the fusion with an f16-accelerated target, and checks that
// one dispatch is left: no host softmax and no runtime MHA op, so a change to
// the split or to view fusion cannot leave f16 scores materialized.

// RUN: hip-mlir-opt --split-input-file \
// RUN:   --hip-decompose-multi-head-attention=prefill-min-scores=16 \
// RUN:   --hip-fuse-rocmlir-elementwise \
// RUN:   --hip-fuse-rocmlir-anchor="gemm-gemm-accel-types=f16" %s \
// RUN:   | FileCheck %s --check-prefixes=CHECK,MERGED
// RUN: hip-mlir-opt --split-input-file \
// RUN:   --hip-decompose-multi-head-attention=prefill-min-scores=16 \
// RUN:   --hip-fuse-rocmlir-elementwise \
// RUN:   --hip-fuse-rocmlir-anchor="gemm-gemm-accel-types=f16 attention=false" %s \
// RUN:   | FileCheck %s --check-prefixes=CHECK,UNMERGED

// 4 queries by 4 keys, 2 heads of dim 8: 16 scores per head, which the
// threshold splits. With the attention merge on, the two matmuls and the
// softmax become one kernel and one dispatch. With it off, the softmax stays
// on the host between two kernels, which is why the EP then keeps f16 on the
// runtime kernel.
// The merged kernel holds the softmax between its two matmuls. The first
// matmul's only reader is the cast to f32, and the scale and the softmax run
// in f32: rocMLIR then folds its own narrowing of the accumulator against that
// cast, so the scores never pass through f16.
// MERGED: func.func @mlir_{{.*}}softmax{{.*}}attributes {rock.kernel}
// MERGED: %[[QK:.+]] = hip.matmul({{.*}}) ins({{.*}}) outs({{.*}}) : tensor<1x2x4x4xf16>
// MERGED-NOT: hip.mul
// MERGED: hip.cast({{.*}}) ins(%[[QK]] : tensor<1x2x4x4xf16>) {{.*}} {to = 1 : i64} : tensor<1x2x4x4xf32>
// MERGED: hip.mul({{.*}}tensor<1x2x4x4xf32>, tensor<f32>)
// MERGED: hip.miopen.softmax({{.*}}tensor<1x2x4x4xf32>
// MERGED: hip.cast({{.*}}tensor<1x2x4x4xf32>) {{.*}} {to = 10 : i64} : tensor<1x2x4x4xf16>
// MERGED: hip.matmul
// CHECK-LABEL: func.func @main_graph
// MERGED-NOT: hip.multi_head_attention
// MERGED-NOT: hip.miopen.softmax
// MERGED: hip.rocmlir
// MERGED-NOT: hip.rocmlir
// MERGED: return
// UNMERGED-NOT: hip.multi_head_attention
// UNMERGED: hip.rocmlir
// UNMERGED: hip.miopen.softmax
// UNMERGED: hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x4x16xf16>,
                      %k: tensor<1x4x16xf16>, %v: tensor<1x4x16xf16>)
    -> tensor<1x4x16xf16> {
  %empty = tensor.empty() : tensor<1x4x16xf16>
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x4x16xf16>,
      tensor<1x4x16xf16>, tensor<1x4x16xf16>)
      outs(%empty : tensor<1x4x16xf16>)
      {num_heads = 2 : i64, scale = 5.000000e-01 : f32} : tensor<1x4x16xf16>
  return %r : tensor<1x4x16xf16>
}

// -----

// With a projection bias and key lengths, the bias adds ride into the merged
// kernel as pre-ops of Q, K, and V and the additive mask as an extra input of
// the scores epilogue, added in f32 after the cast of the scores. The mask
// itself is one small elementwise kernel.
// MERGED: func.func @mlir_{{.*}}matmul_cast_mul_add_miopen.softmax{{.*}}attributes {rock.kernel}
// MERGED: func.func @mlir_less_where{{.*}}rock.elementwise
// CHECK-LABEL: func.func @main_graph({{.*}}tensor<48xf16>, {{.*}}tensor<1xi32>)
// MERGED-NOT: hip.multi_head_attention
// MERGED-NOT: hip.miopen.softmax
// MERGED: hip.rocmlir{{.*}}@mlir_less_where
// MERGED-NOT: hip.miopen.softmax
// MERGED: hip.rocmlir{{.*}}softmax
// MERGED-NOT: hip.rocmlir
// MERGED: return
// UNMERGED-NOT: hip.multi_head_attention
// UNMERGED: hip.miopen.softmax
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x4x16xf16>,
                      %k: tensor<1x4x16xf16>, %v: tensor<1x4x16xf16>,
                      %bias: tensor<48xf16>, %lengths: tensor<1xi32>)
    -> tensor<1x4x16xf16> {
  %empty = tensor.empty() : tensor<1x4x16xf16>
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v, %bias, %lengths :
      tensor<1x4x16xf16>, tensor<1x4x16xf16>, tensor<1x4x16xf16>,
      tensor<48xf16>, tensor<1xi32>)
      outs(%empty : tensor<1x4x16xf16>)
      {num_heads = 2 : i64, mask_filter_value = -1.000000e+04 : f32,
       scale = 5.000000e-01 : f32} : tensor<1x4x16xf16>
  return %r : tensor<1x4x16xf16>
}

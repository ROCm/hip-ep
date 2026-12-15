// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --split-input-file --hip-decompose-multi-head-attention %s \
// RUN:   | FileCheck %s --check-prefixes=CHECK,DECOMPOSE
// RUN: hip-mlir-opt --split-input-file --hip-decompose-multi-head-attention \
// RUN:   --hip-fuse-rocmlir-elementwise --hip-fuse-rocmlir-anchor %s \
// RUN:   | hip-mlir-opt --split-input-file \
// RUN:   | FileCheck %s --check-prefixes=CHECK,FUSE

// f16 prefill, head dim 8. Padded head dim is 16, so the runtime may run this
// as flash attention on wave32. The pass cannot see the device and leaves it.
// CHECK-LABEL: func.func @main_graph
// CHECK: hip.multi_head_attention
// DECOMPOSE-NOT: hip.matmul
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

// Decode is not the flash prefill path, so f16 query sequence 1 still splits
// and each matmul is outlined around the softmax. hip-fuse-rocmlir-anchor
// only outlines func.func @main_graph, so this case uses that name.
// The f16 scores are cast to f32 directly after the first matmul, with no f16
// op in between, and the scale and the softmax run in f32. Inside a merged
// rock.attention that cast meets rocMLIR's narrowing of the f32 accumulator
// to the matmul's f16 result, and its fast-math pass folds the pair, so the
// scores reach the softmax in f32. An f16 op before the cast would keep the
// narrowing, and a large dot product would overflow to infinity.
// CHECK-LABEL: func.func @main_graph({{.*}}tensor<1x1x16xf16>, {{.*}}tensor<1x4x16xf16>
// DECOMPOSE-NOT: hip.multi_head_attention
// DECOMPOSE: %[[QK:.+]] = hip.matmul({{.*}}) ins({{.*}}) outs({{.*}}) : tensor<1x2x1x4xf16>
// DECOMPOSE-NEXT: %[[WE:.+]] = tensor.empty() : tensor<1x2x1x4xf32>
// DECOMPOSE-NEXT: %[[W:.+]] = hip.cast({{.*}}) ins(%[[QK]] : tensor<1x2x1x4xf16>) outs(%[[WE]] : tensor<1x2x1x4xf32>) {to = 1 : i64}
// DECOMPOSE-NEXT: %[[SC:.+]] = hip.constant {value = dense<5.000000e-01> : tensor<f32>}
// DECOMPOSE-NEXT: tensor.empty() : tensor<1x2x1x4xf32>
// DECOMPOSE-NEXT: %[[M:.+]] = hip.mul({{.*}}) ins(%[[W]], %[[SC]] : tensor<1x2x1x4xf32>, tensor<f32>)
// DECOMPOSE-NEXT: tensor.empty() : tensor<1x2x1x4xf32>
// DECOMPOSE-NEXT: %[[P:.+]] = hip.miopen.softmax({{.*}}) ins(%[[M]] : tensor<1x2x1x4xf32>)
// DECOMPOSE-NEXT: tensor.empty() : tensor<1x2x1x4xf16>
// DECOMPOSE-NEXT: %[[PH:.+]] = hip.cast({{.*}}) ins(%[[P]] : tensor<1x2x1x4xf32>) {{.*}} {to = 10 : i64}
// DECOMPOSE: hip.matmul({{.*}}) ins(%[[PH]], {{.*}}) outs({{.*}}) : tensor<1x2x1x8xf16>
// FUSE: hip.rocmlir
// FUSE: hip.miopen.softmax
// FUSE: hip.rocmlir
// FUSE-NOT: hip.multi_head_attention
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x1x16xf16>,
                  %k: tensor<1x4x16xf16>, %v: tensor<1x4x16xf16>)
    -> tensor<1x1x16xf16> {
  %empty = tensor.empty() : tensor<1x1x16xf16>
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x1x16xf16>,
      tensor<1x4x16xf16>, tensor<1x4x16xf16>)
      outs(%empty : tensor<1x1x16xf16>)
      {num_heads = 2 : i64, scale = 5.000000e-01 : f32,
       mask_filter_value = -3.40282347e+38 : f32} : tensor<1x1x16xf16>
  return %r : tensor<1x1x16xf16>
}

// -----

// Cross attention with query sequence 1. A longer query would be f16 prefill
// and would stay on the runtime op; decode still builds the [1, heads, 1, 6]
// score tensor. Named main_graph: f16 splits only there, where the fusion runs.
// CHECK-LABEL: func.func @main_graph({{.*}}tensor<1x6x16xf16>
// DECOMPOSE-NOT: hip.multi_head_attention
// DECOMPOSE: tensor<1x2x1x6xf16>
// DECOMPOSE: hip.miopen.softmax{{.*}}tensor<1x2x1x6xf32>
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x1x16xf16>,
                      %k: tensor<1x6x16xf16>, %v: tensor<1x6x16xf16>)
    -> tensor<1x1x16xf16> {
  %empty = tensor.empty() : tensor<1x1x16xf16>
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x1x16xf16>,
      tensor<1x6x16xf16>, tensor<1x6x16xf16>)
      outs(%empty : tensor<1x1x16xf16>)
      {num_heads = 2 : i64, scale = 5.000000e-01 : f32} : tensor<1x1x16xf16>
  return %r : tensor<1x1x16xf16>
}

// -----

// A scale of 0 means 1/sqrt(head_dim). Head dim 16 gives 0.25, an f32
// constant. Query sequence 1 so the f16 prefill gate does not keep the op.
// CHECK-LABEL: func.func @main_graph({{.*}}tensor<1x1x16xf16>, {{.*}}tensor<1x1x16xf16>, {{.*}}tensor<1x1x16xf16>)
// DECOMPOSE: dense<2.500000e-01> : tensor<f32>
// DECOMPOSE: hip.miopen.softmax
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x1x16xf16>,
                      %k: tensor<1x1x16xf16>, %v: tensor<1x1x16xf16>)
    -> tensor<1x1x16xf16> {
  %empty = tensor.empty() : tensor<1x1x16xf16>
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x1x16xf16>,
      tensor<1x1x16xf16>, tensor<1x1x16xf16>)
      outs(%empty : tensor<1x1x16xf16>)
      {num_heads = 1 : i64, scale = 0.000000e+00 : f32} : tensor<1x1x16xf16>
  return %r : tensor<1x1x16xf16>
}

// -----

// f32 is not the flash kernel, so a short prefill still splits. Named
// main_graph so hip-fuse-rocmlir-anchor outlines the two matmuls.
// CHECK-LABEL: func.func @main_graph({{.*}}tensor<1x4x16xf32>
// DECOMPOSE-NOT: hip.multi_head_attention
// DECOMPOSE: hip.matmul
// DECOMPOSE: hip.mul
// DECOMPOSE: hip.miopen.softmax
// DECOMPOSE: hip.matmul
// FUSE: hip.rocmlir
// FUSE: hip.miopen.softmax
// FUSE: hip.rocmlir
// FUSE-NOT: hip.multi_head_attention
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x4x16xf32>,
               %k: tensor<1x4x16xf32>, %v: tensor<1x4x16xf32>)
    -> tensor<1x4x16xf32> {
  %empty = tensor.empty() : tensor<1x4x16xf32>
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x4x16xf32>,
      tensor<1x4x16xf32>, tensor<1x4x16xf32>)
      outs(%empty : tensor<1x4x16xf32>)
      {num_heads = 2 : i64, scale = 5.000000e-01 : f32} : tensor<1x4x16xf32>
  return %r : tensor<1x4x16xf32>
}

// -----

// An f16 head dim of 272 is above the attention merge limit (256). An unmerged
// f16 split would write f16 scores to memory, so it stays on the runtime
// kernel, which keeps f32 scores.
// CHECK-LABEL: func.func @main_graph({{.*}}tensor<1x2x272xf16>
// CHECK: hip.multi_head_attention
// CHECK-NOT: hip.matmul
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x2x272xf16>,
                     %k: tensor<1x2x272xf16>, %v: tensor<1x2x272xf16>)
    -> tensor<1x2x272xf16> {
  %empty = tensor.empty() : tensor<1x2x272xf16>
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x2x272xf16>,
      tensor<1x2x272xf16>, tensor<1x2x272xf16>)
      outs(%empty : tensor<1x2x272xf16>)
      {num_heads = 1 : i64, scale = 5.000000e-01 : f32} : tensor<1x2x272xf16>
  return %r : tensor<1x2x272xf16>
}

// -----

// f32 always splits, since the runtime MHA kernel is f16-only, so a head dim
// of 272 still splits.
// CHECK-LABEL: func.func @main_graph({{.*}}tensor<1x2x272xf32>
// DECOMPOSE-NOT: hip.multi_head_attention
// DECOMPOSE: hip.matmul
// DECOMPOSE: hip.miopen.softmax
// FUSE: hip.rocmlir
// FUSE-NOT: hip.multi_head_attention
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x2x272xf32>,
                     %k: tensor<1x2x272xf32>, %v: tensor<1x2x272xf32>)
    -> tensor<1x2x272xf32> {
  %empty = tensor.empty() : tensor<1x2x272xf32>
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x2x272xf32>,
      tensor<1x2x272xf32>, tensor<1x2x272xf32>)
      outs(%empty : tensor<1x2x272xf32>)
      {num_heads = 1 : i64, scale = 5.000000e-01 : f32} : tensor<1x2x272xf32>
  return %r : tensor<1x2x272xf32>
}

// -----

// The attention fusion only runs on the top level of main_graph, so f16 in any
// other function (an outlined If or Loop body) stays on the runtime kernel.
// CHECK-LABEL: func.func @outlined_decode
// CHECK: hip.multi_head_attention
// CHECK-NOT: hip.matmul
// CHECK: return
func.func @outlined_decode(%ctx: !hip.context, %q: tensor<1x1x16xf16>,
                           %k: tensor<1x4x16xf16>, %v: tensor<1x4x16xf16>)
    -> tensor<1x1x16xf16> {
  %empty = tensor.empty() : tensor<1x1x16xf16>
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x1x16xf16>,
      tensor<1x4x16xf16>, tensor<1x4x16xf16>)
      outs(%empty : tensor<1x1x16xf16>)
      {num_heads = 2 : i64, scale = 5.000000e-01 : f32} : tensor<1x1x16xf16>
  return %r : tensor<1x1x16xf16>
}

// -----

// The fusion processes only the entry block of main_graph, so an f16 op in a
// later block stays on the runtime kernel too.
// CHECK-LABEL: func.func @main_graph({{.*}}tensor<1x7x16xf16>
// CHECK: hip.multi_head_attention
// CHECK-NOT: hip.matmul
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x1x16xf16>,
                      %k: tensor<1x7x16xf16>, %v: tensor<1x7x16xf16>)
    -> tensor<1x1x16xf16> {
  cf.br ^bb1
^bb1:
  %empty = tensor.empty() : tensor<1x1x16xf16>
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x1x16xf16>,
      tensor<1x7x16xf16>, tensor<1x7x16xf16>)
      outs(%empty : tensor<1x1x16xf16>)
      {num_heads = 2 : i64, scale = 5.000000e-01 : f32} : tensor<1x1x16xf16>
  return %r : tensor<1x1x16xf16>
}

// -----

// f16 scores are scaled in f32, like the runtime kernel does, so no scale
// is rounded to f16. A scale that would round to zero in f16 splits and keeps
// its f32 value.
// CHECK-LABEL: func.func @main_graph({{.*}}tensor<1x3x16xf16>
// DECOMPOSE-NOT: hip.multi_head_attention
// DECOMPOSE: dense<9.99999993E-9> : tensor<f32>
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x1x16xf16>,
                      %k: tensor<1x3x16xf16>, %v: tensor<1x3x16xf16>)
    -> tensor<1x1x16xf16> {
  %empty = tensor.empty() : tensor<1x1x16xf16>
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x1x16xf16>,
      tensor<1x3x16xf16>, tensor<1x3x16xf16>)
      outs(%empty : tensor<1x1x16xf16>)
      {num_heads = 2 : i64, scale = 1.000000e-08 : f32} : tensor<1x1x16xf16>
  return %r : tensor<1x1x16xf16>
}

// -----

// The default scale for head dim 128, 1/sqrt(128), is not exact in f16; it
// splits with the f32 value.
// CHECK-LABEL: func.func @main_graph({{.*}}tensor<1x1x128xf16>
// DECOMPOSE-NOT: hip.multi_head_attention
// DECOMPOSE: dense<0.0883883461> : tensor<f32>
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x1x128xf16>,
                      %k: tensor<1x8x128xf16>, %v: tensor<1x8x128xf16>)
    -> tensor<1x1x128xf16> {
  %empty = tensor.empty() : tensor<1x1x128xf16>
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x1x128xf16>,
      tensor<1x8x128xf16>, tensor<1x8x128xf16>)
      outs(%empty : tensor<1x1x128xf16>)
      {num_heads = 1 : i64, scale = 0.000000e+00 : f32} : tensor<1x1x128xf16>
  return %r : tensor<1x1x128xf16>
}

// -----

// A normal scale that f16 would round (0.12506103515625 = 2^-3 * (1 + 2^-11)
// becomes 0.125 in f16) keeps its f32 value.
// CHECK-LABEL: func.func @main_graph({{.*}}tensor<1x9x16xf16>
// DECOMPOSE-NOT: hip.multi_head_attention
// DECOMPOSE: dense<0.125061035> : tensor<f32>
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x1x16xf16>,
                      %k: tensor<1x9x16xf16>, %v: tensor<1x9x16xf16>)
    -> tensor<1x1x16xf16> {
  %empty = tensor.empty() : tensor<1x1x16xf16>
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x1x16xf16>,
      tensor<1x9x16xf16>, tensor<1x9x16xf16>)
      outs(%empty : tensor<1x1x16xf16>)
      {num_heads = 2 : i64, scale = 0.12506103515625 : f32} : tensor<1x1x16xf16>
  return %r : tensor<1x1x16xf16>
}

// -----

// An f32 scale does not narrow, so even a subnormal one splits. Not named
// main_graph: f32 splits in any function.
// CHECK-LABEL: func.func @f32_subnormal_scale
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.matmul
func.func @f32_subnormal_scale(%ctx: !hip.context, %q: tensor<1x4x16xf32>,
                               %k: tensor<1x4x16xf32>, %v: tensor<1x4x16xf32>)
    -> tensor<1x4x16xf32> {
  %empty = tensor.empty() : tensor<1x4x16xf32>
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x4x16xf32>,
      tensor<1x4x16xf32>, tensor<1x4x16xf32>)
      outs(%empty : tensor<1x4x16xf32>)
      {num_heads = 2 : i64, scale = 1.000000e-40 : f32} : tensor<1x4x16xf32>
  return %r : tensor<1x4x16xf32>
}

// -----

// A scale above the f16 maximum (65504) stays finite in f32.
// CHECK-LABEL: func.func @main_graph({{.*}}tensor<1x5x16xf16>
// DECOMPOSE-NOT: hip.multi_head_attention
// DECOMPOSE: dense<1.000000e+05> : tensor<f32>
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x1x16xf16>,
                      %k: tensor<1x5x16xf16>, %v: tensor<1x5x16xf16>)
    -> tensor<1x1x16xf16> {
  %empty = tensor.empty() : tensor<1x1x16xf16>
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x1x16xf16>,
      tensor<1x5x16xf16>, tensor<1x5x16xf16>)
      outs(%empty : tensor<1x1x16xf16>)
      {num_heads = 2 : i64, scale = 1.000000e+05 : f32} : tensor<1x1x16xf16>
  return %r : tensor<1x1x16xf16>
}

// -----

// f64 has no HIP-to-TOSA matmul, so it stays on the runtime kernel.
// CHECK-LABEL: func.func @f64
// CHECK: hip.multi_head_attention
// CHECK-NOT: hip.matmul
// CHECK: return
func.func @f64(%ctx: !hip.context, %q: tensor<1x4x16xf64>,
               %k: tensor<1x4x16xf64>, %v: tensor<1x4x16xf64>)
    -> tensor<1x4x16xf64> {
  %empty = tensor.empty() : tensor<1x4x16xf64>
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x4x16xf64>,
      tensor<1x4x16xf64>, tensor<1x4x16xf64>)
      outs(%empty : tensor<1x4x16xf64>)
      {num_heads = 2 : i64, scale = 5.000000e-01 : f32} : tensor<1x4x16xf64>
  return %r : tensor<1x4x16xf64>
}

// -----

// Causal masking stays on the runtime kernel.
// CHECK-LABEL: func.func @causal
// CHECK: hip.multi_head_attention
func.func @causal(%ctx: !hip.context, %q: tensor<1x4x16xf16>,
                  %k: tensor<1x4x16xf16>, %v: tensor<1x4x16xf16>)
    -> tensor<1x4x16xf16> {
  %empty = tensor.empty() : tensor<1x4x16xf16>
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x4x16xf16>,
      tensor<1x4x16xf16>, tensor<1x4x16xf16>)
      outs(%empty : tensor<1x4x16xf16>)
      {num_heads = 2 : i64, scale = 5.000000e-01 : f32, unidirectional = 1 : i64}
      : tensor<1x4x16xf16>
  return %r : tensor<1x4x16xf16>
}

// -----

// A zero-size dimension has nothing to score: the split would build a softmax
// over no keys, which the runtime kernel does not do. f32 would otherwise
// split, so only the empty shape keeps the op.
// CHECK-LABEL: func.func @empty_keys
// CHECK: hip.multi_head_attention
// CHECK-NOT: hip.matmul
// CHECK: return
func.func @empty_keys(%ctx: !hip.context, %q: tensor<1x4x16xf32>,
                      %k: tensor<1x0x16xf32>, %v: tensor<1x0x16xf32>)
    -> tensor<1x4x16xf32> {
  %empty = tensor.empty() : tensor<1x4x16xf32>
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x4x16xf32>,
      tensor<1x0x16xf32>, tensor<1x0x16xf32>)
      outs(%empty : tensor<1x4x16xf32>)
      {num_heads = 2 : i64, scale = 5.000000e-01 : f32} : tensor<1x4x16xf32>
  return %r : tensor<1x4x16xf32>
}

// -----

// The projection bias adds to Q, K, and V before the head split, and 1-D key
// lengths become an additive mask on the scaled scores: keys at or past the
// length take the filter. f16 scores are cast to f32 after the first matmul,
// so the mask is built and added in f32, as the runtime kernel adds it.
// CHECK-LABEL: func.func @main_graph({{.*}}tensor<1x1x16xf16>, {{.*}}tensor<1x10x16xf16>
// DECOMPOSE-NOT: hip.multi_head_attention
// DECOMPOSE: tensor.extract_slice %{{.*}}[0] [16] [1]
// DECOMPOSE: hip.add
// DECOMPOSE: tensor.extract_slice %{{.*}}[16] [16] [1]
// DECOMPOSE: hip.add
// DECOMPOSE: tensor.extract_slice %{{.*}}[32] [16] [1]
// DECOMPOSE: hip.add
// DECOMPOSE: hip.matmul
// DECOMPOSE: hip.cast({{.*}}) {{.*}} {to = 1 : i64} : tensor<1x2x1x10xf32>
// DECOMPOSE: hip.mul
// DECOMPOSE: dense<-1.000000e+04> : tensor<f32>
// DECOMPOSE: tensor.expand_shape {{.*}} : tensor<1xi32> into tensor<1x1x1x1xi32>
// DECOMPOSE: dense<{{\[\[\[\[}}0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]]]> : tensor<1x1x1x10xi32>
// DECOMPOSE: hip.less
// DECOMPOSE: hip.where
// DECOMPOSE-SAME: tensor<1x1x1x10xf32>
// DECOMPOSE: hip.add
// DECOMPOSE-SAME: tensor<1x2x1x10xf32>
// DECOMPOSE: hip.miopen.softmax{{.*}}tensor<1x2x1x10xf32>
// DECOMPOSE: hip.cast({{.*}}) {{.*}} {to = 10 : i64} : tensor<1x2x1x10xf16>
// FUSE-NOT: hip.multi_head_attention
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x1x16xf16>,
                      %k: tensor<1x10x16xf16>, %v: tensor<1x10x16xf16>,
                      %bias: tensor<48xf16>, %lengths: tensor<1xi32>)
    -> tensor<1x1x16xf16> {
  %empty = tensor.empty() : tensor<1x1x16xf16>
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v, %bias, %lengths :
      tensor<1x1x16xf16>, tensor<1x10x16xf16>, tensor<1x10x16xf16>,
      tensor<48xf16>, tensor<1xi32>)
      outs(%empty : tensor<1x1x16xf16>)
      {num_heads = 2 : i64, mask_filter_value = -1.000000e+04 : f32,
       scale = 5.000000e-01 : f32} : tensor<1x1x16xf16>
  return %r : tensor<1x1x16xf16>
}

// -----

// The same for an empty batch.
// CHECK-LABEL: func.func @empty_batch
// CHECK: hip.multi_head_attention
// CHECK-NOT: hip.matmul
// CHECK: return
func.func @empty_batch(%ctx: !hip.context, %q: tensor<0x4x16xf32>,
                       %k: tensor<0x4x16xf32>, %v: tensor<0x4x16xf32>)
    -> tensor<0x4x16xf32> {
  %empty = tensor.empty() : tensor<0x4x16xf32>
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<0x4x16xf32>,
      tensor<0x4x16xf32>, tensor<0x4x16xf32>)
      outs(%empty : tensor<0x4x16xf32>)
      {num_heads = 2 : i64, scale = 5.000000e-01 : f32} : tensor<0x4x16xf32>
  return %r : tensor<0x4x16xf32>
}

// -----

// f32 would otherwise split, but the split never reads row_ids/col_ids, so an
// id mask would silently become unmasked attention. Keep the runtime kernel.
// CHECK-LABEL: func.func @id_mask
// CHECK: hip.multi_head_attention
// CHECK-NOT: hip.matmul
// CHECK: return
func.func @id_mask(%ctx: !hip.context, %q: tensor<1x4x16xf32>,
                   %k: tensor<1x4x16xf32>, %v: tensor<1x4x16xf32>,
                   %row_ids: tensor<4xi64>, %col_ids: tensor<4xi64>)
    -> tensor<1x4x16xf32> {
  %empty = tensor.empty() : tensor<1x4x16xf32>
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x4x16xf32>,
      tensor<1x4x16xf32>, tensor<1x4x16xf32>)
      ids(%row_ids, %col_ids : tensor<4xi64>, tensor<4xi64>)
      outs(%empty : tensor<1x4x16xf32>)
      {num_heads = 2 : i64, scale = 5.000000e-01 : f32} : tensor<1x4x16xf32>
  return %r : tensor<1x4x16xf32>
}

// -----

// A filter outside the f16 range, -FLT_MAX, is finite in f32, where the mask
// is added, so it splits with its f32 value like the runtime's fp32 addition.
// CHECK-LABEL: func.func @main_graph({{.*}}tensor<1x1x16xf16>, {{.*}}tensor<1x2x16xf16>, {{.*}}tensor<1x2x16xf16>, {{.*}}tensor<1x2xi32>
// DECOMPOSE-NOT: hip.multi_head_attention
// DECOMPOSE: dense<-3.40282347E+38> : tensor<f32>
// DECOMPOSE: hip.equal
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x1x16xf16>,
                      %k: tensor<1x2x16xf16>, %v: tensor<1x2x16xf16>,
                      %flags: tensor<1x2xi32>) -> tensor<1x1x16xf16> {
  %empty = tensor.empty() : tensor<1x1x16xf16>
  %r = "hip.multi_head_attention"(%ctx, %q, %k, %v, %flags, %empty) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 1 : i64, scale = 1.000000e+00 : f32,
      mask_filter_value = -3.40282347e+38 : f32
    } : (!hip.context, tensor<1x1x16xf16>, tensor<1x2x16xf16>,
         tensor<1x2x16xf16>, tensor<1x2xi32>, tensor<1x1x16xf16>)
      -> tensor<1x1x16xf16>
  return %r : tensor<1x1x16xf16>
}

// -----

// A finite filter that would round in f16 splits too and keeps its f32 value.
// CHECK-LABEL: func.func @main_graph({{.*}}tensor<1x1x16xf16>, {{.*}}tensor<1x3x16xf16>, {{.*}}tensor<1x3x16xf16>, {{.*}}tensor<1xi32>
// DECOMPOSE-NOT: hip.multi_head_attention
// DECOMPOSE: dense<-1.000100e+04> : tensor<f32>
// DECOMPOSE: hip.less
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x1x16xf16>,
                      %k: tensor<1x3x16xf16>, %v: tensor<1x3x16xf16>,
                      %lengths: tensor<1xi32>) -> tensor<1x1x16xf16> {
  %empty = tensor.empty() : tensor<1x1x16xf16>
  %r = "hip.multi_head_attention"(%ctx, %q, %k, %v, %lengths, %empty) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 1 : i64, scale = 1.000000e+00 : f32,
      mask_filter_value = -1.000100e+04 : f32
    } : (!hip.context, tensor<1x1x16xf16>, tensor<1x3x16xf16>,
         tensor<1x3x16xf16>, tensor<1xi32>, tensor<1x1x16xf16>)
      -> tensor<1x1x16xf16>
  return %r : tensor<1x1x16xf16>
}

// -----

// A [B, Sk] mask marks padded keys with 0; they take the filter value.
// CHECK-LABEL: func.func @main_graph({{.*}}tensor<1x1x16xf16>, {{.*}}tensor<1x11x16xf16>
// DECOMPOSE-NOT: hip.multi_head_attention
// DECOMPOSE: hip.mul
// DECOMPOSE: dense<-1.000000e+04> : tensor<f32>
// DECOMPOSE: tensor.expand_shape {{.*}} : tensor<1x11xi32> into tensor<1x1x1x11xi32>
// DECOMPOSE: hip.equal
// DECOMPOSE: hip.where
// DECOMPOSE: hip.add
// DECOMPOSE: hip.miopen.softmax
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x1x16xf16>,
                      %k: tensor<1x11x16xf16>, %v: tensor<1x11x16xf16>,
                      %flags: tensor<1x11xi32>) -> tensor<1x1x16xf16> {
  %empty = tensor.empty() : tensor<1x1x16xf16>
  %r = "hip.multi_head_attention"(%ctx, %q, %k, %v, %flags, %empty) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 2 : i64, scale = 5.000000e-01 : f32
    } : (!hip.context, tensor<1x1x16xf16>, tensor<1x11x16xf16>,
         tensor<1x11x16xf16>, tensor<1x11xi32>, tensor<1x1x16xf16>)
      -> tensor<1x1x16xf16>
  return %r : tensor<1x1x16xf16>
}

// -----

// The 2 * B start and end form of a 1-D mask stays on the runtime kernel.
// CHECK-LABEL: func.func @main_graph({{.*}}tensor<1x1x16xf16>, {{.*}}tensor<1x12x16xf16>
// CHECK: hip.multi_head_attention
// CHECK-NOT: hip.matmul
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x1x16xf16>,
                      %k: tensor<1x12x16xf16>, %v: tensor<1x12x16xf16>,
                      %bounds: tensor<2xi32>) -> tensor<1x1x16xf16> {
  %empty = tensor.empty() : tensor<1x1x16xf16>
  %r = "hip.multi_head_attention"(%ctx, %q, %k, %v, %bounds, %empty) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 2 : i64, scale = 5.000000e-01 : f32
    } : (!hip.context, tensor<1x1x16xf16>, tensor<1x12x16xf16>,
         tensor<1x12x16xf16>, tensor<2xi32>, tensor<1x1x16xf16>)
      -> tensor<1x1x16xf16>
  return %r : tensor<1x1x16xf16>
}

// -----

// A [B, Sq, Sk] mask stays on the runtime kernel.
// CHECK-LABEL: func.func @main_graph({{.*}}tensor<1x1x16xf16>, {{.*}}tensor<1x13x16xf16>
// CHECK: hip.multi_head_attention
// CHECK-NOT: hip.matmul
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x1x16xf16>,
                      %k: tensor<1x13x16xf16>, %v: tensor<1x13x16xf16>,
                      %mask: tensor<1x1x13xi32>) -> tensor<1x1x16xf16> {
  %empty = tensor.empty() : tensor<1x1x16xf16>
  %r = "hip.multi_head_attention"(%ctx, %q, %k, %v, %mask, %empty) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 2 : i64, scale = 5.000000e-01 : f32
    } : (!hip.context, tensor<1x1x16xf16>, tensor<1x13x16xf16>,
         tensor<1x13x16xf16>, tensor<1x1x13xi32>, tensor<1x1x16xf16>)
      -> tensor<1x1x16xf16>
  return %r : tensor<1x1x16xf16>
}

// -----

// A non-finite filter would turn a fully padded row into NaN in the split,
// so a masked op with one stays on the runtime kernel.
// CHECK-LABEL: func.func @main_graph({{.*}}tensor<1x1x16xf16>, {{.*}}tensor<1x14x16xf16>
// CHECK: hip.multi_head_attention
// CHECK-NOT: hip.matmul
// CHECK: return
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x1x16xf16>,
                      %k: tensor<1x14x16xf16>, %v: tensor<1x14x16xf16>,
                      %lengths: tensor<1xi32>) -> tensor<1x1x16xf16> {
  %empty = tensor.empty() : tensor<1x1x16xf16>
  %r = "hip.multi_head_attention"(%ctx, %q, %k, %v, %lengths, %empty) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 2 : i64, scale = 5.000000e-01 : f32,
      mask_filter_value = 0xFF800000 : f32
    } : (!hip.context, tensor<1x1x16xf16>, tensor<1x14x16xf16>,
         tensor<1x14x16xf16>, tensor<1xi32>, tensor<1x1x16xf16>)
      -> tensor<1x1x16xf16>
  return %r : tensor<1x1x16xf16>
}

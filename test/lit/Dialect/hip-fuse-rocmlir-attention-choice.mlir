// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The choice of the attention kernels by hip-fuse-rocmlir-attention
// (chooseAttentionKernel), for a target of 40 compute units with a 32 MiB
// last-level cache. Every hip.multi_head_attention the support rule accepts
// is taken, whatever the kernel costs. An attention in pieces is taken when
// its kernel has a workgroup, one for each 32 queries of each head, for each
// compute unit, and is half precision, or has f32 scores that do not fit the
// cache and a head of 128 at most (or scores over 1 GiB). A declined attention
// in pieces is planned as with attention=false: two matmul kernels and a
// softmax. FORCE takes every attention in pieces
// (force-attention), and so does a target without facts (NOFACTS). REPORT
// checks the decision records of the fusion report.

// RUN: rm -f %t.jsonl
// RUN: hip-mlir-opt --split-input-file \
// RUN:   --hip-rocmlir-fusion="num-cu=40 cache-bytes=33554432 max-f32-head-dim=128 report=%t.jsonl" %s \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s
// RUN: grep '"kind":"attention"' %t.jsonl | FileCheck %s --check-prefix=REPORT
// RUN: hip-mlir-opt --split-input-file \
// RUN:   --hip-rocmlir-fusion="num-cu=40 cache-bytes=33554432 max-f32-head-dim=128 force-attention=true" %s \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s --check-prefix=FORCE
// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-fusion %s \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s --check-prefix=NOFACTS
// RUN: hip-mlir-opt --split-input-file \
// RUN:   --hip-fuse-rocmlir-attention="num-cu=40 cache-bytes=33554432 max-f32-head-dim=128" %s \
// RUN:   | FileCheck %s --check-prefix=CHOICE

// A half-precision operation of 12 heads and 128 queries: 48 workgroups.
// Taken, as every supported operation.

// CHOICE-LABEL: func.func @main_graph
// CHOICE: hip.multi_head_attention
// CHOICE-SAME: hip.rocmlir_anchor
// REPORT: "decision":"taken","groups":12,"head":2,"keys":128,"kind":"attention","max_f32_head":128,"op":"hip.multi_head_attention","queries":128,"reason":"supported","score_bytes":786432,"type":"f16","workgroups":48
// CHECK-LABEL: func.func @mlir_multi_head_attention_0(
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_0
// FORCE-LABEL: func.func @mlir_multi_head_attention_0(
// FORCE-LABEL: func.func @main_graph
// FORCE-NOT: hip.multi_head_attention
// FORCE: hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_0
// NOFACTS-LABEL: func.func @mlir_multi_head_attention_0(
// NOFACTS-LABEL: func.func @main_graph
// NOFACTS-NOT: hip.multi_head_attention
// NOFACTS: hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_0

func.func @main_graph(%ctx: !hip.context, %q: tensor<1x128x24xf16>, %k: tensor<1x128x24xf16>, %v: tensor<1x128x24xf16>) -> tensor<1x128x24xf16> {
  %e = tensor.empty() : tensor<1x128x24xf16>
  %a = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x128x24xf16>,
      tensor<1x128x24xf16>, tensor<1x128x24xf16>)
      outs(%e : tensor<1x128x24xf16>) {num_heads = 12 : i64} : tensor<1x128x24xf16>
  return %a : tensor<1x128x24xf16>
}

// -----

// A half-precision operation of 4 heads and 8 queries: 4 workgroups do not
// fill 40 compute units, so its kernel does not pay. Taken all the same, and
// its three projections merge into one kernel that the attention kernel reads
// as three slices.

// CHOICE-LABEL: func.func @main_graph
// CHOICE: hip.multi_head_attention
// CHOICE-SAME: hip.rocmlir_anchor
// REPORT: "decision":"taken","groups":4,"head":2,"keys":8,"kind":"attention","max_f32_head":128,"op":"hip.multi_head_attention","queries":8,"reason":"supported","score_bytes":1024,"type":"f16","workgroups":4
// CHECK-LABEL: func.func @mlir_extract_slice_extract_slice_extract_slice_multi_head_attention_0(
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.rocmlir(%{{.*}}) @mlir_extract_slice_extract_slice_extract_slice_multi_head_attention_0
// FORCE-LABEL: func.func @mlir_extract_slice_extract_slice_extract_slice_multi_head_attention_0(
// FORCE-LABEL: func.func @main_graph
// FORCE-NOT: hip.multi_head_attention
// FORCE: hip.rocmlir(%{{.*}}) @mlir_extract_slice_extract_slice_extract_slice_multi_head_attention_0
// NOFACTS-LABEL: func.func @mlir_extract_slice_extract_slice_extract_slice_multi_head_attention_0(
// NOFACTS-LABEL: func.func @main_graph
// NOFACTS-NOT: hip.multi_head_attention
// NOFACTS: hip.rocmlir(%{{.*}}) @mlir_extract_slice_extract_slice_extract_slice_multi_head_attention_0

func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x8xf16>) -> tensor<1x8x8xf16> {
  %wq = hip.constant {value = dense<0.25> : tensor<8x8xf16>} : tensor<8x8xf16>
  %eq = tensor.empty() : tensor<1x8x8xf16>
  %q = hip.matmul(%ctx) ins(%x, %wq : tensor<1x8x8xf16>, tensor<8x8xf16>)
      outs(%eq : tensor<1x8x8xf16>) : tensor<1x8x8xf16>
  %wk = hip.constant {value = dense<0.5> : tensor<8x8xf16>} : tensor<8x8xf16>
  %ek = tensor.empty() : tensor<1x8x8xf16>
  %k = hip.matmul(%ctx) ins(%x, %wk : tensor<1x8x8xf16>, tensor<8x8xf16>)
      outs(%ek : tensor<1x8x8xf16>) : tensor<1x8x8xf16>
  %wv = hip.constant {value = dense<0.75> : tensor<8x8xf16>} : tensor<8x8xf16>
  %ev = tensor.empty() : tensor<1x8x8xf16>
  %v = hip.matmul(%ctx) ins(%x, %wv : tensor<1x8x8xf16>, tensor<8x8xf16>)
      outs(%ev : tensor<1x8x8xf16>) : tensor<1x8x8xf16>
  %e = tensor.empty() : tensor<1x8x8xf16>
  %a = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x8x8xf16>,
      tensor<1x8x8xf16>, tensor<1x8x8xf16>)
      outs(%e : tensor<1x8x8xf16>) {num_heads = 4 : i64} : tensor<1x8x8xf16>
  return %a : tensor<1x8x8xf16>
}

// -----

// The same sizes with a projection bias and key lengths: taken, although the
// kernel does not pay.

// CHOICE-LABEL: func.func @main_graph
// CHOICE: hip.multi_head_attention
// CHOICE-SAME: hip.rocmlir_anchor
// REPORT: "decision":"taken","groups":4,{{.*}}"op":"hip.multi_head_attention","queries":8,"reason":"supported"
// CHECK-LABEL: func.func @mlir_multi_head_attention_0(
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_0
// FORCE-LABEL: func.func @mlir_multi_head_attention_0(
// FORCE-LABEL: func.func @main_graph
// FORCE-NOT: hip.multi_head_attention
// FORCE: hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_0
// NOFACTS-LABEL: func.func @mlir_multi_head_attention_0(
// NOFACTS-LABEL: func.func @main_graph
// NOFACTS-NOT: hip.multi_head_attention
// NOFACTS: hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_0

func.func @main_graph(%ctx: !hip.context, %q: tensor<1x8x8xf16>, %k: tensor<1x8x8xf16>, %v: tensor<1x8x8xf16>, %bias: tensor<24xf16>, %len: tensor<1xi32>) -> tensor<1x8x8xf16> {
  %e = tensor.empty() : tensor<1x8x8xf16>
  %a = hip.multi_head_attention(%ctx) ins(%q, %k, %v, %bias, %len : tensor<1x8x8xf16>,
      tensor<1x8x8xf16>, tensor<1x8x8xf16>,
      tensor<24xf16>, tensor<1xi32>)
      outs(%e : tensor<1x8x8xf16>) {num_heads = 4 : i64} : tensor<1x8x8xf16>
  return %a : tensor<1x8x8xf16>
}

// -----

// An f32 operation whose scores (768 KiB) fit the cache: taken, although an
// attention in pieces of these sizes is declined (below).

// CHOICE-LABEL: func.func @main_graph
// CHOICE: hip.multi_head_attention
// CHOICE-SAME: hip.rocmlir_anchor
// REPORT: "decision":"taken","groups":12,{{.*}}"op":"hip.multi_head_attention","queries":128,"reason":"supported","score_bytes":786432,"type":"f32","workgroups":48
// CHECK-LABEL: func.func @mlir_multi_head_attention_0(
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_0
// FORCE-LABEL: func.func @mlir_multi_head_attention_0(
// FORCE-LABEL: func.func @main_graph
// FORCE-NOT: hip.multi_head_attention
// FORCE: hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_0
// NOFACTS-LABEL: func.func @mlir_multi_head_attention_0(
// NOFACTS-LABEL: func.func @main_graph
// NOFACTS-NOT: hip.multi_head_attention
// NOFACTS: hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_0

func.func @main_graph(%ctx: !hip.context, %q: tensor<1x128x24xf32>, %k: tensor<1x128x24xf32>, %v: tensor<1x128x24xf32>) -> tensor<1x128x24xf32> {
  %e = tensor.empty() : tensor<1x128x24xf32>
  %a = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x128x24xf32>,
      tensor<1x128x24xf32>, tensor<1x128x24xf32>)
      outs(%e : tensor<1x128x24xf32>) {num_heads = 12 : i64} : tensor<1x128x24xf32>
  return %a : tensor<1x128x24xf32>
}

// -----

// An attention in pieces of 4 heads and 8 queries. Its ops always run:
// declined, two matmul kernels and the softmax.

// CHOICE-LABEL: func.func @main_graph
// CHOICE-NOT: hip.rocmlir_attention
// CHOICE: hip.miopen.softmax
// REPORT: "decision":"declined","groups":4,{{.*}}"op":"hip.rocmlir_attention","queries":8,"reason":"its 4 workgroups do not fill 40 compute units"
// CHECK-LABEL: func.func @main_graph
// CHECK: hip.rocmlir(%{{.*}}) @mlir_matmul_mul_
// CHECK: hip.miopen.softmax
// CHECK: hip.rocmlir(%{{.*}}) @mlir_matmul_
// FORCE-LABEL: func.func @mlir_attention_0(
// FORCE-LABEL: func.func @main_graph
// FORCE-NOT: hip.miopen.softmax
// FORCE: hip.rocmlir(%{{.*}}) @mlir_attention_0
// NOFACTS-LABEL: func.func @mlir_attention_0(
// NOFACTS-LABEL: func.func @main_graph
// NOFACTS-NOT: hip.miopen.softmax
// NOFACTS: hip.rocmlir(%{{.*}}) @mlir_attention_0

func.func @main_graph(%ctx: !hip.context, %q: tensor<1x4x8x2xf16>, %k: tensor<1x4x2x8xf16>, %v: tensor<1x4x8x2xf16>) -> tensor<1x4x8x2xf16> {
  %e1 = tensor.empty() : tensor<1x4x8x8xf16>
  %s = hip.matmul(%ctx) ins(%q, %k : tensor<1x4x8x2xf16>, tensor<1x4x2x8xf16>)
      outs(%e1 : tensor<1x4x8x8xf16>) : tensor<1x4x8x8xf16>
  %c = hip.constant {value = dense<0.5> : tensor<f16>} : tensor<f16>
  %e2 = tensor.empty() : tensor<1x4x8x8xf16>
  %m = hip.mul(%ctx) ins(%s, %c : tensor<1x4x8x8xf16>, tensor<f16>)
      outs(%e2 : tensor<1x4x8x8xf16>) -> tensor<1x4x8x8xf16>
  %e3 = tensor.empty() : tensor<1x4x8x8xf16>
  %p = hip.miopen.softmax(%ctx) ins(%m : tensor<1x4x8x8xf16>)
      outs(%e3 : tensor<1x4x8x8xf16>) -> tensor<1x4x8x8xf16>
  %e4 = tensor.empty() : tensor<1x4x8x2xf16>
  %r = hip.matmul(%ctx) ins(%p, %v : tensor<1x4x8x8xf16>, tensor<1x4x8x2xf16>)
      outs(%e4 : tensor<1x4x8x2xf16>) : tensor<1x4x8x2xf16>
  return %r : tensor<1x4x8x2xf16>
}

// -----

// An f32 attention in pieces with 48 workgroups whose scores fit the cache:
// declined.

// CHOICE-LABEL: func.func @main_graph
// CHOICE-NOT: hip.rocmlir_attention
// CHOICE: hip.miopen.softmax
// REPORT: "decision":"declined","groups":12,{{.*}}"op":"hip.rocmlir_attention","queries":128,"reason":"its f32 scores (786432 bytes) fit the last-level cache (33554432 bytes)","score_bytes":786432,"type":"f32","workgroups":48
// CHECK-LABEL: func.func @main_graph
// CHECK: hip.rocmlir(%{{.*}}) @mlir_matmul_mul_
// CHECK: hip.miopen.softmax
// CHECK: hip.rocmlir(%{{.*}}) @mlir_matmul_
// FORCE-LABEL: func.func @mlir_attention_0(
// FORCE-LABEL: func.func @main_graph
// FORCE-NOT: hip.miopen.softmax
// FORCE: hip.rocmlir(%{{.*}}) @mlir_attention_0
// NOFACTS-LABEL: func.func @mlir_attention_0(
// NOFACTS-LABEL: func.func @main_graph
// NOFACTS-NOT: hip.miopen.softmax
// NOFACTS: hip.rocmlir(%{{.*}}) @mlir_attention_0

func.func @main_graph(%ctx: !hip.context, %q: tensor<1x12x128x2xf32>, %k: tensor<1x12x2x128xf32>, %v: tensor<1x12x128x2xf32>) -> tensor<1x12x128x2xf32> {
  %e1 = tensor.empty() : tensor<1x12x128x128xf32>
  %s = hip.matmul(%ctx) ins(%q, %k : tensor<1x12x128x2xf32>, tensor<1x12x2x128xf32>)
      outs(%e1 : tensor<1x12x128x128xf32>) : tensor<1x12x128x128xf32>
  %c = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %e2 = tensor.empty() : tensor<1x12x128x128xf32>
  %m = hip.mul(%ctx) ins(%s, %c : tensor<1x12x128x128xf32>, tensor<f32>)
      outs(%e2 : tensor<1x12x128x128xf32>) -> tensor<1x12x128x128xf32>
  %e3 = tensor.empty() : tensor<1x12x128x128xf32>
  %p = hip.miopen.softmax(%ctx) ins(%m : tensor<1x12x128x128xf32>)
      outs(%e3 : tensor<1x12x128x128xf32>) -> tensor<1x12x128x128xf32>
  %e4 = tensor.empty() : tensor<1x12x128x2xf32>
  %r = hip.matmul(%ctx) ins(%p, %v : tensor<1x12x128x128xf32>, tensor<1x12x128x2xf32>)
      outs(%e4 : tensor<1x12x128x2xf32>) : tensor<1x12x128x2xf32>
  return %r : tensor<1x12x128x2xf32>
}

// -----

// An f32 attention in pieces with a head of 129: its scores (256 MiB) do not fit
// the cache, but the head is too wide for the kernel. Declined.

// CHOICE-LABEL: func.func @main_graph
// CHOICE-NOT: hip.rocmlir_attention
// REPORT: "decision":"declined","groups":1,"head":129,"keys":8192,"kind":"attention","max_f32_head":128,"op":"hip.rocmlir_attention","queries":8192,"reason":"its f32 head (129) is wider than 128","score_bytes":268435456,"type":"f32"
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: @mlir_attention
// CHECK: hip.miopen.softmax
// FORCE-LABEL: func.func @mlir_attention_0(
// FORCE-LABEL: func.func @main_graph
// FORCE-NOT: hip.miopen.softmax
// FORCE: hip.rocmlir(%{{.*}}) @mlir_attention_0
// NOFACTS-LABEL: func.func @mlir_attention_0(
// NOFACTS-LABEL: func.func @main_graph
// NOFACTS-NOT: hip.miopen.softmax
// NOFACTS: hip.rocmlir(%{{.*}}) @mlir_attention_0

func.func @main_graph(%ctx: !hip.context, %q: tensor<1x8192x129xf32>, %k: tensor<1x129x8192xf32>, %v: tensor<1x8192x129xf32>) -> tensor<1x8192x129xf32> {
  %e1 = tensor.empty() : tensor<1x8192x8192xf32>
  %s = hip.matmul(%ctx) ins(%q, %k : tensor<1x8192x129xf32>, tensor<1x129x8192xf32>)
      outs(%e1 : tensor<1x8192x8192xf32>) : tensor<1x8192x8192xf32>
  %e2 = tensor.empty() : tensor<1x8192x8192xf32>
  %p = hip.miopen.softmax(%ctx) ins(%s : tensor<1x8192x8192xf32>)
      outs(%e2 : tensor<1x8192x8192xf32>) -> tensor<1x8192x8192xf32>
  %e3 = tensor.empty() : tensor<1x8192x129xf32>
  %r = hip.matmul(%ctx) ins(%p, %v : tensor<1x8192x8192xf32>, tensor<1x8192x129xf32>)
      outs(%e3 : tensor<1x8192x129xf32>) : tensor<1x8192x129xf32>
  return %r : tensor<1x8192x129xf32>
}

// -----

// The same attention with a head of 128: taken.

// CHOICE-LABEL: func.func @main_graph
// CHOICE: hip.rocmlir_attention
// REPORT: "decision":"taken","groups":1,"head":128,"keys":8192,"kind":"attention","max_f32_head":128,"op":"hip.rocmlir_attention","queries":8192,"reason":"pays","score_bytes":268435456,"type":"f32"
// CHECK-LABEL: func.func @mlir_attention_0(
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.miopen.softmax
// CHECK: hip.rocmlir(%{{.*}}) @mlir_attention_0
// FORCE-LABEL: func.func @mlir_attention_0(
// FORCE-LABEL: func.func @main_graph
// FORCE-NOT: hip.miopen.softmax
// FORCE: hip.rocmlir(%{{.*}}) @mlir_attention_0
// NOFACTS-LABEL: func.func @mlir_attention_0(
// NOFACTS-LABEL: func.func @main_graph
// NOFACTS-NOT: hip.miopen.softmax
// NOFACTS: hip.rocmlir(%{{.*}}) @mlir_attention_0

func.func @main_graph(%ctx: !hip.context, %q: tensor<1x8192x128xf32>, %k: tensor<1x128x8192xf32>, %v: tensor<1x8192x128xf32>) -> tensor<1x8192x128xf32> {
  %e1 = tensor.empty() : tensor<1x8192x8192xf32>
  %s = hip.matmul(%ctx) ins(%q, %k : tensor<1x8192x128xf32>, tensor<1x128x8192xf32>)
      outs(%e1 : tensor<1x8192x8192xf32>) : tensor<1x8192x8192xf32>
  %e2 = tensor.empty() : tensor<1x8192x8192xf32>
  %p = hip.miopen.softmax(%ctx) ins(%s : tensor<1x8192x8192xf32>)
      outs(%e2 : tensor<1x8192x8192xf32>) -> tensor<1x8192x8192xf32>
  %e3 = tensor.empty() : tensor<1x8192x128xf32>
  %r = hip.matmul(%ctx) ins(%p, %v : tensor<1x8192x8192xf32>, tensor<1x8192x128xf32>)
      outs(%e3 : tensor<1x8192x128xf32>) : tensor<1x8192x128xf32>
  return %r : tensor<1x8192x128xf32>
}

// -----

// A head of 129 with scores of 1 GiB, the most that is stored: declined.

// CHOICE-LABEL: func.func @main_graph
// CHOICE-NOT: hip.rocmlir_attention
// REPORT: "decision":"declined","groups":1,"head":129,"keys":16384,"kind":"attention","max_f32_head":128,"op":"hip.rocmlir_attention","queries":16384,"reason":"its f32 head (129) is wider than 128","score_bytes":1073741824,"type":"f32"
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: @mlir_attention
// CHECK: hip.miopen.softmax
// FORCE-LABEL: func.func @mlir_attention_0(
// FORCE-LABEL: func.func @main_graph
// FORCE-NOT: hip.miopen.softmax
// FORCE: hip.rocmlir(%{{.*}}) @mlir_attention_0
// NOFACTS-LABEL: func.func @mlir_attention_0(
// NOFACTS-LABEL: func.func @main_graph
// NOFACTS-NOT: hip.miopen.softmax
// NOFACTS: hip.rocmlir(%{{.*}}) @mlir_attention_0

func.func @main_graph(%ctx: !hip.context, %q: tensor<1x16384x129xf32>, %k: tensor<1x129x16384xf32>, %v: tensor<1x16384x129xf32>) -> tensor<1x16384x129xf32> {
  %e1 = tensor.empty() : tensor<1x16384x16384xf32>
  %s = hip.matmul(%ctx) ins(%q, %k : tensor<1x16384x129xf32>, tensor<1x129x16384xf32>)
      outs(%e1 : tensor<1x16384x16384xf32>) : tensor<1x16384x16384xf32>
  %e2 = tensor.empty() : tensor<1x16384x16384xf32>
  %p = hip.miopen.softmax(%ctx) ins(%s : tensor<1x16384x16384xf32>)
      outs(%e2 : tensor<1x16384x16384xf32>) -> tensor<1x16384x16384xf32>
  %e3 = tensor.empty() : tensor<1x16384x129xf32>
  %r = hip.matmul(%ctx) ins(%p, %v : tensor<1x16384x16384xf32>, tensor<1x16384x129xf32>)
      outs(%e3 : tensor<1x16384x129xf32>) : tensor<1x16384x129xf32>
  return %r : tensor<1x16384x129xf32>
}

// -----

// One more key and the scores are too large to store: taken.

// CHOICE-LABEL: func.func @main_graph
// CHOICE: hip.rocmlir_attention
// REPORT: "decision":"taken","groups":1,"head":129,"keys":16385,"kind":"attention","max_f32_head":128,"op":"hip.rocmlir_attention","queries":16384,"reason":"pays","score_bytes":1073807360,"type":"f32"
// CHECK-LABEL: func.func @mlir_attention_0(
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.miopen.softmax
// CHECK: hip.rocmlir(%{{.*}}) @mlir_attention_0
// FORCE-LABEL: func.func @mlir_attention_0(
// FORCE-LABEL: func.func @main_graph
// FORCE-NOT: hip.miopen.softmax
// FORCE: hip.rocmlir(%{{.*}}) @mlir_attention_0
// NOFACTS-LABEL: func.func @mlir_attention_0(
// NOFACTS-LABEL: func.func @main_graph
// NOFACTS-NOT: hip.miopen.softmax
// NOFACTS: hip.rocmlir(%{{.*}}) @mlir_attention_0

func.func @main_graph(%ctx: !hip.context, %q: tensor<1x16384x129xf32>, %k: tensor<1x129x16385xf32>, %v: tensor<1x16385x129xf32>) -> tensor<1x16384x129xf32> {
  %e1 = tensor.empty() : tensor<1x16384x16385xf32>
  %s = hip.matmul(%ctx) ins(%q, %k : tensor<1x16384x129xf32>, tensor<1x129x16385xf32>)
      outs(%e1 : tensor<1x16384x16385xf32>) : tensor<1x16384x16385xf32>
  %e2 = tensor.empty() : tensor<1x16384x16385xf32>
  %p = hip.miopen.softmax(%ctx) ins(%s : tensor<1x16384x16385xf32>)
      outs(%e2 : tensor<1x16384x16385xf32>) -> tensor<1x16384x16385xf32>
  %e3 = tensor.empty() : tensor<1x16384x129xf32>
  %r = hip.matmul(%ctx) ins(%p, %v : tensor<1x16384x16385xf32>, tensor<1x16385x129xf32>)
      outs(%e3 : tensor<1x16384x129xf32>) : tensor<1x16384x129xf32>
  return %r : tensor<1x16384x129xf32>
}

// -----

// The 12-head attention above in half precision: taken.

// CHOICE-LABEL: func.func @main_graph
// CHOICE: hip.rocmlir_attention
// REPORT: "decision":"taken","groups":12,{{.*}}"op":"hip.rocmlir_attention","queries":128,"reason":"pays","score_bytes":786432,"type":"f16","workgroups":48
// CHECK-LABEL: func.func @mlir_attention_0(
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.miopen.softmax
// CHECK: hip.rocmlir(%{{.*}}) @mlir_attention_0
// FORCE-LABEL: func.func @mlir_attention_0(
// FORCE-LABEL: func.func @main_graph
// FORCE-NOT: hip.miopen.softmax
// FORCE: hip.rocmlir(%{{.*}}) @mlir_attention_0
// NOFACTS-LABEL: func.func @mlir_attention_0(
// NOFACTS-LABEL: func.func @main_graph
// NOFACTS-NOT: hip.miopen.softmax
// NOFACTS: hip.rocmlir(%{{.*}}) @mlir_attention_0

func.func @main_graph(%ctx: !hip.context, %q: tensor<1x12x128x2xf16>, %k: tensor<1x12x2x128xf16>, %v: tensor<1x12x128x2xf16>) -> tensor<1x12x128x2xf16> {
  %e1 = tensor.empty() : tensor<1x12x128x128xf16>
  %s = hip.matmul(%ctx) ins(%q, %k : tensor<1x12x128x2xf16>, tensor<1x12x2x128xf16>)
      outs(%e1 : tensor<1x12x128x128xf16>) : tensor<1x12x128x128xf16>
  %c = hip.constant {value = dense<0.5> : tensor<f16>} : tensor<f16>
  %e2 = tensor.empty() : tensor<1x12x128x128xf16>
  %m = hip.mul(%ctx) ins(%s, %c : tensor<1x12x128x128xf16>, tensor<f16>)
      outs(%e2 : tensor<1x12x128x128xf16>) -> tensor<1x12x128x128xf16>
  %e3 = tensor.empty() : tensor<1x12x128x128xf16>
  %p = hip.miopen.softmax(%ctx) ins(%m : tensor<1x12x128x128xf16>)
      outs(%e3 : tensor<1x12x128x128xf16>) -> tensor<1x12x128x128xf16>
  %e4 = tensor.empty() : tensor<1x12x128x2xf16>
  %r = hip.matmul(%ctx) ins(%p, %v : tensor<1x12x128x128xf16>, tensor<1x12x128x2xf16>)
      outs(%e4 : tensor<1x12x128x2xf16>) : tensor<1x12x128x2xf16>
  return %r : tensor<1x12x128x2xf16>
}

// -----

// A half-precision operation whose scores [4, 46341, 46341] are past 32-bit
// offsets, with key lengths. The kernel never stores the scores, and their
// size in the record does not overflow: taken.

// CHOICE-LABEL: func.func @main_graph
// CHOICE: hip.multi_head_attention
// CHOICE-SAME: hip.rocmlir_anchor
// REPORT: "decision":"taken","groups":4,"head":16,"keys":46341,"kind":"attention","max_f32_head":128,"op":"hip.multi_head_attention","queries":46341,"reason":"supported","score_bytes":34359812496,"type":"f16","workgroups":5796
// CHECK-LABEL: func.func @mlir_multi_head_attention_0(
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_0
// FORCE-LABEL: func.func @mlir_multi_head_attention_0(
// FORCE-LABEL: func.func @main_graph
// FORCE-NOT: hip.multi_head_attention
// FORCE: hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_0
// NOFACTS-LABEL: func.func @mlir_multi_head_attention_0(
// NOFACTS-LABEL: func.func @main_graph
// NOFACTS-NOT: hip.multi_head_attention
// NOFACTS: hip.rocmlir(%{{.*}}) @mlir_multi_head_attention_0

func.func @main_graph(%ctx: !hip.context, %q: tensor<2x46341x32xf16>, %k: tensor<2x46341x32xf16>, %v: tensor<2x46341x32xf16>, %len: tensor<2xi32>) -> tensor<2x46341x32xf16> {
  %e = tensor.empty() : tensor<2x46341x32xf16>
  %a = "hip.multi_head_attention"(%ctx, %q, %k, %v, %len, %e) {
      operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0>,
      num_heads = 2 : i64
    } : (!hip.context, tensor<2x46341x32xf16>, tensor<2x46341x32xf16>,
         tensor<2x46341x32xf16>, tensor<2xi32>, tensor<2x46341x32xf16>)
      -> tensor<2x46341x32xf16>
  return %a : tensor<2x46341x32xf16>
}

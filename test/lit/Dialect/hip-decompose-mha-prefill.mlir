// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --split-input-file --hip-decompose-multi-head-attention %s \
// RUN:   | FileCheck %s --check-prefixes=CHECK,DEFAULT,SPLIT
// RUN: hip-mlir-opt --split-input-file \
// RUN:   --hip-decompose-multi-head-attention=prefill-min-scores=16 %s \
// RUN:   | FileCheck %s --check-prefixes=CHECK,MIN16,SPLIT
// RUN: hip-mlir-opt --split-input-file \
// RUN:   --hip-decompose-multi-head-attention=prefill-min-scores=17 %s \
// RUN:   | FileCheck %s --check-prefixes=CHECK,MIN17,SPLIT
// RUN: hip-mlir-opt --split-input-file \
// RUN:   --hip-decompose-multi-head-attention=prefill-min-scores=9223372036854775807 %s \
// RUN:   | FileCheck %s --check-prefixes=CHECK,HUGE,SPLIT
// RUN: hip-mlir-opt --split-input-file \
// RUN:   --hip-decompose-multi-head-attention="prefill-min-scores=16 decompose-f16=false" %s \
// RUN:   | FileCheck %s --check-prefixes=CHECK,NOF16,KEEP

// f16 prefill, 4 queries by 4 keys: 16 scores per head. Without the option the
// op stays for the runtime flash kernel. The option is a lower bound on
// query sequence times key sequence, so 16 splits it and 17 keeps it. A bound
// of INT64_MAX is far above 16, so it keeps the op too: the ceiling division
// behind the comparison must not overflow. decompose-f16=false keeps it even
// at 16.
// All f16 cases are named main_graph: f16 splits only there, where the fusion
// runs.
// CHECK-LABEL: func.func @main_graph({{.*}}tensor<1x4x16xf16>
// DEFAULT: hip.multi_head_attention
// DEFAULT-NOT: hip.matmul
// MIN16-NOT: hip.multi_head_attention
// MIN16: hip.matmul
// MIN16: hip.miopen.softmax
// MIN16: hip.matmul
// MIN17: hip.multi_head_attention
// MIN17-NOT: hip.matmul
// HUGE: hip.multi_head_attention
// HUGE-NOT: hip.matmul
// NOF16: hip.multi_head_attention
// NOF16-NOT: hip.matmul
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

// f16 decode splits by default. With decompose-f16=false it stays on the
// runtime kernel, whose scores are fp32; the split would write them as f16.
// CHECK-LABEL: func.func @main_graph({{.*}}tensor<1x1x16xf16>
// SPLIT-NOT: hip.multi_head_attention
// SPLIT: hip.matmul
// SPLIT: hip.miopen.softmax
// SPLIT: hip.matmul
// KEEP: hip.multi_head_attention
// KEEP-NOT: hip.matmul
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x1x16xf16>,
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

// f32 splits whatever decompose-f16 says: the runtime kernel cannot run it.
// CHECK-LABEL: func.func @f32
// CHECK-NOT: hip.multi_head_attention
// CHECK: hip.matmul
// CHECK: hip.miopen.softmax
// CHECK: hip.matmul
func.func @f32(%ctx: !hip.context, %q: tensor<1x4x16xf32>,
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

// Causal masking is not decomposed, whatever the score count.
// CHECK-LABEL: func.func @main_graph({{.*}}tensor<1x4x16xf16>
// CHECK: hip.multi_head_attention
// CHECK-NOT: hip.matmul
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x4x16xf16>,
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

// Head dim 72 (the Qwen vision encoder) with the default scale. 1/sqrt(72) is
// not exact in f16, but an f16 split scales the scores in f32, so the scale
// does not gate the split: the threshold decides, as for any other scale.
// 16 scores split it, 17 does not.
// CHECK-LABEL: func.func @main_graph({{.*}}tensor<1x4x144xf16>
// DEFAULT: hip.multi_head_attention
// DEFAULT-NOT: hip.matmul
// MIN16-NOT: hip.multi_head_attention
// MIN16: hip.matmul
// MIN16: hip.miopen.softmax
// MIN16: hip.matmul
// MIN17: hip.multi_head_attention
// MIN17-NOT: hip.matmul
// HUGE: hip.multi_head_attention
// HUGE-NOT: hip.matmul
// NOF16: hip.multi_head_attention
// NOF16-NOT: hip.matmul
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x4x144xf16>,
                      %k: tensor<1x4x144xf16>, %v: tensor<1x4x144xf16>)
    -> tensor<1x4x144xf16> {
  %empty = tensor.empty() : tensor<1x4x144xf16>
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x4x144xf16>,
      tensor<1x4x144xf16>, tensor<1x4x144xf16>)
      outs(%empty : tensor<1x4x144xf16>)
      {num_heads = 2 : i64, scale = 0.000000e+00 : f32} : tensor<1x4x144xf16>
  return %r : tensor<1x4x144xf16>
}

// -----

// The same head dim 72 with an explicit scale (0.125) behaves the same way:
// 16 scores split it, 17 does not.
// CHECK-LABEL: func.func @main_graph({{.*}}tensor<1x4x144xf16>
// DEFAULT: hip.multi_head_attention
// DEFAULT-NOT: hip.matmul
// MIN16-NOT: hip.multi_head_attention
// MIN16: hip.matmul
// MIN16: hip.miopen.softmax
// MIN16: hip.matmul
// MIN17: hip.multi_head_attention
// MIN17-NOT: hip.matmul
// HUGE: hip.multi_head_attention
// HUGE-NOT: hip.matmul
// NOF16: hip.multi_head_attention
// NOF16-NOT: hip.matmul
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x4x144xf16>,
                      %k: tensor<1x4x144xf16>, %v: tensor<1x4x144xf16>)
    -> tensor<1x4x144xf16> {
  %empty = tensor.empty() : tensor<1x4x144xf16>
  %r = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x4x144xf16>,
      tensor<1x4x144xf16>, tensor<1x4x144xf16>)
      outs(%empty : tensor<1x4x144xf16>)
      {num_heads = 2 : i64, scale = 1.250000e-01 : f32} : tensor<1x4x144xf16>
  return %r : tensor<1x4x144xf16>
}

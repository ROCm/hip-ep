// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --split-input-file --hip-decompose-multi-head-attention %s \
// RUN:   | FileCheck %s --check-prefixes=CHECK,DEFAULT
// RUN: hip-mlir-opt --split-input-file \
// RUN:   --hip-decompose-multi-head-attention=prefill-min-scores=16 %s \
// RUN:   | FileCheck %s --check-prefixes=CHECK,MIN16
// RUN: hip-mlir-opt --split-input-file \
// RUN:   --hip-decompose-multi-head-attention=prefill-min-scores=17 %s \
// RUN:   | FileCheck %s --check-prefixes=CHECK,MIN17

// f16 prefill, 4 queries by 4 keys: 16 scores per head. Without the option the
// op stays for the runtime flash kernel. The option is a lower bound on
// query sequence times key sequence, so 16 splits it and 17 keeps it.
// CHECK-LABEL: func.func @prefill
// DEFAULT: hip.multi_head_attention
// DEFAULT-NOT: hip.matmul
// MIN16-NOT: hip.multi_head_attention
// MIN16: hip.matmul
// MIN16: hip.miopen.softmax
// MIN16: hip.matmul
// MIN17: hip.multi_head_attention
// MIN17-NOT: hip.matmul
func.func @prefill(%ctx: !hip.context, %q: tensor<1x4x16xf16>,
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

// Causal masking is not decomposed, whatever the score count.
// CHECK-LABEL: func.func @causal
// CHECK: hip.multi_head_attention
// CHECK-NOT: hip.matmul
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

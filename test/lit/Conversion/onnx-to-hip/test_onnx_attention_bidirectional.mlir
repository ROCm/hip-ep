// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify that fp16 onnx.Attention with is_causal = 0, no mask and no past
// lowers to hip.multi_head_attention, whose flash kernel is bidirectional, and
// that every form that kernel does not take keeps the hip.gqa lowering.
//
// Lowered to hip.multi_head_attention: rank-3 self-attention, cross-attention
// without a scale, rank-4 BNSH operands, an output with dynamic dims, and
// present outputs that nothing reads.
//
// Kept on hip.gqa: fewer KV heads than query heads, a head dim past 160, one
// query, dynamic lengths, a softcap, a present output that is read, and
// is_causal = 1. fp32 is in test_onnx_attention.mlir.
// ============================================================================

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip --split-input-file | FileCheck %s

// ===== Rank-3 self-attention =====
module {
  // CHECK-LABEL: func.func @main_graph
  // CHECK-SAME: (%[[CTX:[^:]+]]: !hip.context, %[[Q:[^:]+]]: tensor<1x64x3072xf16>, %[[K:[^:]+]]: tensor<1x64x3072xf16>, %[[V:[^:]+]]: tensor<1x64x3072xf16>)
  // CHECK-NOT: hip.gqa
  // CHECK: %[[INIT:.*]] = tensor.empty() : tensor<1x64x3072xf16>
  // CHECK: %[[Y:.*]] = hip.multi_head_attention(%[[CTX]]) ins(%[[Q]], %[[K]], %[[V]] :
  // CHECK-SAME: outs(%[[INIT]] :
  // CHECK-SAME: num_heads = 24
  // CHECK-SAME: scale = 0.0883883461
  // CHECK-NOT: hip.gqa
  // CHECK: return %[[Y]]
  func.func @main_graph(%q: tensor<1x64x3072xf16>, %k: tensor<1x64x3072xf16>,
                        %v: tensor<1x64x3072xf16>) -> tensor<1x64x3072xf16> {
    %y = "onnx.Attention"(%q, %k, %v)
        {q_num_heads = 24 : si64, kv_num_heads = 24 : si64,
         is_causal = 0 : si64, scale = 0.0883883461 : f32}
        : (tensor<1x64x3072xf16>, tensor<1x64x3072xf16>, tensor<1x64x3072xf16>)
        -> tensor<1x64x3072xf16>
    return %y : tensor<1x64x3072xf16>
  }
}

// -----

// ===== Cross-attention, is_causal and scale left at their defaults =====
//
// An absent scale stays the 0 that both ops read as 1/sqrt(head dim).
module {
  // CHECK-LABEL: func.func @main_graph
  // CHECK-NOT: hip.gqa
  // CHECK: hip.multi_head_attention
  // CHECK-SAME: ins({{.*}} : tensor<2x64x640xf16>, tensor<2x77x640xf16>, tensor<2x77x640xf16>)
  // CHECK-SAME: outs({{.*}} : tensor<2x64x640xf16>)
  // CHECK-SAME: num_heads = 8
  // CHECK-NOT: hip.gqa
  // CHECK: return
  func.func @main_graph(%q: tensor<2x64x640xf16>, %k: tensor<2x77x640xf16>,
                        %v: tensor<2x77x640xf16>) -> tensor<2x64x640xf16> {
    %y = "onnx.Attention"(%q, %k, %v)
        {q_num_heads = 8 : si64, kv_num_heads = 8 : si64}
        : (tensor<2x64x640xf16>, tensor<2x77x640xf16>, tensor<2x77x640xf16>)
        -> tensor<2x64x640xf16>
    return %y : tensor<2x64x640xf16>
  }
}

// -----

// ===== Rank-4 BNSH operands, output declared with dynamic dims =====
//
// Q, K and V are transposed to the rank-3 layout the op takes, and the output
// back to BNSH and to the declared type.
module {
  // CHECK-LABEL: func.func @main_graph
  // CHECK-NOT: hip.gqa
  // CHECK-COUNT-3: hip.transpose
  // CHECK: hip.multi_head_attention
  // CHECK-SAME: tensor<1x32x1024xf16>, tensor<1x32x1024xf16>, tensor<1x32x1024xf16>
  // CHECK-SAME: num_heads = 16
  // CHECK: tensor.expand_shape {{.*}} into tensor<1x32x16x64xf16>
  // CHECK: hip.transpose
  // CHECK: tensor.cast {{.*}} : tensor<1x16x32x64xf16> to tensor<1x?x?x?xf16>
  // CHECK-NOT: hip.gqa
  // CHECK: return
  func.func @main_graph(%q: tensor<1x16x32x64xf16>, %k: tensor<1x16x32x64xf16>,
                        %v: tensor<1x16x32x64xf16>) -> tensor<1x?x?x?xf16> {
    %y = "onnx.Attention"(%q, %k, %v)
        {is_causal = 0 : si64, scale = 1.250000e-01 : f32}
        : (tensor<1x16x32x64xf16>, tensor<1x16x32x64xf16>,
           tensor<1x16x32x64xf16>) -> tensor<1x?x?x?xf16>
    return %y : tensor<1x?x?x?xf16>
  }
}

// -----

// ===== Present outputs that nothing reads =====
module {
  // CHECK-LABEL: func.func @main_graph
  // CHECK-NOT: hip.gqa
  // CHECK: hip.multi_head_attention
  // CHECK-NOT: onnx.Attention
  // CHECK: return
  func.func @main_graph(%q: tensor<1x32x1024xf16>, %k: tensor<1x32x1024xf16>,
                        %v: tensor<1x32x1024xf16>) -> tensor<1x32x1024xf16> {
    %y:3 = "onnx.Attention"(%q, %k, %v)
        {q_num_heads = 16 : si64, kv_num_heads = 16 : si64,
         is_causal = 0 : si64}
        : (tensor<1x32x1024xf16>, tensor<1x32x1024xf16>, tensor<1x32x1024xf16>)
        -> (tensor<1x32x1024xf16>, tensor<1x16x32x64xf16>,
            tensor<1x16x32x64xf16>)
    return %y#0 : tensor<1x32x1024xf16>
  }
}

// -----

// ===== Kept: a present output that is read =====
module {
  // CHECK-LABEL: func.func @main_graph
  // CHECK-NOT: hip.multi_head_attention
  // CHECK: hip.gqa
  // CHECK-SAME: no_causal = true
  // CHECK: return
  func.func @main_graph(%q: tensor<1x32x1024xf16>, %k: tensor<1x32x1024xf16>,
                        %v: tensor<1x32x1024xf16>)
      -> (tensor<1x32x1024xf16>, tensor<1x16x32x64xf16>) {
    %y:3 = "onnx.Attention"(%q, %k, %v)
        {q_num_heads = 16 : si64, kv_num_heads = 16 : si64,
         is_causal = 0 : si64}
        : (tensor<1x32x1024xf16>, tensor<1x32x1024xf16>, tensor<1x32x1024xf16>)
        -> (tensor<1x32x1024xf16>, tensor<1x16x32x64xf16>,
            tensor<1x16x32x64xf16>)
    return %y#0, %y#1 : tensor<1x32x1024xf16>, tensor<1x16x32x64xf16>
  }
}

// -----

// ===== Kept: fewer KV heads than query heads =====
module {
  // CHECK-LABEL: func.func @main_graph
  // CHECK-NOT: hip.multi_head_attention
  // CHECK: hip.gqa
  // CHECK-SAME: no_causal = true
  // CHECK: return
  func.func @main_graph(%q: tensor<1x32x1024xf16>, %k: tensor<1x32x512xf16>,
                        %v: tensor<1x32x512xf16>) -> tensor<1x32x1024xf16> {
    %y = "onnx.Attention"(%q, %k, %v)
        {q_num_heads = 16 : si64, kv_num_heads = 8 : si64,
         is_causal = 0 : si64}
        : (tensor<1x32x1024xf16>, tensor<1x32x512xf16>, tensor<1x32x512xf16>)
        -> tensor<1x32x1024xf16>
    return %y : tensor<1x32x1024xf16>
  }
}

// -----

// ===== Kept: head dim 256, past the kernel's 160 =====
module {
  // CHECK-LABEL: func.func @main_graph
  // CHECK-NOT: hip.multi_head_attention
  // CHECK: hip.gqa
  // CHECK-SAME: no_causal = true
  // CHECK: return
  func.func @main_graph(%q: tensor<1x32x1024xf16>, %k: tensor<1x32x1024xf16>,
                        %v: tensor<1x32x1024xf16>) -> tensor<1x32x1024xf16> {
    %y = "onnx.Attention"(%q, %k, %v)
        {q_num_heads = 4 : si64, kv_num_heads = 4 : si64,
         is_causal = 0 : si64}
        : (tensor<1x32x1024xf16>, tensor<1x32x1024xf16>, tensor<1x32x1024xf16>)
        -> tensor<1x32x1024xf16>
    return %y : tensor<1x32x1024xf16>
  }
}

// -----

// ===== Kept: one query =====
module {
  // CHECK-LABEL: func.func @main_graph
  // CHECK-NOT: hip.multi_head_attention
  // CHECK: hip.gqa
  // CHECK-SAME: no_causal = true
  // CHECK: return
  func.func @main_graph(%q: tensor<1x1x1024xf16>, %k: tensor<1x32x1024xf16>,
                        %v: tensor<1x32x1024xf16>) -> tensor<1x1x1024xf16> {
    %y = "onnx.Attention"(%q, %k, %v)
        {q_num_heads = 16 : si64, kv_num_heads = 16 : si64,
         is_causal = 0 : si64}
        : (tensor<1x1x1024xf16>, tensor<1x32x1024xf16>, tensor<1x32x1024xf16>)
        -> tensor<1x1x1024xf16>
    return %y : tensor<1x1x1024xf16>
  }
}

// -----

// ===== Kept: dynamic lengths, which may turn out to be one query =====
module {
  // CHECK-LABEL: func.func @main_graph
  // CHECK-NOT: hip.multi_head_attention
  // CHECK: hip.gqa
  // CHECK-SAME: no_causal = true
  // CHECK: return
  func.func @main_graph(%q: tensor<1x?x1024xf16>, %k: tensor<1x?x1024xf16>,
                        %v: tensor<1x?x1024xf16>) -> tensor<1x?x1024xf16> {
    %y = "onnx.Attention"(%q, %k, %v)
        {q_num_heads = 16 : si64, kv_num_heads = 16 : si64,
         is_causal = 0 : si64}
        : (tensor<1x?x1024xf16>, tensor<1x?x1024xf16>, tensor<1x?x1024xf16>)
        -> tensor<1x?x1024xf16>
    return %y : tensor<1x?x1024xf16>
  }
}

// -----

// ===== Kept: a softcap =====
module {
  // CHECK-LABEL: func.func @main_graph
  // CHECK-NOT: hip.multi_head_attention
  // CHECK: hip.gqa
  // CHECK-SAME: softcap = 3.000000e+01
  // CHECK: return
  func.func @main_graph(%q: tensor<1x32x1024xf16>, %k: tensor<1x32x1024xf16>,
                        %v: tensor<1x32x1024xf16>) -> tensor<1x32x1024xf16> {
    %y = "onnx.Attention"(%q, %k, %v)
        {q_num_heads = 16 : si64, kv_num_heads = 16 : si64,
         is_causal = 0 : si64, softcap = 3.000000e+01 : f32}
        : (tensor<1x32x1024xf16>, tensor<1x32x1024xf16>, tensor<1x32x1024xf16>)
        -> tensor<1x32x1024xf16>
    return %y : tensor<1x32x1024xf16>
  }
}

// -----

// ===== Kept: causal =====
module {
  // CHECK-LABEL: func.func @main_graph
  // CHECK-NOT: hip.multi_head_attention
  // CHECK: hip.gqa
  // CHECK-NOT: no_causal = true
  // CHECK: return
  func.func @main_graph(%q: tensor<1x32x1024xf16>, %k: tensor<1x32x1024xf16>,
                        %v: tensor<1x32x1024xf16>) -> tensor<1x32x1024xf16> {
    %y = "onnx.Attention"(%q, %k, %v)
        {q_num_heads = 16 : si64, kv_num_heads = 16 : si64,
         is_causal = 1 : si64}
        : (tensor<1x32x1024xf16>, tensor<1x32x1024xf16>, tensor<1x32x1024xf16>)
        -> tensor<1x32x1024xf16>
    return %y : tensor<1x32x1024xf16>
  }
}

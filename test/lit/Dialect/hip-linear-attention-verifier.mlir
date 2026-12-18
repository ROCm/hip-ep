// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --verify-diagnostics --split-input-file %s

func.func @present_window_smaller_than_state_window(%ctx: !hip.context,
    %query: memref<1x3x16xf16, 1>, %key: memref<1x3x8xf16, 1>,
    %value: memref<1x3x10xf16, 1>, %past: memref<7x1x2x4x5xf16, 1>,
    %output: memref<1x3x20xf16, 1>, %present: memref<4x1x2x4x5xf16, 1>) {
  // expected-error @+1 {{present_state dim 0 must match state_window 7, got 4}}
  hip.linear_attention(%ctx)
      ins(%query, %key, %value :
          memref<1x3x16xf16, 1>, memref<1x3x8xf16, 1>, memref<1x3x10xf16, 1>)
      past_state(%past : memref<7x1x2x4x5xf16, 1>)
      outs(%output, %present :
           memref<1x3x20xf16, 1>, memref<4x1x2x4x5xf16, 1>)
      {q_num_heads = 4 : i64, kv_num_heads = 2 : i64,
       state_window = 7 : i64, update_rule = "linear"}
  return
}

// -----

func.func @past_window_smaller_than_state_window(%ctx: !hip.context,
    %query: memref<1x3x16xf16, 1>, %key: memref<1x3x8xf16, 1>,
    %value: memref<1x3x10xf16, 1>, %past: memref<4x1x2x4x5xf16, 1>,
    %output: memref<1x3x20xf16, 1>, %present: memref<7x1x2x4x5xf16, 1>) {
  // expected-error @+1 {{past_state dim 0 must match state_window 7, got 4}}
  hip.linear_attention(%ctx)
      ins(%query, %key, %value :
          memref<1x3x16xf16, 1>, memref<1x3x8xf16, 1>, memref<1x3x10xf16, 1>)
      past_state(%past : memref<4x1x2x4x5xf16, 1>)
      outs(%output, %present :
           memref<1x3x20xf16, 1>, memref<7x1x2x4x5xf16, 1>)
      {q_num_heads = 4 : i64, kv_num_heads = 2 : i64,
       state_window = 7 : i64, update_rule = "linear"}
  return
}

// -----

func.func @windowed_state_missing_window_axis(%ctx: !hip.context,
    %query: memref<1x3x16xf16, 1>, %key: memref<1x3x8xf16, 1>,
    %value: memref<1x3x10xf16, 1>,
    %output: memref<1x3x20xf16, 1>, %present: memref<1x2x4x5xf16, 1>) {
  // expected-error @+1 {{present_state must be rank 5 for state_window 7, got rank 4}}
  hip.linear_attention(%ctx)
      ins(%query, %key, %value :
          memref<1x3x16xf16, 1>, memref<1x3x8xf16, 1>, memref<1x3x10xf16, 1>)
      outs(%output, %present :
           memref<1x3x20xf16, 1>, memref<1x2x4x5xf16, 1>)
      {q_num_heads = 4 : i64, kv_num_heads = 2 : i64,
       state_window = 7 : i64, update_rule = "linear"}
  return
}

// -----

func.func @unwindowed_state_with_window_axis(%ctx: !hip.context,
    %query: memref<1x3x16xf16, 1>, %key: memref<1x3x8xf16, 1>,
    %value: memref<1x3x10xf16, 1>,
    %output: memref<1x3x20xf16, 1>, %present: memref<7x1x2x4x5xf16, 1>) {
  // expected-error @+1 {{present_state must be rank 4 for state_window 0, got rank 5}}
  hip.linear_attention(%ctx)
      ins(%query, %key, %value :
          memref<1x3x16xf16, 1>, memref<1x3x8xf16, 1>, memref<1x3x10xf16, 1>)
      outs(%output, %present :
           memref<1x3x20xf16, 1>, memref<7x1x2x4x5xf16, 1>)
      {q_num_heads = 4 : i64, kv_num_heads = 2 : i64, update_rule = "linear"}
  return
}

// -----

func.func @state_batch_mismatch(%ctx: !hip.context,
    %query: memref<1x3x16xf16, 1>, %key: memref<1x3x8xf16, 1>,
    %value: memref<1x3x10xf16, 1>,
    %output: memref<1x3x20xf16, 1>, %present: memref<7x2x2x4x5xf16, 1>) {
  // expected-error @+1 {{present_state dim 1 must match the query batch 1, got 2}}
  hip.linear_attention(%ctx)
      ins(%query, %key, %value :
          memref<1x3x16xf16, 1>, memref<1x3x8xf16, 1>, memref<1x3x10xf16, 1>)
      outs(%output, %present :
           memref<1x3x20xf16, 1>, memref<7x2x2x4x5xf16, 1>)
      {q_num_heads = 4 : i64, kv_num_heads = 2 : i64,
       state_window = 7 : i64, update_rule = "linear"}
  return
}

// -----

func.func @state_kv_heads_mismatch(%ctx: !hip.context,
    %query: memref<1x3x16xf16, 1>, %key: memref<1x3x8xf16, 1>,
    %value: memref<1x3x10xf16, 1>,
    %output: memref<1x3x20xf16, 1>, %present: memref<7x1x1x4x5xf16, 1>) {
  // expected-error @+1 {{present_state dim 2 must match kv_num_heads 2, got 1}}
  hip.linear_attention(%ctx)
      ins(%query, %key, %value :
          memref<1x3x16xf16, 1>, memref<1x3x8xf16, 1>, memref<1x3x10xf16, 1>)
      outs(%output, %present :
           memref<1x3x20xf16, 1>, memref<7x1x1x4x5xf16, 1>)
      {q_num_heads = 4 : i64, kv_num_heads = 2 : i64,
       state_window = 7 : i64, update_rule = "linear"}
  return
}

// -----

func.func @state_head_dim_k_mismatch(%ctx: !hip.context,
    %query: memref<1x3x16xf16, 1>, %key: memref<1x3x8xf16, 1>,
    %value: memref<1x3x10xf16, 1>,
    %output: memref<1x3x20xf16, 1>, %present: memref<7x1x2x2x5xf16, 1>) {
  // expected-error @+1 {{present_state dim 3 must match the query head size 4, got 2}}
  hip.linear_attention(%ctx)
      ins(%query, %key, %value :
          memref<1x3x16xf16, 1>, memref<1x3x8xf16, 1>, memref<1x3x10xf16, 1>)
      outs(%output, %present :
           memref<1x3x20xf16, 1>, memref<7x1x2x2x5xf16, 1>)
      {q_num_heads = 4 : i64, kv_num_heads = 2 : i64,
       state_window = 7 : i64, update_rule = "linear"}
  return
}

// -----

func.func @past_head_dim_v_mismatch(%ctx: !hip.context,
    %query: memref<1x3x16xf16, 1>, %key: memref<1x3x8xf16, 1>,
    %value: memref<1x3x10xf16, 1>, %past: memref<7x1x2x4x3xf16, 1>,
    %output: memref<1x3x20xf16, 1>, %present: memref<7x1x2x4x5xf16, 1>) {
  // expected-error @+1 {{past_state dim 4 must match present_state dim 4 5, got 3}}
  hip.linear_attention(%ctx)
      ins(%query, %key, %value :
          memref<1x3x16xf16, 1>, memref<1x3x8xf16, 1>, memref<1x3x10xf16, 1>)
      past_state(%past : memref<7x1x2x4x3xf16, 1>)
      outs(%output, %present :
           memref<1x3x20xf16, 1>, memref<7x1x2x4x5xf16, 1>)
      {q_num_heads = 4 : i64, kv_num_heads = 2 : i64,
       state_window = 7 : i64, update_rule = "linear"}
  return
}

// -----

func.func @negative_state_window(%ctx: !hip.context,
    %query: memref<1x3x16xf16, 1>, %key: memref<1x3x8xf16, 1>,
    %value: memref<1x3x10xf16, 1>,
    %output: memref<1x3x20xf16, 1>, %present: memref<1x2x4x5xf16, 1>) {
  // expected-error @+1 {{state_window must be nonnegative, got -1}}
  hip.linear_attention(%ctx)
      ins(%query, %key, %value :
          memref<1x3x16xf16, 1>, memref<1x3x8xf16, 1>, memref<1x3x10xf16, 1>)
      outs(%output, %present :
           memref<1x3x20xf16, 1>, memref<1x2x4x5xf16, 1>)
      {q_num_heads = 4 : i64, kv_num_heads = 2 : i64,
       state_window = -1 : i64, update_rule = "linear"}
  return
}

// -----

func.func @dynamic_batch_window_accepted(%ctx: !hip.context,
    %query: memref<?x3x16xf16, 1>, %key: memref<?x3x8xf16, 1>,
    %value: memref<?x3x10xf16, 1>, %past: memref<7x?x2x4x5xf16, 1>,
    %output: memref<?x3x20xf16, 1>, %present: memref<7x?x2x4x5xf16, 1>) {
  hip.linear_attention(%ctx)
      ins(%query, %key, %value :
          memref<?x3x16xf16, 1>, memref<?x3x8xf16, 1>, memref<?x3x10xf16, 1>)
      past_state(%past : memref<7x?x2x4x5xf16, 1>)
      outs(%output, %present :
           memref<?x3x20xf16, 1>, memref<7x?x2x4x5xf16, 1>)
      {q_num_heads = 4 : i64, kv_num_heads = 2 : i64,
       state_window = 7 : i64, update_rule = "linear"}
  return
}

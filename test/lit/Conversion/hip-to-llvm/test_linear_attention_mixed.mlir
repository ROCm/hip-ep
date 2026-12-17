// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// f16 per-token tensors with an f32 state and decay take the same
// wrap_linear_attention entry as an ordinary op: the io type (HALF = 1) and the
// state type (FLOAT = 0) are separate arguments, followed by the optional gate
// prologue (null / 0 when absent).

// RUN: hip-mlir-opt --convert-hip-to-llvm --cse %s | FileCheck %s

// CHECK-LABEL: llvm.func @mixed_f16_io_f32_state
// CHECK-DAG:     %[[IO:.*]] = llvm.mlir.constant(1 : i64) : i64
// CHECK-DAG:     %[[ST:.*]] = llvm.mlir.constant(0 : i64) : i64
// CHECK-DAG:     %[[NULL:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK:         llvm.call @wrap_linear_attention(
// CHECK-SAME:    %[[IO]], %[[ST]], %[[NULL]], %[[NULL]], %[[ST]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, f32, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i32
// CHECK-NOT:     wrap_linear_attention_mixed
func.func @mixed_f16_io_f32_state(
    %ctx: !hip.context,
    %query: memref<1x1x2048xf16, 1>, %key: memref<1x1x2048xf16, 1>,
    %value: memref<1x1x2048xf16, 1>, %past: memref<1x16x128x128xf32, 1>,
    %decay: memref<1x1x16xf32, 1>, %beta: memref<1x1x16xf16, 1>,
    %output: memref<1x1x2048xf16, 1>, %present: memref<1x16x128x128xf32, 1>) {
  hip.linear_attention(%ctx)
      ins(%query, %key, %value :
          memref<1x1x2048xf16, 1>, memref<1x1x2048xf16, 1>,
          memref<1x1x2048xf16, 1>)
      past_state(%past : memref<1x16x128x128xf32, 1>)
      decay(%decay : memref<1x1x16xf32, 1>)
      beta(%beta : memref<1x1x16xf16, 1>)
      outs(%output, %present :
           memref<1x1x2048xf16, 1>, memref<1x16x128x128xf32, 1>)
      {q_num_heads = 16 : i64, kv_num_heads = 16 : i64,
       scale = 0.0883883461 : f32, update_rule = "gated_delta"}
  return
}

// A gate prologue supplies decay_bias / decay_scale and beta_sigmoid to the
// same call; the decay is the raw f16 projection.
// CHECK-LABEL: llvm.func @gated_f16_io_f32_state
// CHECK-DAG:     %[[IO2:.*]] = llvm.mlir.constant(1 : i64) : i64
// CHECK-DAG:     %[[ST2:.*]] = llvm.mlir.constant(0 : i64) : i64
// CHECK:         llvm.call @wrap_linear_attention(
// CHECK-SAME:    %[[IO2]], %[[ST2]], %{{[0-9]+}}, %{{[0-9]+}}, %[[IO2]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, f32, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i32
// CHECK-NOT:     wrap_linear_attention_gated
func.func @gated_f16_io_f32_state(
    %ctx: !hip.context,
    %query: memref<1x1x2048xf16, 1>, %key: memref<1x1x2048xf16, 1>,
    %value: memref<1x1x2048xf16, 1>, %past: memref<1x16x128x128xf32, 1>,
    %decay: memref<1x1x16xf16, 1>, %bias: memref<16xf32, 1>,
    %dscale: memref<16xf32, 1>, %beta: memref<1x1x16xf16, 1>,
    %output: memref<1x1x2048xf16, 1>, %present: memref<1x16x128x128xf32, 1>) {
  hip.linear_attention(%ctx)
      ins(%query, %key, %value :
          memref<1x1x2048xf16, 1>, memref<1x1x2048xf16, 1>,
          memref<1x1x2048xf16, 1>)
      past_state(%past : memref<1x16x128x128xf32, 1>)
      decay(%decay : memref<1x1x16xf16, 1>)
      beta(%beta : memref<1x1x16xf16, 1>)
      decay_bias(%bias : memref<16xf32, 1>)
      decay_scale(%dscale : memref<16xf32, 1>)
      outs(%output, %present :
           memref<1x1x2048xf16, 1>, memref<1x16x128x128xf32, 1>)
      {q_num_heads = 16 : i64, kv_num_heads = 16 : i64,
       scale = 0.0883883461 : f32, update_rule = "gated_delta",
       beta_sigmoid}
  return
}

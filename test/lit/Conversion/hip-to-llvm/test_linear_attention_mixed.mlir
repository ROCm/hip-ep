// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// f16 per-token tensors with an f32 state and decay lower to
// wrap_linear_attention_mixed: the wrap_linear_attention arguments with
// `type` as the io type (HALF = 1) followed by the state type (FLOAT = 0).

// RUN: hip-mlir-opt --convert-hip-to-llvm --cse %s | FileCheck %s

// CHECK-LABEL: llvm.func @mixed_f16_io_f32_state
// CHECK-DAG:     %[[IO:.*]] = llvm.mlir.constant(1 : i64) : i64
// CHECK-DAG:     %[[ST:.*]] = llvm.mlir.constant(0 : i64) : i64
// CHECK:         llvm.call @wrap_linear_attention_mixed(
// CHECK-SAME:    %[[IO]], %[[ST]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, f32, i64, i64, i64, i64, i64, i64, i64, i64) -> i32
// CHECK-NOT:     @wrap_linear_attention(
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

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s

// hip.mha_flash_prefill -> wrap_mha_flash_prefill(state, query, key, value,
// output, batch, heads, tokens, width, scale, and the key's, value's and
// output's batch and tokens); a dynamic token count is read off each
// operand's own descriptor.

module {
  func.func @mha_flash_prefill_static(
      %ctx: !hip.context,
      %query: memref<1x16x2x72xf16, 1>,
      %key: memref<1x2x16x72xf16, 1>,
      %value: memref<1x2x16x72xf16, 1>,
      %output: memref<1x16x2x72xf16, 1>) {
    // CHECK-LABEL: llvm.func @mha_flash_prefill_static
    // CHECK-DAG: llvm.mlir.constant(16 : i64)
    // CHECK-DAG: llvm.mlir.constant(72 : i64)
    // CHECK: llvm.call @wrap_mha_flash_prefill
    hip.mha_flash_prefill(%ctx) ins(%query, %key, %value : memref<1x16x2x72xf16, 1>,
                                    memref<1x2x16x72xf16, 1>, memref<1x2x16x72xf16, 1>)
                                outs(%output : memref<1x16x2x72xf16, 1>) {scale = 0.117851131 : f32}
    return
  }

  func.func @mha_flash_prefill_dynamic(
      %ctx: !hip.context,
      %query: memref<1x?x16x72xf16, 1>,
      %key: memref<1x16x?x72xf16, 1>,
      %value: memref<1x16x?x72xf16, 1>,
      %output: memref<1x?x16x72xf16, 1>) {
    // CHECK-LABEL: llvm.func @mha_flash_prefill_dynamic
    // CHECK: llvm.extractvalue {{.*}}[3, 1]
    // CHECK: llvm.extractvalue {{.*}}[3, 2]
    // CHECK: llvm.call @wrap_mha_flash_prefill({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, f32, i64, i64, i64, i64, i64, i64) -> i32
    hip.mha_flash_prefill(%ctx) ins(%query, %key, %value : memref<1x?x16x72xf16, 1>,
                                    memref<1x16x?x72xf16, 1>, memref<1x16x?x72xf16, 1>)
                                outs(%output : memref<1x?x16x72xf16, 1>) {scale = 0.117851131 : f32}
    return
  }
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --convert-hip-to-llvm %s | FileCheck %s
// REQUIRES: hip_ggml

// The indexer's operands, then the tokens, heads, width, keys, the mask's
// rows and the key's and mask's element bytes.
// CHECK-LABEL: llvm.func @lightning_indexer(
// CHECK: llvm.call @wrap_lightning_indexer({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> i32
func.func @lightning_indexer(%ctx: !hip.context,
                             %q: memref<1x?x4x128xf32, 1>,
                             %k: memref<1x?x1x128xf16, 1>,
                             %w: memref<1x1x?x4xf32, 1>,
                             %mask: memref<1x1x1x?xf16, 1>,
                             %out: memref<1x1x?x?xf32, 1>) {
  hip.lightning_indexer(%ctx) ins(%q, %k, %w, %mask : memref<1x?x4x128xf32, 1>,
      memref<1x?x1x128xf16, 1>, memref<1x1x?x4xf32, 1>,
      memref<1x1x1x?xf16, 1>)
      outs(%out : memref<1x1x?x?xf32, 1>)
  return
}

// The rows, their length and k.
// CHECK-LABEL: llvm.func @select_top_k(
// CHECK: llvm.call @wrap_select_top_k({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i32
func.func @select_top_k(%ctx: !hip.context, %x: memref<1x1x4x48xf32, 1>,
                        %picks: memref<1x1x4x40xi32, 1>) {
  hip.select_top_k(%ctx) ins(%x : memref<1x1x4x48xf32, 1>)
      outs(%picks : memref<1x1x4x40xi32, 1>)
  return
}

// The mask's and picks' rows, the optional scores, blocks and extra cells
// (null when absent) and their extents.
// CHECK-LABEL: llvm.func @top_k_mask(
// CHECK: llvm.mlir.zero
// CHECK: llvm.call @wrap_top_k_mask(
func.func @top_k_mask(%ctx: !hip.context, %mask: memref<1x?xf16, 1>,
                      %picks: memref<?x8xi32, 1>,
                      %out: memref<?x?xf16, 1>) {
  hip.top_k_mask(%ctx) ins(%mask, %picks : memref<1x?xf16, 1>,
      memref<?x8xi32, 1>)
      outs(%out : memref<?x?xf16, 1>)
  return
}

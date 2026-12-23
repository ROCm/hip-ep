// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// GGML's selective scan calls its wrapper with bare pointers, the state rows,
// the sequences and tokens, the heads and their width, the groups and the
// state width; then x, B and C each as its first element and its sequence and
// token strides (they may be columns of one packed row), and the optional D
// skip, dt bias and final states (null here).
//
// REQUIRES: hip_ggml
// RUN: hip-mlir-opt --convert-hip-to-llvm %s | FileCheck %s

// CHECK-LABEL: llvm.func @scan
// CHECK: llvm.call @wrap_ssm_scan({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
func.func @scan(%ctx: !hip.context, %s: memref<3x4x8x16xf32, 1>,
                %x: memref<1x?x4x8xf32, 1>, %dt: memref<1x1x?x4xf32, 1>,
                %a: memref<1x1x4x1xf32, 1>, %b: memref<1x?x2x16xf32, 1>,
                %c: memref<1x?x2x16xf32, 1>, %ids: memref<1x1x1x1xi32, 1>,
                %out: memref<1x1x1x?xf32, 1>) {
  hip.ssm_scan(%ctx) ins(%s, %x, %dt, %a, %b, %c, %ids
      : memref<3x4x8x16xf32, 1>, memref<1x?x4x8xf32, 1>,
        memref<1x1x?x4xf32, 1>, memref<1x1x4x1xf32, 1>,
        memref<1x?x2x16xf32, 1>, memref<1x?x2x16xf32, 1>,
        memref<1x1x1x1xi32, 1>)
    outs(%out : memref<1x1x1x?xf32, 1>)
  return
}

// With the D skip, the dt bias and the final states' own buffer, the last
// three pointers are theirs rather than null.
// CHECK-LABEL: llvm.func @scan_fused
// CHECK-NOT: llvm.mlir.zero
// CHECK: llvm.call @wrap_ssm_scan(
func.func @scan_fused(%ctx: !hip.context, %s: memref<1x4x8x16xf32, 1>,
                      %x: memref<1x?x4x8xf32, 1>, %dt: memref<1x1x?x4xf32, 1>,
                      %a: memref<1x1x4x1xf32, 1>, %b: memref<1x?x2x16xf32, 1>,
                      %c: memref<1x?x2x16xf32, 1>,
                      %ids: memref<1x1x1x1xi32, 1>, %d: memref<4xf32, 1>,
                      %bias: memref<4xf32, 1>, %out: memref<1x1x1x?xf32, 1>,
                      %final: memref<1x4x8x16xf32, 1>) {
  hip.ssm_scan(%ctx) ins(%s, %x, %dt, %a, %b, %c, %ids
      : memref<1x4x8x16xf32, 1>, memref<1x?x4x8xf32, 1>,
        memref<1x1x?x4xf32, 1>, memref<1x1x4x1xf32, 1>,
        memref<1x?x2x16xf32, 1>, memref<1x?x2x16xf32, 1>,
        memref<1x1x1x1xi32, 1>)
    skip(%d : memref<4xf32, 1>) dt_bias(%bias : memref<4xf32, 1>)
    outs(%out, %final : memref<1x1x1x?xf32, 1>, memref<1x4x8x16xf32, 1>)
  return
}

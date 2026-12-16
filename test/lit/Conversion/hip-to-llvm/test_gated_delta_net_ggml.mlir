// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// GGML's gated delta rule calls its wrappers with bare pointers, the value's
// sequences and tokens, the query's heads, the value's heads and width, the
// snapshots kept - and, writing them into a cache, the cache it copies (or
// null), where the slots begin, how far apart, and the cache's size.
//
// REQUIRES: hip_ggml
// RUN: hip-mlir-opt --convert-hip-to-llvm %s | FileCheck %s

// CHECK-LABEL: llvm.func @packed
// CHECK: llvm.call @wrap_gated_delta_net_ggml({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i32
func.func @packed(%ctx: !hip.context, %q: memref<1x?x16x128xf32, 1>,
                  %k: memref<1x?x16x128xf32, 1>, %v: memref<1x?x32x128xf32, 1>,
                  %g: memref<1x?x32x1xf32, 1>, %b: memref<1x?x32x1xf32, 1>,
                  %s: memref<1x32x128x128xf32, 1>,
                  %out: memref<1x1x?x4096xf32, 1>) {
  hip.gated_delta_net_ggml(%ctx)
    ins(%q, %k, %v, %g, %b, %s : memref<1x?x16x128xf32, 1>,
        memref<1x?x16x128xf32, 1>, memref<1x?x32x128xf32, 1>,
        memref<1x?x32x1xf32, 1>, memref<1x?x32x1xf32, 1>,
        memref<1x32x128x128xf32, 1>)
    outs(%out : memref<1x1x?x4096xf32, 1>) {snapshots = 4 : i64}
  return
}

// CHECK-LABEL: llvm.func @into_cache
// CHECK: %[[NULL:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK: %[[FIRST:.*]] = llvm.mlir.constant(1024 : i64) : i64
// CHECK-NEXT: %[[STRIDE:.*]] = llvm.mlir.constant(524288 : i64) : i64
// CHECK-NEXT: %[[SIZE:.*]] = llvm.mlir.constant(2097152 : i64) : i64
// CHECK: llvm.call @wrap_gated_delta_net_ggml_cache(%{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[NULL]], {{.*}}, %[[FIRST]], %[[STRIDE]], %[[SIZE]])
func.func @into_cache(%ctx: !hip.context, %q: memref<1x?x16x128xf32, 1>,
                      %k: memref<1x?x16x128xf32, 1>,
                      %v: memref<1x?x32x128xf32, 1>,
                      %g: memref<1x?x32x1xf32, 1>, %b: memref<1x?x32x1xf32, 1>,
                      %s: memref<1x32x128x128xf32, 1>,
                      %out: memref<1x1x?x4096xf32, 1>,
                      %cache: memref<1x1x4x524288xf32, 1>) {
  hip.gated_delta_net_ggml_cache(%ctx)
    ins(%q, %k, %v, %g, %b, %s : memref<1x?x16x128xf32, 1>,
        memref<1x?x16x128xf32, 1>, memref<1x?x32x128xf32, 1>,
        memref<1x?x32x1xf32, 1>, memref<1x?x32x1xf32, 1>,
        memref<1x32x128x128xf32, 1>)
    outs(%out, %cache : memref<1x1x?x4096xf32, 1>,
         memref<1x1x4x524288xf32, 1>)
    {snapshots = 2 : i64, first_element = 1024 : i64,
     slot_stride = 524288 : i64}
  return
}

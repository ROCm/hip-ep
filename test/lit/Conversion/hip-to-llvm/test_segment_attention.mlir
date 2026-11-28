// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s

// hip.segment_attention lowers to one hip_segment_attention call: seven
// buffers (ctx, query, key, value, q_ids, k_ids, output), then Sq, Skv, H and
// D (query axes 0 / 2, key axis 1), the two id lengths, and the scale as f32.

module {
  func.func @dynamic(%ctx: !hip.context, %q: memref<?x16x72xf16, 1>, %k: memref<16x?x72xf16, 1>,
                     %v: memref<16x?x72xf16, 1>, %ids: memref<?xi64, 1>, %out: memref<?x16x72xf16, 1>) {
    // CHECK-LABEL: llvm.func @dynamic
    // CHECK: %[[SQ:.*]] = llvm.extractvalue %[[Q:[0-9]+]][3, 0]
    // CHECK: %[[H:.*]] = llvm.extractvalue %[[Q]][3, 1]
    // CHECK: %[[D:.*]] = llvm.extractvalue %[[Q]][3, 2]
    // CHECK: %[[SKV:.*]] = llvm.extractvalue %{{.*}}[3, 1]
    // CHECK: %[[SCALE:.*]] = llvm.mlir.constant(1.250000e-01 : f32) : f32
    // CHECK: llvm.call @hip_segment_attention(%arg0, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[SQ]], %[[SKV]], %[[H]], %[[D]], %{{.*}}, %{{.*}}, %[[SCALE]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, f32) -> ()
    hip.segment_attention(%ctx) ins(%q, %k, %v, %ids, %ids : memref<?x16x72xf16, 1>,
        memref<16x?x72xf16, 1>, memref<16x?x72xf16, 1>, memref<?xi64, 1>, memref<?xi64, 1>)
        outs(%out : memref<?x16x72xf16, 1>) {scale = 1.250000e-01 : f32}
    return
  }
}

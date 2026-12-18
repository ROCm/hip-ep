// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: split-file %s %t
// RUN: hip-mlir-opt --convert-hip-to-llvm %t/offload.mlir | FileCheck %s
// RUN: not hip-mlir-opt --convert-hip-to-llvm %t/mixed.mlir 2>&1 | FileCheck %s --check-prefix=ERR
// RUN: not hip-mlir-opt --convert-hip-to-llvm %t/mixed_zp.mlir 2>&1 | FileCheck %s --check-prefix=ERR

// CHECK-LABEL: llvm.func @offload
// CHECK:      %[[INFO:.*]] = llvm.alloca %{{.*}} x !llvm.array<10 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
// CHECK-NEXT: %[[P0:.*]] = llvm.getelementptr %[[INFO]][0] : (!llvm.ptr) -> !llvm.ptr, i64
// CHECK-NEXT: %[[V0:.*]] = llvm.mlir.constant(101 : i64) : i64
// CHECK-NEXT: llvm.store %[[V0]], %[[P0]] : i64, !llvm.ptr
// CHECK-NEXT: %[[P1:.*]] = llvm.getelementptr %[[INFO]][1] : (!llvm.ptr) -> !llvm.ptr, i64
// CHECK-NEXT: %[[V1:.*]] = llvm.mlir.constant(102 : i64) : i64
// CHECK-NEXT: llvm.store %[[V1]], %[[P1]] : i64, !llvm.ptr
// CHECK-NEXT: %[[P2:.*]] = llvm.getelementptr %[[INFO]][2] : (!llvm.ptr) -> !llvm.ptr, i64
// CHECK-NEXT: %[[V2:.*]] = llvm.mlir.constant(103 : i64) : i64
// CHECK-NEXT: llvm.store %[[V2]], %[[P2]] : i64, !llvm.ptr
// CHECK-NEXT: %[[P3:.*]] = llvm.getelementptr %[[INFO]][3] : (!llvm.ptr) -> !llvm.ptr, i64
// CHECK-NEXT: %[[V3:.*]] = llvm.mlir.constant(104 : i64) : i64
// CHECK-NEXT: llvm.store %[[V3]], %[[P3]] : i64, !llvm.ptr
// CHECK-NEXT: %[[P4:.*]] = llvm.getelementptr %[[INFO]][4] : (!llvm.ptr) -> !llvm.ptr, i64
// CHECK-NEXT: %[[V4:.*]] = llvm.mlir.constant(105 : i64) : i64
// CHECK-NEXT: llvm.store %[[V4]], %[[P4]] : i64, !llvm.ptr
// CHECK-NEXT: %[[P5:.*]] = llvm.getelementptr %[[INFO]][5] : (!llvm.ptr) -> !llvm.ptr, i64
// CHECK-NEXT: %[[V5:.*]] = llvm.mlir.constant(106 : i64) : i64
// CHECK-NEXT: llvm.store %[[V5]], %[[P5]] : i64, !llvm.ptr
// CHECK-NEXT: %[[P6:.*]] = llvm.getelementptr %[[INFO]][6] : (!llvm.ptr) -> !llvm.ptr, i64
// CHECK-NEXT: %[[V6:.*]] = llvm.mlir.constant(-1 : i64) : i64
// CHECK-NEXT: llvm.store %[[V6]], %[[P6]] : i64, !llvm.ptr
// CHECK-NEXT: %[[P7:.*]] = llvm.getelementptr %[[INFO]][7] : (!llvm.ptr) -> !llvm.ptr, i64
// CHECK-NEXT: %[[V7:.*]] = llvm.mlir.constant(-1 : i64) : i64
// CHECK-NEXT: llvm.store %[[V7]], %[[P7]] : i64, !llvm.ptr
// CHECK-NEXT: %[[P8:.*]] = llvm.getelementptr %[[INFO]][8] : (!llvm.ptr) -> !llvm.ptr, i64
// CHECK-NEXT: %[[V8:.*]] = llvm.mlir.constant(7 : i64) : i64
// CHECK-NEXT: llvm.store %[[V8]], %[[P8]] : i64, !llvm.ptr
// CHECK-NEXT: %[[P9:.*]] = llvm.getelementptr %[[INFO]][9] : (!llvm.ptr) -> !llvm.ptr, i64
// CHECK-NEXT: %[[V9:.*]] = llvm.mlir.constant(13 : i64) : i64
// CHECK-NEXT: llvm.store %[[V9]], %[[P9]] : i64, !llvm.ptr
// CHECK-NEXT: %[[W1:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK-NEXT: %[[S1:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK-NEXT: %[[B1:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK-NEXT: %[[W2:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK-NEXT: %[[S2:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK-NEXT: %[[B2:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK-NEXT: llvm.call @wrap_qmoe(%arg0, %{{[0-9]+}}, %{{[0-9]+}}, %{{[0-9]+}}, %[[W1]], %[[S1]], %[[B1]], %[[W2]], %[[S2]], %[[B2]], {{.*}}, %[[INFO]]) : (!llvm.ptr, {{.*}}, f32, f32, !llvm.ptr) -> i32

// CHECK-LABEL: llvm.func @offload_zp
// CHECK:      %[[ZINFO:.*]] = llvm.alloca %{{.*}} x !llvm.array<10 x i64> {alignment = 8 : i64} : (i64) -> !llvm.ptr
// CHECK:      %[[ZP6:.*]] = llvm.getelementptr %[[ZINFO]][6] : (!llvm.ptr) -> !llvm.ptr, i64
// CHECK-NEXT: %[[ZV6:.*]] = llvm.mlir.constant(107 : i64) : i64
// CHECK-NEXT: llvm.store %[[ZV6]], %[[ZP6]] : i64, !llvm.ptr
// CHECK-NEXT: %[[ZP7:.*]] = llvm.getelementptr %[[ZINFO]][7] : (!llvm.ptr) -> !llvm.ptr, i64
// CHECK-NEXT: %[[ZV7:.*]] = llvm.mlir.constant(108 : i64) : i64
// CHECK-NEXT: llvm.store %[[ZV7]], %[[ZP7]] : i64, !llvm.ptr
// CHECK-COUNT-4: llvm.mlir.zero : !llvm.ptr
// CHECK-NEXT: %[[Z1:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK-NEXT: %[[Z2:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK-NEXT: llvm.call @wrap_qmoe(%arg0, {{(%[0-9]+, )+}}%[[Z1]], %[[Z2]], {{.*}}, %[[ZINFO]]) : (!llvm.ptr, {{.*}}, f32, f32, !llvm.ptr) -> i32

// ERR: error: 'hip.qmoe' op expert offload needs every fc1/fc2 weight, scale, bias, and zero point disk-resident and a hip.expert_offload_node attribute

//--- offload.mlir
func.func @offload(%ctx: !hip.context, %x: memref<1x2x64xf16, 1>,
                   %r: memref<2x4xf16, 1>, %out: memref<1x2x64xf16, 1>) {
  %i1 = arith.constant 101 : i64
  %i2 = arith.constant 102 : i64
  %i3 = arith.constant 103 : i64
  %i4 = arith.constant 104 : i64
  %i5 = arith.constant 105 : i64
  %i6 = arith.constant 106 : i64
  %w1 = hip.get_constant(%ctx, %i1) {hip.disk_resident} : memref<4x64x16xui8, 1>
  %s1 = hip.get_constant(%ctx, %i2) {hip.disk_resident} : memref<4x64x2xf16, 1>
  %b1 = hip.get_constant(%ctx, %i3) {hip.disk_resident} : memref<4x64xf16, 1>
  %w2 = hip.get_constant(%ctx, %i4) {hip.disk_resident} : memref<4x64x8xui8, 1>
  %s2 = hip.get_constant(%ctx, %i5) {hip.disk_resident} : memref<4x64x1xf16, 1>
  %b2 = hip.get_constant(%ctx, %i6) {hip.disk_resident} : memref<4x64xf16, 1>
  hip.qmoe(%ctx) ins(%x, %r, %w1, %s1, %w2, %s2 : memref<1x2x64xf16, 1>, memref<2x4xf16, 1>, memref<4x64x16xui8, 1>, memref<4x64x2xf16, 1>, memref<4x64x8xui8, 1>, memref<4x64x1xf16, 1>)
      fc1_bias(%b1 : memref<4x64xf16, 1>) fc2_bias(%b2 : memref<4x64xf16, 1>)
      outs(%out : memref<1x2x64xf16, 1>)
      {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32, activation_type = "swiglu", block_size = 32 : i64, expert_weight_bits = 2 : i64, hip.expert_offload_node = array<i64: 7, 13>, k = 2 : i64, normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64, swiglu_limit = 7.0 : f32, use_sparse_mixer = 0 : i64}
  return
}

func.func @offload_zp(%ctx: !hip.context, %x: memref<1x2x64xf16, 1>,
                      %r: memref<2x4xf16, 1>, %out: memref<1x2x64xf16, 1>) {
  %i1 = arith.constant 101 : i64
  %i2 = arith.constant 102 : i64
  %i4 = arith.constant 104 : i64
  %i5 = arith.constant 105 : i64
  %i7 = arith.constant 107 : i64
  %i8 = arith.constant 108 : i64
  %w1 = hip.get_constant(%ctx, %i1) {hip.disk_resident} : memref<4x64x16xui8, 1>
  %s1 = hip.get_constant(%ctx, %i2) {hip.disk_resident} : memref<4x64x2xf16, 1>
  %w2 = hip.get_constant(%ctx, %i4) {hip.disk_resident} : memref<4x64x8xui8, 1>
  %s2 = hip.get_constant(%ctx, %i5) {hip.disk_resident} : memref<4x64x1xf16, 1>
  %z1 = hip.get_constant(%ctx, %i7) {hip.disk_resident} : memref<4x64x1xui8, 1>
  %z2 = hip.get_constant(%ctx, %i8) {hip.disk_resident} : memref<4x64x1xui8, 1>
  hip.qmoe(%ctx) ins(%x, %r, %w1, %s1, %w2, %s2 : memref<1x2x64xf16, 1>, memref<2x4xf16, 1>, memref<4x64x16xui8, 1>, memref<4x64x2xf16, 1>, memref<4x64x8xui8, 1>, memref<4x64x1xf16, 1>)
      fc1_zero_points(%z1 : memref<4x64x1xui8, 1>) fc2_zero_points(%z2 : memref<4x64x1xui8, 1>)
      outs(%out : memref<1x2x64xf16, 1>)
      {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32, activation_type = "swiglu", block_size = 32 : i64, expert_weight_bits = 2 : i64, hip.expert_offload_node = array<i64: 0, 1>, k = 2 : i64, normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64, swiglu_limit = 7.0 : f32, use_sparse_mixer = 0 : i64}
  return
}

//--- mixed.mlir
func.func @mixed(%ctx: !hip.context, %x: memref<1x2x64xf16, 1>,
                 %r: memref<2x4xf16, 1>, %s1: memref<4x64x2xf16, 1>,
                 %w2: memref<4x64x8xui8, 1>, %s2: memref<4x64x1xf16, 1>,
                 %out: memref<1x2x64xf16, 1>) {
  %i1 = arith.constant 101 : i64
  %w1 = hip.get_constant(%ctx, %i1) {hip.disk_resident} : memref<4x64x16xui8, 1>
  hip.qmoe(%ctx) ins(%x, %r, %w1, %s1, %w2, %s2 : memref<1x2x64xf16, 1>, memref<2x4xf16, 1>, memref<4x64x16xui8, 1>, memref<4x64x2xf16, 1>, memref<4x64x8xui8, 1>, memref<4x64x1xf16, 1>)
      outs(%out : memref<1x2x64xf16, 1>)
      {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32, activation_type = "swiglu", block_size = 32 : i64, expert_weight_bits = 2 : i64, hip.expert_offload_node = array<i64: 0, 1>, k = 2 : i64, normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64, swiglu_limit = 7.0 : f32, use_sparse_mixer = 0 : i64}
  return
}

//--- mixed_zp.mlir
func.func @mixed_zp(%ctx: !hip.context, %x: memref<1x2x64xf16, 1>,
                    %r: memref<2x4xf16, 1>, %z1: memref<4x64x1xui8, 1>,
                    %z2: memref<4x64x1xui8, 1>, %out: memref<1x2x64xf16, 1>) {
  %i1 = arith.constant 101 : i64
  %i2 = arith.constant 102 : i64
  %i4 = arith.constant 104 : i64
  %i5 = arith.constant 105 : i64
  %w1 = hip.get_constant(%ctx, %i1) {hip.disk_resident} : memref<4x64x16xui8, 1>
  %s1 = hip.get_constant(%ctx, %i2) {hip.disk_resident} : memref<4x64x2xf16, 1>
  %w2 = hip.get_constant(%ctx, %i4) {hip.disk_resident} : memref<4x64x8xui8, 1>
  %s2 = hip.get_constant(%ctx, %i5) {hip.disk_resident} : memref<4x64x1xf16, 1>
  hip.qmoe(%ctx) ins(%x, %r, %w1, %s1, %w2, %s2 : memref<1x2x64xf16, 1>, memref<2x4xf16, 1>, memref<4x64x16xui8, 1>, memref<4x64x2xf16, 1>, memref<4x64x8xui8, 1>, memref<4x64x1xf16, 1>)
      fc1_zero_points(%z1 : memref<4x64x1xui8, 1>) fc2_zero_points(%z2 : memref<4x64x1xui8, 1>)
      outs(%out : memref<1x2x64xf16, 1>)
      {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32, activation_type = "swiglu", block_size = 32 : i64, expert_weight_bits = 2 : i64, hip.expert_offload_node = array<i64: 0, 1>, k = 2 : i64, normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64, swiglu_limit = 7.0 : f32, use_sparse_mixer = 0 : i64}
  return
}

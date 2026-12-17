// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
// REQUIRES: hip-batch-fusions
// RUN: env HIPDNN_EP_RESIDUAL_RMS_DUAL=1 hip-mlir-opt --hip-promote-strided-operands %s | FileCheck %s
// RUN: env HIPDNN_EP_RESIDUAL_RMS_DUAL=0 hip-mlir-opt --hip-promote-strided-operands %s | FileCheck %s --check-prefix=OFF

// OFF-LABEL: func.func @publish_both
// OFF-NOT: hipdnn_ep_residual_rms_dual_f16
// OFF: hip.add
// OFF: hip.rms_norm
// OFF: return

// CHECK-LABEL: func.func @publish_both
// CHECK: arith.cmpi
// CHECK: scf.if
// CHECK: llvm.call @hipdnn_ep_residual_rms_dual_f16
// CHECK: llvm.call @hipdnn_ep_state_set_error_flag
// CHECK: scf.if
// CHECK: hip.add
// CHECK: hip.cast
// CHECK: hip.rms_norm
// CHECK: hip.cast
// CHECK: memref.copy
func.func @publish_both(%ctx: !hip.context, %b: index, %s: index,
    %x: memref<?x?x1024xf16>, %y: memref<?x?x1024xf16>,
    %gain: memref<1024xf32>, %dst: memref<?x?x1024xf16>) {
  %sum = memref.alloc(%b, %s) : memref<?x?x1024xf16>
  %wide = memref.alloc(%b, %s) : memref<?x?x1024xf32>
  %norm = memref.alloc(%b, %s) : memref<?x?x1024xf32>
  %out = memref.alloc(%b, %s) : memref<?x?x1024xf16>
  hip.add(%ctx) ins(%x, %y : memref<?x?x1024xf16>, memref<?x?x1024xf16>)
      outs(%sum : memref<?x?x1024xf16>)
  hip.cast(%ctx) ins(%sum : memref<?x?x1024xf16>)
      outs(%wide : memref<?x?x1024xf32>) {to = 1 : i64}
  hip.rms_norm(%ctx) ins(%wide, %gain : memref<?x?x1024xf32>, memref<1024xf32>)
      outs(%norm : memref<?x?x1024xf32>) {axis = -1 : i64, epsilon = 1.0e-6 : f32, stash_type = 1 : i64}
  hip.cast(%ctx) ins(%norm : memref<?x?x1024xf32>)
      outs(%out : memref<?x?x1024xf16>) {to = 10 : i64}
  memref.copy %sum, %dst : memref<?x?x1024xf16> to memref<?x?x1024xf16>
  memref.copy %out, %y : memref<?x?x1024xf16> to memref<?x?x1024xf16>
  memref.dealloc %sum : memref<?x?x1024xf16>
  memref.dealloc %wide : memref<?x?x1024xf32>
  memref.dealloc %norm : memref<?x?x1024xf32>
  memref.dealloc %out : memref<?x?x1024xf16>
  return
}

// The alias precedes the writer and remains live across normalization.
// CHECK-LABEL: func.func @live_float_view
// CHECK-NOT: llvm.call @hipdnn_ep_residual_rms_dual_f16
// CHECK: hip.add
// CHECK: hip.rms_norm
// CHECK: memref.load

func.func @live_float_view(%ctx: !hip.context, %b: index, %s: index,
    %x: memref<?x?x1024xf16>, %y: memref<?x?x1024xf16>,
    %gain: memref<1024xf32>, %dst: memref<?x?x1024xf16>) {
  %sum = memref.alloc(%b, %s) : memref<?x?x1024xf16>
  %wide = memref.alloc(%b, %s) : memref<?x?x1024xf32>
  %norm = memref.alloc(%b, %s) : memref<?x?x1024xf32>
  %out = memref.alloc(%b, %s) : memref<?x?x1024xf16>
  %alias = memref.cast %wide : memref<?x?x1024xf32> to memref<?x?x?xf32>
  hip.add(%ctx) ins(%x, %y : memref<?x?x1024xf16>, memref<?x?x1024xf16>)
      outs(%sum : memref<?x?x1024xf16>)
  hip.cast(%ctx) ins(%sum : memref<?x?x1024xf16>)
      outs(%wide : memref<?x?x1024xf32>) {to = 1 : i64}
  hip.rms_norm(%ctx) ins(%wide, %gain : memref<?x?x1024xf32>, memref<1024xf32>)
      outs(%norm : memref<?x?x1024xf32>) {axis = -1 : i64, epsilon = 1.0e-6 : f32, stash_type = 1 : i64}
  hip.cast(%ctx) ins(%norm : memref<?x?x1024xf32>)
      outs(%out : memref<?x?x1024xf16>) {to = 10 : i64}
  %c0 = arith.constant 0 : index
  %seen = memref.load %alias[%c0, %c0, %c0] : memref<?x?x?xf32>
  memref.store %seen, %gain[%c0] : memref<1024xf32>
  memref.copy %sum, %dst : memref<?x?x1024xf16> to memref<?x?x1024xf16>
  memref.copy %out, %y : memref<?x?x1024xf16> to memref<?x?x1024xf16>
  memref.dealloc %sum : memref<?x?x1024xf16>
  memref.dealloc %wide : memref<?x?x1024xf32>
  memref.dealloc %norm : memref<?x?x1024xf32>
  memref.dealloc %out : memref<?x?x1024xf16>
  return
}

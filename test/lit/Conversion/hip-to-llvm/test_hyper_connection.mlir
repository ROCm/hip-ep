// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s

// Without quant_outs and gate_ins those pointers are null. Buffers are
// arguments so the only llvm.mlir.zero ops are those pointers.
// CHECK-LABEL: llvm.func @pre_mix(
// CHECK: %[[N0:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK-NEXT: %[[N1:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK-NEXT: %[[N2:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK-NEXT: %[[N3:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK-NEXT: %[[N4:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK: llvm.call @wrap_hyper_connection_pre_mix({{.*}}, %[[N0]], %[[N1]], %[[N2]], %[[N3]], %[[N4]], {{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, f64, f64) -> i32
func.func @pre_mix(%ctx: !hip.context, %x: memref<1x4x10240xf16, 1>,
                   %g: memref<1x4x10240xf16, 1>, %y: memref<1x4x2560xf16, 1>) {
  hip.hyper_connection_pre_mix(%ctx)
      ins(%x, %g : memref<1x4x10240xf16, 1>, memref<1x4x10240xf16, 1>)
      outs(%y : memref<1x4x2560xf16, 1>)
      {branches = 4 : i64, flattened = 1 : i64, gate_layout = "feature",
       hidden = 2560 : i64, reduction_scale = 2.500000e-01 : f32}
  return
}

// The quantized-copy pointers come from the buffers; only the three
// gate pointers are null.
// CHECK-LABEL: llvm.func @pre_mix_quant(
// CHECK: %[[G0:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK-NEXT: %[[G1:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK-NEXT: %[[G2:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK-NOT: llvm.mlir.zero
// CHECK: llvm.call @wrap_hyper_connection_pre_mix({{.*}}, %[[G0]], %[[G1]], %[[G2]], {{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, f64, f64) -> i32
func.func @pre_mix_quant(%ctx: !hip.context, %x: memref<1x1x10240xf16, 1>,
                         %g: memref<1x1x10240xf16, 1>,
                         %y: memref<1x1x2560xf16, 1>,
                         %q: memref<1x1x2560xi8, 1>,
                         %s: memref<1x1x80xf32, 1>) {
  hip.hyper_connection_pre_mix(%ctx)
      ins(%x, %g : memref<1x1x10240xf16, 1>, memref<1x1x10240xf16, 1>)
      outs(%y : memref<1x1x2560xf16, 1>)
      quant_outs(%q, %s : memref<1x1x2560xi8, 1>, memref<1x1x80xf32, 1>)
      {branches = 4 : i64, flattened = 1 : i64, gate_layout = "feature",
       hidden = 2560 : i64, reduction_scale = 2.500000e-01 : f32,
       quant_block_size = 32 : i64}
  return
}

// CHECK-LABEL: llvm.func @post_mix_norm_quant
// CHECK: llvm.call @wrap_hyper_connection_post_mix_norm({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, f32, !llvm.ptr, !llvm.ptr) -> i32
func.func @post_mix_norm_quant(%ctx: !hip.context) {
  %x = memref.alloc() : memref<1x1x10240xf16, 1>
  %b = memref.alloc() : memref<1x1x2560xf16, 1>
  %g = memref.alloc() : memref<1x1x4xf16, 1>
  %w = memref.alloc() : memref<10240xf16, 1>
  %r = memref.alloc() : memref<1x1x10240xf16, 1>
  %n = memref.alloc() : memref<1x1x10240xf16, 1>
  %q = memref.alloc() : memref<1x1x10240xi8, 1>
  %s = memref.alloc() : memref<1x1x320xf32, 1>
  hip.hyper_connection_post_mix_norm(%ctx)
      ins(%x, %b, %g, %w : memref<1x1x10240xf16, 1>, memref<1x1x2560xf16, 1>,
          memref<1x1x4xf16, 1>, memref<10240xf16, 1>)
      outs(%r, %n : memref<1x1x10240xf16, 1>, memref<1x1x10240xf16, 1>)
      quant_outs(%q, %s : memref<1x1x10240xi8, 1>, memref<1x1x320xf32, 1>)
      {branches = 4 : i64, epsilon = 1.0e-06 : f32, flattened = 1 : i64,
       gate_activation = 1 : i64, gate_layout = "branch", hidden = 2560 : i64,
       quant_block_size = 32 : i64}
  return
}

// CHECK-LABEL: llvm.func @post_mix
// CHECK: llvm.mlir.zero : !llvm.ptr
// CHECK: llvm.call @wrap_hyper_connection_post_mix({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i32
func.func @post_mix(%ctx: !hip.context) {
  %x = memref.alloc() : memref<1x4x10240xf16, 1>
  %b = memref.alloc() : memref<1x4x2560xf16, 1>
  %g = memref.alloc() : memref<1x4x4xf16, 1>
  %y = memref.alloc() : memref<1x4x10240xf16, 1>
  hip.hyper_connection_post_mix(%ctx)
      ins(%x, %b, %g : memref<1x4x10240xf16, 1>, memref<1x4x2560xf16, 1>, memref<1x4x4xf16, 1>)
      outs(%y : memref<1x4x10240xf16, 1>)
      {branches = 4 : i64, flattened = 1 : i64, gate_layout = "branch", hidden = 2560 : i64}
  return
}

// CHECK-LABEL: llvm.func @post_mix_stream
// CHECK: llvm.call @wrap_hyper_connection_post_mix
func.func @post_mix_stream(%ctx: !hip.context) {
  %x = memref.alloc() : memref<2x3x4x8xf32, 1>
  %b = memref.alloc() : memref<2x3x8xf32, 1>
  %g = memref.alloc() : memref<2x3x4x8xf32, 1>
  %m = memref.alloc() : memref<2x3x4x4xf32, 1>
  %y = memref.alloc() : memref<2x3x4x8xf32, 1>
  hip.hyper_connection_post_mix(%ctx)
      ins(%x, %b, %g, %m : memref<2x3x4x8xf32, 1>, memref<2x3x8xf32, 1>, memref<2x3x4x8xf32, 1>, memref<2x3x4x4xf32, 1>)
      outs(%y : memref<2x3x4x8xf32, 1>)
      {branches = 4 : i64, flattened = 0 : i64, gate_layout = "feature", hidden = 8 : i64}
  return
}

// gate_ins pass x, B and the scales with K (the last dim of x), the block size
// and the swish alpha / input scale; nothing is null.
// CHECK-LABEL: llvm.func @pre_mix_gate(
// CHECK-NOT: llvm.mlir.zero
// CHECK-DAG: %[[K:.*]] = llvm.mlir.constant(320 : i64) : i64
// CHECK-DAG: %[[BS:.*]] = llvm.mlir.constant(32 : i64) : i64
// CHECK-DAG: %[[IS:.*]] = llvm.mlir.constant(2.500000e-01 : f64) : f64
// CHECK: llvm.call @wrap_hyper_connection_pre_mix({{.*}}, %[[K]], %[[BS]], %{{.*}}, %[[IS]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, f32, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, f64, f64) -> i32
func.func @pre_mix_gate(%ctx: !hip.context, %x: memref<1x1x10240xf16, 1>,
                        %g: memref<1x1x10240xf16, 1>,
                        %y: memref<1x1x2560xf16, 1>,
                        %q: memref<1x1x2560xi8, 1>,
                        %s: memref<1x1x80xf32, 1>,
                        %gx: memref<1x1x320xf16, 1>,
                        %gb: memref<10240x10x16xui8, 1>,
                        %gs: memref<10240x10xf16, 1>) {
  hip.hyper_connection_pre_mix(%ctx)
      ins(%x, %g : memref<1x1x10240xf16, 1>, memref<1x1x10240xf16, 1>)
      gate_ins(%gx, %gb, %gs : memref<1x1x320xf16, 1>, memref<10240x10x16xui8, 1>,
               memref<10240x10xf16, 1>)
      outs(%y : memref<1x1x2560xf16, 1>)
      quant_outs(%q, %s : memref<1x1x2560xi8, 1>, memref<1x1x80xf32, 1>)
      {branches = 4 : i64, flattened = 1 : i64, gate_layout = "feature",
       gate_sigmoid = 1 : i64, hidden = 2560 : i64,
       reduction_scale = 2.500000e-01 : f32, quant_block_size = 32 : i64,
       gate_block_size = 32 : i64, gate_swish_input_scale = 2.500000e-01 : f64}
  return
}

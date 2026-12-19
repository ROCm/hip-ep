// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify hip.miopen.softmax lowers to a hip_softmax_typed call whose last
// argument is the HIPDNN_EP_DATATYPE_* code of the element type, not its byte
// size: f16 and bf16 have the same size and need different kernels.
//
// Expected: hip_softmax_typed(state, input_ptr, output_ptr,
//                              rows, cols, data_type)
// with rows = product of all but the last dim (1 for rank 1) and
// cols = the last dim. Codes: FLOAT = 0, HALF = 1, BFLOAT16 = 2.
// ============================================================================

// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s

// CHECK-DAG: llvm.func @hip_softmax_strided_typed(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64)
// CHECK-DAG: llvm.func @hip_softmax_typed(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64)
// CHECK-DAG: llvm.func @hip_log_softmax_typed(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64)
// CHECK-DAG: llvm.func @hip_softmax_typed_qdq(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, f32, i64, f32, i64)

module {
  // CHECK-LABEL: llvm.func @softmax_f16
  // CHECK: %[[COLS:.*]] = llvm.extractvalue %{{.*}}[3, 2]
  // CHECK: %[[ONE:.*]] = llvm.mlir.constant(1 : i64) : i64
  // CHECK: %[[D0:.*]] = llvm.extractvalue %{{.*}}[3, 0]
  // CHECK: %[[R0:.*]] = llvm.mul %[[ONE]], %[[D0]] : i64
  // CHECK: %[[D1:.*]] = llvm.extractvalue %{{.*}}[3, 1]
  // CHECK: %[[ROWS:.*]] = llvm.mul %[[R0]], %[[D1]] : i64
  // CHECK: %[[DT:.*]] = llvm.mlir.constant(1 : i64) : i64
  // CHECK: llvm.call @hip_softmax_typed(%{{.*}}, %{{.*}}, %{{.*}}, %[[ROWS]], %[[COLS]], %[[DT]])
  func.func @softmax_f16(%ctx: !hip.context,
                         %input: memref<2x8x64xf16, 1>,
                         %output: memref<2x8x64xf16, 1>) {
    hip.miopen.softmax(%ctx) ins(%input : memref<2x8x64xf16, 1>)
                             outs(%output : memref<2x8x64xf16, 1>)
    return
  }

  // CHECK-LABEL: llvm.func @softmax_bf16
  // CHECK: llvm.mul
  // CHECK: %[[DT:.*]] = llvm.mlir.constant(2 : i64) : i64
  // CHECK: llvm.call @hip_softmax_typed(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[DT]])
  func.func @softmax_bf16(%ctx: !hip.context,
                          %input: memref<16x1500xbf16, 1>,
                          %output: memref<16x1500xbf16, 1>) {
    hip.miopen.softmax(%ctx) ins(%input : memref<16x1500xbf16, 1>)
                             outs(%output : memref<16x1500xbf16, 1>)
    return
  }

  // CHECK-LABEL: llvm.func @softmax_f32
  // CHECK: llvm.mul
  // CHECK: %[[DT:.*]] = llvm.mlir.constant(0 : i64) : i64
  // CHECK: llvm.call @hip_softmax_typed(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[DT]])
  func.func @softmax_f32(%ctx: !hip.context,
                         %input: memref<4x4096xf32, 1>,
                         %output: memref<4x4096xf32, 1>) {
    hip.miopen.softmax(%ctx) ins(%input : memref<4x4096xf32, 1>)
                             outs(%output : memref<4x4096xf32, 1>)
    return
  }

  // A rank-1 input is a single row: rows must be the constant 1, not the
  // length of the only dimension.
  // A non-last axis is the strided entry point: outer = product of the dims
  // before the axis, axis_len = the axis, inner = product of the dims after it.
  // CHECK-LABEL: llvm.func @softmax_axis1_strided
  // CHECK: llvm.call @hip_softmax_strided_typed(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}})
  // CHECK-NOT: llvm.call @hip_softmax_typed
  func.func @softmax_axis1_strided(%ctx: !hip.context,
                                   %input: memref<2x8x64xf32, 1>,
                                   %output: memref<2x8x64xf32, 1>) {
    hip.miopen.softmax(%ctx) ins(%input : memref<2x8x64xf32, 1>)
                             outs(%output : memref<2x8x64xf32, 1>) {axis = 1 : i64}
    return
  }

  // CHECK-LABEL: llvm.func @softmax_last_explicit
  // CHECK: llvm.call @hip_softmax_typed(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}})
  // CHECK-NOT: llvm.call @hip_softmax_strided_typed
  func.func @softmax_last_explicit(%ctx: !hip.context,
                                   %input: memref<2x8x64xf32, 1>,
                                   %output: memref<2x8x64xf32, 1>) {
    hip.miopen.softmax(%ctx) ins(%input : memref<2x8x64xf32, 1>)
                             outs(%output : memref<2x8x64xf32, 1>) {axis = 2 : i64}
    return
  }

  // CHECK-LABEL: llvm.func @softmax_rank1
  // CHECK: %[[COLS:.*]] = llvm.extractvalue %{{.*}}[3, 0]
  // CHECK: %[[ROWS:.*]] = llvm.mlir.constant(1 : i64) : i64
  // CHECK-NOT: llvm.mul
  // CHECK: llvm.call @hip_softmax_typed(%{{.*}}, %{{.*}}, %{{.*}}, %[[ROWS]], %[[COLS]], %{{.*}})
  func.func @softmax_rank1(%ctx: !hip.context,
                           %input: memref<?xf32, 1>,
                           %output: memref<?xf32, 1>) {
    hip.miopen.softmax(%ctx) ins(%input : memref<?xf32, 1>)
                             outs(%output : memref<?xf32, 1>)
    return
  }

  // log_output selects hip_log_softmax_typed, with the same arguments.
  // CHECK-LABEL: llvm.func @log_softmax_f32
  // CHECK: %[[DT:.*]] = llvm.mlir.constant(0 : i64) : i64
  // CHECK: llvm.call @hip_log_softmax_typed(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[DT]])
  func.func @log_softmax_f32(%ctx: !hip.context,
                             %x: memref<4x10xf32, 1>, %y: memref<4x10xf32, 1>) {
    hip.miopen.softmax(%ctx) ins(%x : memref<4x10xf32, 1>)
                             outs(%y : memref<4x10xf32, 1>) {log_output = true}
    return
  }

  // Quantized I/O: the entry with the four parameters behind the float
  // entry's arguments, and the type code of the codes (UINT16 = 9).
  // CHECK-LABEL: llvm.func @softmax_qdq_ui16
  // CHECK: %[[DT:.*]] = llvm.mlir.constant(9 : i64) : i64
  // CHECK: %[[IS:.*]] = llvm.mlir.constant(5.000000e-04 : f32) : f32
  // CHECK: %[[IZ:.*]] = llvm.mlir.constant(32768 : i64) : i64
  // CHECK: %[[OS:.*]] = llvm.mlir.constant(1.52587891E-5 : f32) : f32
  // CHECK: %[[OZ:.*]] = llvm.mlir.constant(0 : i64) : i64
  // CHECK: llvm.call @hip_softmax_typed_qdq(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[DT]], %[[IS]], %[[IZ]], %[[OS]], %[[OZ]])
  func.func @softmax_qdq_ui16(%ctx: !hip.context,
                              %input: memref<2x8x64xui16, 1>,
                              %output: memref<2x8x64xui16, 1>) {
    hip.miopen.softmax(%ctx) ins(%input : memref<2x8x64xui16, 1>)
                             outs(%output : memref<2x8x64xui16, 1>)
        {qdq_input_scale = 5.000000e-04 : f32, qdq_input_zp = 32768 : i64,
         qdq_output_scale = 1.52587891E-5 : f32, qdq_output_zp = 0 : i64}
    return
  }
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s

// hip.mul_reduce_sum lowers to one wrap_mul_reduce_sum call: output, the count
// output (null when there is none), weights, the number of inputs with host
// arrays of their pointers and last extents, the rank with host arrays of the
// joined shape and the weights shape, the reduced run of axes (first axis,
// count) and the runtime data-type code (f32=0, f16=1). hip.mul_reduce_sum_count
// lowers to the same call with the count output.

module {
  func.func @two_inputs_f32(
      %ctx: !hip.context,
      %w: memref<2x1x6x8xf32, 1>,
      %a: memref<2x4x6x4xf32, 1>,
      %b: memref<2x4x6x4xf32, 1>,
      %out: memref<2x4x6xf32, 1>) {
    // CHECK-LABEL: llvm.func @two_inputs_f32
    // CHECK-DAG: llvm.mlir.constant(2 : i64) : i64
    // CHECK-DAG: llvm.mlir.constant(4 : i64) : i64
    // CHECK-DAG: llvm.mlir.constant(8 : i64) : i64
    // CHECK-DAG: llvm.mlir.constant(3 : i64) : i64
    // CHECK: llvm.call @wrap_mul_reduce_sum({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i32
    hip.mul_reduce_sum(%ctx) ins(%w, %a, %b : memref<2x1x6x8xf32, 1>,
                                 memref<2x4x6x4xf32, 1>, memref<2x4x6x4xf32, 1>)
                             outs(%out : memref<2x4x6xf32, 1>)
                             {reduced_axes = array<i64: 3>}
    return
  }

  func.func @outer_axis_f16(
      %ctx: !hip.context,
      %w: memref<1x6x4x8xf16, 1>,
      %x: memref<1x6x4x8xf16, 1>,
      %out: memref<1x4x8xf16, 1>) {
    // CHECK-LABEL: llvm.func @outer_axis_f16
    // CHECK-DAG: llvm.mlir.constant(1 : i64) : i64
    // CHECK: llvm.call @wrap_mul_reduce_sum({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i32
    hip.mul_reduce_sum(%ctx) ins(%w, %x : memref<1x6x4x8xf16, 1>,
                                 memref<1x6x4x8xf16, 1>)
                             outs(%out : memref<1x4x8xf16, 1>)
                             {reduced_axes = array<i64: 1>}
    return
  }

  func.func @dynamic_f32(
      %ctx: !hip.context,
      %w: memref<?x1x6x8xf32, 1>,
      %x: memref<?x4x6x8xf32, 1>,
      %out: memref<?x4x6xf32, 1>) {
    // CHECK-LABEL: llvm.func @dynamic_f32
    // CHECK-DAG: llvm.extractvalue %{{.*}}[3, 0]
    // CHECK: llvm.call @wrap_mul_reduce_sum({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i32
    hip.mul_reduce_sum(%ctx) ins(%w, %x : memref<?x1x6x8xf32, 1>,
                                 memref<?x4x6x8xf32, 1>)
                             outs(%out : memref<?x4x6xf32, 1>)
                             {reduced_axes = array<i64: 3>}
    return
  }

  func.func @count_f32(
      %ctx: !hip.context,
      %w: memref<6x1x20x16xf32, 1>,
      %x: memref<6x8x20x16xf32, 1>,
      %sum: memref<8x20x16xf32, 1>,
      %count: memref<8x20x16xf32, 1>) {
    // CHECK-LABEL: llvm.func @count_f32
    // CHECK: llvm.call @wrap_mul_reduce_sum({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i32
    hip.mul_reduce_sum_count(%ctx) ins(%w, %x : memref<6x1x20x16xf32, 1>,
                                       memref<6x8x20x16xf32, 1>)
                                   outs(%sum, %count : memref<8x20x16xf32, 1>,
                                                       memref<8x20x16xf32, 1>)
                                   {reduced_axes = array<i64: 0>}
    return
  }
}

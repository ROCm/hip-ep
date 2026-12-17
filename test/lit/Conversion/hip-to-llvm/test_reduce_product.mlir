// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip.reduce_product lowers to wrap_reduce_product(state, lhs, rhs, output,
// lhs_shape, lhs_rank, rhs_shape, rhs_rank, first_axis, num_axes, mean,
// data_type). The shapes are static and go in two stack arrays.

// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s

// CHECK: llvm.func @wrap_reduce_product(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i32

module {
  // CHECK-LABEL: llvm.func @weighted_sum
  // CHECK: %[[LS:.*]] = llvm.alloca %{{.*}} x !llvm.array<5 x i64>
  // CHECK: %[[RS:.*]] = llvm.alloca %{{.*}} x !llvm.array<5 x i64>
  // CHECK: llvm.call @wrap_reduce_product(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[LS]], %{{.*}}, %[[RS]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}})
  func.func @weighted_sum(%ctx: !hip.context,
                          %a: memref<1x2x32x32x32xf32, 1>,
                          %b: memref<1x2x1x32x32xf32, 1>,
                          %y: memref<1x32x32x32xf32, 1>) {
    hip.reduce_product(%ctx) ins(%a, %b : memref<1x2x32x32x32xf32, 1>, memref<1x2x1x32x32xf32, 1>)
                             outs(%y : memref<1x32x32x32xf32, 1>)
        {reduced_axes = array<i64: 1>, keepdims = 0 : i64, mean = 0 : i64}
    return
  }

  // A mean over two axes in f16: first_axis 2, num_axes 2, mean 1, HALF (1).
  // CHECK-LABEL: llvm.func @mean_of_squares
  // CHECK-DAG: %[[FIRST:.*]] = llvm.mlir.constant(2 : i64) : i64
  // CHECK-DAG: %[[MEAN:.*]] = llvm.mlir.constant(1 : i64) : i64
  // CHECK: llvm.call @wrap_reduce_product(
  func.func @mean_of_squares(%ctx: !hip.context,
                             %x: memref<2x8x16x16xf16, 1>,
                             %y: memref<2x8x1x1xf16, 1>) {
    hip.reduce_product(%ctx) ins(%x, %x : memref<2x8x16x16xf16, 1>, memref<2x8x16x16xf16, 1>)
                             outs(%y : memref<2x8x1x1xf16, 1>)
        {reduced_axes = array<i64: 2, 3>, keepdims = 1 : i64, mean = 1 : i64}
    return
  }
}

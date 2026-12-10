// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// hip.qreduce -> wrap_qreduce
//
// The eleven arguments of every reduction, then the reduction mode (0 sum,
// 1 mean) and the input and output scale and zero point. UINT8 storage is
// HIPDNN_EP_DATATYPE_UINT8 = 7. The inner size of a reduction over H and W of
// NCHW is 1; over the channel axis it is H * W.
//
// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s
// ============================================================================

module {

// CHECK-LABEL: llvm.func @qreduce_mean_hw
// CHECK-DAG:   %[[DT:.*]] = llvm.mlir.constant(7 : i64)
// CHECK-DAG:   %[[MODE:.*]] = llvm.mlir.constant(1 : i64)
// CHECK-DAG:   %[[S0:.*]] = llvm.mlir.constant(2.000000e-02 : f32)
// CHECK-DAG:   %[[Z0:.*]] = llvm.mlir.constant(128 : i64)
// CHECK-DAG:   %[[S1:.*]] = llvm.mlir.constant(3.500000e-02 : f32)
// CHECK-DAG:   %[[Z1:.*]] = llvm.mlir.constant(110 : i64)
// CHECK:       llvm.call @wrap_qreduce({{.*}}, %[[S0]], %[[Z0]], %[[S1]], %[[Z1]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, f32, i64, f32, i64) -> i32
  func.func @qreduce_mean_hw(%ctx: !hip.context,
                             %in: memref<1x64x8x8xui8, 1>,
                             %axes: memref<2xi64, 1>,
                             %out: memref<1x64x1x1xui8, 1>) {
    hip.qreduce(%ctx) ins(%in, %axes : memref<1x64x8x8xui8, 1>, memref<2xi64, 1>)
                      outs(%out : memref<1x64x1x1xui8, 1>)
                      {reduce_mode = 1 : i64, reduced_axes = array<i64: 2, 3>,
                       input_scale = 2.000000e-02 : f32, input_zp = 128 : i64,
                       output_scale = 3.500000e-02 : f32, output_zp = 110 : i64}
    return
  }

// A sum over the channel axis: inner size 8 * 8 = 64, mode 0.
// CHECK-LABEL: llvm.func @qreduce_sum_channel
// CHECK:       %[[INNER:.*]] = llvm.mlir.constant(64 : i64) : i64{{[[:space:]]+}}%[[MODE:.*]] = llvm.mlir.constant(0 : i64)
// CHECK:       llvm.call @wrap_qreduce({{.*}}, %[[INNER]], %[[MODE]], {{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, f32, i64, f32, i64) -> i32
  func.func @qreduce_sum_channel(%ctx: !hip.context,
                                 %in: memref<1x16x8x8xi16, 1>,
                                 %axes: memref<1xi64, 1>,
                                 %out: memref<1x1x8x8xi16, 1>) {
    hip.qreduce(%ctx) ins(%in, %axes : memref<1x16x8x8xi16, 1>, memref<1xi64, 1>)
                      outs(%out : memref<1x1x8x8xi16, 1>)
                      {reduce_mode = 0 : i64, reduced_axes = array<i64: 1>,
                       input_scale = 1.000000e-02 : f32, input_zp = 3 : i64,
                       output_scale = 5.000000e-01 : f32, output_zp = -9 : i64}
    return
  }
}

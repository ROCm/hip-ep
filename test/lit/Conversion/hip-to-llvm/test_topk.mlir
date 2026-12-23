// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --convert-hip-to-llvm %s | FileCheck %s

// wrap_top_k_kvalue(state, x, k, k_value, values, indices, axis, largest, sorted,
//            rank, x_shape, num_elements, data_type)
//
// `k_value` is the op's compile-time K, or -1 when the runtime must read the
// K tensor back from the device (which synchronizes the stream). Every call
// still passes the K pointer.

module {
  // Constant K, static extents: the compile-time K is passed.
  func.func @topk_const_k_static_2d_f32(
      %ctx: !hip.context,
      %x: memref<3x10xf32, 1>,
      %k: memref<i64, 1>,
      %values: memref<3x7xf32, 1>,
      %indices: memref<3x7xi64, 1>) {
    // CHECK-LABEL: llvm.func @topk_const_k_static_2d_f32

    hip.top_k(%ctx)
        ins(%x, %k : memref<3x10xf32, 1>, memref<i64, 1>)
        outs(%values, %indices : memref<3x7xf32, 1>, memref<3x7xi64, 1>)
        {axis = 1 : i64, k_value = 7 : i64, largest = true, sorted = true}

    // CHECK: [[KV:%[0-9]+]] = llvm.mlir.constant(7 : i64) : i64
    // CHECK: llvm.call @wrap_top_k_kvalue({{[^,]*}}, {{[^,]*}}, {{[^,]*}}, [[KV]], {{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64) -> i32
    return
  }

  // Constant K with a dynamic result extent: K does not come from the memref
  // descriptor, so it is still known at compile time.
  func.func @topk_const_k_dynamic_extent_f32(
      %ctx: !hip.context,
      %x: memref<?x16xf32, 1>,
      %k: memref<1xi64, 1>,
      %values: memref<?x5xf32, 1>,
      %indices: memref<?x5xi64, 1>) {
    // CHECK-LABEL: llvm.func @topk_const_k_dynamic_extent_f32

    hip.top_k(%ctx)
        ins(%x, %k : memref<?x16xf32, 1>, memref<1xi64, 1>)
        outs(%values, %indices : memref<?x5xf32, 1>, memref<?x5xi64, 1>)
        {axis = 1 : i64, k_value = 5 : i64}

    // CHECK: [[KV:%[0-9]+]] = llvm.mlir.constant(5 : i64) : i64
    // CHECK: llvm.call @wrap_top_k_kvalue({{[^,]*}}, {{[^,]*}}, {{[^,]*}}, [[KV]], {{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64) -> i32
    return
  }

  // A negative axis is normalized and the compile-time K is unaffected.
  func.func @topk_const_k_negative_axis(
      %ctx: !hip.context,
      %x: memref<4x9xf16, 1>,
      %k: memref<i64, 1>,
      %values: memref<4x3xf16, 1>,
      %indices: memref<4x3xi64, 1>) {
    // CHECK-LABEL: llvm.func @topk_const_k_negative_axis

    hip.top_k(%ctx)
        ins(%x, %k : memref<4x9xf16, 1>, memref<i64, 1>)
        outs(%values, %indices : memref<4x3xf16, 1>, memref<4x3xi64, 1>)
        {axis = -1 : i64, k_value = 3 : i64}

    // CHECK: [[KV:%[0-9]+]] = llvm.mlir.constant(3 : i64) : i64
    // CHECK: llvm.call @wrap_top_k_kvalue({{[^,]*}}, {{[^,]*}}, {{[^,]*}}, [[KV]], {{.*}})
    return
  }

  // K = 0 is a valid compile-time K and is not confused with "unknown".
  func.func @topk_const_k_zero(
      %ctx: !hip.context,
      %x: memref<2x6xf32, 1>,
      %k: memref<i64, 1>,
      %values: memref<2x0xf32, 1>,
      %indices: memref<2x0xi64, 1>) {
    // CHECK-LABEL: llvm.func @topk_const_k_zero

    hip.top_k(%ctx)
        ins(%x, %k : memref<2x6xf32, 1>, memref<i64, 1>)
        outs(%values, %indices : memref<2x0xf32, 1>, memref<2x0xi64, 1>)
        {axis = 1 : i64, k_value = 0 : i64}

    // CHECK-NOT: llvm.mlir.constant(-1 : i64)
    // CHECK: llvm.call @wrap_top_k_kvalue
    return
  }

  // K is a device scalar and the op carries no k_value: the runtime reads it.
  func.func @topk_unknown_k_scalar_f32(
      %ctx: !hip.context,
      %x: memref<3x4xf32, 1>,
      %k: memref<i64, 1>,
      %values: memref<3x2xf32, 1>,
      %indices: memref<3x2xi64, 1>) {
    // CHECK-LABEL: llvm.func @topk_unknown_k_scalar_f32

    hip.top_k(%ctx)
        ins(%x, %k : memref<3x4xf32, 1>, memref<i64, 1>)
        outs(%values, %indices : memref<3x2xf32, 1>, memref<3x2xi64, 1>)
        {axis = 1 : i64, largest = true, sorted = true}

    // CHECK: [[KV:%[0-9]+]] = llvm.mlir.constant(-1 : i64) : i64
    // CHECK: llvm.call @wrap_top_k_kvalue({{[^,]*}}, {{[^,]*}}, {{[^,]*}}, [[KV]], {{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64) -> i32
    return
  }

  // K is a 1-element device tensor with a dynamic output extent. The output
  // descriptor already carries the host-resolved K, so pass that value instead
  // of reading K from device memory a second time.
  func.func @topk_unknown_k_vector_dynamic_2d_f16(
      %ctx: !hip.context,
      %x: memref<?x?xf16, 1>,
      %k: memref<1xi64, 1>,
      %values: memref<?x?xf16, 1>,
      %indices: memref<?x?xi64, 1>) {
    // CHECK-LABEL: llvm.func @topk_unknown_k_vector_dynamic_2d_f16

    hip.top_k(%ctx)
        ins(%x, %k : memref<?x?xf16, 1>, memref<1xi64, 1>)
        outs(%values, %indices : memref<?x?xf16, 1>, memref<?x?xi64, 1>)
        {axis = 1 : i64, largest = true, sorted = true}

    // CHECK: llvm.extractvalue %{{.*}}[3, 0]
    // CHECK: llvm.extractvalue %{{.*}}[3, 1]
    // CHECK: llvm.mul
    // CHECK: llvm.mul
    // CHECK: [[KV:%[0-9]+]] = llvm.extractvalue %{{.*}}[3, 1]
    // CHECK: llvm.call @wrap_top_k_kvalue({{[^,]*}}, {{[^,]*}}, {{[^,]*}}, [[KV]], {{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64) -> i32
    return
  }

  func.func @topk_static_1d_bf16(
      %ctx: !hip.context,
      %x: memref<16xbf16, 1>,
      %k: memref<i64, 1>,
      %values: memref<4xbf16, 1>,
      %indices: memref<4xi64, 1>) {
    // CHECK-LABEL: llvm.func @topk_static_1d_bf16

    hip.top_k(%ctx)
        ins(%x, %k : memref<16xbf16, 1>, memref<i64, 1>)
        outs(%values, %indices : memref<4xbf16, 1>, memref<4xi64, 1>)
        {axis = 0 : i64, largest = true, sorted = true}

    // HIPDNN_EP_DATATYPE_BFLOAT16 = 2. The runtime rejects dtypes the kernel
    // does not implement.
    // CHECK: [[DT:%[0-9]+]] = llvm.mlir.constant(2 : i64) : i64
    // CHECK-NEXT: llvm.call @wrap_top_k_kvalue({{.*}}, [[DT]]) :
    return
  }
}

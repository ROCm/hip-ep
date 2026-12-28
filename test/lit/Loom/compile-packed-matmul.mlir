// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// Loom compiles each distinct (encoding, N, K, storage) once into a
// packed-matmul image and a host grid function, and attaches both to every
// operation with that key. The compiled operation then lowers to
// wrap_packed_matmul.

// REQUIRES: hip_loom
// RUN: hip-mlir-opt %s --loom-compile="processor=%loom_processor compute-units=40" | FileCheck %s
// loom-compile-packed-matmul is the pass's earlier name.
// RUN: hip-mlir-opt %s --loom-compile-packed-matmul="processor=%loom_processor compute-units=40" | FileCheck %s
// RUN: hip-mlir-opt %s --loom-compile="processor=%loom_processor compute-units=40" --assign-op-state-slots --convert-hip-to-llvm | FileCheck %s --check-prefix=LLVM

// CHECK-DAG: llvm.mlir.global internal constant @__hip_packed_0_image({{.*}}) {addr_space = 0 : i32, alignment = 16 : i64}
// CHECK-DAG: llvm.func internal @__hip_packed_0_grid(
// CHECK-DAG: llvm.mlir.global internal constant @__hip_packed_1_image(
// CHECK-DAG: llvm.func internal @__hip_packed_1_grid(
// CHECK-NOT: __hip_packed_2

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.matmul_packed{{.*}}hip.packed.grid = @__hip_packed_0_grid, hip.packed.image = @__hip_packed_0_image
// CHECK: hip.matmul_packed{{.*}}hip.packed.grid = @__hip_packed_0_grid, hip.packed.image = @__hip_packed_0_image
// CHECK: hip.matmul_packed{{.*}}hip.packed.grid = @__hip_packed_1_grid, hip.packed.image = @__hip_packed_1_image

// LLVM-COUNT-3: llvm.call @wrap_packed_matmul

func.func @main_graph(%ctx: !hip.context, %a: memref<?x256xf32>,
                      %b: memref<65x144xi8>, %y: memref<?x65xf32>,
                      %z: memref<?x65xf32>, %ah: memref<?x256xf16>,
                      %yh: memref<?x65xf16>) {
  hip.matmul_packed(%ctx) ins(%a, %b : memref<?x256xf32>, memref<65x144xi8>)
      outs(%y : memref<?x65xf32>) {K = 256 : i64, N = 65 : i64,
      encoding = "q4_0", encoding_version = 1 : i64, group_size = 32 : i64,
      arithmetic = #hip.arithmetic<f16_operands_f32_accumulate_reassoc>}
  // Same key: reuses the first product.
  hip.matmul_packed(%ctx) ins(%a, %b : memref<?x256xf32>, memref<65x144xi8>)
      outs(%z : memref<?x65xf32>) {K = 256 : i64, N = 65 : i64,
      encoding = "q4_0", encoding_version = 1 : i64, group_size = 32 : i64,
      arithmetic = #hip.arithmetic<f16_operands_f32_accumulate_reassoc>}
  // F16 storage: a second product.
  hip.matmul_packed(%ctx) ins(%ah, %b : memref<?x256xf16>, memref<65x144xi8>)
      outs(%yh : memref<?x65xf16>) {K = 256 : i64, N = 65 : i64,
      encoding = "q4_0", encoding_version = 1 : i64, group_size = 32 : i64,
      arithmetic = #hip.arithmetic<f16_operands_f32_accumulate_reassoc>}
  return
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// What Loom refuses to compile, each before any tool runs.

// REQUIRES: hip_loom
// RUN: hip-mlir-opt %s --split-input-file --verify-diagnostics --loom-compile="processor=%loom_processor compute-units=40"
// RUN: hip-mlir-opt %s --split-input-file --verify-diagnostics --loom-compile-packed-matmul="processor=%loom_processor compute-units=40"
// RUN: not hip-mlir-opt %s --split-input-file --loom-compile="processor=gfx90a compute-units=104" 2>&1 | FileCheck %s --check-prefix=PROCESSOR
// RUN: not hip-mlir-opt %s --split-input-file --loom-compile="processor=%loom_processor" 2>&1 | FileCheck %s --check-prefix=UNITS

// PROCESSOR: no Loom packed-matmul recipes for processor gfx90a
// UNITS: processor {{gfx[0-9a-z]+}} needs a positive compute-units

// Storage alone does not permit F16 operands or reassociation.
func.func @exact(%ctx: !hip.context, %a: memref<?x256xf32>,
                 %b: memref<65x144xi8>, %y: memref<?x65xf32>) {
  // expected-error @+1 {{Loom requires arithmetic f16_operands_f32_accumulate_reassoc}}
  hip.matmul_packed(%ctx) ins(%a, %b : memref<?x256xf32>, memref<65x144xi8>)
      outs(%y : memref<?x65xf32>) {K = 256 : i64, N = 65 : i64,
      encoding = "q4_0", encoding_version = 1 : i64, group_size = 32 : i64}
  return
}

// -----

func.func private @helper(%ctx: !hip.context, %a: memref<?x256xf32>,
                          %b: memref<65x144xi8>, %y: memref<?x65xf32>) {
  // expected-error @+1 {{Loom compiles only operations in an entry function}}
  hip.matmul_packed(%ctx) ins(%a, %b : memref<?x256xf32>, memref<65x144xi8>)
      outs(%y : memref<?x65xf32>) {K = 256 : i64, N = 65 : i64,
      encoding = "q4_0", encoding_version = 1 : i64, group_size = 32 : i64,
      arithmetic = #hip.arithmetic<f16_operands_f32_accumulate_reassoc>}
  return
}

// -----

func.func @strided(%ctx: !hip.context, %a: memref<?x256xf32, strided<[512, 1]>>,
                   %b: memref<65x144xi8>, %y: memref<?x65xf32>) {
  // expected-error @+1 {{Loom requires bufferized operands with dense rows}}
  hip.matmul_packed(%ctx) ins(%a, %b : memref<?x256xf32, strided<[512, 1]>>, memref<65x144xi8>)
      outs(%y : memref<?x65xf32>) {K = 256 : i64, N = 65 : i64,
      encoding = "q4_0", encoding_version = 1 : i64, group_size = 32 : i64,
      arithmetic = #hip.arithmetic<f16_operands_f32_accumulate_reassoc>}
  return
}

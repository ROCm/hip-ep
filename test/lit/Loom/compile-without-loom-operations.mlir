// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// loom-compile hands operations only to the operator providers that own them.
// A module without such operations is left unchanged, and the pass then
// needs no device, so it runs without a GPU.

// REQUIRES: hip_loom
// RUN: hip-mlir-opt %s --loom-compile | FileCheck %s

// CHECK-LABEL: func.func @no_loom_operations
// CHECK-NEXT: return %arg0 : memref<4xf32>
// CHECK-NOT: llvm.mlir.global
func.func @no_loom_operations(%a: memref<4xf32>) -> memref<4xf32> {
  return %a : memref<4xf32>
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s

module {
  // CHECK-LABEL: llvm.func @bf16_small
  // CHECK: %[[DT:.*]] = llvm.mlir.constant(2 : i64) : i64
  // CHECK: llvm.call @hip_softmax_typed(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[DT]])
  func.func @bf16_small(%ctx: !hip.context, %x: memref<1x3xbf16, 1>, %y: memref<1x3xbf16, 1>) {
    hip.miopen.softmax(%ctx) ins(%x : memref<1x3xbf16, 1>) outs(%y : memref<1x3xbf16, 1>)
    return
  }
}

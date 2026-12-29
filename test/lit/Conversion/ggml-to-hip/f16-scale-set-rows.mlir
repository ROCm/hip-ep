// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s
// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-ggml-to-hip --one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" | FileCheck %s --check-prefix=BUF

// Phi's coefficient is F32 even when Q and the result are F16.
// CHECK-LABEL: func.func @scale_half
// CHECK-NOT: hip.cast
// CHECK: hip.scale
// CHECK-SAME: tensor<1x1x3x128xf16>
// CHECK-SAME: scale = 0.0883883461 : f32
// CHECK-NOT: hip.cast
// CHECK: return
// BUF-LABEL: func.func @scale_half
// BUF: hip.scale
// BUF-SAME: memref<1x1x3x128xf16>
func.func @scale_half(%x: tensor<1x1x3x128xf16>) -> tensor<1x1x3x128xf16> {
  %y = "ggml.scale"(%x) {ggml.contiguous = true, scale = 0.0883883461 : f32, bias = 0.01337 : f32} : (tensor<1x1x3x128xf16>) -> tensor<1x1x3x128xf16>
  return %y : tensor<1x1x3x128xf16>
}

// -----

// CHECK-LABEL: func.func @scale_dynamic
// CHECK: hip.scale
// CHECK-SAME: tensor<1x1x?x128xf16>
// BUF-LABEL: func.func @scale_dynamic
// BUF: hip.scale
// BUF-SAME: memref<1x1x?x128xf16>
#dynamic = #ggml.layout<ne = [128, 1*s0, 1, 1], nb = [2, 256, 256*s0, 256*s0], offset = 0>
module attributes {ggml.symbols = [{inputs = [{dimension = 1 : i64, input = "x", scale = 1 : i64}], maximum = 512 : i64, minimum = 1 : i64, name = "s0", type = "index"}]} {
func.func @scale_dynamic(%x: tensor<1x1x?x128xf16, #dynamic>) -> tensor<1x1x?x128xf16, #dynamic> {
  %y = "ggml.scale"(%x) {ggml.contiguous = true, scale = 0.0883883461 : f32, bias = 0.0 : f32} : (tensor<1x1x?x128xf16, #dynamic>) -> tensor<1x1x?x128xf16, #dynamic>
  return %y : tensor<1x1x?x128xf16, #dynamic>
}
}

// -----

// CHECK-LABEL: func.func @set_rows_half
// CHECK-NOT: hip.cast
// CHECK: hip.set_rows
// CHECK-SAME: tensor<3x1024xf16>, tensor<3xi64>, tensor<16x1024xf16>
// CHECK-NOT: hip.cast
// CHECK: return
// BUF-LABEL: func.func @set_rows_half
// BUF: hip.set_rows
// BUF-SAME: memref<3x1024xf16>, memref<3xi64>, memref<16x1024xf16>
func.func @set_rows_half(%rows: tensor<1x1x3x1024xf16>, %indices: tensor<1x1x1x3xi64>, %state: tensor<1x1x16x1024xf16>) -> tensor<1x1x16x1024xf16> {
  %y = "ggml.set_rows"(%rows, %indices, %state) {ggml.contiguous = true} : (tensor<1x1x3x1024xf16>, tensor<1x1x1x3xi64>, tensor<1x1x16x1024xf16>) -> tensor<1x1x16x1024xf16>
  return %y : tensor<1x1x16x1024xf16>
}

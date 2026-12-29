// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-ggml-to-hip --verify-diagnostics | FileCheck %s

// The public logits boundary flattens N*T values and converts F16 to F32.
#rows = #ggml.layout<ne = [8, 1*s0, 1, 1], nb = [2, 16, 16*s0, 16*s0], offset = 0>
#flat = #ggml.layout<ne = [8*s0, 1, 1, 1], nb = [4, 32*s0, 32*s0, 32*s0], offset = 0>
module attributes {ggml.symbols = [{inputs = [{dimension = 1 : i64, input = "rows", scale = 1 : i64}], maximum = 512 : i64, minimum = 1 : i64, name = "s0", type = "index"}]} {
// CHECK-LABEL: func.func @flatten_logits
// CHECK: tensor.reshape
// CHECK: hip.cast
// CHECK-SAME: tensor<1x1x1x?xf16>
// CHECK-SAME: tensor<1x1x1x?xf32>
func.func @flatten_logits(%rows: tensor<1x1x?x8xf16, #rows>) -> tensor<1x1x1x?xf32, #flat> {
  %out = ggml.cpy %rows {implicit_destination = true} : (tensor<1x1x?x8xf16, #rows>) -> tensor<1x1x1x?xf32, #flat>
  return %out : tensor<1x1x1x?xf32, #flat>
}
}

// -----

// An extra row's worth of elements must still be refused.
#rows = #ggml.layout<ne = [8, 1*s0, 1, 1], nb = [2, 16, 16*s0, 16*s0], offset = 0>
#wrong = #ggml.layout<ne = [8*s0 + 8, 1, 1, 1], nb = [4, 32*s0 + 32, 32*s0 + 32, 32*s0 + 32], offset = 0>
module attributes {ggml.symbols = [{inputs = [{dimension = 1 : i64, input = "rows", scale = 1 : i64}], maximum = 512 : i64, minimum = 1 : i64, name = "s0", type = "index"}]} {
func.func @wrong_count(%rows: tensor<1x1x?x8xf16, #rows>) -> tensor<1x1x1x?xf32, #wrong> {
  // expected-error @+2 {{HIP lowering cannot prove equal source and result element counts}}
  // expected-error @+1 {{failed to legalize operation 'ggml.cpy'}}
  %out = ggml.cpy %rows {implicit_destination = true} : (tensor<1x1x?x8xf16, #rows>) -> tensor<1x1x1x?xf32, #wrong>
  return %out : tensor<1x1x1x?xf32, #wrong>
}
}

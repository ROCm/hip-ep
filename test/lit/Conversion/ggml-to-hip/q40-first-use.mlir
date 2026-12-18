// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: split-file %s %t
// RUN: hip-mlir-opt %t/prepared.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=PREPARED
// RUN: hip-mlir-opt %t/native.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=NATIVE

// Two Q4_0 products of one activation stay F32 on the first-use path.
// Their original packed weights stay runtime operands, not compiler constants.
// PREPARED-LABEL: func.func @main_graph(
// PREPARED-NOT: hip.quantize_q8_1
// PREPARED: hip.kquant_matmul(
// PREPARED-SAME: ggml.q40_matmul_nbits
// PREPARED-NOT: hip.quantize_q8_1
// PREPARED: hip.kquant_matmul(
// PREPARED-SAME: ggml.q40_matmul_nbits
// PREPARED-NOT: hip.kquant_matmul_q8_1

// Without the backend mode, the existing shared Q8_1 route stays available.
// NATIVE-LABEL: func.func @main_graph(
// NATIVE: hip.quantize_q8_1
// NATIVE: hip.kquant_matmul_q8_1(
// NATIVE: hip.kquant_matmul_q8_1(
// NATIVE-NOT: ggml.q40_matmul_nbits

//--- prepared.mlir
#weight = #ggml.layout<ne = [64, 32, 1, 1], nb = [18, 36, 1152, 1152], offset = 0, storage = "q4_0">
#input = #ggml.layout<ne = [64, 4, 1, 1], nb = [4, 256, 1024, 1024], offset = 0>
#output = #ggml.layout<ne = [32, 4, 1, 1], nb = [4, 128, 512, 512], offset = 0>
module attributes {ggml.q40_matmul_nbits} {
  func.func @main_graph(
      %w0: tensor<1x1x32x64xf32, #weight> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
      %w1: tensor<1x1x32x64xf32, #weight> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
      %a: tensor<1x1x4x64xf32, #input>) -> (tensor<1x1x4x32xf32, #output>, tensor<1x1x4x32xf32, #output>) {
    %y0 = ggml.mul_mat %w0, %a {hint = 0 : i64, precision = #ggml.compute_precision<default>} : (tensor<1x1x32x64xf32, #weight>, tensor<1x1x4x64xf32, #input>) -> tensor<1x1x4x32xf32, #output>
    %y1 = ggml.mul_mat %w1, %a {hint = 0 : i64, precision = #ggml.compute_precision<default>} : (tensor<1x1x32x64xf32, #weight>, tensor<1x1x4x64xf32, #input>) -> tensor<1x1x4x32xf32, #output>
    return %y0, %y1 : tensor<1x1x4x32xf32, #output>, tensor<1x1x4x32xf32, #output>
  }
}

//--- native.mlir
#weight = #ggml.layout<ne = [64, 32, 1, 1], nb = [18, 36, 1152, 1152], offset = 0, storage = "q4_0">
#input = #ggml.layout<ne = [64, 4, 1, 1], nb = [4, 256, 1024, 1024], offset = 0>
#output = #ggml.layout<ne = [32, 4, 1, 1], nb = [4, 128, 512, 512], offset = 0>
func.func @main_graph(
    %w0: tensor<1x1x32x64xf32, #weight> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
    %w1: tensor<1x1x32x64xf32, #weight> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
    %a: tensor<1x1x4x64xf32, #input>) -> (tensor<1x1x4x32xf32, #output>, tensor<1x1x4x32xf32, #output>) {
  %y0 = ggml.mul_mat %w0, %a {hint = 0 : i64, precision = #ggml.compute_precision<default>} : (tensor<1x1x32x64xf32, #weight>, tensor<1x1x4x64xf32, #input>) -> tensor<1x1x4x32xf32, #output>
  %y1 = ggml.mul_mat %w1, %a {hint = 0 : i64, precision = #ggml.compute_precision<default>} : (tensor<1x1x32x64xf32, #weight>, tensor<1x1x4x64xf32, #input>) -> tensor<1x1x4x32xf32, #output>
  return %y0, %y1 : tensor<1x1x4x32xf32, #output>, tensor<1x1x4x32xf32, #output>
}

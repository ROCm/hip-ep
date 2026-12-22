// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: split-file %s %t
// RUN: hip-mlir-opt %t/prepared.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=PREPARED --implicit-check-not=hip.quantize_q8_1 --implicit-check-not=hip.kquant_matmul_q8_1 --implicit-check-not=ggml.q40_matmul_nbits
// RUN: hip-mlir-opt %t/native.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=NATIVE --implicit-check-not=ggml.q40_matmul_nbits
// RUN: hip-mlir-opt %t/prepared-prologue.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=PREPARED-PROLOGUE --implicit-check-not=hip.quantize_q8_1 --implicit-check-not=hip.kquant_matmul_q8_1 --implicit-check-not=ggml.q40_matmul_nbits
// RUN: hip-mlir-opt %t/native-prologue.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=NATIVE-PROLOGUE --implicit-check-not=hip.swish --implicit-check-not=ggml.q40_matmul_nbits

// GGML annotations are temporary and are stripped at the end of conversion.
// Check the observable contract: both Q4_0 products read the original F32
// activation, without an intermediate Q8_1 preparation.
// PREPARED-LABEL: func.func @main_graph(
// PREPARED-SAME: %[[A:[a-zA-Z0-9_]+]]: tensor<1x1x4x64xf32>
// PREPARED: hip.kquant_matmul(%{{.*}}) ins(%[[A]],
// PREPARED-SAME: format = "q4_0"
// PREPARED: hip.kquant_matmul(%{{.*}}) ins(%[[A]],
// PREPARED-SAME: format = "q4_0"

// Without the mode, the existing Q8_1 preparation stays shared. Projection
// merging may combine the products; the activation must still be its Q8_1
// result, never the F32-only route.
// NATIVE-LABEL: func.func @main_graph(
// NATIVE-NOT: hip.kquant_matmul(
// NATIVE: %[[Q:[a-zA-Z0-9_]+]] = hip.quantize_q8_1(
// NATIVE-NOT: hip.quantize_q8_1
// NATIVE-NOT: hip.kquant_matmul(
// NATIVE: hip.kquant_matmul_q8_1
// NATIVE-SAME: ins(%[[Q]],
// NATIVE-NOT: hip.quantize_q8_1
// NATIVE-NOT: hip.kquant_matmul(

// The temporary per-op marker must protect F32 prologue work during fusion,
// even though the marker itself is absent from the final IR.
// PREPARED-PROLOGUE-LABEL: func.func @prepared_prologue(
// PREPARED-PROLOGUE: %[[S:[a-zA-Z0-9_]+]] = hip.swish(
// PREPARED-PROLOGUE: hip.kquant_matmul(%{{.*}}) ins(%[[S]],
// PREPARED-PROLOGUE-SAME: format = "q4_0"

// The unmarked control still fuses SiLU into the Q8_1 prologue.
// NATIVE-PROLOGUE-LABEL: func.func @native_prologue(
// NATIVE-PROLOGUE: %[[Q:[a-zA-Z0-9_]+]] = hip.quantize_q8_1(
// NATIVE-PROLOGUE-SAME: input_activation = "silu"
// NATIVE-PROLOGUE: hip.kquant_matmul_q8_1(%{{.*}}) ins(%[[Q]],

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

//--- prepared-prologue.mlir
func.func @prepared_prologue(%ctx: !hip.context, %x: tensor<1x1x4x64xf32>,
                            %w: tensor<1152xui8>) -> tensor<1x1x4x32xf32> {
  %e0 = tensor.empty() : tensor<1x1x4x64xf32>
  %s = hip.swish(%ctx) ins(%x : tensor<1x1x4x64xf32>)
      outs(%e0 : tensor<1x1x4x64xf32>) : tensor<1x1x4x64xf32>
  %e1 = tensor.empty() : tensor<1x1x4x32xf32>
  %y = hip.kquant_matmul(%ctx) ins(%s, %w : tensor<1x1x4x64xf32>, tensor<1152xui8>)
      outs(%e1 : tensor<1x1x4x32xf32>)
      {K = 64 : i64, N = 32 : i64, format = "q4_0", ggml.q40_matmul_nbits}
      : tensor<1x1x4x32xf32>
  return %y : tensor<1x1x4x32xf32>
}

//--- native-prologue.mlir
func.func @native_prologue(%ctx: !hip.context, %x: tensor<1x1x4x64xf32>,
                          %w: tensor<1152xui8>) -> tensor<1x1x4x32xf32> {
  %e0 = tensor.empty() : tensor<1x1x4x64xf32>
  %s = hip.swish(%ctx) ins(%x : tensor<1x1x4x64xf32>)
      outs(%e0 : tensor<1x1x4x64xf32>) : tensor<1x1x4x64xf32>
  %e1 = tensor.empty() : tensor<1x1x4x32xf32>
  %y = hip.kquant_matmul(%ctx) ins(%s, %w : tensor<1x1x4x64xf32>, tensor<1152xui8>)
      outs(%e1 : tensor<1x1x4x32xf32>)
      {K = 64 : i64, N = 32 : i64, format = "q4_0"}
      : tensor<1x1x4x32xf32>
  return %y : tensor<1x1x4x32xf32>
}

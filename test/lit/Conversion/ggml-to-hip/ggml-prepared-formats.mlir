// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: split-file %s %t
// RUN: hip-mlir-opt %t/prepared.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=PREPARED --implicit-check-not=ggml.q40_matmul_nbits
// RUN: hip-mlir-opt %t/native.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=NATIVE --implicit-check-not=ggml.q40_matmul_nbits
// RUN: hip-mlir-opt %t/prepared-prologue.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=PREPARED-PROLOGUE --implicit-check-not=hip.quantize_q8_1 --implicit-check-not=hip.kquant_matmul_q8_1 --implicit-check-not=ggml.q40_matmul_nbits

// With the prepared-weight cache, dense Q8_0 and Q4_K products read the
// original F32 activation through hip.kquant_matmul (the runtime hands them
// to the cache). Q5_1 is not a prepared format: it keeps the native Q8_1
// route even when it shares the activation with prepared products.
// PREPARED-LABEL: func.func @main_graph(
// PREPARED-SAME: %[[A:[a-zA-Z0-9_]+]]: tensor<1x1x4x256xf32>
// PREPARED-DAG: hip.kquant_matmul(%{{.*}}) ins(%[[A]], %{{.*}} : tensor<1x1x4x256xf32>, tensor<8704xui8>) {{.*}}format = "q8_0"
// PREPARED-DAG: hip.kquant_matmul(%{{.*}}) ins(%[[A]], %{{.*}} : tensor<1x1x4x256xf32>, tensor<4608xui8>) {{.*}}format = "q4_k"
// PREPARED-DAG: %[[Q:[a-zA-Z0-9_]+]] = hip.quantize_q8_1(
// PREPARED-DAG: hip.kquant_matmul_q8_1(%{{.*}}) ins(%[[Q]], {{.*}}format = "q5_1"

// Without the cache the same graph keeps every product on Q8_1: no F32
// hip.kquant_matmul at all.
// NATIVE-LABEL: func.func @main_graph(
// NATIVE-NOT: hip.kquant_matmul(
// NATIVE: hip.quantize_q8_1(
// NATIVE-NOT: hip.kquant_matmul(

// The temporary marker keeps a prepared Q4_K / Q8_0 product's F32 prologue
// (here SiLU) out of the Q8_1 prologue fusion.
// PREPARED-PROLOGUE-LABEL: func.func @prepared_prologue(
// PREPARED-PROLOGUE: %[[S:[a-zA-Z0-9_]+]] = hip.swish(
// PREPARED-PROLOGUE-DAG: hip.kquant_matmul(%{{.*}}) ins(%[[S]], {{.*}}format = "q4_k"
// PREPARED-PROLOGUE-DAG: hip.kquant_matmul(%{{.*}}) ins(%[[S]], {{.*}}format = "q8_0"

//--- prepared.mlir
#wq8 = #ggml.layout<ne = [256, 32, 1, 1], nb = [34, 272, 8704, 8704], offset = 0, storage = "q8_0">
#wq4k = #ggml.layout<ne = [256, 32, 1, 1], nb = [144, 144, 4608, 4608], offset = 0, storage = "q4_K">
#wq51 = #ggml.layout<ne = [256, 32, 1, 1], nb = [24, 192, 6144, 6144], offset = 0, storage = "q5_1">
#input = #ggml.layout<ne = [256, 4, 1, 1], nb = [4, 1024, 4096, 4096], offset = 0>
#output = #ggml.layout<ne = [32, 4, 1, 1], nb = [4, 128, 512, 512], offset = 0>
module attributes {ggml.q40_matmul_nbits} {
  func.func @main_graph(
      %w0: tensor<1x1x32x256xf32, #wq8> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
      %w1: tensor<1x1x32x256xf32, #wq4k> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
      %w2: tensor<1x1x32x256xf32, #wq51> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
      %a: tensor<1x1x4x256xf32, #input>) -> (tensor<1x1x4x32xf32, #output>, tensor<1x1x4x32xf32, #output>, tensor<1x1x4x32xf32, #output>) {
    %y0 = ggml.mul_mat %w0, %a {hint = 0 : i64, precision = #ggml.compute_precision<default>} : (tensor<1x1x32x256xf32, #wq8>, tensor<1x1x4x256xf32, #input>) -> tensor<1x1x4x32xf32, #output>
    %y1 = ggml.mul_mat %w1, %a {hint = 0 : i64, precision = #ggml.compute_precision<default>} : (tensor<1x1x32x256xf32, #wq4k>, tensor<1x1x4x256xf32, #input>) -> tensor<1x1x4x32xf32, #output>
    %y2 = ggml.mul_mat %w2, %a {hint = 0 : i64, precision = #ggml.compute_precision<default>} : (tensor<1x1x32x256xf32, #wq51>, tensor<1x1x4x256xf32, #input>) -> tensor<1x1x4x32xf32, #output>
    return %y0, %y1, %y2 : tensor<1x1x4x32xf32, #output>, tensor<1x1x4x32xf32, #output>, tensor<1x1x4x32xf32, #output>
  }
}

//--- native.mlir
#wq8 = #ggml.layout<ne = [256, 32, 1, 1], nb = [34, 272, 8704, 8704], offset = 0, storage = "q8_0">
#wq4k = #ggml.layout<ne = [256, 32, 1, 1], nb = [144, 144, 4608, 4608], offset = 0, storage = "q4_K">
#input = #ggml.layout<ne = [256, 4, 1, 1], nb = [4, 1024, 4096, 4096], offset = 0>
#output = #ggml.layout<ne = [32, 4, 1, 1], nb = [4, 128, 512, 512], offset = 0>
func.func @main_graph(
    %w0: tensor<1x1x32x256xf32, #wq8> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
    %w1: tensor<1x1x32x256xf32, #wq4k> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
    %a: tensor<1x1x4x256xf32, #input>) -> (tensor<1x1x4x32xf32, #output>, tensor<1x1x4x32xf32, #output>) {
  %y0 = ggml.mul_mat %w0, %a {hint = 0 : i64, precision = #ggml.compute_precision<default>} : (tensor<1x1x32x256xf32, #wq8>, tensor<1x1x4x256xf32, #input>) -> tensor<1x1x4x32xf32, #output>
  %y1 = ggml.mul_mat %w1, %a {hint = 0 : i64, precision = #ggml.compute_precision<default>} : (tensor<1x1x32x256xf32, #wq4k>, tensor<1x1x4x256xf32, #input>) -> tensor<1x1x4x32xf32, #output>
  return %y0, %y1 : tensor<1x1x4x32xf32, #output>, tensor<1x1x4x32xf32, #output>
}

//--- prepared-prologue.mlir
func.func @prepared_prologue(%ctx: !hip.context, %x: tensor<1x1x4x256xf32>,
                            %w0: tensor<4608xui8>, %w1: tensor<8704xui8>)
    -> (tensor<1x1x4x32xf32>, tensor<1x1x4x32xf32>) {
  %e0 = tensor.empty() : tensor<1x1x4x256xf32>
  %s = hip.swish(%ctx) ins(%x : tensor<1x1x4x256xf32>)
      outs(%e0 : tensor<1x1x4x256xf32>) : tensor<1x1x4x256xf32>
  %e1 = tensor.empty() : tensor<1x1x4x32xf32>
  %y0 = hip.kquant_matmul(%ctx) ins(%s, %w0 : tensor<1x1x4x256xf32>, tensor<4608xui8>)
      outs(%e1 : tensor<1x1x4x32xf32>)
      {K = 256 : i64, N = 32 : i64, format = "q4_k", ggml.q40_matmul_nbits}
      : tensor<1x1x4x32xf32>
  %e2 = tensor.empty() : tensor<1x1x4x32xf32>
  %y1 = hip.kquant_matmul(%ctx) ins(%s, %w1 : tensor<1x1x4x256xf32>, tensor<8704xui8>)
      outs(%e2 : tensor<1x1x4x32xf32>)
      {K = 256 : i64, N = 32 : i64, format = "q8_0", ggml.q40_matmul_nbits}
      : tensor<1x1x4x32xf32>
  return %y0, %y1 : tensor<1x1x4x32xf32>, tensor<1x1x4x32xf32>
}

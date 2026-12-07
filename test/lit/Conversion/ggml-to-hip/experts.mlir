// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// A mixture of experts' products (MUL_MAT_ID) and what fuses into them.

// RUN: split-file %s %t
// RUN: hip-mlir-opt %t/swiglu.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=SWIGLU

// The experts' gate and up products of one activation, by the same ids, and
// their SwiGLU: one fused call.
// SWIGLU-LABEL: func.func @main_graph(
// SWIGLU: hip.quantize_q8_1
// SWIGLU: hip.kquant_mul_mat_id_swiglu_q8_1
// SWIGLU-SAME: expert_count = 2 : i64
// SWIGLU-SAME: gate_format = "q4_k"
// SWIGLU-NOT: hip.kquant_mul_mat_id_q8_1
// SWIGLU-NOT: hip.swiglu

//--- swiglu.mlir
#w = #ggml.layout<ne = [256, 32, 2, 1], nb = [144, 144, 4608, 9216], offset = 0, storage = "q4_K">
#x = #ggml.layout<ne = [256, 1, 2, 1], nb = [4, 1024, 1024, 2048], offset = 0>
#ids = #ggml.layout<ne = [2, 2, 1, 1], nb = [4, 8, 16, 16], offset = 0>
#r = #ggml.layout<ne = [32, 2, 2, 1], nb = [4, 128, 256, 512], offset = 0>

func.func @main_graph(
    %wg: tensor<1x2x32x256xf32, #w> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
    %wu: tensor<1x2x32x256xf32, #w> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
    %x: tensor<1x2x1x256xf32, #x>, %ids: tensor<1x1x2x2xi32, #ids>)
    -> tensor<1x2x2x32xf32, #r> {
  %g = ggml.mul_mat_id %wg, %x, %ids : (tensor<1x2x32x256xf32, #w>, tensor<1x2x1x256xf32, #x>, tensor<1x1x2x2xi32, #ids>) -> tensor<1x2x2x32xf32, #r>
  %u = ggml.mul_mat_id %wu, %x, %ids : (tensor<1x2x32x256xf32, #w>, tensor<1x2x1x256xf32, #x>, tensor<1x1x2x2xi32, #ids>) -> tensor<1x2x2x32xf32, #r>
  %y = ggml.glu %g, %u {glu_kind = #ggml.glu_kind<swiglu>} : (tensor<1x2x2x32xf32, #r>, tensor<1x2x2x32xf32, #r>) -> tensor<1x2x2x32xf32, #r>
  return %y : tensor<1x2x2x32xf32, #r>
}

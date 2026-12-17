// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// A mixture of experts' products (MUL_MAT_ID) and what fuses into them.

// RUN: split-file %s %t
// RUN: hip-mlir-opt %t/swiglu.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=SWIGLU
// RUN: hip-mlir-opt %t/bias.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=BIAS
// RUN: hip-mlir-opt %t/add-id.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=ADD-ID
// RUN: hip-mlir-opt %t/oai.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=OAI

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

// An expert bias (ADD_ID) by the product's ids joins the product.
// BIAS-LABEL: func.func @main_graph(
// BIAS: hip.kquant_mul_mat_id_q8_1
// BIAS-SAME: bias(%{{.*}} : tensor<1x1x2x32xf32>)
// BIAS-NOT: hip.gather
// BIAS-NOT: hip.add

// An ADD_ID of rows no expert product made: each row's bias row gathered by
// its index, as many as the indices, and added.
// ADD-ID-LABEL: func.func @main_graph(
// ADD-ID: tensor.collapse_shape {{.*}} : tensor<1x1x2x2xi32> into tensor<4xi32>
// ADD-ID: hip.gather
// ADD-ID-SAME: outs(%{{.*}} : tensor<1x1x4x32xf32>)
// ADD-ID: hip.add
// ADD-ID-NOT: ggml.

//--- add-id.mlir
#ids = #ggml.layout<ne = [2, 2, 1, 1], nb = [4, 8, 16, 16], offset = 0>
#b = #ggml.layout<ne = [32, 2, 1, 1], nb = [4, 128, 256, 256], offset = 0>
#r = #ggml.layout<ne = [32, 2, 2, 1], nb = [4, 128, 256, 512], offset = 0>

func.func @main_graph(%p: tensor<1x2x2x32xf32, #r>,
                      %b: tensor<1x1x2x32xf32, #b>,
                      %ids: tensor<1x1x2x2xi32, #ids>)
    -> tensor<1x2x2x32xf32, #r> {
  %y = ggml.add_id %p, %b, %ids : (tensor<1x2x2x32xf32, #r>, tensor<1x1x2x32xf32, #b>, tensor<1x1x2x2xi32, #ids>) -> tensor<1x2x2x32xf32, #r>
  return %y : tensor<1x2x2x32xf32, #r>
}

//--- bias.mlir
#w = #ggml.layout<ne = [64, 32, 2, 1], nb = [34, 68, 2176, 4352], offset = 0, storage = "q8_0">
#x = #ggml.layout<ne = [64, 1, 2, 1], nb = [4, 256, 256, 512], offset = 0>
#ids = #ggml.layout<ne = [2, 2, 1, 1], nb = [4, 8, 16, 16], offset = 0>
#b = #ggml.layout<ne = [32, 2, 1, 1], nb = [4, 128, 256, 256], offset = 0>
#r = #ggml.layout<ne = [32, 2, 2, 1], nb = [4, 128, 256, 512], offset = 0>

func.func @main_graph(
    %w: tensor<1x2x32x64xf32, #w> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
    %x: tensor<1x2x1x64xf32, #x>, %ids: tensor<1x1x2x2xi32, #ids>,
    %b: tensor<1x1x2x32xf32, #b> {ggml.io_kind = "runtime", ggml.source_kind = "constant"})
    -> tensor<1x2x2x32xf32, #r> {
  %p = ggml.mul_mat_id %w, %x, %ids : (tensor<1x2x32x64xf32, #w>, tensor<1x2x1x64xf32, #x>, tensor<1x1x2x2xi32, #ids>) -> tensor<1x2x2x32xf32, #r>
  %y = ggml.add_id %p, %b, %ids : (tensor<1x2x2x32xf32, #r>, tensor<1x1x2x32xf32, #b>, tensor<1x1x2x2xi32, #ids>) -> tensor<1x2x2x32xf32, #r>
  return %y : tensor<1x2x2x32xf32, #r>
}

// gpt-oss's experts: MXFP4 gate and up products with their biases and
// SWIGLU_OAI, all in the fused call.
// OAI-LABEL: func.func @main_graph(
// OAI: hip.kquant_mul_mat_id_swiglu_q8_1
// OAI-SAME: gate_bias(%{{.*}} : tensor<1x1x2x32xf32>) up_bias(%{{.*}} : tensor<1x1x2x32xf32>)
// OAI-SAME: activation_alpha = 1.702000e+00 : f32, activation_beta = 1.000000e+00 : f32
// OAI-SAME: gate_format = "mxfp4", swiglu_limit = 7.000000e+00 : f32
// OAI-NOT: hip.gather
// OAI-NOT: hip.swiglu

//--- oai.mlir
#w = #ggml.layout<ne = [64, 32, 2, 1], nb = [17, 34, 1088, 2176], offset = 0, storage = "mxfp4">
#x = #ggml.layout<ne = [64, 1, 2, 1], nb = [4, 256, 256, 512], offset = 0>
#ids = #ggml.layout<ne = [2, 2, 1, 1], nb = [4, 8, 16, 16], offset = 0>
#b = #ggml.layout<ne = [32, 2, 1, 1], nb = [4, 128, 256, 256], offset = 0>
#r = #ggml.layout<ne = [32, 2, 2, 1], nb = [4, 128, 256, 512], offset = 0>

func.func @main_graph(
    %wg: tensor<1x2x32x64xf32, #w> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
    %wu: tensor<1x2x32x64xf32, #w> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
    %x: tensor<1x2x1x64xf32, #x>, %ids: tensor<1x1x2x2xi32, #ids>,
    %bg: tensor<1x1x2x32xf32, #b> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
    %bu: tensor<1x1x2x32xf32, #b> {ggml.io_kind = "runtime", ggml.source_kind = "constant"})
    -> tensor<1x2x2x32xf32, #r> {
  %g = ggml.mul_mat_id %wg, %x, %ids : (tensor<1x2x32x64xf32, #w>, tensor<1x2x1x64xf32, #x>, tensor<1x1x2x2xi32, #ids>) -> tensor<1x2x2x32xf32, #r>
  %gb = ggml.add_id %g, %bg, %ids : (tensor<1x2x2x32xf32, #r>, tensor<1x1x2x32xf32, #b>, tensor<1x1x2x2xi32, #ids>) -> tensor<1x2x2x32xf32, #r>
  %u = ggml.mul_mat_id %wu, %x, %ids : (tensor<1x2x32x64xf32, #w>, tensor<1x2x1x64xf32, #x>, tensor<1x1x2x2xi32, #ids>) -> tensor<1x2x2x32xf32, #r>
  %ub = ggml.add_id %u, %bu, %ids : (tensor<1x2x2x32xf32, #r>, tensor<1x1x2x32xf32, #b>, tensor<1x1x2x2xi32, #ids>) -> tensor<1x2x2x32xf32, #r>
  %y = ggml.glu %gb, %ub {alpha = 1.702 : f32, glu_kind = #ggml.glu_kind<swiglu_oai>, limit = 7.0 : f32} : (tensor<1x2x2x32xf32, #r>, tensor<1x2x2x32xf32, #r>) -> tensor<1x2x2x32xf32, #r>
  return %y : tensor<1x2x2x32xf32, #r>
}

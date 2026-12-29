// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: split-file %s %t
// RUN: hip-mlir-opt %t/add-rms-q8.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=ADD-RMS
// RUN: hip-mlir-opt %t/post-norm-add-rms-q8.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=POST-NORM
// RUN: hip-mlir-opt %t/projection-parts.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=PARTS-MERGED
// RUN: hip-mlir-opt %t/row-program.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=ROW-PROGRAM
// RUN: hip-mlir-opt %t/packed-swiglu.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=PACKED-SWIGLU
// RUN: hip-mlir-opt %t/packed-swiglu-q8.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=SWIGLU-Q8
// RUN: hip-mlir-opt %t/packed-swiglu-mixed.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=SWIGLU-MIXED
// RUN: hip-mlir-opt %t/packed-geglu.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=GEGLU
// RUN: hip-mlir-opt %t/fused-projections.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=PARTS
// RUN: hip-mlir-opt %t/scaled-slices.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=SCALED-SLICES
// RUN: hip-mlir-opt %t/flash.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=FLASH
// RUN: hip-mlir-opt %t/flash-sinks.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=FLASH-SINKS
// RUN: not hip-mlir-opt %t/flash-sinks-f16.mlir --hip-add-context-arg --convert-ggml-to-hip 2>&1 | FileCheck %s --check-prefix=FLASH-SINKS-F16
// RUN: hip-mlir-opt %t/flash-wide.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=FLASH-WIDE
// RUN: hip-mlir-opt %t/flash-latent.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=FLASH-LATENT
// RUN: hip-mlir-opt %t/flash-top-k.mlir --hip-add-context-arg --convert-ggml-to-hip --canonicalize | FileCheck %s --check-prefix=FLASH-TOP-K
// RUN: hip-mlir-opt %t/flash-wide-ungrouped.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=FLASH-WIDE-UNGROUPED
// RUN: not hip-mlir-opt %t/flash-wide-partial.mlir --hip-add-context-arg --convert-ggml-to-hip 2>&1 | FileCheck %s --check-prefix=FLASH-WIDE-PARTIAL
// RUN: hip-mlir-opt %t/flash-latent-groups.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=FLASH-LATENT-GROUPS
// RUN: hip-mlir-opt %t/flash-cache-update.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=FLASH-UPDATE
// RUN: hip-mlir-opt %t/rope-set-rows.mlir --hip-add-context-arg --convert-ggml-to-hip --canonicalize | FileCheck %s --check-prefix=ROPE-SET-ROWS
// RUN: hip-mlir-opt %t/head-norm-rope.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=HEAD-NORM-ROPE
// RUN: hip-mlir-opt %t/norm-set-rows.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=NORM-SET-ROWS
// RUN: hip-mlir-opt %t/flash-query-scale.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=FLASH-SCALE
// RUN: hip-mlir-opt %t/flash-query-rows.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=FLASH-QUERY-ROWS
// RUN: hip-mlir-opt %t/flash-query-rows.mlir --ggml-to-hip-pipeline | FileCheck %s --check-prefix=FLASH-QUERY-ROWS-PIPELINE
// RUN: hip-mlir-opt %t/flash-image-qkv.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=FLASH-IMAGE-QKV

// ADD-RMS-LABEL: func.func @add_rms_q8(
// ADD-RMS: %[[FUSED:.*]]:2 = hip.skip_rms_norm_q8_1
// ADD-RMS-NOT: hip.add
// ADD-RMS-NOT: hip.rms_norm
// ADD-RMS-NOT: hip.quantize_q8_1

//--- add-rms-q8.mlir


func.func @add_rms_q8(
    %ctx: !hip.context, %lhs: tensor<1x1x4x512xf32>,
    %rhs: tensor<1x1x4x512xf32>, %scale: tensor<512xf32>,
    %residual_init: tensor<1x1x4x512xf32>,
    %normalized_init: tensor<1x1x4x512xf32>,
    %q8_init: tensor<1x1x4x576xui8>)
    -> (tensor<1x1x4x512xf32>, tensor<1x1x4x576xui8>) {
  %residual = hip.add(%ctx)
    ins(%lhs, %rhs : tensor<1x1x4x512xf32>, tensor<1x1x4x512xf32>)
    outs(%residual_init : tensor<1x1x4x512xf32>)
      -> tensor<1x1x4x512xf32>
  %normalized = hip.rms_norm(%ctx)
    ins(%residual, %scale : tensor<1x1x4x512xf32>, tensor<512xf32>)
    outs(%normalized_init : tensor<1x1x4x512xf32>)
    {axis = -1 : i64, epsilon = 0.00001 : f32, stash_type = 1 : i64}
      : tensor<1x1x4x512xf32>
  %q8 = hip.quantize_q8_1(%ctx)
    ins(%normalized : tensor<1x1x4x512xf32>)
    outs(%q8_init : tensor<1x1x4x576xui8>)
    {K = 512 : i64} : tensor<1x1x4x576xui8>
  return %residual, %q8 : tensor<1x1x4x512xf32>, tensor<1x1x4x576xui8>
}

// A block's output RMS-normalized by its own weight (a sandwich norm's
// post-norm) before the residual add: the fused add-norm-quantize
// normalizes it.
// POST-NORM-LABEL: func.func @post_norm_add_rms_q8(
// POST-NORM: hip.skip_rms_norm_q8_1(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<1x1x4x512xf32>, tensor<1x1x4x512xf32>, tensor<512xf32>) skip_norm(%{{.*}} : tensor<512xf32>)
// POST-NORM-SAME: skip_epsilon = 9.99999997E-7 : f32
// POST-NORM-NOT: hip.rms_norm
// POST-NORM-NOT: hip.add

//--- post-norm-add-rms-q8.mlir
func.func @post_norm_add_rms_q8(
    %ctx: !hip.context, %block: tensor<1x1x4x512xf32>,
    %stream: tensor<1x1x4x512xf32>, %post: tensor<512xf32>,
    %scale: tensor<512xf32>, %post_init: tensor<1x1x4x512xf32>,
    %residual_init: tensor<1x1x4x512xf32>,
    %normalized_init: tensor<1x1x4x512xf32>,
    %q8_init: tensor<1x1x4x576xui8>)
    -> (tensor<1x1x4x512xf32>, tensor<1x1x4x576xui8>) {
  %posted = hip.rms_norm(%ctx)
    ins(%block, %post : tensor<1x1x4x512xf32>, tensor<512xf32>)
    outs(%post_init : tensor<1x1x4x512xf32>)
    {axis = -1 : i64, epsilon = 0.000001 : f32, stash_type = 1 : i64}
      : tensor<1x1x4x512xf32>
  %residual = hip.add(%ctx)
    ins(%posted, %stream : tensor<1x1x4x512xf32>, tensor<1x1x4x512xf32>)
    outs(%residual_init : tensor<1x1x4x512xf32>)
      -> tensor<1x1x4x512xf32>
  %normalized = hip.rms_norm(%ctx)
    ins(%residual, %scale : tensor<1x1x4x512xf32>, tensor<512xf32>)
    outs(%normalized_init : tensor<1x1x4x512xf32>)
    {axis = -1 : i64, epsilon = 0.00001 : f32, stash_type = 1 : i64}
      : tensor<1x1x4x512xf32>
  %q8 = hip.quantize_q8_1(%ctx)
    ins(%normalized : tensor<1x1x4x512xf32>)
    outs(%q8_init : tensor<1x1x4x576xui8>)
    {K = 512 : i64} : tensor<1x1x4x576xui8>
  return %residual, %q8 : tensor<1x1x4x512xf32>, tensor<1x1x4x576xui8>
}

// Three projections of one Q8_1 activation - two weights of one format, one
// of them read in two row ranges - and one of another format: the three of
// one format are one product of parts.
// PARTS-MERGED-LABEL: func.func @projection_parts(
// PARTS-MERGED: hip.kquant_matmul_q8_1_parts
// PARTS-MERGED-SAME: Ns = array<i64: 256, 128, 128>
// PARTS-MERGED-SAME: row_offsets = array<i64: 0, 0, 128>
// PARTS-MERGED: hip.kquant_matmul_q8_1(
// PARTS-MERGED-SAME: format = "q6_k"
// PARTS-MERGED-NOT: hip.kquant_matmul_q8_1

//--- projection-parts.mlir
func.func @projection_parts(
    %ctx: !hip.context, %q8: tensor<1x1x4x288xui8>,
    %wq: tensor<36864xui8>, %wkv: tensor<36864xui8>, %wo: tensor<26880xui8>)
    -> (tensor<1x1x4x256xf32>, tensor<1x1x4x128xf32>, tensor<1x1x4x128xf32>,
        tensor<1x1x4x128xf32>) {
  %e0 = tensor.empty() : tensor<1x1x4x256xf32>
  %q = hip.kquant_matmul_q8_1(%ctx) ins(%q8, %wq : tensor<1x1x4x288xui8>, tensor<36864xui8>)
    outs(%e0 : tensor<1x1x4x256xf32>) {K = 256 : i64, N = 256 : i64, format = "q4_k"} : tensor<1x1x4x256xf32>
  %e1 = tensor.empty() : tensor<1x1x4x128xf32>
  %k = hip.kquant_matmul_q8_1(%ctx) ins(%q8, %wkv : tensor<1x1x4x288xui8>, tensor<36864xui8>)
    outs(%e1 : tensor<1x1x4x128xf32>) {K = 256 : i64, N = 128 : i64, format = "q4_k"} : tensor<1x1x4x128xf32>
  %e2 = tensor.empty() : tensor<1x1x4x128xf32>
  %v = hip.kquant_matmul_q8_1(%ctx) ins(%q8, %wkv : tensor<1x1x4x288xui8>, tensor<36864xui8>)
    outs(%e2 : tensor<1x1x4x128xf32>) {K = 256 : i64, N = 128 : i64, format = "q4_k", row_offset = 128 : i64} : tensor<1x1x4x128xf32>
  %e3 = tensor.empty() : tensor<1x1x4x128xf32>
  %o = hip.kquant_matmul_q8_1(%ctx) ins(%q8, %wo : tensor<1x1x4x288xui8>, tensor<26880xui8>)
    outs(%e3 : tensor<1x1x4x128xf32>) {K = 256 : i64, N = 128 : i64, format = "q6_k"} : tensor<1x1x4x128xf32>
  return %q, %k, %v, %o : tensor<1x1x4x256xf32>, tensor<1x1x4x128xf32>, tensor<1x1x4x128xf32>, tensor<1x1x4x128xf32>
}

// A sandwich norm's chain between projections - two post-norms, their sum,
// its norm, the residual add, a layer scale and the next norm's Q8_1 - one
// row program: the scaled residual and the Q8_1 rows its outputs.
// ROW-PROGRAM-LABEL: func.func @row_program(
// ROW-PROGRAM: %[[P:.*]]:2 = hip.row_program(%{{.*}}) ins(%arg1, %arg2, %arg6
// ROW-PROGRAM-SAME: vectors(
// ROW-PROGRAM-SAME: outs(
// ROW-PROGRAM-SAME: K = 256 : i64
// ROW-PROGRAM-NOT: hip.rms_norm
// ROW-PROGRAM-NOT: hip.add
// ROW-PROGRAM-NOT: hip.mul
// ROW-PROGRAM: return %[[P]]#{{[01]}}, %[[P]]#{{[01]}}

//--- row-program.mlir
func.func @row_program(
    %ctx: !hip.context, %a: tensor<1x1x2x256xf32>, %b: tensor<1x1x2x256xf32>,
    %w1: tensor<256xf32>, %w2: tensor<256xf32>, %w3: tensor<256xf32>,
    %resid: tensor<1x1x2x256xf32>, %scale: tensor<1x1x1x1xf32>,
    %w4: tensor<256xf32>) -> (tensor<1x1x2x256xf32>, tensor<1x1x2x288xui8>) {
  %e0 = tensor.empty() : tensor<1x1x2x256xf32>
  %n0 = hip.rms_norm(%ctx) ins(%a, %w1 : tensor<1x1x2x256xf32>, tensor<256xf32>) outs(%e0 : tensor<1x1x2x256xf32>) {axis = -1 : i64, epsilon = 1.0e-06 : f32, stash_type = 1 : i64} : tensor<1x1x2x256xf32>
  %e1 = tensor.empty() : tensor<1x1x2x256xf32>
  %n1 = hip.rms_norm(%ctx) ins(%b, %w2 : tensor<1x1x2x256xf32>, tensor<256xf32>) outs(%e1 : tensor<1x1x2x256xf32>) {axis = -1 : i64, epsilon = 1.0e-06 : f32, stash_type = 1 : i64} : tensor<1x1x2x256xf32>
  %e2 = tensor.empty() : tensor<1x1x2x256xf32>
  %s = hip.add(%ctx) ins(%n0, %n1 : tensor<1x1x2x256xf32>, tensor<1x1x2x256xf32>) outs(%e2 : tensor<1x1x2x256xf32>) -> tensor<1x1x2x256xf32>
  %e3 = tensor.empty() : tensor<1x1x2x256xf32>
  %n2 = hip.rms_norm(%ctx) ins(%s, %w3 : tensor<1x1x2x256xf32>, tensor<256xf32>) outs(%e3 : tensor<1x1x2x256xf32>) {axis = -1 : i64, epsilon = 1.0e-06 : f32, stash_type = 1 : i64} : tensor<1x1x2x256xf32>
  %e4 = tensor.empty() : tensor<1x1x2x256xf32>
  %r = hip.add(%ctx) ins(%n2, %resid : tensor<1x1x2x256xf32>, tensor<1x1x2x256xf32>) outs(%e4 : tensor<1x1x2x256xf32>) -> tensor<1x1x2x256xf32>
  %e5 = tensor.empty() : tensor<1x1x2x256xf32>
  %m = hip.mul(%ctx) ins(%r, %scale : tensor<1x1x2x256xf32>, tensor<1x1x1x1xf32>) outs(%e5 : tensor<1x1x2x256xf32>) -> tensor<1x1x2x256xf32>
  %e6 = tensor.empty() : tensor<1x1x2x288xui8>
  %q = hip.rms_norm_q8_1(%ctx) ins(%m, %w4 : tensor<1x1x2x256xf32>, tensor<256xf32>) outs(%e6 : tensor<1x1x2x288xui8>) {K = 256 : i64, epsilon = 1.0e-06 : f32, group_width = 256 : i64} : tensor<1x1x2x288xui8>
  return %m, %q : tensor<1x1x2x256xf32>, tensor<1x1x2x288xui8>
}

// PACKED-SWIGLU-LABEL: func.func @packed_swiglu(
// PACKED-SWIGLU: hip.kquant_swiglu_q8_1
// PACKED-SWIGLU-SAME: gate_format = "q4_k"
// PACKED-SWIGLU-NOT: hip.kquant_matmul_q8_1
// PACKED-SWIGLU-NOT: hip.swiglu

//--- packed-swiglu.mlir


func.func @packed_swiglu(
    %ctx: !hip.context, %q8: tensor<1x1x1x576xui8>,
    %gate_weight: tensor<864xui8>, %up_weight: tensor<864xui8>,
    %gate_init: tensor<1x1x1x3xf32>, %up_init: tensor<1x1x1x3xf32>,
    %output_init: tensor<1x1x1x3xf32>) -> tensor<1x1x1x3xf32> {
  %gate = hip.kquant_matmul_q8_1(%ctx)
    ins(%q8, %gate_weight : tensor<1x1x1x576xui8>, tensor<864xui8>)
    outs(%gate_init : tensor<1x1x1x3xf32>)
    {K = 512 : i64, N = 3 : i64, format = "q4_k"}
      : tensor<1x1x1x3xf32>
  %up = hip.kquant_matmul_q8_1(%ctx)
    ins(%q8, %up_weight : tensor<1x1x1x576xui8>, tensor<864xui8>)
    outs(%up_init : tensor<1x1x1x3xf32>)
    {K = 512 : i64, N = 3 : i64, format = "q4_k"}
      : tensor<1x1x1x3xf32>
  %result = hip.swiglu(%ctx)
    ins(%gate, %up : tensor<1x1x1x3xf32>, tensor<1x1x1x3xf32>)
    outs(%output_init : tensor<1x1x1x3xf32>) : tensor<1x1x1x3xf32>
  return %result : tensor<1x1x1x3xf32>
}

// Gate and up of one format fuse whatever the format.
// SWIGLU-Q8-LABEL: func.func @packed_swiglu_q8(
// SWIGLU-Q8: hip.kquant_swiglu_q8_1
// SWIGLU-Q8-SAME: gate_format = "q8_0"
// SWIGLU-Q8-SAME: up_format = "q8_0"
// SWIGLU-Q8-NOT: hip.swiglu

//--- packed-swiglu-q8.mlir


func.func @packed_swiglu_q8(
    %ctx: !hip.context, %q8: tensor<1x1x1x72xui8>,
    %gate_weight: tensor<204xui8>, %up_weight: tensor<204xui8>,
    %gate_init: tensor<1x1x1x3xf32>, %up_init: tensor<1x1x1x3xf32>,
    %output_init: tensor<1x1x1x3xf32>) -> tensor<1x1x1x3xf32> {
  %gate = hip.kquant_matmul_q8_1(%ctx)
    ins(%q8, %gate_weight : tensor<1x1x1x72xui8>, tensor<204xui8>)
    outs(%gate_init : tensor<1x1x1x3xf32>)
    {K = 64 : i64, N = 3 : i64, format = "q8_0"}
      : tensor<1x1x1x3xf32>
  %up = hip.kquant_matmul_q8_1(%ctx)
    ins(%q8, %up_weight : tensor<1x1x1x72xui8>, tensor<204xui8>)
    outs(%up_init : tensor<1x1x1x3xf32>)
    {K = 64 : i64, N = 3 : i64, format = "q8_0"}
      : tensor<1x1x1x3xf32>
  %result = hip.swiglu(%ctx)
    ins(%gate, %up : tensor<1x1x1x3xf32>, tensor<1x1x1x3xf32>)
    outs(%output_init : tensor<1x1x1x3xf32>) : tensor<1x1x1x3xf32>
  return %result : tensor<1x1x1x3xf32>
}

// Of two formats only Q4_K with Q6_K has a fused kernel; others stay apart.
// SWIGLU-MIXED-LABEL: func.func @packed_swiglu_mixed(
// SWIGLU-MIXED-NOT: hip.kquant_swiglu_q8_1
// SWIGLU-MIXED-COUNT-2: hip.kquant_matmul_q8_1
// SWIGLU-MIXED: hip.swiglu

//--- packed-swiglu-mixed.mlir


func.func @packed_swiglu_mixed(
    %ctx: !hip.context, %q8: tensor<1x1x1x576xui8>,
    %gate_weight: tensor<1056xui8>, %up_weight: tensor<1260xui8>,
    %gate_init: tensor<1x1x1x3xf32>, %up_init: tensor<1x1x1x3xf32>,
    %output_init: tensor<1x1x1x3xf32>) -> tensor<1x1x1x3xf32> {
  %gate = hip.kquant_matmul_q8_1(%ctx)
    ins(%q8, %gate_weight : tensor<1x1x1x576xui8>, tensor<1056xui8>)
    outs(%gate_init : tensor<1x1x1x3xf32>)
    {K = 512 : i64, N = 3 : i64, format = "q5_k"}
      : tensor<1x1x1x3xf32>
  %up = hip.kquant_matmul_q8_1(%ctx)
    ins(%q8, %up_weight : tensor<1x1x1x576xui8>, tensor<1260xui8>)
    outs(%up_init : tensor<1x1x1x3xf32>)
    {K = 512 : i64, N = 3 : i64, format = "q6_k"}
      : tensor<1x1x1x3xf32>
  %result = hip.swiglu(%ctx)
    ins(%gate, %up : tensor<1x1x1x3xf32>, tensor<1x1x1x3xf32>)
    outs(%output_init : tensor<1x1x1x3xf32>) : tensor<1x1x1x3xf32>
  return %result : tensor<1x1x1x3xf32>
}


// GEGLU, the gate's tanh GELU times up, fuses as SwiGLU does; the exact GELU
// has no fused kernel.
// GEGLU-LABEL: func.func @packed_geglu(
// GEGLU: hip.kquant_swiglu_q8_1
// GEGLU-SAME: activation = "gelu_tanh"
// GEGLU-NOT: hip.gelu
// GEGLU-NOT: hip.mul
// GEGLU-LABEL: func.func @packed_geglu_erf(
// GEGLU-NOT: hip.kquant_swiglu_q8_1
// GEGLU: hip.gelu
// GEGLU: hip.mul

//--- packed-geglu.mlir


func.func @packed_geglu(
    %ctx: !hip.context, %q8: tensor<1x1x1x576xui8>,
    %gate_weight: tensor<864xui8>, %up_weight: tensor<1260xui8>,
    %gate_init: tensor<1x1x1x3xf32>, %up_init: tensor<1x1x1x3xf32>,
    %gelu_init: tensor<1x1x1x3xf32>,
    %output_init: tensor<1x1x1x3xf32>) -> tensor<1x1x1x3xf32> {
  %gate = hip.kquant_matmul_q8_1(%ctx)
    ins(%q8, %gate_weight : tensor<1x1x1x576xui8>, tensor<864xui8>)
    outs(%gate_init : tensor<1x1x1x3xf32>)
    {K = 512 : i64, N = 3 : i64, format = "q4_k"}
      : tensor<1x1x1x3xf32>
  %up = hip.kquant_matmul_q8_1(%ctx)
    ins(%q8, %up_weight : tensor<1x1x1x576xui8>, tensor<1260xui8>)
    outs(%up_init : tensor<1x1x1x3xf32>)
    {K = 512 : i64, N = 3 : i64, format = "q6_k"}
      : tensor<1x1x1x3xf32>
  %activated = hip.gelu(%ctx) ins(%gate : tensor<1x1x1x3xf32>)
    outs(%gelu_init : tensor<1x1x1x3xf32>) {approximate = "tanh"}
      : tensor<1x1x1x3xf32>
  %result = hip.mul(%ctx)
    ins(%activated, %up : tensor<1x1x1x3xf32>, tensor<1x1x1x3xf32>)
    outs(%output_init : tensor<1x1x1x3xf32>) -> tensor<1x1x1x3xf32>
  return %result : tensor<1x1x1x3xf32>
}

func.func @packed_geglu_erf(
    %ctx: !hip.context, %q8: tensor<1x1x1x576xui8>,
    %gate_weight: tensor<864xui8>, %up_weight: tensor<864xui8>,
    %gate_init: tensor<1x1x1x3xf32>, %up_init: tensor<1x1x1x3xf32>,
    %gelu_init: tensor<1x1x1x3xf32>,
    %output_init: tensor<1x1x1x3xf32>) -> tensor<1x1x1x3xf32> {
  %gate = hip.kquant_matmul_q8_1(%ctx)
    ins(%q8, %gate_weight : tensor<1x1x1x576xui8>, tensor<864xui8>)
    outs(%gate_init : tensor<1x1x1x3xf32>)
    {K = 512 : i64, N = 3 : i64, format = "q4_k"}
      : tensor<1x1x1x3xf32>
  %up = hip.kquant_matmul_q8_1(%ctx)
    ins(%q8, %up_weight : tensor<1x1x1x576xui8>, tensor<864xui8>)
    outs(%up_init : tensor<1x1x1x3xf32>)
    {K = 512 : i64, N = 3 : i64, format = "q4_k"}
      : tensor<1x1x1x3xf32>
  %activated = hip.gelu(%ctx) ins(%gate : tensor<1x1x1x3xf32>)
    outs(%gelu_init : tensor<1x1x1x3xf32>)
      : tensor<1x1x1x3xf32>
  %result = hip.mul(%ctx)
    ins(%activated, %up : tensor<1x1x1x3xf32>, tensor<1x1x1x3xf32>)
    outs(%output_init : tensor<1x1x1x3xf32>) -> tensor<1x1x1x3xf32>
  return %result : tensor<1x1x1x3xf32>
}

// A projection read in column ranges (a fused gate-up or QKV weight) is a
// projection of each range's rows of the weight, read in place: the halves
// of a gate-up product then fuse with their SwiGLU, and the F32 activation is
// put in Q8_1 once for the parts.
// PARTS-LABEL: func.func @gate_up(
// PARTS: hip.quantize_q8_1
// PARTS: hip.kquant_swiglu_q8_1
// PARTS-SAME: up_row_offset = 3
// PARTS-NOT: hip.kquant_matmul
// PARTS-NOT: tensor.extract_slice
// PARTS-NOT: hip.swiglu
// The ranges' products, of one activation, are then one product of parts.
// PARTS-LABEL: func.func @qkv(
// PARTS: %[[QK:.*]]:2 = hip.kquant_matmul_q8_1_parts
// PARTS-SAME: Ns = array<i64: 2, 1>
// PARTS-SAME: row_offsets = array<i64: 0, 2>
// PARTS: tensor.collapse_shape %[[QK]]#1
// PARTS-NOT: tensor.extract_slice

//--- fused-projections.mlir


func.func @gate_up(
    %ctx: !hip.context, %x: tensor<1x1x1x512xf32>, %weight: tensor<1728xui8>,
    %init: tensor<1x1x1x6xf32>, %output_init: tensor<1x1x1x3xf32>)
    -> tensor<1x1x1x3xf32> {
  %product = hip.kquant_matmul(%ctx)
    ins(%x, %weight : tensor<1x1x1x512xf32>, tensor<1728xui8>)
    outs(%init : tensor<1x1x1x6xf32>)
    {K = 512 : i64, N = 6 : i64, format = "q4_k"} : tensor<1x1x1x6xf32>
  %gate = tensor.extract_slice %product[0, 0, 0, 0] [1, 1, 1, 3] [1, 1, 1, 1]
      : tensor<1x1x1x6xf32> to tensor<1x1x1x3xf32>
  %up = tensor.extract_slice %product[0, 0, 0, 3] [1, 1, 1, 3] [1, 1, 1, 1]
      : tensor<1x1x1x6xf32> to tensor<1x1x1x3xf32>
  %result = hip.swiglu(%ctx)
    ins(%gate, %up : tensor<1x1x1x3xf32>, tensor<1x1x1x3xf32>)
    outs(%output_init : tensor<1x1x1x3xf32>) : tensor<1x1x1x3xf32>
  return %result : tensor<1x1x1x3xf32>
}

func.func @qkv(
    %ctx: !hip.context, %q8: tensor<1x1x4x576xui8>, %weight: tensor<1728xui8>,
    %init: tensor<1x1x4x6xf32>)
    -> (tensor<1x1x4x2xf32>, tensor<4x1xf32>) {
  %product = hip.kquant_matmul_q8_1(%ctx)
    ins(%q8, %weight : tensor<1x1x4x576xui8>, tensor<1728xui8>)
    outs(%init : tensor<1x1x4x6xf32>)
    {K = 512 : i64, N = 6 : i64, format = "q4_k"} : tensor<1x1x4x6xf32>
  %q = tensor.extract_slice %product[0, 0, 0, 0] [1, 1, 4, 2] [1, 1, 1, 1]
      : tensor<1x1x4x6xf32> to tensor<1x1x4x2xf32>
  %k = tensor.extract_slice %product[0, 0, 0, 2] [1, 1, 4, 1] [1, 1, 1, 1]
      : tensor<1x1x4x6xf32> to tensor<4x1xf32>
  return %q, %k : tensor<1x1x4x2xf32>, tensor<4x1xf32>
}

// FLASH-LABEL: func.func @flash(
// FLASH: hip.token_major_gqa
// FLASH-NOT: visible(
// FLASH-SAME: outs(
// FLASH-NOT: hip.transpose
// FLASH-NOT: = ggml.

// A cache produced by an indexed update does not hand attention its
// destination rows: llama.cpp reuses freed cells, so the rows a step writes
// do not bound the rows its queries see. The mask does.
// FLASH-UPDATE-LABEL: func.func @flash_cache_update(
// FLASH-UPDATE: hip.set_rows
// FLASH-UPDATE: hip.token_major_gqa
// FLASH-UPDATE-NOT: rows(
// FLASH-UPDATE-SAME: outs(
// FLASH-UPDATE-NOT: = ggml.

// Keys wider than 256 (512 here) are read grouped over their key head - two
// query heads a key head, or one padded to a group - which reads the keys in
// whole tiles: a cache that is not is refused.
// FLASH-WIDE-LABEL: func.func @flash_wide(
// FLASH-WIDE: hip.token_major_gqa
// FLASH-WIDE-NOT: = ggml.
// FLASH-WIDE-UNGROUPED-LABEL: func.func @flash_wide_ungrouped(
// FLASH-WIDE-UNGROUPED: hip.token_major_gqa
// FLASH-WIDE-UNGROUPED-NOT: = ggml.
// FLASH-WIDE-PARTIAL: error: failed to legalize operation 'ggml.

// Latent attention of any width pair the kernel has, with any number of
// query heads a key head: 576-wide keys whose first 512 columns are the
// values, twenty query heads a key head.
// FLASH-LATENT-GROUPS-LABEL: func.func @flash_latent_groups(
// FLASH-LATENT-GROUPS-SAME: %[[CTX:[^:]+]]: !hip.context
// FLASH-LATENT-GROUPS-SAME: %[[QUERY:[^:]+]]: tensor<1x3x20x576xf32>
// FLASH-LATENT-GROUPS-SAME: %[[CACHE:[^:]+]]: tensor<1x256x1x576xf16>
// FLASH-LATENT-GROUPS: hip.token_major_gqa(%[[CTX]]) ins(%[[QUERY]], %[[CACHE]], %[[CACHE]],
// FLASH-LATENT-GROUPS-SAME: outs({{.*}} : tensor<1x3x20x512xf32>)
// FLASH-LATENT-GROUPS-NOT: = ggml.

// A latent attention (Mistral Small 4's): 320-wide keys, whose first 256
// columns are the values - a view of the keys' cache the kernel reads in
// place, the cache handed over as both.
// FLASH-LATENT-LABEL: func.func @flash_latent(
// FLASH-LATENT-SAME: %[[CTX:[^:]+]]: !hip.context
// FLASH-LATENT-SAME: %[[QUERY:[^:]+]]: tensor<1x3x32x320xf32>
// FLASH-LATENT-SAME: %[[CACHE:[^:]+]]: tensor<1x256x1x320xf16>
// FLASH-LATENT: hip.token_major_gqa(%[[CTX]]) ins(%[[QUERY]], %[[CACHE]], %[[CACHE]],
// FLASH-LATENT-SAME: outs({{.*}} : tensor<1x3x32x256xf32>)
// FLASH-LATENT-NOT: = ggml.

//--- flash-latent.mlir
#latent_q = #ggml.layout<ne = [320, 32, 3, 1], nb = [4, 1280, 40960, 122880], offset = 0>
#latent_qh = #ggml.layout<ne = [320, 3, 32, 1], nb = [4, 40960, 1280, 122880], offset = 0>
#latent_k = #ggml.layout<ne = [320, 1, 256, 1], nb = [2, 640, 640, 163840], offset = 0>
#latent_kh = #ggml.layout<ne = [320, 256, 1, 1], nb = [2, 640, 640, 163840], offset = 0>
#latent_v = #ggml.layout<ne = [256, 1, 256, 1], nb = [2, 640, 640, 163840], offset = 0>
#latent_vh = #ggml.layout<ne = [256, 256, 1, 1], nb = [2, 640, 640, 163840], offset = 0>
#latent_o = #ggml.layout<ne = [256, 32, 3, 1], nb = [4, 1024, 32768, 98304], offset = 0>

func.func @flash_latent(%query: tensor<1x3x32x320xf32, #latent_q>, %cache: tensor<1x256x1x320xf16, #latent_k>,
    %mask: tensor<1x1x3x256xf16>) -> tensor<1x3x32x256xf32, #latent_o> {
  %query_h = "ggml.permute"(%query) <{axes = [0, 2, 1, 3]}> : (tensor<1x3x32x320xf32, #latent_q>) -> tensor<1x32x3x320xf32, #latent_qh>
  %key_h = "ggml.permute"(%cache) <{axes = [0, 2, 1, 3]}> : (tensor<1x256x1x320xf16, #latent_k>) -> tensor<1x1x256x320xf16, #latent_kh>
  %values = "ggml.view"(%cache) : (tensor<1x256x1x320xf16, #latent_k>) -> tensor<1x256x1x256xf16, #latent_v>
  %value_h = "ggml.permute"(%values) <{axes = [0, 2, 1, 3]}> : (tensor<1x256x1x256xf16, #latent_v>) -> tensor<1x1x256x256xf16, #latent_vh>
  %result = "ggml.flash_attention_ext"(%query_h, %key_h, %value_h, %mask) <{
    operandSegmentSizes = array<i32: 1, 1, 1, 1, 0>,
    scale = 0.0559016994 : f32, max_bias = 0.0 : f32,
    logit_softcap = 0.0 : f32,
    precision = #ggml.compute_precision<f32>
  }> : (tensor<1x32x3x320xf32, #latent_qh>, tensor<1x1x256x320xf16, #latent_kh>, tensor<1x1x256x256xf16, #latent_vh>, tensor<1x1x3x256xf16>) -> tensor<1x3x32x256xf32, #latent_o>
  return %result : tensor<1x3x32x256xf32, #latent_o>
}

//--- flash-latent-groups.mlir
#latent_groups_q = #ggml.layout<ne = [576, 20, 3, 1], nb = [4, 2304, 46080, 138240], offset = 0>
#latent_groups_qh = #ggml.layout<ne = [576, 3, 20, 1], nb = [4, 46080, 2304, 138240], offset = 0>
#latent_groups_k = #ggml.layout<ne = [576, 1, 256, 1], nb = [2, 1152, 1152, 294912], offset = 0>
#latent_groups_kh = #ggml.layout<ne = [576, 256, 1, 1], nb = [2, 1152, 1152, 294912], offset = 0>
#latent_groups_v = #ggml.layout<ne = [512, 1, 256, 1], nb = [2, 1152, 1152, 294912], offset = 0>
#latent_groups_vh = #ggml.layout<ne = [512, 256, 1, 1], nb = [2, 1152, 1152, 294912], offset = 0>
#latent_groups_o = #ggml.layout<ne = [512, 20, 3, 1], nb = [4, 2048, 40960, 122880], offset = 0>

func.func @flash_latent_groups(%query: tensor<1x3x20x576xf32, #latent_groups_q>, %cache: tensor<1x256x1x576xf16, #latent_groups_k>,
    %mask: tensor<1x1x3x256xf16>) -> tensor<1x3x20x512xf32, #latent_groups_o> {
  %query_h = "ggml.permute"(%query) <{axes = [0, 2, 1, 3]}> : (tensor<1x3x20x576xf32, #latent_groups_q>) -> tensor<1x20x3x576xf32, #latent_groups_qh>
  %key_h = "ggml.permute"(%cache) <{axes = [0, 2, 1, 3]}> : (tensor<1x256x1x576xf16, #latent_groups_k>) -> tensor<1x1x256x576xf16, #latent_groups_kh>
  %values = "ggml.view"(%cache) : (tensor<1x256x1x576xf16, #latent_groups_k>) -> tensor<1x256x1x512xf16, #latent_groups_v>
  %value_h = "ggml.permute"(%values) <{axes = [0, 2, 1, 3]}> : (tensor<1x256x1x512xf16, #latent_groups_v>) -> tensor<1x1x256x512xf16, #latent_groups_vh>
  %result = "ggml.flash_attention_ext"(%query_h, %key_h, %value_h, %mask) <{
    operandSegmentSizes = array<i32: 1, 1, 1, 1, 0>,
    scale = 0.0416666679 : f32, max_bias = 0.0 : f32,
    logit_softcap = 0.0 : f32,
    precision = #ggml.compute_precision<f32>
  }> : (tensor<1x20x3x576xf32, #latent_groups_qh>, tensor<1x1x256x576xf16, #latent_groups_kh>, tensor<1x1x256x512xf16, #latent_groups_vh>, tensor<1x1x3x256xf16>) -> tensor<1x3x20x512xf32, #latent_groups_o>
  return %result : tensor<1x3x20x512xf32, #latent_groups_o>
}

//--- flash-wide.mlir
#flash-wide_q = #ggml.layout<ne = [512, 4, 3, 1], nb = [4, 2048, 8192, 24576], offset = 0>
#flash-wide_k = #ggml.layout<ne = [512, 2, 256, 1], nb = [2, 1024, 2048, 524288], offset = 0>
#flash-wide_qh = #ggml.layout<ne = [512, 3, 4, 1], nb = [4, 8192, 2048, 24576], offset = 0>
#flash-wide_kh = #ggml.layout<ne = [512, 256, 2, 1], nb = [2, 2048, 1024, 524288], offset = 0>

func.func @flash_wide(%query: tensor<1x3x4x512xf32, #flash-wide_q>, %key: tensor<1x256x2x512xf16, #flash-wide_k>, %value: tensor<1x256x2x512xf16, #flash-wide_k>,
    %mask: tensor<1x1x3x256xf16>) -> tensor<1x3x4x512xf32, #flash-wide_q> {
  %query_h = "ggml.permute"(%query) <{axes = [0, 2, 1, 3]}> : (tensor<1x3x4x512xf32, #flash-wide_q>) -> tensor<1x4x3x512xf32, #flash-wide_qh>
  %key_h = "ggml.permute"(%key) <{axes = [0, 2, 1, 3]}> : (tensor<1x256x2x512xf16, #flash-wide_k>) -> tensor<1x2x256x512xf16, #flash-wide_kh>
  %value_h = "ggml.permute"(%value) <{axes = [0, 2, 1, 3]}> : (tensor<1x256x2x512xf16, #flash-wide_k>) -> tensor<1x2x256x512xf16, #flash-wide_kh>
  %result = "ggml.flash_attention_ext"(%query_h, %key_h, %value_h, %mask) <{
    operandSegmentSizes = array<i32: 1, 1, 1, 1, 0>,
    scale = 0.0441941738 : f32, max_bias = 0.0 : f32,
    logit_softcap = 0.0 : f32,
    precision = #ggml.compute_precision<f32>
  }> : (tensor<1x4x3x512xf32, #flash-wide_qh>, tensor<1x2x256x512xf16, #flash-wide_kh>, tensor<1x2x256x512xf16, #flash-wide_kh>, tensor<1x1x3x256xf16>) -> tensor<1x3x4x512xf32, #flash-wide_q>
  return %result : tensor<1x3x4x512xf32, #flash-wide_q>
}

//--- flash-wide-partial.mlir
#flash-wide-partial_q = #ggml.layout<ne = [512, 4, 3, 1], nb = [4, 2048, 8192, 24576], offset = 0>
#flash-wide-partial_k = #ggml.layout<ne = [512, 2, 16, 1], nb = [2, 1024, 2048, 32768], offset = 0>
#flash-wide-partial_qh = #ggml.layout<ne = [512, 3, 4, 1], nb = [4, 8192, 2048, 24576], offset = 0>
#flash-wide-partial_kh = #ggml.layout<ne = [512, 16, 2, 1], nb = [2, 2048, 1024, 32768], offset = 0>

func.func @flash_wide_partial(%query: tensor<1x3x4x512xf32, #flash-wide-partial_q>, %key: tensor<1x16x2x512xf16, #flash-wide-partial_k>, %value: tensor<1x16x2x512xf16, #flash-wide-partial_k>,
    %mask: tensor<1x1x3x16xf16>) -> tensor<1x3x4x512xf32, #flash-wide-partial_q> {
  %query_h = "ggml.permute"(%query) <{axes = [0, 2, 1, 3]}> : (tensor<1x3x4x512xf32, #flash-wide-partial_q>) -> tensor<1x4x3x512xf32, #flash-wide-partial_qh>
  %key_h = "ggml.permute"(%key) <{axes = [0, 2, 1, 3]}> : (tensor<1x16x2x512xf16, #flash-wide-partial_k>) -> tensor<1x2x16x512xf16, #flash-wide-partial_kh>
  %value_h = "ggml.permute"(%value) <{axes = [0, 2, 1, 3]}> : (tensor<1x16x2x512xf16, #flash-wide-partial_k>) -> tensor<1x2x16x512xf16, #flash-wide-partial_kh>
  %result = "ggml.flash_attention_ext"(%query_h, %key_h, %value_h, %mask) <{
    operandSegmentSizes = array<i32: 1, 1, 1, 1, 0>,
    scale = 0.0441941738 : f32, max_bias = 0.0 : f32,
    logit_softcap = 0.0 : f32,
    precision = #ggml.compute_precision<f32>
  }> : (tensor<1x4x3x512xf32, #flash-wide-partial_qh>, tensor<1x2x16x512xf16, #flash-wide-partial_kh>, tensor<1x2x16x512xf16, #flash-wide-partial_kh>, tensor<1x1x3x16xf16>) -> tensor<1x3x4x512xf32, #flash-wide-partial_q>
  return %result : tensor<1x3x4x512xf32, #flash-wide-partial_q>
}

//--- flash-wide-ungrouped.mlir
#flash-wide-ungrouped_q = #ggml.layout<ne = [512, 2, 3, 1], nb = [4, 2048, 4096, 12288], offset = 0>
#flash-wide-ungrouped_k = #ggml.layout<ne = [512, 2, 256, 1], nb = [2, 1024, 2048, 524288], offset = 0>
#flash-wide-ungrouped_qh = #ggml.layout<ne = [512, 3, 2, 1], nb = [4, 4096, 2048, 12288], offset = 0>
#flash-wide-ungrouped_kh = #ggml.layout<ne = [512, 256, 2, 1], nb = [2, 2048, 1024, 524288], offset = 0>

func.func @flash_wide_ungrouped(%query: tensor<1x3x2x512xf32, #flash-wide-ungrouped_q>, %key: tensor<1x256x2x512xf16, #flash-wide-ungrouped_k>, %value: tensor<1x256x2x512xf16, #flash-wide-ungrouped_k>,
    %mask: tensor<1x1x3x256xf16>) -> tensor<1x3x2x512xf32, #flash-wide-ungrouped_q> {
  %query_h = "ggml.permute"(%query) <{axes = [0, 2, 1, 3]}> : (tensor<1x3x2x512xf32, #flash-wide-ungrouped_q>) -> tensor<1x2x3x512xf32, #flash-wide-ungrouped_qh>
  %key_h = "ggml.permute"(%key) <{axes = [0, 2, 1, 3]}> : (tensor<1x256x2x512xf16, #flash-wide-ungrouped_k>) -> tensor<1x2x256x512xf16, #flash-wide-ungrouped_kh>
  %value_h = "ggml.permute"(%value) <{axes = [0, 2, 1, 3]}> : (tensor<1x256x2x512xf16, #flash-wide-ungrouped_k>) -> tensor<1x2x256x512xf16, #flash-wide-ungrouped_kh>
  %result = "ggml.flash_attention_ext"(%query_h, %key_h, %value_h, %mask) <{
    operandSegmentSizes = array<i32: 1, 1, 1, 1, 0>,
    scale = 0.0441941738 : f32, max_bias = 0.0 : f32,
    logit_softcap = 0.0 : f32,
    precision = #ggml.compute_precision<f32>
  }> : (tensor<1x2x3x512xf32, #flash-wide-ungrouped_qh>, tensor<1x2x256x512xf16, #flash-wide-ungrouped_kh>, tensor<1x2x256x512xf16, #flash-wide-ungrouped_kh>, tensor<1x1x3x256xf16>) -> tensor<1x3x2x512xf32, #flash-wide-ungrouped_q>
  return %result : tensor<1x3x2x512xf32, #flash-wide-ungrouped_q>
}

// A sparse attention's mask, a TOP_K_MASK's reshaped: each row keeps at most
// its two picks' two cells and one extra cell, the bound the attention
// gathers by.
// FLASH-TOP-K-LABEL: func.func @flash_top_k(
// FLASH-TOP-K: %[[BOUND:.*]] = arith.constant 5 : index
// FLASH-TOP-K: hip.token_major_gqa
// FLASH-TOP-K-SAME: visible(%[[BOUND]])
// FLASH-TOP-K-NOT: = ggml.

//--- flash-top-k.mlir
#query = #ggml.layout<ne = [64, 4, 3, 1], nb = [4, 256, 1024, 3072], offset = 0>
#key = #ggml.layout<ne = [64, 2, 16, 1], nb = [2, 128, 256, 4096], offset = 0>
#query_h = #ggml.layout<ne = [64, 3, 4, 1], nb = [4, 1024, 256, 3072], offset = 0>
#key_h = #ggml.layout<ne = [64, 16, 2, 1], nb = [2, 256, 128, 4096], offset = 0>
#cells = #ggml.layout<ne = [16, 1, 1, 1], nb = [2, 32, 32, 32], offset = 0>
#picks = #ggml.layout<ne = [2, 3, 1, 1], nb = [4, 8, 24, 24], offset = 0>
#blocks = #ggml.layout<ne = [2, 8, 1, 1], nb = [4, 8, 64, 64], offset = 0>
#extra = #ggml.layout<ne = [1, 3, 1, 1], nb = [4, 4, 12, 12], offset = 0>
#rows = #ggml.layout<ne = [16, 3, 1, 1], nb = [2, 32, 96, 96], offset = 0>

func.func @flash_top_k(
    %query: tensor<1x3x4x64xf32, #query> ,
    %key: tensor<1x16x2x64xf16, #key> ,
    %value: tensor<1x16x2x64xf16, #key> ,
    %cells: tensor<1x1x1x16xf16, #cells>,
    %picks: tensor<1x1x3x2xi32, #picks>,
    %blocks: tensor<1x1x8x2xi32, #blocks>,
    %extra: tensor<1x1x3x1xi32, #extra>) -> tensor<1x3x4x64xf32, #query> {
  %kept = ggml.top_k_mask %cells, %picks blocks %blocks extra %extra
    : (tensor<1x1x1x16xf16, #cells>, tensor<1x1x3x2xi32, #picks>,
       tensor<1x1x8x2xi32, #blocks>, tensor<1x1x3x1xi32, #extra>)
      -> tensor<1x1x3x16xf16, #rows>
  %mask = "ggml.reshape"(%kept) : (tensor<1x1x3x16xf16, #rows>) -> tensor<1x1x3x16xf16, #rows>
  %query_h = "ggml.permute"(%query) <{axes = [0, 2, 1, 3]}>  : (tensor<1x3x4x64xf32, #query>) -> tensor<1x4x3x64xf32, #query_h>
  %key_h = "ggml.permute"(%key) <{axes = [0, 2, 1, 3]}>  : (tensor<1x16x2x64xf16, #key>) -> tensor<1x2x16x64xf16, #key_h>
  %value_h = "ggml.permute"(%value) <{axes = [0, 2, 1, 3]}>  : (tensor<1x16x2x64xf16, #key>) -> tensor<1x2x16x64xf16, #key_h>
  %result = "ggml.flash_attention_ext"(%query_h, %key_h, %value_h, %mask) <{
    operandSegmentSizes = array<i32: 1, 1, 1, 1, 0>,
    scale = 0.125 : f32, max_bias = 0.0 : f32,
    logit_softcap = 0.0 : f32,
    precision = #ggml.compute_precision<f32>
  }>  :
    (tensor<1x4x3x64xf32, #query_h>, tensor<1x2x16x64xf16, #key_h>, tensor<1x2x16x64xf16, #key_h>, tensor<1x1x3x16xf16, #rows>)
      -> tensor<1x3x4x64xf32, #query>
  return %result : tensor<1x3x4x64xf32, #query>
}

//--- flash.mlir
// The heads are permuted rather than copied, so the operands the fusion sees
// are strided views of dense buffers. Their extents and strides say so; nothing
// records the conclusion.
#query = #ggml.layout<ne = [64, 4, 3, 1], nb = [4, 256, 1024, 3072], offset = 0>
#key = #ggml.layout<ne = [64, 2, 16, 1], nb = [2, 128, 256, 4096], offset = 0>
#query_h = #ggml.layout<ne = [64, 3, 4, 1], nb = [4, 1024, 256, 3072], offset = 0>
#key_h = #ggml.layout<ne = [64, 16, 2, 1], nb = [2, 256, 128, 4096], offset = 0>

func.func @flash(
    %query: tensor<1x3x4x64xf32, #query> ,
    %key: tensor<1x16x2x64xf16, #key> ,
    %value: tensor<1x16x2x64xf16, #key> ,
    %mask: tensor<1x1x3x16xf16>) -> tensor<1x3x4x64xf32, #query> {
  %query_h = "ggml.permute"(%query) <{axes = [0, 2, 1, 3]}>  : (tensor<1x3x4x64xf32, #query>) -> tensor<1x4x3x64xf32, #query_h>
  %key_h = "ggml.permute"(%key) <{axes = [0, 2, 1, 3]}>  : (tensor<1x16x2x64xf16, #key>) -> tensor<1x2x16x64xf16, #key_h>
  %value_h = "ggml.permute"(%value) <{axes = [0, 2, 1, 3]}>  : (tensor<1x16x2x64xf16, #key>) -> tensor<1x2x16x64xf16, #key_h>
  %result = "ggml.flash_attention_ext"(%query_h, %key_h, %value_h, %mask) <{
    operandSegmentSizes = array<i32: 1, 1, 1, 1, 0>,
    scale = 0.125 : f32, max_bias = 0.0 : f32,
    logit_softcap = 0.0 : f32,
    precision = #ggml.compute_precision<f32>
  }>  :
    (tensor<1x4x3x64xf32, #query_h>, tensor<1x2x16x64xf16, #key_h>, tensor<1x2x16x64xf16, #key_h>, tensor<1x1x3x16xf16>)
      -> tensor<1x3x4x64xf32, #query>
  return %result : tensor<1x3x4x64xf32, #query>
}

// Attention sinks (one f32 logit per query head) go to the kernel.
// FLASH-SINKS-LABEL: func.func @flash_sinks(
// FLASH-SINKS: hip.token_major_gqa
// FLASH-SINKS-SAME: sinks(%{{.*}} : tensor<1x1x1x4xf32>)
// FLASH-SINKS-NOT: = ggml.

//--- flash-sinks.mlir
#query = #ggml.layout<ne = [64, 4, 3, 1], nb = [4, 256, 1024, 3072], offset = 0>
#key = #ggml.layout<ne = [64, 2, 16, 1], nb = [2, 128, 256, 4096], offset = 0>
#query_h = #ggml.layout<ne = [64, 3, 4, 1], nb = [4, 1024, 256, 3072], offset = 0>
#key_h = #ggml.layout<ne = [64, 16, 2, 1], nb = [2, 256, 128, 4096], offset = 0>

func.func @flash_sinks(
    %query: tensor<1x3x4x64xf32, #query> ,
    %key: tensor<1x16x2x64xf16, #key> ,
    %value: tensor<1x16x2x64xf16, #key> ,
    %mask: tensor<1x1x3x16xf16>,
    %sinks: tensor<1x1x1x4xf32>) -> tensor<1x3x4x64xf32, #query> {
  %query_h = "ggml.permute"(%query) <{axes = [0, 2, 1, 3]}>  : (tensor<1x3x4x64xf32, #query>) -> tensor<1x4x3x64xf32, #query_h>
  %key_h = "ggml.permute"(%key) <{axes = [0, 2, 1, 3]}>  : (tensor<1x16x2x64xf16, #key>) -> tensor<1x2x16x64xf16, #key_h>
  %value_h = "ggml.permute"(%value) <{axes = [0, 2, 1, 3]}>  : (tensor<1x16x2x64xf16, #key>) -> tensor<1x2x16x64xf16, #key_h>
  %result = "ggml.flash_attention_ext"(%query_h, %key_h, %value_h, %mask, %sinks) <{
    operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>,
    scale = 0.125 : f32, max_bias = 0.0 : f32,
    logit_softcap = 0.0 : f32,
    precision = #ggml.compute_precision<f32>
  }>  :
    (tensor<1x4x3x64xf32, #query_h>, tensor<1x2x16x64xf16, #key_h>, tensor<1x2x16x64xf16, #key_h>, tensor<1x1x3x16xf16>, tensor<1x1x1x4xf32>)
      -> tensor<1x3x4x64xf32, #query>
  return %result : tensor<1x3x4x64xf32, #query>
}

// Sinks the kernel cannot read leave the attention unfused, and the fusion
// that refused them added nothing to the IR: the conversion reports what it
// cannot lower instead of the greedy driver failing, silently, to converge.
// FLASH-SINKS-F16: failed to legalize operation 'ggml.

//--- flash-sinks-f16.mlir
#query = #ggml.layout<ne = [64, 4, 3, 1], nb = [4, 256, 1024, 3072], offset = 0>
#key = #ggml.layout<ne = [64, 2, 16, 1], nb = [2, 128, 256, 4096], offset = 0>
#query_h = #ggml.layout<ne = [64, 3, 4, 1], nb = [4, 1024, 256, 3072], offset = 0>
#key_h = #ggml.layout<ne = [64, 16, 2, 1], nb = [2, 256, 128, 4096], offset = 0>

func.func @flash_sinks_f16(
    %query: tensor<1x3x4x64xf32, #query> ,
    %key: tensor<1x16x2x64xf16, #key> ,
    %value: tensor<1x16x2x64xf16, #key> ,
    %mask: tensor<1x1x3x16xf16>,
    %sinks: tensor<1x1x1x4xf16>) -> tensor<1x3x4x64xf32, #query> {
  %query_h = "ggml.permute"(%query) <{axes = [0, 2, 1, 3]}>  : (tensor<1x3x4x64xf32, #query>) -> tensor<1x4x3x64xf32, #query_h>
  %key_h = "ggml.permute"(%key) <{axes = [0, 2, 1, 3]}>  : (tensor<1x16x2x64xf16, #key>) -> tensor<1x2x16x64xf16, #key_h>
  %value_h = "ggml.permute"(%value) <{axes = [0, 2, 1, 3]}>  : (tensor<1x16x2x64xf16, #key>) -> tensor<1x2x16x64xf16, #key_h>
  %result = "ggml.flash_attention_ext"(%query_h, %key_h, %value_h, %mask, %sinks) <{
    operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>,
    scale = 0.125 : f32, max_bias = 0.0 : f32,
    logit_softcap = 0.0 : f32,
    precision = #ggml.compute_precision<f32>
  }>  :
    (tensor<1x4x3x64xf32, #query_h>, tensor<1x2x16x64xf16, #key_h>, tensor<1x2x16x64xf16, #key_h>, tensor<1x1x3x16xf16>, tensor<1x1x1x4xf16>)
      -> tensor<1x3x4x64xf32, #query>
  return %result : tensor<1x3x4x64xf32, #query>
}

//--- flash-cache-update.mlir
func.func @flash_cache_update(
    %query: tensor<1x3x4x64xf32> {ggml.contiguous = true},
    %new_key: tensor<1x1x3x128xf32> {
      ggml.contiguous = true, ggml.storage_id = 0 : i64},
    %indices: tensor<1x1x1x3xi64> {
      ggml.contiguous = true, ggml.storage_id = 1 : i64},
    %key_cache: tensor<1x1x16x128xf16> {
      ggml.contiguous = true, ggml.storage_id = 2 : i64},
    %value: tensor<1x16x2x64xf16> {ggml.contiguous = true},
    %mask: tensor<1x1x3x16xf16>) -> tensor<1x3x4x64xf32> {
  %updated = "ggml.set_rows"(%new_key, %indices, %key_cache) {
    ggml.contiguous = true, ggml.output_storage_id = 2 : i64
  } : (tensor<1x1x3x128xf32>, tensor<1x1x1x3xi64>, tensor<1x1x16x128xf16>)
      -> tensor<1x1x16x128xf16>
  %key = "ggml.reshape"(%updated) {
    ggml.contiguous = true, ggml.nb = [2, 128, 256, 4096],
    ggml.ne = [64, 2, 16, 1]
  } : (tensor<1x1x16x128xf16>) -> tensor<1x16x2x64xf16>
  %query_h = "ggml.permute"(%query) <{axes = [0, 2, 1, 3]}> {
    ggml.contiguous = false
  } : (tensor<1x3x4x64xf32>) -> tensor<1x4x3x64xf32>
  %key_h = "ggml.permute"(%key) <{axes = [0, 2, 1, 3]}> {
    ggml.contiguous = false
  } : (tensor<1x16x2x64xf16>) -> tensor<1x2x16x64xf16>
  %value_h = "ggml.permute"(%value) <{axes = [0, 2, 1, 3]}> {
    ggml.contiguous = false
  } : (tensor<1x16x2x64xf16>) -> tensor<1x2x16x64xf16>
  %result = "ggml.flash_attention_ext"(%query_h, %key_h, %value_h, %mask) <{
    operandSegmentSizes = array<i32: 1, 1, 1, 1, 0>,
    scale = 0.125 : f32, max_bias = 0.0 : f32,
    logit_softcap = 0.0 : f32,
    precision = #ggml.compute_precision<f32>
  }> {ggml.contiguous = true} :
    (tensor<1x4x3x64xf32>, tensor<1x2x16x64xf16>,
     tensor<1x2x16x64xf16>, tensor<1x1x3x16xf16>)
      -> tensor<1x3x4x64xf32>
  return %result : tensor<1x3x4x64xf32>
}

// A product scaled by a constant and read in column ranges (a hyper-
// connection's down-and-inject projection): each range scaled is the range of
// the product, scaled; the product is then read only in ranges, which become
// projections of the weight's rows, read in place - parts of one launch, as
// they read one activation.
// SCALED-SLICES-LABEL: func.func @scaled_slices(
// SCALED-SLICES: %[[SPLIT:.*]]:2 = hip.kquant_matmul_q8_1_parts
// SCALED-SLICES-SAME: Ns = array<i64: 32, 4>
// SCALED-SLICES-SAME: row_offsets = array<i64: 0, 32>
// SCALED-SLICES: %[[SCALED:.*]] = hip.mul(%{{.*}}) ins(%[[SPLIT]]#0, %{{.*}} : tensor<1x1x4x32xf32>, tensor<1x1x1x1xf32>)
// SCALED-SLICES-NOT: tensor.extract_slice
// SCALED-SLICES: return %[[SCALED]], %[[SPLIT]]#1

//--- scaled-slices.mlir
func.func @scaled_slices(%ctx: !hip.context, %q8: tensor<1x1x4x288xui8>,
                         %w: tensor<9792xui8>)
    -> (tensor<1x1x4x32xf32>, tensor<1x1x4x4xf32>) {
  %e0 = tensor.empty() : tensor<1x1x4x36xf32>
  %p = hip.kquant_matmul_q8_1(%ctx) ins(%q8, %w : tensor<1x1x4x288xui8>, tensor<9792xui8>)
    outs(%e0 : tensor<1x1x4x36xf32>) {K = 256 : i64, N = 36 : i64, format = "q8_0"} : tensor<1x1x4x36xf32>
  %c = hip.constant {value = dense<2.500000e-01> : tensor<1x1x1x1xf32>} : tensor<1x1x1x1xf32>
  %e1 = tensor.empty() : tensor<1x1x4x36xf32>
  %m = hip.mul(%ctx) ins(%p, %c : tensor<1x1x4x36xf32>, tensor<1x1x1x1xf32>)
    outs(%e1 : tensor<1x1x4x36xf32>) -> tensor<1x1x4x36xf32>
  %lo = tensor.extract_slice %m[0, 0, 0, 0] [1, 1, 4, 32] [1, 1, 1, 1]
    : tensor<1x1x4x36xf32> to tensor<1x1x4x32xf32>
  %inject = tensor.extract_slice %p[0, 0, 0, 32] [1, 1, 4, 4] [1, 1, 1, 1]
    : tensor<1x1x4x36xf32> to tensor<1x1x4x4xf32>
  return %lo, %inject : tensor<1x1x4x32xf32>, tensor<1x1x4x4xf32>
}

// Keys rotated, then written into their cache: the write rotates them, by
// the rotation's angles, and no rotation of its own is left.
// ROPE-SET-ROWS-LABEL: func.func @rope_set_rows(
// ROPE-SET-ROWS-NOT: hip.rope
// ROPE-SET-ROWS: hip.set_rows
// ROPE-SET-ROWS-SAME: tensor<2x8xf32>, tensor<2xi64>, tensor<16x8xf16>
// ROPE-SET-ROWS-SAME: cos(
// ROPE-SET-ROWS-SAME: sin(
// ROPE-SET-ROWS-SAME: rope_heads = 2 : i64, rotary_dim = 4 : i64
// ROPE-SET-ROWS-NOT: hip.rope
// ROPE-SET-ROWS-NOT: ggml.

//--- rope-set-rows.mlir
func.func @rope_set_rows(
    %key: tensor<1x2x2x4xf32> {ggml.contiguous = true},
    %positions: tensor<1x1x1x2xi32>,
    %indices: tensor<1x1x1x2xi64> {ggml.contiguous = true},
    %cache: tensor<1x1x16x8xf16> {ggml.contiguous = true}
  ) -> tensor<1x1x16x8xf16> {
  %rotated = "ggml.rope"(%key, %positions) <{
    attention_factor = 1.0 : f32, beta_fast = 32.0 : f32,
    beta_slow = 1.0 : f32, dimensions = 4 : i64,
    extension_factor = 0.0 : f32, frequency_base = 10000.0 : f32,
    frequency_scale = 1.0 : f32, mode = #ggml.rope_mode<neox>,
    original_context = 8 : i64
  }> {ggml.contiguous = true} : (tensor<1x2x2x4xf32>, tensor<1x1x1x2xi32>)
    -> tensor<1x2x2x4xf32>
  %rows = "ggml.reshape"(%rotated) {
    ggml.contiguous = true, ggml.nb = [4, 32, 64, 64],
    ggml.ne = [8, 2, 1, 1]
  } : (tensor<1x2x2x4xf32>) -> tensor<1x1x2x8xf32>
  %updated = "ggml.set_rows"(%rows, %indices, %cache) {
    ggml.contiguous = true
  } : (tensor<1x1x2x8xf32>, tensor<1x1x1x2xi64>, tensor<1x1x16x8xf16>)
      -> tensor<1x1x16x8xf16>
  return %updated : tensor<1x1x16x8xf16>
}

// A query's heads RMS-normalized by a weight, then rotated: one pass, the
// norm's weight and epsilon the pass's.
// HEAD-NORM-ROPE-LABEL: func.func @head_norm_rope(
// HEAD-NORM-ROPE-NOT: hip.rms_norm
// HEAD-NORM-ROPE-NOT: hip.rope
// HEAD-NORM-ROPE: hip.head_norm_rope
// HEAD-NORM-ROPE-SAME: tensor<3x16xf32>
// HEAD-NORM-ROPE-SAME: norm(%{{.*}} : tensor<8xf32>)
// HEAD-NORM-ROPE-SAME: epsilon = 9.99999997E-7 : f32, rope_heads = 2 : i64, rotary_dim = 8 : i64
// HEAD-NORM-ROPE-NOT: hip.rms_norm

//--- head-norm-rope.mlir
func.func @head_norm_rope(%q: tensor<1x1x3x16xf32> {ggml.contiguous = true},
                          %w: tensor<1x1x1x8xf32> {ggml.contiguous = true},
                          %positions: tensor<1x1x1x3xi32>)
    -> tensor<1x3x2x8xf32> {
  %heads = "ggml.reshape"(%q) {ggml.contiguous = true, ggml.nb = [4, 32, 64, 192], ggml.ne = [8, 2, 3, 1]} : (tensor<1x1x3x16xf32>) -> tensor<1x3x2x8xf32>
  %n = "ggml.rms_norm"(%heads) <{epsilon = 1.0e-6 : f32}> {ggml.contiguous = true} : (tensor<1x3x2x8xf32>) -> tensor<1x3x2x8xf32>
  %m = "ggml.mul"(%n, %w) {ggml.contiguous = true} : (tensor<1x3x2x8xf32>, tensor<1x1x1x8xf32>) -> tensor<1x3x2x8xf32>
  %r = "ggml.rope"(%m, %positions) <{
    attention_factor = 1.0 : f32, beta_fast = 32.0 : f32,
    beta_slow = 1.0 : f32, dimensions = 8 : i64,
    extension_factor = 0.0 : f32, frequency_base = 10000.0 : f32,
    frequency_scale = 1.0 : f32, mode = #ggml.rope_mode<neox>,
    original_context = 8 : i64
  }> {ggml.contiguous = true} : (tensor<1x3x2x8xf32>, tensor<1x1x1x3xi32>) -> tensor<1x3x2x8xf32>
  return %r : tensor<1x3x2x8xf32>
}

// Keys' heads normalized (a rotation-free key, or a value): the cache's
// write normalizes them.
// NORM-SET-ROWS-LABEL: func.func @norm_set_rows(
// NORM-SET-ROWS-NOT: hip.rms_norm
// NORM-SET-ROWS: hip.set_rows
// NORM-SET-ROWS-SAME: tensor<3x16xf32>, tensor<3xi64>, tensor<8x16xf16>
// NORM-SET-ROWS-SAME: norm(%{{.*}} : tensor<8xf32>)
// NORM-SET-ROWS-NOT: cos(
// NORM-SET-ROWS-NOT: hip.rms_norm

//--- norm-set-rows.mlir
func.func @norm_set_rows(%k: tensor<1x1x3x16xf32> {ggml.contiguous = true},
                         %w: tensor<1x1x1x8xf32> {ggml.contiguous = true},
                         %indices: tensor<1x1x1x3xi64> {ggml.contiguous = true},
                         %cache: tensor<1x1x8x16xf16> {ggml.contiguous = true})
    -> tensor<1x1x8x16xf16> {
  %heads = "ggml.reshape"(%k) {ggml.contiguous = true, ggml.nb = [4, 32, 64, 192], ggml.ne = [8, 2, 3, 1]} : (tensor<1x1x3x16xf32>) -> tensor<1x3x2x8xf32>
  %n = "ggml.rms_norm"(%heads) <{epsilon = 1.0e-6 : f32}> {ggml.contiguous = true} : (tensor<1x3x2x8xf32>) -> tensor<1x3x2x8xf32>
  %m = "ggml.mul"(%n, %w) {ggml.contiguous = true} : (tensor<1x3x2x8xf32>, tensor<1x1x1x8xf32>) -> tensor<1x3x2x8xf32>
  %rows = "ggml.reshape"(%m) {ggml.contiguous = true, ggml.nb = [4, 64, 192, 192], ggml.ne = [16, 3, 1, 1]} : (tensor<1x3x2x8xf32>) -> tensor<1x1x3x16xf32>
  %updated = "ggml.set_rows"(%rows, %indices, %cache) {ggml.contiguous = true} : (tensor<1x1x3x16xf32>, tensor<1x1x1x3xi64>, tensor<1x1x8x16xf16>) -> tensor<1x1x8x16xf16>
  return %updated : tensor<1x1x8x16xf16>
}

// A query scaled by a constant before attention: the attention's scale
// takes the constant.
// FLASH-SCALE-LABEL: func.func @flash_query_scale(
// FLASH-SCALE-NOT: hip.mul
// FLASH-SCALE: hip.token_major_gqa
// FLASH-SCALE-SAME: scale = 6.250000e-02 : f32

//--- flash-query-scale.mlir
func.func @flash_query_scale(
    %query: tensor<1x3x4x64xf32> {ggml.contiguous = true},
    %key: tensor<1x16x2x64xf16> {ggml.contiguous = true},
    %value: tensor<1x16x2x64xf16> {ggml.contiguous = true},
    %mask: tensor<1x1x3x16xf16>) -> tensor<1x3x4x64xf32> {
  %scaled = "ggml.scale"(%query) {ggml.contiguous = true, scale = 0.5 : f32, bias = 0.0 : f32} : (tensor<1x3x4x64xf32>) -> tensor<1x3x4x64xf32>
  %query_h = "ggml.permute"(%scaled) <{axes = [0, 2, 1, 3]}> {
    ggml.contiguous = false
  } : (tensor<1x3x4x64xf32>) -> tensor<1x4x3x64xf32>
  %key_h = "ggml.permute"(%key) <{axes = [0, 2, 1, 3]}> {
    ggml.contiguous = false
  } : (tensor<1x16x2x64xf16>) -> tensor<1x2x16x64xf16>
  %value_h = "ggml.permute"(%value) <{axes = [0, 2, 1, 3]}> {
    ggml.contiguous = false
  } : (tensor<1x16x2x64xf16>) -> tensor<1x2x16x64xf16>
  %result = "ggml.flash_attention_ext"(%query_h, %key_h, %value_h, %mask) <{
    operandSegmentSizes = array<i32: 1, 1, 1, 1, 0>,
    scale = 0.125 : f32, max_bias = 0.0 : f32,
    logit_softcap = 0.0 : f32,
    precision = #ggml.compute_precision<f32>
  }> {ggml.contiguous = true} :
    (tensor<1x4x3x64xf32>, tensor<1x2x16x64xf16>,
     tensor<1x2x16x64xf16>, tensor<1x1x3x16xf16>)
      -> tensor<1x3x4x64xf32>
  return %result : tensor<1x3x4x64xf32>
}

// A query read out of a fused QKV projection's rows - each token's query heads
// followed by its keys' and values' - is no dense tensor: the cache kernel
// takes the projection's slice, and the full pipeline copies it into dense
// rows right before the kernel (hip-promote-strided-operands).
// FLASH-QUERY-ROWS-LABEL: func.func @flash_query_rows(
// FLASH-QUERY-ROWS-SAME: %[[QKV:[a-z0-9]+]]: tensor<1x1x3x384xf32>
// FLASH-QUERY-ROWS: %[[SLICE:.*]] = tensor.extract_slice %[[QKV]][0, 0, 0, 0] [1, 1, 3, 128]
// FLASH-QUERY-ROWS: %[[QUERY:.*]] = tensor.expand_shape %[[SLICE]]
// FLASH-QUERY-ROWS-NOT: hip.transpose
// FLASH-QUERY-ROWS: hip.token_major_gqa({{.*}}) ins(%[[QUERY]],
// FLASH-QUERY-ROWS-NOT: = ggml.
// FLASH-QUERY-ROWS-PIPELINE-LABEL: func.func @flash_query_rows(
// FLASH-QUERY-ROWS-PIPELINE: memref.copy %{{.*}}, %[[DENSE:.*]] : memref<1x3x2x64xf32, strided<[1152, 384, 64, 1]>> to memref<1x3x2x64xf32>
// FLASH-QUERY-ROWS-PIPELINE: hip.token_major_gqa(%{{.*}}) ins(%[[DENSE]],

//--- flash-query-rows.mlir
#query-rows_qkv = #ggml.layout<ne = [384, 3, 1, 1], nb = [4, 1536, 4608, 4608], offset = 0>
#query-rows_q = #ggml.layout<ne = [64, 2, 3, 1], nb = [4, 256, 1536, 4608], offset = 0>
#query-rows_qh = #ggml.layout<ne = [64, 3, 2, 1], nb = [4, 1536, 256, 4608], offset = 0>
#query-rows_k = #ggml.layout<ne = [64, 2, 16, 1], nb = [2, 128, 256, 4096], offset = 0>
#query-rows_kh = #ggml.layout<ne = [64, 16, 2, 1], nb = [2, 256, 128, 4096], offset = 0>
#query-rows_r = #ggml.layout<ne = [64, 2, 3, 1], nb = [4, 256, 512, 1536], offset = 0>

func.func @flash_query_rows(
    %qkv: tensor<1x1x3x384xf32, #query-rows_qkv>,
    %key: tensor<1x16x2x64xf16, #query-rows_k>,
    %value: tensor<1x16x2x64xf16, #query-rows_k>,
    %mask: tensor<1x1x3x16xf16>) -> tensor<1x3x2x64xf32, #query-rows_r> {
  %query = "ggml.view"(%qkv) : (tensor<1x1x3x384xf32, #query-rows_qkv>) -> tensor<1x3x2x64xf32, #query-rows_q>
  %query_h = "ggml.permute"(%query) <{axes = [0, 2, 1, 3]}> : (tensor<1x3x2x64xf32, #query-rows_q>) -> tensor<1x2x3x64xf32, #query-rows_qh>
  %key_h = "ggml.permute"(%key) <{axes = [0, 2, 1, 3]}> : (tensor<1x16x2x64xf16, #query-rows_k>) -> tensor<1x2x16x64xf16, #query-rows_kh>
  %value_h = "ggml.permute"(%value) <{axes = [0, 2, 1, 3]}> : (tensor<1x16x2x64xf16, #query-rows_k>) -> tensor<1x2x16x64xf16, #query-rows_kh>
  %result = "ggml.flash_attention_ext"(%query_h, %key_h, %value_h, %mask) <{
    operandSegmentSizes = array<i32: 1, 1, 1, 1, 0>,
    scale = 0.125 : f32, max_bias = 0.0 : f32,
    logit_softcap = 0.0 : f32,
    precision = #ggml.compute_precision<f32>
  }> :
    (tensor<1x2x3x64xf32, #query-rows_qh>, tensor<1x2x16x64xf16, #query-rows_kh>, tensor<1x2x16x64xf16, #query-rows_kh>, tensor<1x1x3x16xf16>)
      -> tensor<1x3x2x64xf32, #query-rows_r>
  return %result : tensor<1x3x2x64xf32, #query-rows_r>
}

// An image's attention with one QKV projection: its query heads read from the
// projection's rows as they lie, its keys and values copied to f16 first. The
// flash prefill casts the query to f16 from the rows' slice (which the full
// pipeline copies into dense rows first, as it does any strided operand).
// FLASH-IMAGE-QKV-LABEL: func.func @flash_image_qkv(
// FLASH-IMAGE-QKV-SAME: %[[QKV:[a-z0-9]+]]: tensor<1x1x3x384xf32>
// FLASH-IMAGE-QKV: %[[SLICE:.*]] = tensor.extract_slice %[[QKV]][0, 0, 0, 0] [1, 1, 3, 128]
// FLASH-IMAGE-QKV: %[[QUERY:.*]] = tensor.expand_shape %[[SLICE]]
// FLASH-IMAGE-QKV-NOT: hip.transpose
// FLASH-IMAGE-QKV: hip.cast({{.*}}) ins(%[[QUERY]] : tensor<1x3x2x64xf32>)
// FLASH-IMAGE-QKV: hip.multi_head_attention
// FLASH-IMAGE-QKV-NOT: = ggml.

//--- flash-image-qkv.mlir
#image-qkv_qkv = #ggml.layout<ne = [384, 3, 1, 1], nb = [4, 1536, 4608, 4608], offset = 0>
#image-qkv_q = #ggml.layout<ne = [64, 2, 3, 1], nb = [4, 256, 1536, 4608], offset = 0>
#image-qkv_qh = #ggml.layout<ne = [64, 3, 2, 1], nb = [4, 1536, 256, 4608], offset = 0>
#image-qkv_k = #ggml.layout<ne = [64, 2, 3, 1], nb = [4, 256, 1536, 4608], offset = 512>
#image-qkv_v = #ggml.layout<ne = [64, 2, 3, 1], nb = [4, 256, 1536, 4608], offset = 1024>
#image-qkv_half = #ggml.layout<ne = [64, 2, 3, 1], nb = [2, 128, 256, 768], offset = 0>
#image-qkv_halfh = #ggml.layout<ne = [64, 3, 2, 1], nb = [2, 256, 128, 768], offset = 0>
#image-qkv_r = #ggml.layout<ne = [64, 2, 3, 1], nb = [4, 256, 512, 1536], offset = 0>

func.func @flash_image_qkv(%qkv: tensor<1x1x3x384xf32, #image-qkv_qkv>)
    -> tensor<1x3x2x64xf32, #image-qkv_r> {
  %query = "ggml.view"(%qkv) : (tensor<1x1x3x384xf32, #image-qkv_qkv>) -> tensor<1x3x2x64xf32, #image-qkv_q>
  %key = "ggml.view"(%qkv) : (tensor<1x1x3x384xf32, #image-qkv_qkv>) -> tensor<1x3x2x64xf32, #image-qkv_k>
  %value = "ggml.view"(%qkv) : (tensor<1x1x3x384xf32, #image-qkv_qkv>) -> tensor<1x3x2x64xf32, #image-qkv_v>
  %query_h = "ggml.permute"(%query) <{axes = [0, 2, 1, 3]}> : (tensor<1x3x2x64xf32, #image-qkv_q>) -> tensor<1x2x3x64xf32, #image-qkv_qh>
  %key16 = ggml.cpy %key {implicit_destination = true} : (tensor<1x3x2x64xf32, #image-qkv_k>) -> tensor<1x3x2x64xf16, #image-qkv_half>
  %key_h = "ggml.permute"(%key16) <{axes = [0, 2, 1, 3]}> : (tensor<1x3x2x64xf16, #image-qkv_half>) -> tensor<1x2x3x64xf16, #image-qkv_halfh>
  %value16 = ggml.cpy %value {implicit_destination = true} : (tensor<1x3x2x64xf32, #image-qkv_v>) -> tensor<1x3x2x64xf16, #image-qkv_half>
  %value_h = "ggml.permute"(%value16) <{axes = [0, 2, 1, 3]}> : (tensor<1x3x2x64xf16, #image-qkv_half>) -> tensor<1x2x3x64xf16, #image-qkv_halfh>
  %result = "ggml.flash_attention_ext"(%query_h, %key_h, %value_h) <{
    operandSegmentSizes = array<i32: 1, 1, 1, 0, 0>,
    scale = 0.125 : f32, max_bias = 0.0 : f32,
    logit_softcap = 0.0 : f32,
    precision = #ggml.compute_precision<f32>
  }> :
    (tensor<1x2x3x64xf32, #image-qkv_qh>, tensor<1x2x3x64xf16, #image-qkv_halfh>, tensor<1x2x3x64xf16, #image-qkv_halfh>)
      -> tensor<1x3x2x64xf32, #image-qkv_r>
  return %result : tensor<1x3x2x64xf32, #image-qkv_r>
}

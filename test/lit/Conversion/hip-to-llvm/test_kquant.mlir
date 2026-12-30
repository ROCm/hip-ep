// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The K-quant projections and token-major GQA call their runtime wrappers with
// bare pointers, the rows (dimension -2) and the folded leading dimensions,
// and formats as the kernels' ids, the projections then their quantized
// output (null here) and its activation; the routing with the logits' leading
// dimensions folded into rows, the experts, k, the gate's id and the weights'
// attributes.
//
// REQUIRES: hip_ggml
// RUN: hip-mlir-opt --convert-hip-to-llvm %s | FileCheck %s

// CHECK-LABEL: llvm.func @row_updates
// CHECK: llvm.call @wrap_set_rows(
// CHECK: llvm.call @wrap_head_norm_rope(
// CHECK: llvm.call @wrap_ssm_conv_ggml_cache(
func.func @row_updates(%ctx: !hip.context, %rows: memref<2x16xf32, 1>,
    %ids: memref<2xi64, 1>, %table: memref<64x16xf16, 1>,
    %out: memref<64x16xf16, 1>, %normalized: memref<2x16xf32, 1>,
    %norm: memref<16xf32, 1>, %x: memref<1x1x2x16xf32, 1>,
    %weights: memref<16x4xf32, 1>, %state: memref<48xf32, 1>,
    %y: memref<1x1x2x16xf32, 1>, %next: memref<48xf32, 1>) {
  hip.set_rows(%ctx) ins(%rows, %ids, %table : memref<2x16xf32, 1>, memref<2xi64, 1>, memref<64x16xf16, 1>)
      outs(%out : memref<64x16xf16, 1>)
  hip.head_norm_rope(%ctx) ins(%rows : memref<2x16xf32, 1>) norm(%norm : memref<16xf32, 1>)
      outs(%normalized : memref<2x16xf32, 1>) {epsilon = 1.0e-5 : f32}
  hip.ssm_conv_ggml_cache(%ctx) ins(%x, %weights, %state : memref<1x1x2x16xf32, 1>, memref<16x4xf32, 1>, memref<48xf32, 1>)
      outs(%y, %next : memref<1x1x2x16xf32, 1>, memref<48xf32, 1>) {kernel_size = 4 : i64}
  return
}

// Rows into columns of wider state rows: the state's width, then the first
// column, after the head transform's knobs.
// CHECK-LABEL: llvm.func @row_part
// CHECK: %[[WIDTH:.*]] = llvm.mlir.constant(24 : i64) : i64
// CHECK-NEXT: %[[OFFSET:.*]] = llvm.mlir.constant(16 : i64) : i64
// CHECK: llvm.call @wrap_set_rows({{.*}}, %[[WIDTH]], %[[OFFSET]])
func.func @row_part(%ctx: !hip.context, %rows: memref<2x8xf32, 1>,
    %ids: memref<2xi64, 1>, %table: memref<64x24xf16, 1>) {
  hip.set_rows(%ctx) ins(%rows, %ids, %table : memref<2x8xf32, 1>, memref<2xi64, 1>, memref<64x24xf16, 1>)
      outs(%table : memref<64x24xf16, 1>) {column_offset = 16 : i64}
  return
}

// Heads read from wider rows: the output's width, then after the transform's
// knobs the rows' width and the first column of a head's share.
// CHECK-LABEL: llvm.func @head_columns
// CHECK: %[[WIDTH:.*]] = llvm.mlir.constant(32 : i64) : i64
// CHECK: %[[ROWS:.*]] = llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: %[[OFFSET:.*]] = llvm.mlir.constant(32 : i64) : i64
// CHECK: llvm.call @wrap_head_norm_rope(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[WIDTH]], {{.*}}, %[[ROWS]], %[[OFFSET]], %{{.*}}, %{{.*}})
func.func @head_columns(%ctx: !hip.context, %rows: memref<3x96xf32, 1>,
    %cos: memref<1x3x8xf32, 1>, %sin: memref<1x3x8xf32, 1>,
    %out: memref<3x32xf32, 1>) {
  hip.head_norm_rope(%ctx) ins(%rows : memref<3x96xf32, 1>)
      cos(%cos : memref<1x3x8xf32, 1>) sin(%sin : memref<1x3x8xf32, 1>)
      outs(%out : memref<3x32xf32, 1>)
      {input_offset = 32 : i64, rope_heads = 2 : i64, rotary_dim = 16 : i64}
  return
}

// Parts written into concatenated rows: a routed product's rows' width and
// first column last, a head preparation's output width and first column
// after its rows'.
// CHECK-LABEL: llvm.func @concatenated_parts
// CHECK: %[[ROWW:.*]] = llvm.mlir.constant(48 : i64) : i64
// CHECK-NEXT: %[[ROWO:.*]] = llvm.mlir.constant(0 : i64) : i64
// CHECK: llvm.call @wrap_kquant_mul_mat_id_q8_1({{.*}}, %[[ROWW]], %[[ROWO]])
// CHECK: %[[HEADS:.*]] = llvm.mlir.constant(32 : i64) : i64
// CHECK: %[[OUTW:.*]] = llvm.mlir.constant(96 : i64) : i64
// CHECK-NEXT: %[[OUTO:.*]] = llvm.mlir.constant(32 : i64) : i64
// CHECK: llvm.call @wrap_head_norm_rope(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[HEADS]], {{.*}}, %[[OUTW]], %[[OUTO]])
func.func @concatenated_parts(%ctx: !hip.context, %q: memref<1x3x2x36xui8, 1>,
    %w: memref<2176xui8, 1>, %ids: memref<1x1x3x2xi32, 1>,
    %rows: memref<3x32xf32, 1>, %cos: memref<1x3x8xf32, 1>,
    %sin: memref<1x3x8xf32, 1>, %out: memref<1x3x2x48xf32, 1>,
    %heads: memref<3x96xf32, 1>) {
  hip.kquant_mul_mat_id_q8_1(%ctx) ins(%q, %w, %ids : memref<1x3x2x36xui8, 1>, memref<2176xui8, 1>, memref<1x1x3x2xi32, 1>)
      outs(%out : memref<1x3x2x48xf32, 1>)
      {K = 32 : i64, N = 32 : i64, expert_count = 2 : i64, format = "q8_0"}
  hip.head_norm_rope(%ctx) ins(%rows : memref<3x32xf32, 1>)
      cos(%cos : memref<1x3x8xf32, 1>) sin(%sin : memref<1x3x8xf32, 1>)
      outs(%heads : memref<3x96xf32, 1>)
      {head_width = 16 : i64, output_offset = 32 : i64, rope_heads = 2 : i64, rotary_dim = 16 : i64}
  return
}

// CHECK-LABEL: llvm.func @projections
// CHECK: llvm.call @wrap_quantize_q8_1({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, f32, i64, !llvm.ptr, i64, i64, i64) -> i32
// CHECK: llvm.call @wrap_skip_rms_norm_q8_1({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, f32, !llvm.ptr, !llvm.ptr, f32) -> i32
// CHECK: llvm.call @wrap_kquant_matmul_q8_1({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i32
// CHECK: llvm.mlir.constant(512 : i64)
// CHECK-NEXT: llvm.mlir.constant(3 : i64)
// CHECK-NEXT: llvm.mlir.constant(0 : i64)
// CHECK-NEXT: llvm.mlir.constant(2 : i64)
// CHECK-NEXT: %[[GELU:.*]] = llvm.mlir.constant(1 : i64) : i64
// CHECK: llvm.call @wrap_kquant_swiglu_q8_1({{.*}}, %[[GELU]], {{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, i64) -> i32
// CHECK: llvm.call @wrap_kquant_matmul({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i32
func.func @projections(
    %ctx: !hip.context, %x: memref<1x1x?x512xf32, 1>,
    %skip: memref<1x1x?x512xf32, 1>, %gamma: memref<512xf32, 1>,
    %sum: memref<1x1x?x512xf32, 1>, %q: memref<1x1x?x576xui8, 1>,
    %q4: memref<864xui8, 1>, %q5: memref<1056xui8, 1>,
    %q6: memref<1260xui8, 1>, %y: memref<1x1x?x3xf32, 1>) {
  hip.quantize_q8_1(%ctx) ins(%x : memref<1x1x?x512xf32, 1>)
    outs(%q : memref<1x1x?x576xui8, 1>) {K = 512 : i64}
  hip.skip_rms_norm_q8_1(%ctx)
    ins(%x, %skip, %gamma : memref<1x1x?x512xf32, 1>,
        memref<1x1x?x512xf32, 1>, memref<512xf32, 1>)
    outs(%sum, %q : memref<1x1x?x512xf32, 1>, memref<1x1x?x576xui8, 1>)
    {K = 512 : i64, epsilon = 1.0e-05 : f32}
  hip.kquant_matmul_q8_1(%ctx)
    ins(%q, %q6 : memref<1x1x?x576xui8, 1>, memref<1260xui8, 1>)
    outs(%y : memref<1x1x?x3xf32, 1>)
    {K = 512 : i64, N = 3 : i64, format = "q6_k"}
  hip.kquant_swiglu_q8_1(%ctx)
    ins(%q, %q4, %q6 : memref<1x1x?x576xui8, 1>, memref<864xui8, 1>,
        memref<1260xui8, 1>)
    outs(%y : memref<1x1x?x3xf32, 1>)
    {K = 512 : i64, N = 3 : i64, gate_format = "q4_k", up_format = "q6_k",
     activation = "gelu_tanh"}
  hip.kquant_matmul(%ctx)
    ins(%x, %q5 : memref<1x1x?x512xf32, 1>, memref<1056xui8, 1>)
    outs(%y : memref<1x1x?x3xf32, 1>)
    {K = 512 : i64, N = 3 : i64, format = "q5_k"}
  return
}

// Without written rows the wrapper gets a null pointer and a zero count.
// CHECK-LABEL: llvm.func @attention
// CHECK: %[[NULL:.*]] = llvm.mlir.zero : !llvm.ptr
// CHECK: %[[ZERO:.*]] = llvm.mlir.constant(0 : i64) : i64
// CHECK: llvm.call @wrap_token_major_gqa({{.*}}, %[[NULL]], %[[ZERO]], %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, f32, !llvm.ptr, i64, !llvm.ptr, i64) -> i32
func.func @attention(
    %ctx: !hip.context, %q: memref<1x?x8x64xf32, 1>,
    %k: memref<1x?x2x64xf16, 1>, %v: memref<1x?x2x64xf16, 1>,
    %mask: memref<1x1x?x?xf16, 1>, %o: memref<1x?x8x64xf32, 1>) {
  hip.token_major_gqa(%ctx)
    ins(%q, %k, %v, %mask : memref<1x?x8x64xf32, 1>, memref<1x?x2x64xf16, 1>,
        memref<1x?x2x64xf16, 1>, memref<1x1x?x?xf16, 1>)
    outs(%o : memref<1x?x8x64xf32, 1>) {scale = 0.125 : f32}
  return
}

// A bound on each mask row's visible keys goes as the last argument.
// CHECK-LABEL: llvm.func @attention_visible(
// CHECK-SAME: %{{[^:]+}}: !llvm.ptr, %[[BOUND:[^:]+]]: i64
// CHECK: llvm.call @wrap_token_major_gqa({{.*}}, %[[BOUND]]) :
func.func @attention_visible(
    %ctx: !hip.context, %bound: index, %q: memref<1x?x8x64xf32, 1>,
    %k: memref<1x?x2x64xf16, 1>, %v: memref<1x?x2x64xf16, 1>,
    %mask: memref<1x1x?x?xf16, 1>, %o: memref<1x?x8x64xf32, 1>) {
  hip.token_major_gqa(%ctx)
    ins(%q, %k, %v, %mask : memref<1x?x8x64xf32, 1>, memref<1x?x2x64xf16, 1>,
        memref<1x?x2x64xf16, 1>, memref<1x1x?x?xf16, 1>)
    visible(%bound)
    outs(%o : memref<1x?x8x64xf32, 1>) {scale = 0.125 : f32}
  return
}

// The format's kernel id is the last argument: q6_k is 2.
// CHECK-LABEL: llvm.func @format_id
// CHECK: %[[FORMAT:.*]] = llvm.mlir.constant(2 : i64) : i64
// CHECK: llvm.call @wrap_kquant_matmul({{.*}}, %[[FORMAT]])
func.func @format_id(%ctx: !hip.context, %x: memref<4x512xf32, 1>,
                     %w: memref<1260xui8, 1>, %y: memref<4x3xf32, 1>) {
  hip.kquant_matmul(%ctx) ins(%x, %w : memref<4x512xf32, 1>, memref<1260xui8, 1>)
    outs(%y : memref<4x3xf32, 1>) {K = 512 : i64, N = 3 : i64, format = "q6_k"}
  return
}

// Every format's id is its HIP_KQUANT_FORMATS entry's: mxfp4 is 9, in
// 32-value blocks of 17 bytes.
// CHECK-LABEL: llvm.func @format_id_mxfp4
// CHECK: %[[FORMAT:.*]] = llvm.mlir.constant(9 : i64) : i64
// CHECK: llvm.call @wrap_kquant_matmul({{.*}}, %[[FORMAT]])
func.func @format_id_mxfp4(%ctx: !hip.context, %x: memref<4x96xf32, 1>,
                           %w: memref<153xui8, 1>, %y: memref<4x3xf32, 1>) {
  hip.kquant_matmul(%ctx) ins(%x, %w : memref<4x96xf32, 1>, memref<153xui8, 1>)
    outs(%y : memref<4x3xf32, 1>) {K = 96 : i64, N = 3 : i64, format = "mxfp4"}
  return
}

// The routed products take the tokens and activation routes from the
// activation, the selected routes from the expert ids, and the experts, N, K
// and the formats from the operation.
// CHECK-LABEL: llvm.func @routed
// CHECK: llvm.call @wrap_kquant_mul_mat_id_q8_1({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i32
// CHECK: llvm.call @wrap_kquant_mul_mat_id_swiglu_q8_1({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, f32, f32, f32, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> i32
// CHECK: llvm.call @wrap_kquant_mul_mat_id_weighted_sum_q8_1({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i32
func.func @routed(
    %ctx: !hip.context, %q: memref<1x?x1x576xui8, 1>,
    %qr: memref<1x?x2x576xui8, 1>, %q4: memref<1728xui8, 1>,
    %q6: memref<2520xui8, 1>, %ids: memref<1x1x?x2xi32, 1>,
    %w: memref<1x1x?x2xf32, 1>, %y: memref<1x?x2x3xf32, 1>,
    %z: memref<1x1x?x3xf32, 1>) {
  hip.kquant_mul_mat_id_q8_1(%ctx)
    ins(%q, %q4, %ids : memref<1x?x1x576xui8, 1>, memref<1728xui8, 1>,
        memref<1x1x?x2xi32, 1>)
    outs(%y : memref<1x?x2x3xf32, 1>)
    {K = 512 : i64, N = 3 : i64, expert_count = 2 : i64, format = "q4_k"}
  hip.kquant_mul_mat_id_swiglu_q8_1(%ctx)
    ins(%q, %q4, %q6, %ids : memref<1x?x1x576xui8, 1>, memref<1728xui8, 1>,
        memref<2520xui8, 1>, memref<1x1x?x2xi32, 1>)
    outs(%y : memref<1x?x2x3xf32, 1>)
    {K = 512 : i64, N = 3 : i64, expert_count = 2 : i64,
     gate_format = "q4_k", up_format = "q6_k"}
  hip.kquant_mul_mat_id_weighted_sum_q8_1(%ctx)
    ins(%qr, %q6, %ids, %w : memref<1x?x2x576xui8, 1>, memref<2520xui8, 1>,
        memref<1x1x?x2xi32, 1>, memref<1x1x?x2xf32, 1>)
    outs(%z : memref<1x1x?x3xf32, 1>)
    {K = 512 : i64, N = 3 : i64, expert_count = 2 : i64, format = "q6_k"}
  return
}

// A packed table's rows: the indices' element count, the table's rows, K and
// the format's id (Q8_0, 3).
// CHECK-LABEL: llvm.func @packed_rows
// CHECK: %[[ROWS:.*]] = llvm.mlir.constant(10 : i64) : i64
// CHECK-NEXT: %[[WIDTH:.*]] = llvm.mlir.constant(256 : i64) : i64
// CHECK-NEXT: %[[THREE:.*]] = llvm.mlir.constant(3 : i64) : i64
// CHECK: llvm.call @wrap_kquant_get_rows(%arg0, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[ROWS]], %[[WIDTH]], %[[THREE]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i32
func.func @packed_rows(%ctx: !hip.context, %table: memref<2720xui8, 1>,
                       %ids: memref<1x1x1x?xi32, 1>,
                       %rows: memref<1x1x?x256xf32, 1>) {
  hip.kquant_get_rows(%ctx) ins(%table, %ids : memref<2720xui8, 1>,
                                memref<1x1x1x?xi32, 1>)
    outs(%rows : memref<1x1x?x256xf32, 1>)
    {K = 256 : i64, N = 10 : i64, format = "q8_0"}
  return
}

// A strided read made dense: the element bytes, the output's extents, the
// offset and the strides.
// CHECK-LABEL: llvm.func @strided_gather
// CHECK: %[[BYTES:.*]] = llvm.mlir.constant(4 : i64) : i64
// CHECK: llvm.call @wrap_strided_gather(%arg0, %{{.*}}, %{{.*}}, %[[BYTES]], {{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> i32
func.func @strided_gather(%ctx: !hip.context, %rows: memref<1x1x2x8xf32, 1>,
                          %windows: memref<1x3x2x4xf32, 1>, %offset: index,
                          %s0: index, %s1: index, %s2: index, %s3: index) {
  hip.strided_gather(%ctx) ins(%rows : memref<1x1x2x8xf32, 1>)
    offset(%offset) strides(%s0, %s1, %s2, %s3)
    outs(%windows : memref<1x3x2x4xf32, 1>)
  return
}
// A quantization with a prologue: its input scale, its input activation's
// id (2: max(v, 0) squared), the gate's pointer and the gate activation's id
// (1: sigmoid).
// CHECK-LABEL: llvm.func @quantize_prologue(
// CHECK: %[[SCALE:.*]] = llvm.mlir.constant(2.500000e-01 : f32) : f32
// CHECK-NEXT: %[[RELU_SQR:.*]] = llvm.mlir.constant(2 : i64) : i64
// CHECK: %[[SIGMOID:.*]] = llvm.mlir.constant(1 : i64) : i64
// CHECK: llvm.call @wrap_quantize_q8_1({{.*}}, %[[SCALE]], %[[RELU_SQR]], %{{.*}}, %[[SIGMOID]], %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, f32, i64, !llvm.ptr, i64, i64, i64) -> i32
func.func @quantize_prologue(%ctx: !hip.context, %x: memref<1x1x4x64xf32, 1>,
                             %g: memref<1x1x4x64xf32, 1>,
                             %q: memref<1x1x4x72xui8, 1>) {
  hip.quantize_q8_1(%ctx) ins(%x : memref<1x1x4x64xf32, 1>)
      gate(%g : memref<1x1x4x64xf32, 1>)
      outs(%q : memref<1x1x4x72xui8, 1>)
      {K = 64 : i64, input_activation = "relu_sqr", input_scale = 0.25 : f32}
  return
}

// A gated norm of groups into Q8_1: the output's rows and batch, K, the group
// width, gamma's and the input's values, epsilon and the gate.
// CHECK-LABEL: llvm.func @rms_norm_q8_1(
// CHECK: llvm.call @wrap_rms_norm_q8_1({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, f32, !llvm.ptr) -> i32
func.func @rms_norm_q8_1(%ctx: !hip.context, %y: memref<1x?x4x64xf32, 1>,
                         %z: memref<1x?x4x64xf32, 1>,
                         %w: memref<2x128xf32, 1>,
                         %q: memref<1x1x?x288xui8, 1>) {
  hip.rms_norm_q8_1(%ctx) ins(%y, %w : memref<1x?x4x64xf32, 1>, memref<2x128xf32, 1>)
      gate(%z : memref<1x?x4x64xf32, 1>)
      outs(%q : memref<1x1x?x288xui8, 1>)
      {K = 256 : i64, group_width = 128 : i64, epsilon = 1.0e-05 : f32}
  return
}

// CHECK-LABEL: llvm.func @routing
// CHECK-DAG: %[[EXPERTS:.*]] = llvm.mlir.constant(128 : i64) : i64
// CHECK-DAG: %[[K:.*]] = llvm.mlir.constant(8 : i64) : i64
// CHECK-DAG: %[[FLOOR:.*]] = llvm.mlir.constant({{.*}}e-05 : f32) : f32
// CHECK-DAG: %[[SCALE:.*]] = llvm.mlir.constant(2.500000e+00 : f32) : f32
// CHECK: llvm.call @wrap_moe_route({{.*}}, %[[EXPERTS]], %[[K]], %{{.*}}, %[[FLOOR]], %{{.*}}, %[[SCALE]], %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, f32, i64, f32, i64, !llvm.ptr) -> i32
func.func @routing(%ctx: !hip.context, %logits: memref<1x1x?x128xf32, 1>,
                   %w: memref<1x1x?x8xf32, 1>, %ids: memref<1x1x?x8xi32, 1>) {
  hip.moe_route(%ctx) ins(%logits : memref<1x1x?x128xf32, 1>)
    outs(%w, %ids : memref<1x1x?x8xf32, 1>, memref<1x1x?x8xi32, 1>)
    {k = 8 : i64, gate = "softmax", denominator_floor = 6.1e-05 : f32,
     scale = 2.5 : f32, additive_floor = true}
  return
}

// CHECK-LABEL: llvm.func @sigmoid_routing
func.func @sigmoid_routing(%ctx: !hip.context, %logits: memref<1x1x?x256xf32, 1>,
                           %bias: memref<1x1x1x256xf32, 1>,
                           %w: memref<1x1x?x8xf32, 1>, %ids: memref<1x1x?x8xi32, 1>) {
  hip.moe_route(%ctx) ins(%logits : memref<1x1x?x256xf32, 1>)
    bias(%bias : memref<1x1x1x256xf32, 1>)
    outs(%w, %ids : memref<1x1x?x8xf32, 1>, memref<1x1x?x8xi32, 1>)
    {k = 8 : i64, gate = "sigmoid", denominator_floor = 6.1e-05 : f32,
     scale = 2.5 : f32}
  return
}

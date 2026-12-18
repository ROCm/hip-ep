// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// HyperConnectionUpPreMix folds hip.swish -> hip.matmul_nbits ->
// hip.hyper_connection_pre_mix into one hip.hyper_connection_up_pre_mix.

// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// The chain becomes one op that takes the swish and matmul destinations as
// its own. Its output feeds a group, which reads the quantized copy the fused
// op now writes. The matmul destination is sized from the swish result, as
// the conversion emits it; that tensor.dim reads the swish destination now.
// CHECK-LABEL: func.func @up_pre_mix
// CHECK:         %[[ES:.*]] = tensor.empty(%{{.*}}) : tensor<1x?x32xf16>
// CHECK-NOT:     hip.swish
// CHECK:         tensor.dim %[[ES]], %{{.*}} : tensor<1x?x32xf16>
// CHECK-NOT:     hip.matmul_nbits(
// CHECK:         %[[F:.*]]:5 = hip.hyper_connection_up_pre_mix(%{{.*}}) ins(%arg1, %arg2, %arg3, %arg4 :
// CHECK-SAME:      outs(%{{.*}}, %{{.*}}, %{{.*}} : tensor<1x?x32xf16>, tensor<1x?x64xf16>, tensor<1x?x32xf16>)
// CHECK-SAME:      quant_outs(%{{.*}}, %{{.*}} : tensor<1x?x32xi8>, tensor<1x?x1xf32>)
// CHECK-SAME:      K = 32 : i64, N = 64 : i64
// CHECK-SAME:      branches = 2 : i64
// CHECK-SAME:      gate_sigmoid = 1 : i64
// CHECK-SAME:      hidden = 32 : i64
// CHECK-SAME:      quant_block_size = 32 : i64
// CHECK-SAME:      reduction_scale = 5.000000e-01 : f32
// CHECK-SAME:      silu_scale = 2.000000e+00 : f64
// CHECK-NOT:     hip.hyper_connection_pre_mix
// CHECK:         hip.matmul_nbits_group(%{{.*}}) ins(%[[F]]#2 : tensor<1x?x32xf16>)
// CHECK-SAME:      quantized(%[[F]]#3, %[[F]]#4 :
func.func @up_pre_mix(%ctx: !hip.context, %x: tensor<1x?x32xf16>,
                      %b: tensor<64x1x16xui8>, %s: tensor<64x1xf16>,
                      %streams: tensor<1x?x64xf16>,
                      %bq: tensor<64x1x16xui8>, %sq: tensor<64x1xf16>,
                      %bk: tensor<32x1x16xui8>, %sk: tensor<32x1xf16>)
    -> (tensor<1x?x64xf16>, tensor<1x?x32xf16>) {
  %c1 = arith.constant 1 : index
  %m = tensor.dim %x, %c1 : tensor<1x?x32xf16>
  %es = tensor.empty(%m) : tensor<1x?x32xf16>
  %sw = hip.swish(%ctx) ins(%x : tensor<1x?x32xf16>)
      outs(%es : tensor<1x?x32xf16>) {input_scale = 2.0 : f64}
      : tensor<1x?x32xf16>
  %msw = tensor.dim %sw, %c1 : tensor<1x?x32xf16>
  %eg = tensor.empty(%msw) : tensor<1x?x64xf16>
  %g = hip.matmul_nbits(%ctx) ins(%sw, %b, %s :
      tensor<1x?x32xf16>, tensor<64x1x16xui8>, tensor<64x1xf16>)
      outs(%eg : tensor<1x?x64xf16>)
      {K = 32 : i64, N = 64 : i64, bits = 4 : i64, block_size = 32 : i64,
       accuracy_level = 4 : i64, zp_elem_size = 0 : i64} : tensor<1x?x64xf16>
  %ey = tensor.empty(%m) : tensor<1x?x32xf16>
  %y = hip.hyper_connection_pre_mix(%ctx)
      ins(%streams, %g : tensor<1x?x64xf16>, tensor<1x?x64xf16>)
      outs(%ey : tensor<1x?x32xf16>)
      {branches = 2 : i64, flattened = 1 : i64, gate_layout = "feature",
       gate_sigmoid = 1 : i64, hidden = 32 : i64,
       reduction_scale = 5.000000e-01 : f32} : tensor<1x?x32xf16>
  %eq = tensor.empty(%m) : tensor<1x?x64xf16>
  %q = hip.matmul_nbits(%ctx) ins(%y, %bq, %sq :
      tensor<1x?x32xf16>, tensor<64x1x16xui8>, tensor<64x1xf16>)
      outs(%eq : tensor<1x?x64xf16>)
      {K = 32 : i64, N = 64 : i64, bits = 4 : i64, block_size = 32 : i64,
       accuracy_level = 4 : i64, zp_elem_size = 0 : i64} : tensor<1x?x64xf16>
  %ek = tensor.empty(%m) : tensor<1x?x32xf16>
  %k = hip.matmul_nbits(%ctx) ins(%y, %bk, %sk :
      tensor<1x?x32xf16>, tensor<32x1x16xui8>, tensor<32x1xf16>)
      outs(%ek : tensor<1x?x32xf16>)
      {K = 32 : i64, N = 32 : i64, bits = 4 : i64, block_size = 32 : i64,
       accuracy_level = 4 : i64, zp_elem_size = 0 : i64} : tensor<1x?x32xf16>
  return %q, %k : tensor<1x?x64xf16>, tensor<1x?x32xf16>
}

// -----

// The returned Swish stays, and the gate GEMM still fuses with pre-mix.
// CHECK-LABEL: func.func @swish_has_other_use
// CHECK:         hip.swish
// CHECK:         hip.matmul_nbits_hc_pre_mix
// CHECK-NOT:     hip.hyper_connection_up_pre_mix
func.func @swish_has_other_use(%ctx: !hip.context, %x: tensor<1x1x32xf16>,
                               %b: tensor<64x1x16xui8>, %s: tensor<64x1xf16>,
                               %streams: tensor<1x1x64xf16>)
    -> (tensor<1x1x32xf16>, tensor<1x1x32xf16>) {
  %es = tensor.empty() : tensor<1x1x32xf16>
  %sw = hip.swish(%ctx) ins(%x : tensor<1x1x32xf16>)
      outs(%es : tensor<1x1x32xf16>) : tensor<1x1x32xf16>
  %eg = tensor.empty() : tensor<1x1x64xf16>
  %g = hip.matmul_nbits(%ctx) ins(%sw, %b, %s :
      tensor<1x1x32xf16>, tensor<64x1x16xui8>, tensor<64x1xf16>)
      outs(%eg : tensor<1x1x64xf16>)
      {K = 32 : i64, N = 64 : i64, bits = 4 : i64, block_size = 32 : i64,
       accuracy_level = 4 : i64, zp_elem_size = 0 : i64} : tensor<1x1x64xf16>
  %ey = tensor.empty() : tensor<1x1x32xf16>
  %y = hip.hyper_connection_pre_mix(%ctx)
      ins(%streams, %g : tensor<1x1x64xf16>, tensor<1x1x64xf16>)
      outs(%ey : tensor<1x1x32xf16>)
      {branches = 2 : i64, flattened = 1 : i64, gate_layout = "feature",
       gate_sigmoid = 1 : i64, hidden = 32 : i64,
       reduction_scale = 5.000000e-01 : f32} : tensor<1x1x32xf16>
  return %sw, %y : tensor<1x1x32xf16>, tensor<1x1x32xf16>
}

// -----

// Asymmetric weights are not served by the fused kernel: no fusion.
// CHECK-LABEL: func.func @zero_points
// CHECK:         hip.swish
// CHECK:         hip.matmul_nbits(
// CHECK:         hip.hyper_connection_pre_mix
// CHECK-NOT:     hip.hyper_connection_up_pre_mix
func.func @zero_points(%ctx: !hip.context, %x: tensor<1x1x32xf16>,
                       %b: tensor<64x1x16xui8>, %s: tensor<64x1xf16>,
                       %z: tensor<64xui8>, %streams: tensor<1x1x64xf16>)
    -> tensor<1x1x32xf16> {
  %es = tensor.empty() : tensor<1x1x32xf16>
  %sw = hip.swish(%ctx) ins(%x : tensor<1x1x32xf16>)
      outs(%es : tensor<1x1x32xf16>) : tensor<1x1x32xf16>
  %eg = tensor.empty() : tensor<1x1x64xf16>
  %g = hip.matmul_nbits(%ctx) ins(%sw, %b, %s :
      tensor<1x1x32xf16>, tensor<64x1x16xui8>, tensor<64x1xf16>)
      zero_points(%z : tensor<64xui8>)
      outs(%eg : tensor<1x1x64xf16>)
      {K = 32 : i64, N = 64 : i64, bits = 4 : i64, block_size = 32 : i64,
       accuracy_level = 4 : i64, zp_elem_size = 1 : i64} : tensor<1x1x64xf16>
  %ey = tensor.empty() : tensor<1x1x32xf16>
  %y = hip.hyper_connection_pre_mix(%ctx)
      ins(%streams, %g : tensor<1x1x64xf16>, tensor<1x1x64xf16>)
      outs(%ey : tensor<1x1x32xf16>)
      {branches = 2 : i64, flattened = 1 : i64, gate_layout = "feature",
       gate_sigmoid = 1 : i64, hidden = 32 : i64,
       reduction_scale = 5.000000e-01 : f32} : tensor<1x1x32xf16>
  return %y : tensor<1x1x32xf16>
}

// -----

// K = 48 is not a multiple of 32, so only the gate GEMM fuses.
// CHECK-LABEL: func.func @k_not_multiple_of_32
// CHECK-NOT:     hip.hyper_connection_up_pre_mix
// CHECK:         hip.matmul_nbits_hc_pre_mix
func.func @k_not_multiple_of_32(%ctx: !hip.context, %x: tensor<1x1x48xf16>,
                                %b: tensor<64x2x16xui8>, %s: tensor<64x2xf16>,
                                %streams: tensor<1x1x64xf16>)
    -> tensor<1x1x32xf16> {
  %es = tensor.empty() : tensor<1x1x48xf16>
  %sw = hip.swish(%ctx) ins(%x : tensor<1x1x48xf16>)
      outs(%es : tensor<1x1x48xf16>) : tensor<1x1x48xf16>
  %eg = tensor.empty() : tensor<1x1x64xf16>
  %g = hip.matmul_nbits(%ctx) ins(%sw, %b, %s :
      tensor<1x1x48xf16>, tensor<64x2x16xui8>, tensor<64x2xf16>)
      outs(%eg : tensor<1x1x64xf16>)
      {K = 48 : i64, N = 64 : i64, bits = 4 : i64, block_size = 32 : i64,
       accuracy_level = 4 : i64, zp_elem_size = 0 : i64} : tensor<1x1x64xf16>
  %ey = tensor.empty() : tensor<1x1x32xf16>
  %y = hip.hyper_connection_pre_mix(%ctx)
      ins(%streams, %g : tensor<1x1x64xf16>, tensor<1x1x64xf16>)
      outs(%ey : tensor<1x1x32xf16>)
      {branches = 2 : i64, flattened = 1 : i64, gate_layout = "feature",
       gate_sigmoid = 1 : i64, hidden = 32 : i64,
       reduction_scale = 5.000000e-01 : f32} : tensor<1x1x32xf16>
  return %y : tensor<1x1x32xf16>
}

// -----

// K = 96 with block_size 64: the last block is padded, so a column's packed
// row is longer than K / 2 bytes. The fused kernel reads the padded row.
// CHECK-LABEL: func.func @block_size_not_dividing_k
// CHECK-NOT:     hip.swish
// CHECK:         hip.hyper_connection_up_pre_mix
// CHECK-SAME:      K = 96 : i64
// CHECK-SAME:      block_size = 64 : i64
// CHECK-NOT:     hip.matmul_nbits_hc_pre_mix
func.func @block_size_not_dividing_k(%ctx: !hip.context, %x: tensor<1x1x96xf16>,
                                     %b: tensor<64x2x32xui8>, %s: tensor<64x2xf16>,
                                     %streams: tensor<1x1x64xf16>)
    -> tensor<1x1x32xf16> {
  %es = tensor.empty() : tensor<1x1x96xf16>
  %sw = hip.swish(%ctx) ins(%x : tensor<1x1x96xf16>)
      outs(%es : tensor<1x1x96xf16>) : tensor<1x1x96xf16>
  %eg = tensor.empty() : tensor<1x1x64xf16>
  %g = hip.matmul_nbits(%ctx) ins(%sw, %b, %s :
      tensor<1x1x96xf16>, tensor<64x2x32xui8>, tensor<64x2xf16>)
      outs(%eg : tensor<1x1x64xf16>)
      {K = 96 : i64, N = 64 : i64, bits = 4 : i64, block_size = 64 : i64,
       accuracy_level = 4 : i64, zp_elem_size = 0 : i64} : tensor<1x1x64xf16>
  %ey = tensor.empty() : tensor<1x1x32xf16>
  %y = hip.hyper_connection_pre_mix(%ctx)
      ins(%streams, %g : tensor<1x1x64xf16>, tensor<1x1x64xf16>)
      outs(%ey : tensor<1x1x32xf16>)
      {branches = 2 : i64, flattened = 1 : i64, gate_layout = "feature",
       gate_sigmoid = 1 : i64, hidden = 32 : i64,
       reduction_scale = 5.000000e-01 : f32} : tensor<1x1x32xf16>
  return %y : tensor<1x1x32xf16>
}

// -----


// The gate reads the second half of the weight and scale buffers. Only the
// standalone matmul lowering applies that offset.
// CHECK-LABEL: func.func @gate_with_row_offset(
// CHECK:         %[[SW:.*]] = hip.swish(
// CHECK:         %[[GATE:.*]] = hip.matmul_nbits(%{{.*}}) ins(%[[SW]],
// CHECK-SAME:      row_offset = 64 : i64
// CHECK:         hip.hyper_connection_pre_mix(%{{.*}}) ins(%{{[^,]*}}, %[[GATE]] :
func.func @gate_with_row_offset(%ctx: !hip.context, %x: tensor<1x2x32xf16>,
                                %b: tensor<128x1x16xui8>, %s: tensor<128x1xf16>,
                                %streams: tensor<1x2x64xf16>) -> tensor<1x2x32xf16> {
  %es = tensor.empty() : tensor<1x2x32xf16>
  %sw = hip.swish(%ctx) ins(%x : tensor<1x2x32xf16>)
      outs(%es : tensor<1x2x32xf16>) : tensor<1x2x32xf16>
  %eg = tensor.empty() : tensor<1x2x64xf16>
  %g = hip.matmul_nbits(%ctx) ins(%sw, %b, %s :
      tensor<1x2x32xf16>, tensor<128x1x16xui8>, tensor<128x1xf16>)
      outs(%eg : tensor<1x2x64xf16>)
      {K = 32 : i64, N = 64 : i64, bits = 4 : i64, block_size = 32 : i64,
       accuracy_level = 4 : i64, zp_elem_size = 0 : i64, row_offset = 64 : i64}
      : tensor<1x2x64xf16>
  %ey = tensor.empty() : tensor<1x2x32xf16>
  %y = hip.hyper_connection_pre_mix(%ctx)
      ins(%streams, %g : tensor<1x2x64xf16>, tensor<1x2x64xf16>)
      outs(%ey : tensor<1x2x32xf16>)
      {branches = 2 : i64, flattened = 1 : i64, gate_layout = "feature",
       gate_sigmoid = 1 : i64, hidden = 32 : i64,
       reduction_scale = 5.000000e-01 : f32} : tensor<1x2x32xf16>
  return %y : tensor<1x2x32xf16>
}

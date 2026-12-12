// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// swish -> int4 up projection -> sigmoid-gated pre-mix becomes one op that
// reads the swish input, the projection weights and the streams. The pre-mix
// init sized from the projection output now reads the streams' size.
// CHECK-LABEL: func.func @up_pre_mix
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context, %[[S:.*]]: tensor<1x?x64xf16>, %[[X:.*]]: tensor<1x?x64xf16>, %[[W:.*]]: tensor<64x2x16xui8>, %[[SC:.*]]: tensor<64x2xf16>)
// CHECK:         %[[D:.*]] = tensor.dim %[[S]], %{{.*}} : tensor<1x?x64xf16>
// CHECK:         %[[E:.*]] = tensor.empty(%[[D]]) : tensor<1x?x32xf16>
// CHECK-NOT:     hip.swish
// CHECK-NOT:     hip.matmul_nbits
// CHECK:         %[[Y:.*]] = hip.hyper_connection_up_pre_mix(%[[CTX]])
// CHECK-SAME:      ins(%[[S]], %[[X]], %[[W]], %[[SC]] :
// CHECK-SAME:      outs(%[[E]] : tensor<1x?x32xf16>)
// CHECK-SAME:      K = 64 : i64, alpha = 1.000000e+00 : f64, block_size = 32 : i64, branches = 2 : i64, hidden = 32 : i64, input_scale = 2.500000e-01 : f64
// CHECK-NOT:     hip.hyper_connection_pre_mix
// CHECK:         return %[[Y]]
func.func @up_pre_mix(%ctx: !hip.context, %s: tensor<1x?x64xf16>,
                      %x: tensor<1x?x64xf16>, %w: tensor<64x2x16xui8>,
                      %sc: tensor<64x2xf16>) -> tensor<1x?x32xf16> {
  %c1 = arith.constant 1 : index
  %d0 = tensor.dim %x, %c1 : tensor<1x?x64xf16>
  %ea = tensor.empty(%d0) : tensor<1x?x64xf16>
  %a = hip.swish(%ctx) ins(%x : tensor<1x?x64xf16>)
      outs(%ea : tensor<1x?x64xf16>)
      {alpha = 1.0 : f64, input_scale = 2.5e-01 : f64} : tensor<1x?x64xf16>
  %d1 = tensor.dim %a, %c1 : tensor<1x?x64xf16>
  %eg = tensor.empty(%d1) : tensor<1x?x64xf16>
  %g = hip.matmul_nbits(%ctx) ins(%a, %w, %sc :
      tensor<1x?x64xf16>, tensor<64x2x16xui8>, tensor<64x2xf16>)
      outs(%eg : tensor<1x?x64xf16>)
      {K = 64 : i64, N = 64 : i64, bits = 4 : i64, block_size = 32 : i64,
       accuracy_level = 4 : i64, zp_elem_size = 0 : i64} : tensor<1x?x64xf16>
  %d2 = tensor.dim %g, %c1 : tensor<1x?x64xf16>
  %ey = tensor.empty(%d2) : tensor<1x?x32xf16>
  %y = hip.hyper_connection_pre_mix(%ctx)
      ins(%s, %g : tensor<1x?x64xf16>, tensor<1x?x64xf16>)
      outs(%ey : tensor<1x?x32xf16>)
      {branches = 2 : i64, flattened = 1 : i64, gate_layout = "feature",
       gate_sigmoid = 1 : i64, hidden = 32 : i64,
       reduction_scale = 5.000000e-01 : f32} : tensor<1x?x32xf16>
  return %y : tensor<1x?x32xf16>
}

// -----

// A fused pre-mix feeding a projection group still writes the group's
// quantized activation.
// CHECK-LABEL: func.func @up_pre_mix_feeds_group
// CHECK:         %[[P:.*]]:3 = hip.hyper_connection_up_pre_mix
// CHECK-SAME:      quant_outs(%{{.*}}, %{{.*}} : tensor<1x1x32xi8>, tensor<1x1x1xf32>)
// CHECK-SAME:      quant_block_size = 32
// CHECK:         hip.matmul_nbits_group(%{{.*}}) ins(%[[P]]#0 : tensor<1x1x32xf16>)
// CHECK-SAME:      quantized(%[[P]]#1, %[[P]]#2 : tensor<1x1x32xi8>, tensor<1x1x1xf32>)
func.func @up_pre_mix_feeds_group(%ctx: !hip.context, %s: tensor<1x1x64xf16>,
                                  %x: tensor<1x1x64xf16>,
                                  %w: tensor<64x2x16xui8>,
                                  %sc: tensor<64x2xf16>,
                                  %bq: tensor<64x1x16xui8>, %sq: tensor<64x1xf16>,
                                  %bk: tensor<32x1x16xui8>, %sk: tensor<32x1xf16>)
    -> (tensor<1x1x64xf16>, tensor<1x1x32xf16>) {
  %ea = tensor.empty() : tensor<1x1x64xf16>
  %a = hip.swish(%ctx) ins(%x : tensor<1x1x64xf16>)
      outs(%ea : tensor<1x1x64xf16>)
      {alpha = 1.0 : f64, input_scale = 2.5e-01 : f64} : tensor<1x1x64xf16>
  %eg = tensor.empty() : tensor<1x1x64xf16>
  %g = hip.matmul_nbits(%ctx) ins(%a, %w, %sc :
      tensor<1x1x64xf16>, tensor<64x2x16xui8>, tensor<64x2xf16>)
      outs(%eg : tensor<1x1x64xf16>)
      {K = 64 : i64, N = 64 : i64, bits = 4 : i64, block_size = 32 : i64,
       accuracy_level = 4 : i64, zp_elem_size = 0 : i64} : tensor<1x1x64xf16>
  %ey = tensor.empty() : tensor<1x1x32xf16>
  %y = hip.hyper_connection_pre_mix(%ctx)
      ins(%s, %g : tensor<1x1x64xf16>, tensor<1x1x64xf16>)
      outs(%ey : tensor<1x1x32xf16>)
      {branches = 2 : i64, flattened = 1 : i64, gate_layout = "feature",
       gate_sigmoid = 1 : i64, hidden = 32 : i64,
       reduction_scale = 5.000000e-01 : f32} : tensor<1x1x32xf16>
  %eq = tensor.empty() : tensor<1x1x64xf16>
  %q = hip.matmul_nbits(%ctx) ins(%y, %bq, %sq :
      tensor<1x1x32xf16>, tensor<64x1x16xui8>, tensor<64x1xf16>)
      outs(%eq : tensor<1x1x64xf16>)
      {K = 32 : i64, N = 64 : i64, bits = 4 : i64, block_size = 32 : i64,
       accuracy_level = 4 : i64, zp_elem_size = 0 : i64} : tensor<1x1x64xf16>
  %ek = tensor.empty() : tensor<1x1x32xf16>
  %k = hip.matmul_nbits(%ctx) ins(%y, %bk, %sk :
      tensor<1x1x32xf16>, tensor<32x1x16xui8>, tensor<32x1xf16>)
      outs(%ek : tensor<1x1x32xf16>)
      {K = 32 : i64, N = 32 : i64, bits = 4 : i64, block_size = 32 : i64,
       accuracy_level = 4 : i64, zp_elem_size = 0 : i64} : tensor<1x1x32xf16>
  return %q, %k : tensor<1x1x64xf16>, tensor<1x1x32xf16>
}

// -----

// The swish output is also returned, so it has to be materialized and the
// chain stays as it is.
// CHECK-LABEL: func.func @swish_has_other_user
// CHECK:         hip.swish
// CHECK:         hip.matmul_nbits
// CHECK:         hip.hyper_connection_pre_mix
// CHECK-NOT:     hip.hyper_connection_up_pre_mix
func.func @swish_has_other_user(%ctx: !hip.context, %s: tensor<1x1x64xf16>,
                                %x: tensor<1x1x64xf16>,
                                %w: tensor<64x2x16xui8>, %sc: tensor<64x2xf16>)
    -> (tensor<1x1x32xf16>, tensor<1x1x64xf16>) {
  %ea = tensor.empty() : tensor<1x1x64xf16>
  %a = hip.swish(%ctx) ins(%x : tensor<1x1x64xf16>)
      outs(%ea : tensor<1x1x64xf16>)
      {alpha = 1.0 : f64, input_scale = 2.5e-01 : f64} : tensor<1x1x64xf16>
  %eg = tensor.empty() : tensor<1x1x64xf16>
  %g = hip.matmul_nbits(%ctx) ins(%a, %w, %sc :
      tensor<1x1x64xf16>, tensor<64x2x16xui8>, tensor<64x2xf16>)
      outs(%eg : tensor<1x1x64xf16>)
      {K = 64 : i64, N = 64 : i64, bits = 4 : i64, block_size = 32 : i64,
       accuracy_level = 4 : i64, zp_elem_size = 0 : i64} : tensor<1x1x64xf16>
  %ey = tensor.empty() : tensor<1x1x32xf16>
  %y = hip.hyper_connection_pre_mix(%ctx)
      ins(%s, %g : tensor<1x1x64xf16>, tensor<1x1x64xf16>)
      outs(%ey : tensor<1x1x32xf16>)
      {branches = 2 : i64, flattened = 1 : i64, gate_layout = "feature",
       gate_sigmoid = 1 : i64, hidden = 32 : i64,
       reduction_scale = 5.000000e-01 : f32} : tensor<1x1x32xf16>
  return %y, %a : tensor<1x1x32xf16>, tensor<1x1x64xf16>
}

// -----

// Without the folded sigmoid the gate is used as given; not this op.
// CHECK-LABEL: func.func @no_gate_sigmoid
// CHECK:         hip.hyper_connection_pre_mix
// CHECK-NOT:     hip.hyper_connection_up_pre_mix
func.func @no_gate_sigmoid(%ctx: !hip.context, %s: tensor<1x1x64xf16>,
                           %x: tensor<1x1x64xf16>,
                           %w: tensor<64x2x16xui8>, %sc: tensor<64x2xf16>)
    -> tensor<1x1x32xf16> {
  %ea = tensor.empty() : tensor<1x1x64xf16>
  %a = hip.swish(%ctx) ins(%x : tensor<1x1x64xf16>)
      outs(%ea : tensor<1x1x64xf16>)
      {alpha = 1.0 : f64, input_scale = 2.5e-01 : f64} : tensor<1x1x64xf16>
  %eg = tensor.empty() : tensor<1x1x64xf16>
  %g = hip.matmul_nbits(%ctx) ins(%a, %w, %sc :
      tensor<1x1x64xf16>, tensor<64x2x16xui8>, tensor<64x2xf16>)
      outs(%eg : tensor<1x1x64xf16>)
      {K = 64 : i64, N = 64 : i64, bits = 4 : i64, block_size = 32 : i64,
       accuracy_level = 4 : i64, zp_elem_size = 0 : i64} : tensor<1x1x64xf16>
  %ey = tensor.empty() : tensor<1x1x32xf16>
  %y = hip.hyper_connection_pre_mix(%ctx)
      ins(%s, %g : tensor<1x1x64xf16>, tensor<1x1x64xf16>)
      outs(%ey : tensor<1x1x32xf16>)
      {branches = 2 : i64, flattened = 1 : i64, gate_layout = "feature",
       hidden = 32 : i64, reduction_scale = 5.000000e-01 : f32}
      : tensor<1x1x32xf16>
  return %y : tensor<1x1x32xf16>
}

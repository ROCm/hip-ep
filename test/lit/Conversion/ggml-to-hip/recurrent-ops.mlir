// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// GGML's elementwise functions: SiLU as a swish of alpha one, softplus.

#x = #ggml.layout<ne = [8, 2, 1, 1], nb = [4, 32, 64, 64], offset = 0>

// CHECK-LABEL: func.func @unary(
// CHECK: hip.swish
// CHECK: hip.softplus
// CHECK-NOT: ggml.
func.func @unary(%x: tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x> {
  %silu = ggml.unary %x {unary_kind = #ggml.unary_kind<silu>}
    : (tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x>
  %softplus = ggml.unary %silu {unary_kind = #ggml.unary_kind<softplus>}
    : (tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x>
  return %softplus : tensor<1x1x2x8xf32, #x>
}

// -----

// A copy into dense storage, of the result's extents: the permutation's
// transpose made the value dense, so no copy of it is left.

#rows = #ggml.layout<ne = [2, 4, 1, 1], nb = [4, 8, 32, 32], offset = 0>
#columns = #ggml.layout<ne = [4, 2, 1, 1], nb = [8, 4, 32, 32], offset = 0>
#dense = #ggml.layout<ne = [8, 1, 1, 1], nb = [4, 32, 32, 32], offset = 0>

// CHECK-LABEL: func.func @cont(
// CHECK: hip.transpose{{.*}}perm = [0, 1, 3, 2]
// CHECK-NOT: hip.transpose
// CHECK: tensor.reshape
// CHECK-SAME: -> tensor<1x1x1x8xf32>
func.func @cont(%x: tensor<1x1x4x2xf32, #rows>) -> tensor<1x1x1x8xf32, #dense> {
  %t = ggml.permute %x {axes = [1, 0, 2, 3]}
    : (tensor<1x1x4x2xf32, #rows>) -> tensor<1x1x2x4xf32, #columns>
  %c = ggml.cont %t : (tensor<1x1x2x4xf32, #columns>) -> tensor<1x1x1x8xf32, #dense>
  return %c : tensor<1x1x1x8xf32, #dense>
}

// -----

// A fill: the value broadcast; ARANGE: a constant.

#x = #ggml.layout<ne = [8, 2, 1, 1], nb = [4, 32, 64, 64], offset = 0>
#four = #ggml.layout<ne = [4, 1, 1, 1], nb = [4, 16, 16, 16], offset = 0>

// CHECK-LABEL: func.func @fill_arange(
// CHECK: hip.constant {value = dense<5.000000e-01> : tensor<1x1x1x1xf32>}
// CHECK: hip.expand
// CHECK: hip.constant {value = dense<{{\[\[\[\[}}0.000000e+00, 1.000000e+00, 2.000000e+00, 3.000000e+00{{\]\]\]\]}}> : tensor<1x1x1x4xf32>}
func.func @fill_arange(%x: tensor<1x1x2x8xf32, #x>)
    -> (tensor<1x1x2x8xf32, #x>, tensor<1x1x1x4xf32, #four>) {
  %filled = ggml.fill %x {value = 0.5 : f32}
    : (tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x>
  %slots = ggml.arange {start = 0.0 : f32, stop = 4.0 : f32, step = 1.0 : f32}
    : () -> tensor<1x1x1x4xf32, #four>
  return %filled, %slots : tensor<1x1x2x8xf32, #x>, tensor<1x1x1x4xf32, #four>
}

// -----

// An F16 fill (a mask's): the value broadcast in F16.

#mask = #ggml.layout<ne = [8, 1, 1, 1], nb = [2, 16, 16, 16], offset = 0>

// CHECK-LABEL: func.func @fill_half(
// CHECK: hip.constant {value = dense<0.000000e+00> : tensor<1x1x1x1xf16>}
// CHECK: hip.expand
// CHECK-SAME: outs(%{{.*}} : tensor<1x1x1x8xf16>)
func.func @fill_half(%x: tensor<1x1x1x8xf16, #mask>) -> tensor<1x1x1x8xf16, #mask> {
  %filled = ggml.fill %x {value = 0.0 : f32}
    : (tensor<1x1x1x8xf16, #mask>) -> tensor<1x1x1x8xf16, #mask>
  return %filled : tensor<1x1x1x8xf16, #mask>
}

// -----

// Rows of a state written through a view of them (llama.cpp zeroing a
// recurrent state's cell): the state with those rows scattered in.

#state = #ggml.layout<ne = [8, 4, 1, 1], nb = [4, 32, 128, 128], offset = 0>
#row = #ggml.layout<ne = [8, 1, 1, 1], nb = [4, 32, 32, 32], offset = 32>

// CHECK-LABEL: func.func @store_row(
// CHECK: %[[ROW:.*]] = hip.constant {value = dense<1> : tensor<1x1xi64>}
// CHECK: hip.scatter_nd(%{{.*}}) ins(%{{.*}}, %[[ROW]], %{{.*}} : tensor<4x8xf32>, tensor<1x1xi64>, tensor<1x8xf32>)
func.func @store_row(%state: tensor<1x1x4x8xf32, #state>)
    -> tensor<1x1x4x8xf32, #state> {
  %row = ggml.view %state : (tensor<1x1x4x8xf32, #state>) -> tensor<1x1x1x8xf32, #row>
  %zeros = ggml.fill %row {in_place = true, value = 0.0 : f32}
    : (tensor<1x1x1x8xf32, #row>) -> tensor<1x1x1x8xf32, #row>
  %cleared = ggml.store %state, %zeros
    : (tensor<1x1x4x8xf32, #state>, tensor<1x1x1x8xf32, #row>) -> tensor<1x1x4x8xf32, #state>
  return %cleared : tensor<1x1x4x8xf32, #state>
}

// -----

// As many rows as the step's tokens (the states a step keeps): their
// indices a range.

#state = #ggml.layout<ne = [8, 16, 1, 1], nb = [4, 32, 512, 512], offset = 0>
#rows = #ggml.layout<ne = [8, 1*s0, 1, 1], nb = [4, 32, 32*s0, 32*s0], offset = 0>

module attributes {ggml.symbols = [{inputs = [{dimension = 1 : i64, input = "rows", scale = 1 : i64}], maximum = 16 : i64, minimum = 1 : i64, name = "s0", type = "index"}]} {
// CHECK-LABEL: func.func @store_rows(
// CHECK: hip.range
// CHECK: hip.scatter_nd
// CHECK-SAME: tensor<16x8xf32>, tensor<?x1xi64>, tensor<?x8xf32>
func.func @store_rows(%state: tensor<1x1x16x8xf32, #state>,
                      %rows: tensor<1x1x?x8xf32, #rows> {ggml.source_name = "rows"})
    -> tensor<1x1x16x8xf32, #state> {
  %stored = ggml.store %state, %rows
    : (tensor<1x1x16x8xf32, #state>, tensor<1x1x?x8xf32, #rows>) -> tensor<1x1x16x8xf32, #state>
  return %stored : tensor<1x1x16x8xf32, #state>
}
}

// -----

// I32 row indices (the slots a convolution's states are written to), as
// they are.

#state = #ggml.layout<ne = [8, 4, 1, 1], nb = [4, 32, 128, 128], offset = 0>
#rows = #ggml.layout<ne = [8, 2, 1, 1], nb = [4, 32, 64, 64], offset = 0>
#ids = #ggml.layout<ne = [2, 1, 1, 1], nb = [4, 8, 8, 8], offset = 0>

// CHECK-LABEL: func.func @set_rows_i32(
// CHECK-NOT: hip.cast
// CHECK: hip.set_rows
// CHECK-SAME: tensor<2xi32>
func.func @set_rows_i32(%state: tensor<1x1x4x8xf32, #state>,
                        %rows: tensor<1x1x2x8xf32, #rows>,
                        %ids: tensor<1x1x1x2xi32, #ids>)
    -> tensor<1x1x4x8xf32, #state> {
  %w = ggml.set_rows %rows, %ids, %state
    : (tensor<1x1x2x8xf32, #rows>, tensor<1x1x1x2xi32, #ids>, tensor<1x1x4x8xf32, #state>) -> tensor<1x1x4x8xf32, #state>
  return %w : tensor<1x1x4x8xf32, #state>
}

// -----

// An RMS norm scaled by a constant (llama.cpp's L2 norm of a gated delta
// rule's query and key), and one nothing scales: hip.rms_norm, its gamma
// the constant.

#x = #ggml.layout<ne = [8, 2, 1, 1], nb = [4, 32, 64, 64], offset = 0>

// CHECK-LABEL: func.func @rms_norm_by_constant(
// CHECK: %[[SCALE:.*]] = hip.constant {value = dense<2.500000e-01> : tensor<8xf32>}
// CHECK: hip.rms_norm(%{{.*}}) ins(%{{.*}}, %[[SCALE]]
// CHECK: %[[ONE:.*]] = hip.constant {value = dense<1.000000e+00> : tensor<8xf32>}
// CHECK: hip.rms_norm(%{{.*}}) ins(%{{.*}}, %[[ONE]]
// CHECK-NOT: hip.mul
func.func @rms_norm_by_constant(%x: tensor<1x1x2x8xf32, #x>)
    -> (tensor<1x1x2x8xf32, #x>, tensor<1x1x2x8xf32, #x>) {
  %n = ggml.rms_norm %x {epsilon = 1.0e-6 : f32}
    : (tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x>
  %s = ggml.scale %n {scale = 0.25 : f32, bias = 0.0 : f32}
    : (tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x>
  %plain = ggml.rms_norm %x {epsilon = 1.0e-6 : f32}
    : (tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x8xf32, #x>
  return %s, %plain : tensor<1x1x2x8xf32, #x>, tensor<1x1x2x8xf32, #x>
}

// -----

// A product by a dense bf16 weight (a multi-token prediction layer's
// gates): read as stored, with scratch to widen it into for many rows.

#w = #ggml.layout<ne = [8, 4, 1, 1], nb = [2, 16, 64, 64], offset = 0>
#x = #ggml.layout<ne = [8, 2, 1, 1], nb = [4, 32, 64, 64], offset = 0>
#y = #ggml.layout<ne = [4, 2, 1, 1], nb = [4, 16, 32, 32], offset = 0>

// CHECK-LABEL: func.func @bf16_weight(
// CHECK: hip.ggml_dense_matmul
// CHECK-SAME: tensor<1x1x4x8xbf16>
// CHECK-SAME: outs(%{{.*}}, %{{.*}} : tensor<1x1x2x4xf32>, tensor<1x1x4x8xf32>)
func.func @bf16_weight(%w: tensor<1x1x4x8xbf16, #w>, %x: tensor<1x1x2x8xf32, #x>)
    -> tensor<1x1x2x4xf32, #y> {
  %y = ggml.mul_mat %w, %x {precision = #ggml.compute_precision<default>, hint = 0 : i64}
    : (tensor<1x1x4x8xbf16, #w>, tensor<1x1x2x8xf32, #x>) -> tensor<1x1x2x4xf32, #y>
  return %y : tensor<1x1x2x4xf32, #y>
}

// -----

// ggml_cast of I32 ids to F32 (DFlash2's selector rows).

#ids = #ggml.layout<ne = [4, 1, 1, 1], nb = [4, 16, 16, 16], offset = 0>

// CHECK-LABEL: func.func @cast_ids(
// CHECK: hip.cast{{.*}}outs(%{{.*}} : tensor<1x1x1x4xf32>)
func.func @cast_ids(%ids: tensor<1x1x1x4xi32, #ids>) -> tensor<1x1x1x4xf32, #ids> {
  %f = ggml.cpy %ids {implicit_destination = true}
    : (tensor<1x1x1x4xi32, #ids>) -> tensor<1x1x1x4xf32, #ids>
  return %f : tensor<1x1x1x4xf32, #ids>
}

// -----

// ggml_cast of I64 row indices to I32 (a state write's, read back by
// GET_ROWS).

#ids64 = #ggml.layout<ne = [4, 1, 1, 1], nb = [8, 32, 32, 32], offset = 0>
#ids32 = #ggml.layout<ne = [4, 1, 1, 1], nb = [4, 16, 16, 16], offset = 0>

// CHECK-LABEL: func.func @narrow_ids(
// CHECK: hip.cast{{.*}}outs(%{{.*}} : tensor<1x1x1x4xi32>)
func.func @narrow_ids(%ids: tensor<1x1x1x4xi64, #ids64>) -> tensor<1x1x1x4xi32, #ids32> {
  %n = ggml.cpy %ids {implicit_destination = true}
    : (tensor<1x1x1x4xi64, #ids64>) -> tensor<1x1x1x4xi32, #ids32>
  return %n : tensor<1x1x1x4xi32, #ids32>
}

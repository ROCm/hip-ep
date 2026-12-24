// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: split-file %s %t
// RUN: hip-mlir-opt %t/block.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=BLOCK
// RUN: hip-mlir-opt %t/state.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=STATE
// RUN: hip-mlir-opt %t/few-rows.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=FEW-ROWS
// RUN: hip-mlir-opt %t/round-trip.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=ROUND-TRIP

// An encoder's products by f16 weights - a graph without state, many rows -
// are f16 products. The conversions around them are row programs' f16 loads
// and stores: the norm, its scale and bias store the first product's f16
// rows; the bias and GELU between the products read and store f16 rows; the
// last bias and the residual read the f16 product. (The layer norm is
// hip.layer_norm, as a GGML norm and its scale and bias convert.)

//--- block.mlir
// BLOCK-LABEL: func.func @encoder(
// BLOCK: %[[N:.*]] = hip.row_program(%{{.*}}) ins(%arg1 : tensor<1x1x64x64xf32>)
// BLOCK-SAME: outs(%{{.*}} : tensor<1x1x64x64xf16>)
// BLOCK: %[[U:.*]] = hip.matmul(%{{.*}}) ins(%[[N]], %arg4 : tensor<1x1x64x64xf16>, tensor<1x1x128x64xf16>)
// BLOCK-SAME: outs(%{{.*}} : tensor<1x1x64x128xf16>) {constant_b, transB = 1 : i64}
// BLOCK: %[[A:.*]] = hip.row_program(%{{.*}}) ins(%[[U]] : tensor<1x1x64x128xf16>)
// BLOCK-SAME: outs(%{{.*}} : tensor<1x1x64x128xf16>)
// BLOCK: %[[D:.*]] = hip.matmul(%{{.*}}) ins(%[[A]], %arg6 : tensor<1x1x64x128xf16>, tensor<1x1x64x128xf16>)
// BLOCK: %[[R:.*]] = hip.row_program(%{{.*}}) ins(%[[D]], %arg1 : tensor<1x1x64x64xf16>, tensor<1x1x64x64xf32>)
// BLOCK-SAME: outs(%{{.*}} : tensor<1x1x64x64xf32>)
// BLOCK-NOT: hip.cast
// BLOCK-NOT: hip.layer_norm
// BLOCK-NOT: hip.gelu
// BLOCK: return %[[R]]
func.func @encoder(%ctx: !hip.context,
                   %x: tensor<1x1x64x64xf32> {ggml.source_kind = "input"},
                   %g: tensor<64xf32> {ggml.source_kind = "constant", ggml.model_weight},
                   %b: tensor<64xf32> {ggml.source_kind = "constant", ggml.model_weight},
                   %w1: tensor<1x1x128x64xf16> {ggml.source_kind = "constant", ggml.model_weight},
                   %b1: tensor<1x1x1x128xf32> {ggml.source_kind = "constant", ggml.model_weight},
                   %w2: tensor<1x1x64x128xf16> {ggml.source_kind = "constant", ggml.model_weight},
                   %b2: tensor<1x1x1x64xf32> {ggml.source_kind = "constant", ggml.model_weight})
    -> tensor<1x1x64x64xf32> {
  %e = tensor.empty() : tensor<1x1x64x64xf32>
  %t = hip.layer_norm(%ctx) ins(%x, %g, %b : tensor<1x1x64x64xf32>, tensor<64xf32>, tensor<64xf32>) outs(%e : tensor<1x1x64x64xf32>) {epsilon = 1.0e-06 : f32} : tensor<1x1x64x64xf32>
  %u = ggml.mul_mat %w1, %t {hint = 0 : i64, precision = #ggml.compute_precision<default>} : (tensor<1x1x128x64xf16>, tensor<1x1x64x64xf32>) -> tensor<1x1x64x128xf32>
  %v = ggml.add %u, %b1 : (tensor<1x1x64x128xf32>, tensor<1x1x1x128xf32>) -> tensor<1x1x64x128xf32>
  %a = ggml.unary %v {unary_kind = #ggml.unary_kind<gelu>} : (tensor<1x1x64x128xf32>) -> tensor<1x1x64x128xf32>
  %d = ggml.mul_mat %w2, %a {hint = 0 : i64, precision = #ggml.compute_precision<default>} : (tensor<1x1x64x128xf16>, tensor<1x1x64x128xf32>) -> tensor<1x1x64x64xf32>
  %f = ggml.add %d, %b2 : (tensor<1x1x64x64xf32>, tensor<1x1x1x64xf32>) -> tensor<1x1x64x64xf32>
  %r = ggml.add %f, %x : (tensor<1x1x64x64xf32>, tensor<1x1x64x64xf32>) -> tensor<1x1x64x64xf32>
  return %r : tensor<1x1x64x64xf32>
}

//--- state.mlir
// A graph with state is a decoder's: its products keep f32 rows.
// STATE-LABEL: func.func @decode(
// STATE: hip.matmul(%{{.*}}) ins(%arg1, %arg2 : tensor<1x1x64x64xf32>, tensor<1x1x128x64xf16>)
// STATE-SAME: outs(%{{.*}} : tensor<1x1x64x128xf32>)
// STATE-NOT: hip.cast
// STATE: hip.add
func.func @decode(%x: tensor<1x1x64x64xf32> {ggml.source_kind = "input"},
                  %w: tensor<1x1x128x64xf16> {ggml.source_kind = "constant", ggml.model_weight},
                  %b: tensor<1x1x1x128xf32> {ggml.source_kind = "constant", ggml.model_weight},
                  %cache: tensor<1x1x4x128xf32> {ggml.source_kind = "state"})
    -> (tensor<1x1x64x128xf32>, tensor<1x1x4x128xf32>) {
  %u = ggml.mul_mat %w, %x {hint = 0 : i64, precision = #ggml.compute_precision<default>} : (tensor<1x1x128x64xf16>, tensor<1x1x64x64xf32>) -> tensor<1x1x64x128xf32>
  %v = ggml.add %u, %b : (tensor<1x1x64x128xf32>, tensor<1x1x1x128xf32>) -> tensor<1x1x64x128xf32>
  return %v, %cache : tensor<1x1x64x128xf32>, tensor<1x1x4x128xf32>
}

//--- few-rows.mlir
// Fewer rows than an f16 product pays for: f32 rows.
// FEW-ROWS-LABEL: func.func @few_rows(
// FEW-ROWS: hip.matmul(%{{.*}}) ins(%arg1, %arg2 : tensor<1x1x8x64xf32>, tensor<1x1x128x64xf16>)
// FEW-ROWS-SAME: outs(%{{.*}} : tensor<1x1x8x128xf32>)
// FEW-ROWS-NOT: hip.cast
func.func @few_rows(%x: tensor<1x1x8x64xf32> {ggml.source_kind = "input"},
                    %w: tensor<1x1x128x64xf16> {ggml.source_kind = "constant", ggml.model_weight},
                    %b: tensor<1x1x1x128xf32> {ggml.source_kind = "constant", ggml.model_weight})
    -> tensor<1x1x8x128xf32> {
  %u = ggml.mul_mat %w, %x {hint = 0 : i64, precision = #ggml.compute_precision<default>} : (tensor<1x1x128x64xf16>, tensor<1x1x8x64xf32>) -> tensor<1x1x8x128xf32>
  %v = ggml.add %u, %b : (tensor<1x1x8x128xf32>, tensor<1x1x1x128xf32>) -> tensor<1x1x8x128xf32>
  return %v : tensor<1x1x8x128xf32>
}
#prod = #ggml.layout<ne = [128, 64, 1, 1], nb = [4, 512, 32768, 32768], offset = 0>
#heads = #ggml.layout<ne = [64, 2, 64, 1], nb = [4, 256, 512, 32768], offset = 0>
#heads16 = #ggml.layout<ne = [64, 2, 64, 1], nb = [2, 128, 256, 16384], offset = 0>

//--- round-trip.mlir
// An f16 product's rows reshaped into heads and copied to f16 (attention's
// keys): the f16 rows reshaped, no widening and narrowing again.
// ROUND-TRIP-LABEL: func.func @round_trip(
// ROUND-TRIP: %[[U:.*]] = hip.matmul
// ROUND-TRIP-SAME: outs(%{{.*}} : tensor<1x1x64x128xf16>)
// ROUND-TRIP-NEXT: %[[H:.*]] = tensor.reshape %[[U]]
// ROUND-TRIP-SAME: -> tensor<1x64x2x64xf16>
// ROUND-TRIP-NOT: hip.cast
// ROUND-TRIP: return %[[H]]
#prod = #ggml.layout<ne = [128, 64, 1, 1], nb = [4, 512, 32768, 32768], offset = 0>
#heads = #ggml.layout<ne = [64, 2, 64, 1], nb = [4, 256, 512, 32768], offset = 0>
#heads16 = #ggml.layout<ne = [64, 2, 64, 1], nb = [2, 128, 256, 16384], offset = 0>
func.func @round_trip(%x: tensor<1x1x64x64xf32> {ggml.source_kind = "input"},
                      %w: tensor<1x1x128x64xf16> {ggml.source_kind = "constant", ggml.model_weight})
    -> tensor<1x64x2x64xf16, #heads16> {
  %u = ggml.mul_mat %w, %x {hint = 0 : i64, precision = #ggml.compute_precision<default>} : (tensor<1x1x128x64xf16>, tensor<1x1x64x64xf32>) -> tensor<1x1x64x128xf32, #prod>
  %r = ggml.reshape %u : (tensor<1x1x64x128xf32, #prod>) -> tensor<1x64x2x64xf32, #heads>
  %h = ggml.cpy %r {implicit_destination = true} : (tensor<1x64x2x64xf32, #heads>) -> tensor<1x64x2x64xf16, #heads16>
  return %h : tensor<1x64x2x64xf16, #heads16>
}

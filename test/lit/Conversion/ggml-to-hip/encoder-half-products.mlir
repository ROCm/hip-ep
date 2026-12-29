// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: split-file %s %t
// RUN: hip-mlir-opt %t/block.mlir --convert-ggml-to-hip | FileCheck %s --check-prefix=BLOCK
// RUN: hip-mlir-opt %t/state.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=STATE
// RUN: hip-mlir-opt %t/few-rows.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=FEW-ROWS
// RUN: hip-mlir-opt %t/round-trip.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=ROUND-TRIP
// RUN: hip-mlir-opt %t/clamps.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=CLAMPS
// RUN: hip-mlir-opt %t/clamped-mlp.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=CLAMPED-MLP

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

//--- clamps.mlir
// A product's operand and result clamped (a vision encoder's clippable
// projections): the operand's clamp is the program that stores its f16
// rows, the result's the program that reads the f16 product - each clamp a
// minimum and a maximum by its bounds, no elementwise op or cast between.
// CLAMPS-LABEL: func.func @clamps(
// CLAMPS: %[[I:.*]] = hip.row_program(%{{.*}}) ins(%arg1 : tensor<1x1x64x64xf32>)
// CLAMPS-SAME: vectors(%{{.*}}, %{{.*}} : tensor<1xf32>, tensor<1xf32>)
// CLAMPS-SAME: outs(%{{.*}} : tensor<1x1x64x64xf16>)
// CLAMPS-SAME: code = array<i32: 0, 0, 0, 0, 13, 0, 0, 0, 14, 0, 0, 1, 12, 0, 0, 0>
// CLAMPS: %[[P:.*]] = hip.matmul(%{{.*}}) ins(%[[I]], %arg2 : tensor<1x1x64x64xf16>, tensor<1x1x128x64xf16>)
// CLAMPS: %[[O:.*]] = hip.row_program(%{{.*}}) ins(%[[P]] : tensor<1x1x64x128xf16>)
// CLAMPS-SAME: outs(%{{.*}} : tensor<1x1x64x128xf32>)
// CLAMPS-SAME: code = array<i32: 0, 0, 0, 0, 13, 0, 0, 0, 14, 0, 0, 1, 7, 0, 0, 0>
// CLAMPS-NOT: hip.min
// CLAMPS-NOT: hip.max
// CLAMPS-NOT: hip.cast
// CLAMPS: return %[[O]]
func.func @clamps(%x: tensor<1x1x64x64xf32> {ggml.source_kind = "input"},
                  %w: tensor<1x1x128x64xf16> {ggml.source_kind = "constant", ggml.model_weight})
    -> tensor<1x1x64x128xf32> {
  %i = ggml.clamp %x {maximum = 6.0 : f32, minimum = -6.5 : f32} : (tensor<1x1x64x64xf32>) -> tensor<1x1x64x64xf32>
  %u = ggml.mul_mat %w, %i {hint = 0 : i64, precision = #ggml.compute_precision<default>} : (tensor<1x1x128x64xf16>, tensor<1x1x64x64xf32>) -> tensor<1x1x64x128xf32>
  %o = ggml.clamp %u {maximum = 10.0 : f32, minimum = -11.0 : f32} : (tensor<1x1x64x128xf32>) -> tensor<1x1x64x128xf32>
  return %o : tensor<1x1x64x128xf32>
}

//--- clamped-mlp.mlir
// One row clamped alike for two products (a query's and a key's): one
// clamp, its f16 rows read by both. A gated GELU between clamps (an
// encoder's MLP): the GELU of the clamped gate product, its product by the
// clamped up product and the clamp of that, one program reading the two
// f16 products and writing the down product's f16 operand.
// CLAMPED-MLP-LABEL: func.func @clamped_mlp(
// CLAMPED-MLP: %[[I:.*]] = hip.row_program(%{{.*}}) ins(%arg1 : tensor<1x1x64x64xf32>)
// CLAMPED-MLP-SAME: outs(%{{.*}} : tensor<1x1x64x64xf16>)
// CLAMPED-MLP: %[[G:.*]] = hip.matmul(%{{.*}}) ins(%[[I]], %arg2
// CLAMPED-MLP: %[[U:.*]] = hip.matmul(%{{.*}}) ins(%[[I]], %arg3
// CLAMPED-MLP: %[[A:.*]] = hip.row_program(%{{.*}}) ins(%[[G]], %[[U]] : tensor<1x1x64x128xf16>, tensor<1x1x64x128xf16>)
// CLAMPED-MLP-SAME: outs(%{{.*}} : tensor<1x1x64x128xf16>)
// CLAMPED-MLP-NOT: hip.gelu
// CLAMPED-MLP-NOT: hip.min
// CLAMPED-MLP-NOT: hip.cast
// CLAMPED-MLP: hip.matmul(%{{.*}}) ins(%[[A]], %arg4
func.func @clamped_mlp(%x: tensor<1x1x64x64xf32> {ggml.source_kind = "input"},
                       %wg: tensor<1x1x128x64xf16> {ggml.source_kind = "constant", ggml.model_weight},
                       %wu: tensor<1x1x128x64xf16> {ggml.source_kind = "constant", ggml.model_weight},
                       %wd: tensor<1x1x64x128xf16> {ggml.source_kind = "constant", ggml.model_weight})
    -> tensor<1x1x64x64xf32> {
  %i1 = ggml.clamp %x {maximum = 6.0 : f32, minimum = -6.5 : f32} : (tensor<1x1x64x64xf32>) -> tensor<1x1x64x64xf32>
  %g = ggml.mul_mat %wg, %i1 {hint = 0 : i64, precision = #ggml.compute_precision<default>} : (tensor<1x1x128x64xf16>, tensor<1x1x64x64xf32>) -> tensor<1x1x64x128xf32>
  %i2 = ggml.clamp %x {maximum = 6.0 : f32, minimum = -6.5 : f32} : (tensor<1x1x64x64xf32>) -> tensor<1x1x64x64xf32>
  %u = ggml.mul_mat %wu, %i2 {hint = 0 : i64, precision = #ggml.compute_precision<default>} : (tensor<1x1x128x64xf16>, tensor<1x1x64x64xf32>) -> tensor<1x1x64x128xf32>
  %gc = ggml.clamp %g {maximum = 9.0 : f32, minimum = -9.0 : f32} : (tensor<1x1x64x128xf32>) -> tensor<1x1x64x128xf32>
  %uc = ggml.clamp %u {maximum = 8.0 : f32, minimum = -8.0 : f32} : (tensor<1x1x64x128xf32>) -> tensor<1x1x64x128xf32>
  %a = ggml.unary %gc {unary_kind = #ggml.unary_kind<gelu>} : (tensor<1x1x64x128xf32>) -> tensor<1x1x64x128xf32>
  %h = ggml.mul %a, %uc : (tensor<1x1x64x128xf32>, tensor<1x1x64x128xf32>) -> tensor<1x1x64x128xf32>
  %hc = ggml.clamp %h {maximum = 7.0 : f32, minimum = -7.0 : f32} : (tensor<1x1x64x128xf32>) -> tensor<1x1x64x128xf32>
  %d = ggml.mul_mat %wd, %hc {hint = 0 : i64, precision = #ggml.compute_precision<default>} : (tensor<1x1x64x128xf16>, tensor<1x1x64x128xf32>) -> tensor<1x1x64x64xf32>
  return %d : tensor<1x1x64x64xf32>
}

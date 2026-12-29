// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: split-file %s %t
// RUN: hip-mlir-opt %t/accumulation.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=ACC
// RUN: hip-mlir-opt %t/quantized-kept.mlir --hip-add-context-arg --convert-ggml-to-hip --verify-diagnostics
// RUN: hip-mlir-opt %t/experts-kept.mlir --hip-add-context-arg --convert-ggml-to-hip --verify-diagnostics
// RUN: hip-mlir-opt %t/half-f32.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=HALF-F32
// RUN: hip-mlir-opt %t/half-f32-row.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=HALF-F32-ROW
// RUN: hip-mlir-opt %t/half-kept.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=HALF-KEPT
// RUN: hip-mlir-opt %t/half-bf16.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=HALF
// RUN: hip-mlir-opt %t/half-f16.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=HALF-F16
// RUN: hip-mlir-opt %t/bf16-kept.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=BF16
// RUN: hip-mlir-opt %t/bf16-product.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=BF16-PRODUCT
// RUN: hip-mlir-opt %t/bf16-f16.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=BF16-F16

// A product's precisions (ggml_prec_set_acc, ggml_prec_set_src) choose the
// fastest product that keeps them (MulMatProducts.h): what each product
// converts its activations and result to, against what they allow. A
// product by a quantized weight quantizes its activations to Q8_1, so
// activations kept above 8 bits keep it off the lowering.

//--- accumulation.mlir
// A quantized weight's product with BF16 accumulation (a Pixtral encoder's)
// and activations allowed 8 bits (llama.cpp's W4A4 policy).
// ACC: hip.kquant_matmul
// ACC-NOT: ggml.
#weight = #ggml.layout<ne = [256, 65, 1, 1], nb = [144, 144, 9360, 9360], offset = 0, storage = "q4_K">
#input = #ggml.layout<ne = [256, 128, 1, 1], nb = [4, 1024, 131072, 131072], offset = 0>
#output = #ggml.layout<ne = [65, 128, 1, 1], nb = [4, 260, 33280, 33280], offset = 0>
module attributes {ggml.schema = "hip-ggml-graph-v1"} {
  func.func @main_graph(
      %w: tensor<1x1x65x256xf32, #weight> {ggml.io_kind = "runtime", ggml.io_name = "runtime.0", ggml.source_kind = "constant"},
      %a: tensor<1x1x128x256xf32, #input> {ggml.io_kind = "runtime", ggml.io_name = "runtime.1", ggml.source_kind = "input"})
      -> (tensor<1x1x128x65xf32, #output> {ggml.io_kind = "model_output", ggml.io_name = "output.0"}) {
    %r = ggml.mul_mat %w, %a {precision = #ggml.compute_precision<bf16>, hint = 0 : i64, source_precision = #ggml.source_precision<q8>} :
      (tensor<1x1x65x256xf32, #weight>, tensor<1x1x128x256xf32, #input>) -> tensor<1x1x128x65xf32, #output>
    return %r : tensor<1x1x128x65xf32, #output>
  }
}

//--- quantized-kept.mlir
// Its activations kept in F32: the product would quantize them.
#weight = #ggml.layout<ne = [256, 65, 1, 1], nb = [144, 144, 9360, 9360], offset = 0, storage = "q4_K">
#input = #ggml.layout<ne = [256, 128, 1, 1], nb = [4, 1024, 131072, 131072], offset = 0>
#output = #ggml.layout<ne = [65, 128, 1, 1], nb = [4, 260, 33280, 33280], offset = 0>
module attributes {ggml.schema = "hip-ggml-graph-v1"} {
  func.func @main_graph(
      %w: tensor<1x1x65x256xf32, #weight> {ggml.io_kind = "runtime", ggml.io_name = "runtime.0", ggml.source_kind = "constant"},
      %a: tensor<1x1x128x256xf32, #input> {ggml.io_kind = "runtime", ggml.io_name = "runtime.1", ggml.source_kind = "input"})
      -> (tensor<1x1x128x65xf32, #output> {ggml.io_kind = "model_output", ggml.io_name = "output.0"}) {
    // expected-error@+2 {{HIP lowering does not take the product's parameters: no product keeps the precisions it asks for}}
    // expected-error@+1 {{failed to legalize operation 'ggml.mul_mat'}}
    %r = ggml.mul_mat %w, %a {precision = #ggml.compute_precision<default>, hint = 0 : i64, source_precision = #ggml.source_precision<f32>} :
      (tensor<1x1x65x256xf32, #weight>, tensor<1x1x128x256xf32, #input>) -> tensor<1x1x128x65xf32, #output>
    return %r : tensor<1x1x128x65xf32, #output>
  }
}

//--- experts-kept.mlir
// The experts' products alike.
#w = #ggml.layout<ne = [256, 32, 2, 1], nb = [144, 144, 4608, 9216], offset = 0, storage = "q4_K">
#x = #ggml.layout<ne = [256, 1, 2, 1], nb = [4, 1024, 1024, 2048], offset = 0>
#ids = #ggml.layout<ne = [2, 2, 1, 1], nb = [4, 8, 16, 16], offset = 0>
#r = #ggml.layout<ne = [32, 2, 2, 1], nb = [4, 128, 256, 512], offset = 0>
func.func @main_graph(
    %w: tensor<1x2x32x256xf32, #w> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
    %x: tensor<1x2x1x256xf32, #x>, %ids: tensor<1x1x2x2xi32, #ids>)
    -> tensor<1x2x2x32xf32, #r> {
  // expected-error@+2 {{HIP lowering does not take the product's parameters: no product keeps the precisions it asks for}}
  // expected-error@+1 {{failed to legalize operation 'ggml.mul_mat_id'}}
  %p = ggml.mul_mat_id %w, %x, %ids {source_precision = #ggml.source_precision<bf16>} : (tensor<1x2x32x256xf32, #w>, tensor<1x2x1x256xf32, #x>, tensor<1x1x2x2xi32, #ids>) -> tensor<1x2x2x32xf32, #r>
  return %p : tensor<1x2x2x32xf32, #r>
}

//--- half-f32.mlir
// An encoder's product by an f16 weight with an F32 result: f32 rows by the
// weight widened here, so that the runtime's product of many rows is an f32
// one rather than its scaled f16 one.
// HALF-F32: %[[W:.*]] = hip.cast(%{{.*}}) ins(%arg2 : tensor<1x1x128x64xf16>) outs(%{{.*}} : tensor<1x1x128x64xf32>)
// HALF-F32: hip.matmul(%{{.*}}) ins(%arg1, %[[W]] : tensor<1x1x64x64xf32>, tensor<1x1x128x64xf32>)
// HALF-F32-SAME: outs(%{{.*}} : tensor<1x1x64x128xf32>) {transB = 1 : i64}
func.func @half_f32(%x: tensor<1x1x64x64xf32> {ggml.source_kind = "input"},
                    %w: tensor<1x1x128x64xf16> {ggml.source_kind = "constant", ggml.model_weight})
    -> tensor<1x1x64x128xf32> {
  %u = ggml.mul_mat %w, %x {hint = 0 : i64, precision = #ggml.compute_precision<f32>} : (tensor<1x1x128x64xf16>, tensor<1x1x64x64xf32>) -> tensor<1x1x64x128xf32>
  return %u : tensor<1x1x64x128xf32>
}

//--- half-f32-row.mlir
// The same of one row (a decode step's): the runtime reads the f16 weight as
// stored, in f32, so it is not converted.
// HALF-F32-ROW-NOT: hip.cast
// HALF-F32-ROW: hip.matmul(%{{.*}}) ins(%arg1, %arg2 : tensor<1x1x1x64xf32>, tensor<1x1x128x64xf16>)
func.func @half_f32_row(%x: tensor<1x1x1x64xf32> {ggml.source_kind = "input"},
                        %w: tensor<1x1x128x64xf16> {ggml.source_kind = "constant", ggml.model_weight})
    -> tensor<1x1x1x128xf32> {
  %u = ggml.mul_mat %w, %x {hint = 0 : i64, precision = #ggml.compute_precision<f32>} : (tensor<1x1x128x64xf16>, tensor<1x1x1x64xf32>) -> tensor<1x1x1x128xf32>
  return %u : tensor<1x1x1x128xf32>
}

//--- half-kept.mlir
// Its activations kept above f16 (bf16 at least): the bf16 product.
// HALF-KEPT: hip.matmul(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x1x64x64xbf16>, tensor<1x1x128x64xbf16>)
func.func @half_kept(%x: tensor<1x1x64x64xf32> {ggml.source_kind = "input"},
                     %w: tensor<1x1x128x64xf16> {ggml.source_kind = "constant", ggml.model_weight})
    -> tensor<1x1x64x128xf32> {
  %u = ggml.mul_mat %w, %x {hint = 0 : i64, precision = #ggml.compute_precision<default>, source_precision = #ggml.source_precision<bf16>} : (tensor<1x1x128x64xf16>, tensor<1x1x64x64xf32>) -> tensor<1x1x64x128xf32>
  return %u : tensor<1x1x64x128xf32>
}

//--- half-bf16.mlir
// With BF16 accumulation (more range than f16's) an encoder's product by an
// f16 weight is a bf16 one, its rows and the weight narrowed to bf16, as
// ggml-hip computes it.
// HALF-DAG: hip.cast(%{{.*}}) ins(%arg1 : tensor<1x1x64x64xf32>) outs(%{{.*}} : tensor<1x1x64x64xbf16>)
// HALF-DAG: hip.cast(%{{.*}}) ins(%arg2 : tensor<1x1x128x64xf16>) outs(%{{.*}} : tensor<1x1x128x64xbf16>)
// HALF: hip.matmul(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x1x64x64xbf16>, tensor<1x1x128x64xbf16>)
// HALF-SAME: outs(%{{.*}} : tensor<1x1x64x128xbf16>)
func.func @half_bf16(%x: tensor<1x1x64x64xf32> {ggml.source_kind = "input"},
                     %w: tensor<1x1x128x64xf16> {ggml.source_kind = "constant", ggml.model_weight})
    -> tensor<1x1x64x128xf32> {
  %u = ggml.mul_mat %w, %x {hint = 0 : i64, precision = #ggml.compute_precision<bf16>} : (tensor<1x1x128x64xf16>, tensor<1x1x64x64xf32>) -> tensor<1x1x64x128xf32>
  return %u : tensor<1x1x64x128xf32>
}

//--- half-f16.mlir
// With F16 accumulation it is the explicit f16 product.
// HALF-F16: hip.cast(%{{.*}}) ins(%arg1 : tensor<1x1x64x64xf32>)
// HALF-F16: hip.matmul(%{{.*}}) ins(%{{.*}}, %arg2 : tensor<1x1x64x64xf16>, tensor<1x1x128x64xf16>)
// HALF-F16-SAME: outs(%{{.*}} : tensor<1x1x64x128xf16>)
func.func @half_f16(%x: tensor<1x1x64x64xf32> {ggml.source_kind = "input"},
                    %w: tensor<1x1x128x64xf16> {ggml.source_kind = "constant", ggml.model_weight})
    -> tensor<1x1x64x128xf32> {
  %u = ggml.mul_mat %w, %x {hint = 0 : i64, precision = #ggml.compute_precision<f16>} : (tensor<1x1x128x64xf16>, tensor<1x1x64x64xf32>) -> tensor<1x1x64x128xf32>
  return %u : tensor<1x1x64x128xf32>
}

//--- bf16-kept.mlir
// A bf16 weight's product of activations kept in F32: the weight widened, the
// activations F32.
// BF16: hip.matmul(%{{.*}}) ins(%arg1, %arg2 : tensor<1x1x64x64xf32>, tensor<1x1x128x64xbf16>)
// BF16-SAME: outs(%{{.*}} : tensor<1x1x64x128xf32>)
func.func @bf16_kept(%x: tensor<1x1x64x64xf32> {ggml.source_kind = "input"},
                     %w: tensor<1x1x128x64xbf16> {ggml.source_kind = "constant", ggml.model_weight})
    -> tensor<1x1x64x128xf32> {
  %u = ggml.mul_mat %w, %x {hint = 0 : i64, precision = #ggml.compute_precision<f32>, source_precision = #ggml.source_precision<f32>} : (tensor<1x1x128x64xbf16>, tensor<1x1x64x64xf32>) -> tensor<1x1x64x128xf32>
  return %u : tensor<1x1x64x128xf32>
}

//--- bf16-product.mlir
// An encoder's product by a bf16 weight with BF16 accumulation (MiMo-VL's):
// hipBLASLt's bf16 product of its rows rounded to bf16, as ggml-hip makes it.
// BF16-PRODUCT: %[[ROWS:.*]] = hip.cast(%{{.*}}) ins(%arg1 : tensor<1x1x64x64xf32>)
// BF16-PRODUCT-SAME: outs(%{{.*}} : tensor<1x1x64x64xbf16>)
// BF16-PRODUCT: %[[P:.*]] = hip.matmul(%{{.*}}) ins(%[[ROWS]], %arg2 : tensor<1x1x64x64xbf16>, tensor<1x1x128x64xbf16>)
// BF16-PRODUCT-SAME: outs(%{{.*}} : tensor<1x1x64x128xbf16>)
// BF16-PRODUCT: hip.cast(%{{.*}}) ins(%[[P]] : tensor<1x1x64x128xbf16>)
func.func @bf16_product(%x: tensor<1x1x64x64xf32> {ggml.source_kind = "input"},
                        %w: tensor<1x1x128x64xbf16> {ggml.source_kind = "constant", ggml.model_weight})
    -> tensor<1x1x64x128xf32> {
  %u = ggml.mul_mat %w, %x {hint = 0 : i64, precision = #ggml.compute_precision<bf16>} : (tensor<1x1x128x64xbf16>, tensor<1x1x64x64xf32>) -> tensor<1x1x64x128xf32>
  return %u : tensor<1x1x64x128xf32>
}

//--- bf16-f16.mlir
// F16 accumulation allows bf16 too (GGML ranks BF16 above F16): the bf16
// product.
// BF16-F16: hip.matmul(%{{.*}}) ins(%{{.*}}, %arg2 : tensor<1x1x64x64xbf16>, tensor<1x1x128x64xbf16>)
func.func @bf16_f16(%x: tensor<1x1x64x64xf32> {ggml.source_kind = "input"},
                    %w: tensor<1x1x128x64xbf16> {ggml.source_kind = "constant", ggml.model_weight})
    -> tensor<1x1x64x128xf32> {
  %u = ggml.mul_mat %w, %x {hint = 0 : i64, precision = #ggml.compute_precision<f16>} : (tensor<1x1x128x64xbf16>, tensor<1x1x64x64xf32>) -> tensor<1x1x64x128xf32>
  return %u : tensor<1x1x64x128xf32>
}

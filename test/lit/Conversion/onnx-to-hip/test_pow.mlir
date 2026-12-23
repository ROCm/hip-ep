// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify ONNX Pow with a constant scalar exponent lowers to hip.pow with the
// exponent as an attribute. Rewriting the exponents that hip.mul / hip.sqrt /
// hip.reciprocal express is the hip-normalize pass (test/lit/Transforms/
// normalize-pow.mlir), not this conversion.
//
// Covered exponent sources (PowToHip reads the constant behind casts):
//   * arith.constant (this file's hand-written tests)
//   * onnx.Constant (production form), with externalization off and on
//   * onnx.Cast / onnx.CastLike wrapping either of the above (Gemma-3 inlined
//     Gelu, SAM LayerNorm2d — ORT emits the literal as f32 and casts to the
//     activation dtype)
// An integer base is accepted only for an integer exponent hip-normalize can
// multiply out; a runtime exponent stays an onnx.Pow.
// ============================================================================

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s
// RUN: mkdir -p %t && hip-mlir-opt %s --hip-add-context-arg \
// RUN:   --convert-onnx-to-hip \
// RUN:   --hip-externalize-constants="externalize-min-num-elements=1 externalize-output-dir=%t" \
// RUN:   | FileCheck %s --check-prefix=EXTERN

module {
  // Dummy entry point required by generateModuleMetadata.
  func.func @main_graph(%arg0: tensor<4x8xf16>) -> tensor<4x8xf16> {
    return %arg0 : tensor<4x8xf16>
  }

  // Test 1: Pow(x, 2) -> hip.pow with exponent 2.
  func.func @test_pow_square(%arg0: tensor<4x8xf16>) -> tensor<4x8xf16> {
    %exp = arith.constant dense<2.0> : tensor<f16>
    %0 = "onnx.Pow"(%arg0, %exp) : (tensor<4x8xf16>, tensor<f16>) -> tensor<4x8xf16>
    return %0 : tensor<4x8xf16>
  }
  // CHECK-LABEL: func.func @test_pow_square
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[ARG:.*]]: tensor<4x8xf16>) -> tensor<4x8xf16>
  // CHECK-NOT: onnx.Pow
  // CHECK: %[[INIT:.*]] = tensor.empty() : tensor<4x8xf16>
  // CHECK: %[[RES:.*]] = hip.pow(%[[CTX]]) ins(%[[ARG]] : tensor<4x8xf16>) outs(%[[INIT]] : tensor<4x8xf16>)
  // CHECK-SAME: exponent = 2.000000e+00 : f64
  // CHECK: return %[[RES]] : tensor<4x8xf16>

  // Test 2: Pow(x, -0.5) keeps its exponent for hip-normalize.
  func.func @test_pow_inverse_sqrt(%arg0: tensor<128xf32>) -> tensor<128xf32> {
    %exp = arith.constant dense<-5.000000e-01> : tensor<f32>
    %0 = "onnx.Pow"(%arg0, %exp) : (tensor<128xf32>, tensor<f32>) -> tensor<128xf32>
    return %0 : tensor<128xf32>
  }
  // CHECK-LABEL: func.func @test_pow_inverse_sqrt
  // CHECK-NOT: onnx.Pow
  // CHECK: hip.pow
  // CHECK-SAME: exponent = -5.000000e-01 : f64

  // Test 3: Dynamic-shape Pow(x, 2) -> tensor.dim + tensor.empty(dyn) + hip.pow.
  func.func @test_pow_dynamic(%arg0: tensor<?x?xf16>) -> tensor<?x?xf16> {
    %exp = arith.constant dense<2.0> : tensor<f16>
    %0 = "onnx.Pow"(%arg0, %exp) : (tensor<?x?xf16>, tensor<f16>) -> tensor<?x?xf16>
    return %0 : tensor<?x?xf16>
  }
  // CHECK-LABEL: func.func @test_pow_dynamic
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[ARG:.*]]: tensor<?x?xf16>) -> tensor<?x?xf16>
  // CHECK-NOT: onnx.Pow
  // CHECK-DAG: %[[C0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[C1:.*]] = arith.constant 1 : index
  // CHECK: %[[DIM0:.*]] = tensor.dim %[[ARG]], %[[C0]] : tensor<?x?xf16>
  // CHECK: %[[DIM1:.*]] = tensor.dim %[[ARG]], %[[C1]] : tensor<?x?xf16>
  // CHECK: %[[INIT:.*]] = tensor.empty(%[[DIM0]], %[[DIM1]]) : tensor<?x?xf16>
  // CHECK: hip.pow(%[[CTX]]) ins(%[[ARG]] : tensor<?x?xf16>) outs(%[[INIT]] : tensor<?x?xf16>)
  // CHECK-SAME: exponent = 2.000000e+00 : f64

  // Test 4: Cast-wrapped exponent (arith.constant source). PowToHip peeks
  // through `onnx.Cast` to read the underlying constant.
  func.func @test_pow_cast_exp(%arg0: tensor<4x8xf16>) -> tensor<4x8xf16> {
    %c = arith.constant dense<2.0> : tensor<f32>
    %cast = "onnx.Cast"(%c) {to = 10 : si64} : (tensor<f32>) -> tensor<f16>
    %0 = "onnx.Pow"(%arg0, %cast) : (tensor<4x8xf16>, tensor<f16>) -> tensor<4x8xf16>
    return %0 : tensor<4x8xf16>
  }
  // CHECK-LABEL: func.func @test_pow_cast_exp
  // CHECK-NOT: onnx.Pow
  // CHECK: hip.pow
  // CHECK-SAME: exponent = 2.000000e+00 : f64

  // Test 5: Production form — onnx.Constant exponent (Pow(x, 3)) wrapped in
  // onnx.Cast. Validates the actual SAM `output_upscaling.1/Pow` pattern.
  // Verified BOTH with externalization off (CHECK) AND on (EXTERN), so the
  // exponent is read before the externalizer moves its value into the
  // constants file.
  func.func @test_pow_onnx_const_cast(%arg0: tensor<1x64x128x128xf16>) -> tensor<1x64x128x128xf16> {
    %c = "onnx.Constant"() {value = dense<3.0> : tensor<f32>} : () -> tensor<f32>
    %ec = "onnx.Cast"(%c) {to = 10 : si64} : (tensor<f32>) -> tensor<f16>
    %0 = "onnx.Pow"(%arg0, %ec) {onnx_node_name = "/output_upscaling.1/Pow"} : (tensor<1x64x128x128xf16>, tensor<f16>) -> tensor<1x64x128x128xf16>
    return %0 : tensor<1x64x128x128xf16>
  }
  // CHECK-LABEL:  func.func @test_pow_onnx_const_cast
  // CHECK-NOT:    onnx.Pow
  // CHECK:        hip.pow
  // CHECK-SAME:   exponent = 3.000000e+00 : f64
  // EXTERN-LABEL: func.func @test_pow_onnx_const_cast
  // EXTERN-NOT:   onnx.Pow
  // EXTERN:       hip.pow
  // EXTERN-SAME:  exponent = 3.000000e+00 : f64

  // Test 6: a fractional exponent. 0.25 is exact in f32 and f64.
  func.func @test_pow_fractional(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %exp = arith.constant dense<2.500000e-01> : tensor<f32>
    %0 = "onnx.Pow"(%arg0, %exp) : (tensor<4x8xf32>, tensor<f32>) -> tensor<4x8xf32>
    return %0 : tensor<4x8xf32>
  }
  // CHECK-LABEL: func.func @test_pow_fractional
  // CHECK-NOT: onnx.Pow
  // CHECK: hip.pow
  // CHECK-SAME: exponent = 2.500000e-01 : f64

  // Test 7: a splat exponent of any shape counts as a scalar when the base
  // shape is preserved.
  func.func @test_pow_splat_exp(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %exp = arith.constant dense<2.000000e+00> : tensor<8xf32>
    %0 = "onnx.Pow"(%arg0, %exp) : (tensor<4x8xf32>, tensor<8xf32>) -> tensor<4x8xf32>
    return %0 : tensor<4x8xf32>
  }
  // CHECK-LABEL: func.func @test_pow_splat_exp
  // CHECK-NOT: onnx.Pow
  // CHECK: hip.pow
  // CHECK-SAME: exponent = 2.000000e+00 : f64

  // Test 7b: a runtime exponent is not a compile-time scalar.
  func.func @test_pow_runtime_exp(%arg0: tensor<4x8xf32>, %arg1: tensor<f32>) -> tensor<4x8xf32> {
    %0 = "onnx.Pow"(%arg0, %arg1) : (tensor<4x8xf32>, tensor<f32>) -> tensor<4x8xf32>
    return %0 : tensor<4x8xf32>
  }
  // CHECK-LABEL: func.func @test_pow_runtime_exp
  // CHECK: onnx.Pow
  // CHECK-NOT: hip.pow

  // Test 8: an integer base with an integer exponent becomes hip.pow, which
  // hip-normalize multiplies out.
  func.func @test_pow_int_base(%arg0: tensor<4x8xi32>) -> tensor<4x8xi32> {
    %exp = arith.constant dense<3> : tensor<i32>
    %0 = "onnx.Pow"(%arg0, %exp) : (tensor<4x8xi32>, tensor<i32>) -> tensor<4x8xi32>
    return %0 : tensor<4x8xi32>
  }
  // CHECK-LABEL: func.func @test_pow_int_base
  // CHECK-NOT: onnx.Pow
  // CHECK: hip.pow
  // CHECK-SAME: exponent = 3.000000e+00 : f64

  // Test 9: an integer base has no hip.pow kernel for a fractional exponent, so
  // the Pow stays unconverted.
  func.func @test_pow_int_base_fractional(%arg0: tensor<4x8xi32>) -> tensor<4x8xi32> {
    %exp = arith.constant dense<5.000000e-01> : tensor<f32>
    %0 = "onnx.Pow"(%arg0, %exp) : (tensor<4x8xi32>, tensor<f32>) -> tensor<4x8xi32>
    return %0 : tensor<4x8xi32>
  }
  // CHECK-LABEL: func.func @test_pow_int_base_fractional
  // CHECK: onnx.Pow
  // CHECK-NOT: hip.pow

  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}

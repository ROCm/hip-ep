// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify ONNX Gemm (General Matrix-Matrix Multiplication) is correctly lowered
// to hip.gemm operation in tensor-first mode.
//
// This test validates:
// - Gemm operation lowering (onnx.Gemm → hip.gemm)
// - Three-input operation (A, B, C), where C is optional
// - f16 element type support
// - GEMM-specific attributes: alpha, beta, transA, transB
// - Proper !hip.context threading through operations
// - Tensor-first DPS: tensor.empty() used as output init
//
// Model: qwen-2.5 FC layer
// ============================================================================

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s

module {

  // --- Case 1: Gemm with C (bias), default attributes ---
  func.func @test_gemm_with_c(%a: tensor<1x5120xf16>, %b: tensor<5120x5120xf16>, %c: tensor<5120xf16>) -> tensor<1x5120xf16> {
    // CHECK-LABEL: func.func @test_gemm_with_c
    // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[A:.*]]: tensor<1x5120xf16>, %[[B:.*]]: tensor<5120x5120xf16>, %[[C:.*]]: tensor<5120xf16>) -> tensor<1x5120xf16>

    %output = "onnx.Gemm"(%a, %b, %c) : (tensor<1x5120xf16>, tensor<5120x5120xf16>, tensor<5120xf16>) -> tensor<1x5120xf16>

    // CHECK: tensor.empty() : tensor<1x5120xf16>
    // CHECK: hip.gemm(%[[CTX]]) ins(%[[A]], %[[B]], %[[C]] : tensor<1x5120xf16>, tensor<5120x5120xf16>, tensor<5120xf16>) outs({{.*}} : tensor<1x5120xf16>)
    // CHECK-NOT: hip.alloc
    // CHECK-NOT: hip.copy

    return %output : tensor<1x5120xf16>
  }

  // --- Case 2: Gemm without C (no bias) ---
  func.func @test_gemm_no_c(%a: tensor<1x5120xf16>, %b: tensor<5120x5120xf16>) -> tensor<1x5120xf16> {
    // CHECK-LABEL: func.func @test_gemm_no_c
    // CHECK-SAME: (%[[CTX2:.*]]: !hip.context, %[[A2:.*]]: tensor<1x5120xf16>, %[[B2:.*]]: tensor<5120x5120xf16>) -> tensor<1x5120xf16>

    %none = "onnx.NoValue"() {value} : () -> none
    %output = "onnx.Gemm"(%a, %b, %none) : (tensor<1x5120xf16>, tensor<5120x5120xf16>, none) -> tensor<1x5120xf16>

    // CHECK: tensor.empty() : tensor<1x5120xf16>
    // CHECK: hip.gemm(%[[CTX2]]) ins(%[[A2]], %[[B2]] : tensor<1x5120xf16>, tensor<5120x5120xf16>) outs({{.*}} : tensor<1x5120xf16>)
    // CHECK-NOT: hip.alloc
    // CHECK-NOT: hip.copy

    return %output : tensor<1x5120xf16>
  }

  // --- Case 3: Gemm with transB = 1 ---
  func.func @test_gemm_transB(%a: tensor<1x5120xf16>, %b: tensor<5120x5120xf16>, %c: tensor<5120xf16>) -> tensor<1x5120xf16> {
    // CHECK-LABEL: func.func @test_gemm_transB
    // CHECK-SAME: (%[[CTX3:.*]]: !hip.context, %[[A3:.*]]: tensor<1x5120xf16>, %[[B3:.*]]: tensor<5120x5120xf16>, %[[C3:.*]]: tensor<5120xf16>) -> tensor<1x5120xf16>

    %output = "onnx.Gemm"(%a, %b, %c) {transB = 1 : si64} : (tensor<1x5120xf16>, tensor<5120x5120xf16>, tensor<5120xf16>) -> tensor<1x5120xf16>

    // CHECK: tensor.empty() : tensor<1x5120xf16>
    // CHECK: hip.gemm(%[[CTX3]]) ins(%[[A3]], %[[B3]], %[[C3]] : tensor<1x5120xf16>, tensor<5120x5120xf16>, tensor<5120xf16>) outs({{.*}} : tensor<1x5120xf16>)
    // CHECK-SAME: transB = 1 : i64
    // CHECK-NOT: hip.alloc
    // CHECK-NOT: hip.copy

    return %output : tensor<1x5120xf16>
  }

  // --- Case 4: Gemm with an unranked result ---
  // hip.gemm sizes its output from the result type, so a result whose rank
  // is unknown is declined and the op is left as onnx.Gemm.
  func.func @test_gemm_unranked_result(%a: tensor<*xf32>, %b: tensor<3x576xf32>, %c: tensor<3xf32>) -> tensor<*xf32> {
    // CHECK-LABEL: func.func @test_gemm_unranked_result
    // CHECK: "onnx.Gemm"
    // CHECK-NOT: hip.gemm

    %output = "onnx.Gemm"(%a, %b, %c) {transB = 1 : si64} : (tensor<*xf32>, tensor<3x576xf32>, tensor<3xf32>) -> tensor<*xf32>

    return %output : tensor<*xf32>
  }

  // --- Case 5: dynamic rows ---
  // The rows of the result are A's dim 0.
  func.func @test_gemm_dynamic_rows(%a: tensor<?x576xf32>, %b: tensor<3x576xf32>, %c: tensor<3xf32>) -> tensor<?x3xf32> {
    // CHECK-LABEL: func.func @test_gemm_dynamic_rows
    // CHECK-SAME: (%{{.*}}: !hip.context, %[[A5:.*]]: tensor<?x576xf32>, %{{.*}}: tensor<3x576xf32>, %{{.*}}: tensor<3xf32>)
    // CHECK: %[[C0_5:.*]] = arith.constant 0 : index
    // CHECK: %[[M5:.*]] = tensor.dim %[[A5]], %[[C0_5]] : tensor<?x576xf32>
    // CHECK: tensor.empty(%[[M5]]) : tensor<?x3xf32>
    // CHECK: hip.gemm

    %output = "onnx.Gemm"(%a, %b, %c) {transB = 1 : si64} : (tensor<?x576xf32>, tensor<3x576xf32>, tensor<3xf32>) -> tensor<?x3xf32>

    return %output : tensor<?x3xf32>
  }

  // --- Case 6: dynamic rows with transA = 1 ---
  // A is [K, M], so the rows of the result are A's dim 1. Sizing them from
  // dim 0 would allocate K rows for a kernel that writes M.
  func.func @test_gemm_transA_dynamic_rows(%a: tensor<2x?xf32>, %b: tensor<2x3xf32>, %c: tensor<3xf32>) -> tensor<?x3xf32> {
    // CHECK-LABEL: func.func @test_gemm_transA_dynamic_rows
    // CHECK-SAME: (%{{.*}}: !hip.context, %[[A6:.*]]: tensor<2x?xf32>, %{{.*}}: tensor<2x3xf32>, %{{.*}}: tensor<3xf32>)
    // CHECK: %[[C1_6:.*]] = arith.constant 1 : index
    // CHECK: %[[M6:.*]] = tensor.dim %[[A6]], %[[C1_6]] : tensor<2x?xf32>
    // CHECK: tensor.empty(%[[M6]]) : tensor<?x3xf32>
    // CHECK: hip.gemm
    // CHECK-SAME: transA = 1 : i64

    %output = "onnx.Gemm"(%a, %b, %c) {transA = 1 : si64} : (tensor<2x?xf32>, tensor<2x3xf32>, tensor<3xf32>) -> tensor<?x3xf32>

    return %output : tensor<?x3xf32>
  }

  // --- Case 7: dynamic columns ---
  // The columns of the result are B's dim 1, not a dim of A.
  func.func @test_gemm_dynamic_columns(%a: tensor<4x2xf32>, %b: tensor<2x?xf32>) -> tensor<4x?xf32> {
    // CHECK-LABEL: func.func @test_gemm_dynamic_columns
    // CHECK-SAME: (%{{.*}}: !hip.context, %{{.*}}: tensor<4x2xf32>, %[[B7:.*]]: tensor<2x?xf32>)
    // CHECK: %[[C1_7:.*]] = arith.constant 1 : index
    // CHECK: %[[N7:.*]] = tensor.dim %[[B7]], %[[C1_7]] : tensor<2x?xf32>
    // CHECK: tensor.empty(%[[N7]]) : tensor<4x?xf32>
    // CHECK: hip.gemm

    %none = "onnx.NoValue"() {value} : () -> none
    %output = "onnx.Gemm"(%a, %b, %none) : (tensor<4x2xf32>, tensor<2x?xf32>, none) -> tensor<4x?xf32>

    return %output : tensor<4x?xf32>
  }

  // --- Case 8: dynamic rows and columns with transB = 1 ---
  // B is [N, K], so the columns of the result are B's dim 0.
  func.func @test_gemm_transB_dynamic_columns(%a: tensor<?x2xf32>, %b: tensor<?x2xf32>) -> tensor<?x?xf32> {
    // CHECK-LABEL: func.func @test_gemm_transB_dynamic_columns
    // CHECK-SAME: (%{{.*}}: !hip.context, %[[A8:.*]]: tensor<?x2xf32>, %[[B8:.*]]: tensor<?x2xf32>)
    // CHECK: %[[C0_8:.*]] = arith.constant 0 : index
    // CHECK: %[[M8:.*]] = tensor.dim %[[A8]], %[[C0_8]] : tensor<?x2xf32>
    // CHECK: %[[N8:.*]] = tensor.dim %[[B8]], %[[C0_8]] : tensor<?x2xf32>
    // CHECK: tensor.empty(%[[M8]], %[[N8]]) : tensor<?x?xf32>
    // CHECK: hip.gemm
    // CHECK-SAME: transB = 1 : i64

    %none = "onnx.NoValue"() {value} : () -> none
    %output = "onnx.Gemm"(%a, %b, %none) {transB = 1 : si64} : (tensor<?x2xf32>, tensor<?x2xf32>, none) -> tensor<?x?xf32>

    return %output : tensor<?x?xf32>
  }

  // --- Case 9: operands that contradict the result type ---
  // A' is [4, 2] and B' is [2, 3], so the result is [4, 3]. A stored result
  // of [5, 3] is declined and the op is left as onnx.Gemm.
  func.func @test_gemm_conflicting_result(%a: tensor<4x2xf32>, %b: tensor<2x3xf32>) -> tensor<5x3xf32> {
    // CHECK-LABEL: func.func @test_gemm_conflicting_result
    // CHECK: "onnx.Gemm"
    // CHECK-NOT: hip.gemm

    %none = "onnx.NoValue"() {value} : () -> none
    %output = "onnx.Gemm"(%a, %b, %none) : (tensor<4x2xf32>, tensor<2x3xf32>, none) -> tensor<5x3xf32>

    return %output : tensor<5x3xf32>
  }

  // CHECK-LABEL: func.func @main_graph
  // Dummy entry point required by generateModuleMetadata.
  func.func @main_graph(%arg0: tensor<1x5120xf16>, %arg1: tensor<5120x5120xf16>, %arg2: tensor<5120xf16>) -> tensor<1x5120xf16> {
    return %arg0 : tensor<1x5120xf16>
  }
}

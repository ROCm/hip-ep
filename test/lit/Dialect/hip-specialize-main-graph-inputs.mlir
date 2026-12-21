// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The pass alone: the argument becomes static and a tensor.cast feeds the
// ONNX ops their old type; both unnamed and named modules get the shape suffix.
// RUN: hip-mlir-opt %s --split-input-file --hip-specialize-main-graph-inputs="input-shapes=x:2x8x4x4" \
// RUN:   | FileCheck %s --check-prefix=PASS

// A QDQ conv with a dynamic batch gets a rocMLIR kernel only once the batch
// is fixed: the fusion takes static operands only.
// RUN: hip-mlir-opt %s --split-input-file --hip-specialize-main-graph-inputs="input-shapes=x:2x8x4x4" \
// RUN:   --hip-add-context-arg --convert-onnx-to-hip --canonicalize \
// RUN:   --hip-rocmlir-prepare-quant --hip-fuse-rocmlir-elementwise \
// RUN:   --hip-fuse-rocmlir-anchor | FileCheck %s --check-prefix=SPEC
// RUN: hip-mlir-opt %s --split-input-file --hip-specialize-main-graph-inputs \
// RUN:   --hip-add-context-arg --convert-onnx-to-hip --canonicalize \
// RUN:   --hip-rocmlir-prepare-quant --hip-fuse-rocmlir-elementwise \
// RUN:   --hip-fuse-rocmlir-anchor | FileCheck %s --check-prefix=DYN

// A shape that contradicts a static dim, a wrong rank, an unknown name and a
// malformed entry all fail.
// RUN: not hip-mlir-opt %s --split-input-file --hip-specialize-main-graph-inputs="input-shapes=x:2x9x4x4" 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MISMATCH
// RUN: not hip-mlir-opt %s --split-input-file --hip-specialize-main-graph-inputs="input-shapes=x:2x8x4" 2>&1 \
// RUN:   | FileCheck %s --check-prefix=RANK
// RUN: not hip-mlir-opt %s --split-input-file --hip-specialize-main-graph-inputs="input-shapes=images:2x8x4x4" 2>&1 \
// RUN:   | FileCheck %s --check-prefix=NAME
// RUN: not hip-mlir-opt %s --split-input-file --hip-specialize-main-graph-inputs="input-shapes=x:0x8x4x4" 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MALFORMED

// PASS: module @model_2x8x4x4
// PASS: func.func @main_graph(%[[ARG:.*]]: tensor<2x8x4x4xf32> {onnx.name = "x"})
// PASS-NEXT: %[[CAST:.*]] = tensor.cast %[[ARG]] : tensor<2x8x4x4xf32> to tensor<?x8x4x4xf32>
// PASS: "onnx.QuantizeLinear"(%[[CAST]]
// PASS: module @foo_2x8x4x4
// PASS: func.func @main_graph(%[[NAMED_ARG:.*]]: tensor<2x8x4x4xf32> {onnx.name = "x"})
// PASS-NEXT: %[[NAMED_CAST:.*]] = tensor.cast %[[NAMED_ARG]] : tensor<2x8x4x4xf32> to tensor<?x8x4x4xf32>

// SPEC-LABEL: func.func @main_graph
// SPEC-SAME: tensor<2x8x4x4xf32>
// SPEC-NOT: hip.conv
// SPEC: hip.rocmlir
// SPEC-SAME: tensor<2x8x4x4xi8>

// DYN-LABEL: func.func @main_graph
// DYN-SAME: tensor<?x8x4x4xf32>
// DYN-NOT: hip.rocmlir
// DYN: hip.conv

// MISMATCH: error: hip-specialize-main-graph-inputs: input 'x' is 'tensor<?x8x4x4xf32>', which does not match x:2x9x4x4
// RANK: error: hip-specialize-main-graph-inputs: input 'x' is 'tensor<?x8x4x4xf32>', not of rank 3
// NAME: error: hip-specialize-main-graph-inputs: no input named 'images'
// MALFORMED: error: hip-specialize-main-graph-inputs: malformed input shape 'x:0x8x4x4'

func.func @main_graph(%arg0: tensor<?x8x4x4xf32> {onnx.name = "x"}) -> (tensor<?x8x4x4xf32> {onnx.name = "y"}) {
  %s = "onnx.Constant"() {value = dense<0.125> : tensor<f32>} : () -> tensor<f32>
  %z = "onnx.Constant"() {value = dense<0> : tensor<i8>} : () -> tensor<i8>
  %w = "onnx.Constant"() {value = dense<1> : tensor<8x8x3x3xi8>} : () -> tensor<8x8x3x3xi8>
  %ws = "onnx.Constant"() {value = dense<0.25> : tensor<f32>} : () -> tensor<f32>
  %q = "onnx.QuantizeLinear"(%arg0, %s, %z) : (tensor<?x8x4x4xf32>, tensor<f32>, tensor<i8>) -> tensor<?x8x4x4xi8>
  %dq = "onnx.DequantizeLinear"(%q, %s, %z) : (tensor<?x8x4x4xi8>, tensor<f32>, tensor<i8>) -> tensor<?x8x4x4xf32>
  %wdq = "onnx.DequantizeLinear"(%w, %ws, %z) : (tensor<8x8x3x3xi8>, tensor<f32>, tensor<i8>) -> tensor<8x8x3x3xf32>
  %none = "onnx.NoValue"() {value} : () -> none
  %c = "onnx.Conv"(%dq, %wdq, %none) {pads = [1, 1, 1, 1], kernel_shape = [3, 3]} : (tensor<?x8x4x4xf32>, tensor<8x8x3x3xf32>, none) -> tensor<?x8x4x4xf32>
  %r = "onnx.Relu"(%c) : (tensor<?x8x4x4xf32>) -> tensor<?x8x4x4xf32>
  %q2 = "onnx.QuantizeLinear"(%r, %s, %z) : (tensor<?x8x4x4xf32>, tensor<f32>, tensor<i8>) -> tensor<?x8x4x4xi8>
  %dq2 = "onnx.DequantizeLinear"(%q2, %s, %z) : (tensor<?x8x4x4xi8>, tensor<f32>, tensor<i8>) -> tensor<?x8x4x4xf32>
  return %dq2 : tensor<?x8x4x4xf32>
}

// -----

module @foo {
  func.func @main_graph(%arg0: tensor<?x8x4x4xf32> {onnx.name = "x"}) -> (tensor<?x8x4x4xf32> {onnx.name = "y"}) {
    %r = "onnx.Relu"(%arg0) : (tensor<?x8x4x4xf32>) -> tensor<?x8x4x4xf32>
    return %r : tensor<?x8x4x4xf32>
  }
}

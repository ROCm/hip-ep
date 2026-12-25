// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// After hip-specialize-main-graph-inputs fixes the batch, every way exporters
// write the flatten in front of a classifier's Gemm must leave the Gemm static
// (hip.residual_dynamic = 0), or the rocMLIR fusion skips it. A general
// Reshape that keeps the batch as -1 is converted to tensor.reshape with the
// model's dynamic result type; hip-refine-static-reshapes makes it static.
// Without it that chain leaves the Gemm dynamic (last case, NOREFINE).

// RUN: hip-mlir-opt %s --split-input-file \
// RUN:   --hip-specialize-main-graph-inputs="input-shapes=x:4x2048x1x1" \
// RUN:   --hip-add-context-arg --convert-onnx-to-hip --canonicalize \
// RUN:   --hip-refine-static-reshapes --canonicalize \
// RUN:   --hip-report-residual-dynamic | FileCheck %s
// RUN: hip-mlir-opt %s --split-input-file \
// RUN:   --hip-specialize-main-graph-inputs="input-shapes=x:4x2048x1x1" \
// RUN:   --hip-add-context-arg --convert-onnx-to-hip --canonicalize \
// RUN:   --hip-report-residual-dynamic | FileCheck %s --check-prefix=NOREFINE

// Flatten
// CHECK: hip.residual_dynamic = 0 : i64
// CHECK: hip.gemm
// CHECK-SAME: : tensor<4x1000xf32>
// NOREFINE: hip.residual_dynamic = 0 : i64

func.func @main_graph(%x: tensor<?x2048x1x1xf32> {onnx.name = "x"}) -> (tensor<?x1000xf32> {onnx.name = "y"}) {
  %w = "onnx.Constant"() {value = dense<0.5> : tensor<1000x2048xf32>} : () -> tensor<1000x2048xf32>
  %b = "onnx.Constant"() {value = dense<0.25> : tensor<1000xf32>} : () -> tensor<1000xf32>
  %r = "onnx.Flatten"(%x) {axis = 1 : si64} : (tensor<?x2048x1x1xf32>) -> tensor<?x2048xf32>
  %y = "onnx.Gemm"(%r, %w, %b) {transB = 1 : si64} : (tensor<?x2048xf32>, tensor<1000x2048xf32>, tensor<1000xf32>) -> tensor<?x1000xf32>
  return %y : tensor<?x1000xf32>
}

// -----

// Reshape [-1, 2048]
// CHECK: hip.residual_dynamic = 0 : i64
// CHECK: hip.gemm
// CHECK-SAME: : tensor<4x1000xf32>
// NOREFINE: hip.residual_dynamic = 0 : i64

func.func @main_graph(%x: tensor<?x2048x1x1xf32> {onnx.name = "x"}) -> (tensor<?x1000xf32> {onnx.name = "y"}) {
  %w = "onnx.Constant"() {value = dense<0.5> : tensor<1000x2048xf32>} : () -> tensor<1000x2048xf32>
  %b = "onnx.Constant"() {value = dense<0.25> : tensor<1000xf32>} : () -> tensor<1000xf32>
  %s = "onnx.Constant"() {value = dense<[-1, 2048]> : tensor<2xi64>} : () -> tensor<2xi64>
  %r = "onnx.Reshape"(%x, %s) {allowzero = 0 : si64} : (tensor<?x2048x1x1xf32>, tensor<2xi64>) -> tensor<?x2048xf32>
  %y = "onnx.Gemm"(%r, %w, %b) {transB = 1 : si64} : (tensor<?x2048xf32>, tensor<1000x2048xf32>, tensor<1000xf32>) -> tensor<?x1000xf32>
  return %y : tensor<?x1000xf32>
}

// -----

// Reshape [0, 2048]
// CHECK: hip.residual_dynamic = 0 : i64
// CHECK: hip.gemm
// CHECK-SAME: : tensor<4x1000xf32>
// NOREFINE: hip.residual_dynamic = 0 : i64

func.func @main_graph(%x: tensor<?x2048x1x1xf32> {onnx.name = "x"}) -> (tensor<?x1000xf32> {onnx.name = "y"}) {
  %w = "onnx.Constant"() {value = dense<0.5> : tensor<1000x2048xf32>} : () -> tensor<1000x2048xf32>
  %b = "onnx.Constant"() {value = dense<0.25> : tensor<1000xf32>} : () -> tensor<1000xf32>
  %s = "onnx.Constant"() {value = dense<[0, 2048]> : tensor<2xi64>} : () -> tensor<2xi64>
  %r = "onnx.Reshape"(%x, %s) {allowzero = 0 : si64} : (tensor<?x2048x1x1xf32>, tensor<2xi64>) -> tensor<?x2048xf32>
  %y = "onnx.Gemm"(%r, %w, %b) {transB = 1 : si64} : (tensor<?x2048xf32>, tensor<1000x2048xf32>, tensor<1000xf32>) -> tensor<?x1000xf32>
  return %y : tensor<?x1000xf32>
}

// -----

// Reshape [0, -1]
// CHECK: hip.residual_dynamic = 0 : i64
// CHECK: hip.gemm
// CHECK-SAME: : tensor<4x1000xf32>
// NOREFINE: hip.residual_dynamic = 0 : i64

func.func @main_graph(%x: tensor<?x2048x1x1xf32> {onnx.name = "x"}) -> (tensor<?x1000xf32> {onnx.name = "y"}) {
  %w = "onnx.Constant"() {value = dense<0.5> : tensor<1000x2048xf32>} : () -> tensor<1000x2048xf32>
  %b = "onnx.Constant"() {value = dense<0.25> : tensor<1000xf32>} : () -> tensor<1000xf32>
  %s = "onnx.Constant"() {value = dense<[0, -1]> : tensor<2xi64>} : () -> tensor<2xi64>
  %r = "onnx.Reshape"(%x, %s) {allowzero = 0 : si64} : (tensor<?x2048x1x1xf32>, tensor<2xi64>) -> tensor<?x2048xf32>
  %y = "onnx.Gemm"(%r, %w, %b) {transB = 1 : si64} : (tensor<?x2048xf32>, tensor<1000x2048xf32>, tensor<1000xf32>) -> tensor<?x1000xf32>
  return %y : tensor<?x1000xf32>
}

// -----

// Reshape to Concat(Unsqueeze(Gather(Shape(x), 0)), [2048]), as PyTorch exports it
// CHECK: hip.residual_dynamic = 0 : i64
// CHECK: hip.gemm
// CHECK-SAME: : tensor<4x1000xf32>
// NOREFINE: hip.residual_dynamic = 0 : i64

func.func @main_graph(%x: tensor<?x2048x1x1xf32> {onnx.name = "x"}) -> (tensor<?x1000xf32> {onnx.name = "y"}) {
  %w = "onnx.Constant"() {value = dense<0.5> : tensor<1000x2048xf32>} : () -> tensor<1000x2048xf32>
  %b = "onnx.Constant"() {value = dense<0.25> : tensor<1000xf32>} : () -> tensor<1000xf32>
  %sh = "onnx.Shape"(%x) : (tensor<?x2048x1x1xf32>) -> tensor<4xi64>
  %i0 = "onnx.Constant"() {value = dense<0> : tensor<i64>} : () -> tensor<i64>
  %g = "onnx.Gather"(%sh, %i0) {axis = 0 : si64} : (tensor<4xi64>, tensor<i64>) -> tensor<i64>
  %ax = "onnx.Constant"() {value = dense<0> : tensor<1xi64>} : () -> tensor<1xi64>
  %u = "onnx.Unsqueeze"(%g, %ax) : (tensor<i64>, tensor<1xi64>) -> tensor<1xi64>
  %c = "onnx.Constant"() {value = dense<2048> : tensor<1xi64>} : () -> tensor<1xi64>
  %s = "onnx.Concat"(%u, %c) {axis = 0 : si64} : (tensor<1xi64>, tensor<1xi64>) -> tensor<2xi64>
  %r = "onnx.Reshape"(%x, %s) {allowzero = 0 : si64} : (tensor<?x2048x1x1xf32>, tensor<2xi64>) -> tensor<?x2048xf32>
  %y = "onnx.Gemm"(%r, %w, %b) {transB = 1 : si64} : (tensor<?x2048xf32>, tensor<1000x2048xf32>, tensor<1000xf32>) -> tensor<?x1000xf32>
  return %y : tensor<?x1000xf32>
}

// -----

// Transpose, Reshape [-1, 32, 64], Reshape [-1, 2048]
// CHECK: hip.residual_dynamic = 0 : i64
// CHECK: hip.gemm
// CHECK-SAME: : tensor<4x1000xf32>
// NOREFINE: hip.residual_dynamic = 1 : i64

func.func @main_graph(%x: tensor<?x2048x1x1xf32> {onnx.name = "x"}) -> (tensor<?x1000xf32> {onnx.name = "y"}) {
  %w = "onnx.Constant"() {value = dense<0.5> : tensor<1000x2048xf32>} : () -> tensor<1000x2048xf32>
  %b = "onnx.Constant"() {value = dense<0.25> : tensor<1000xf32>} : () -> tensor<1000xf32>
  %t = "onnx.Transpose"(%x) {perm = [0, 2, 3, 1]} : (tensor<?x2048x1x1xf32>) -> tensor<?x1x1x2048xf32>
  %s1 = "onnx.Constant"() {value = dense<[-1, 32, 64]> : tensor<3xi64>} : () -> tensor<3xi64>
  %r1 = "onnx.Reshape"(%t, %s1) {allowzero = 0 : si64} : (tensor<?x1x1x2048xf32>, tensor<3xi64>) -> tensor<?x32x64xf32>
  %s2 = "onnx.Constant"() {value = dense<[-1, 2048]> : tensor<2xi64>} : () -> tensor<2xi64>
  %r = "onnx.Reshape"(%r1, %s2) {allowzero = 0 : si64} : (tensor<?x32x64xf32>, tensor<2xi64>) -> tensor<?x2048xf32>
  %y = "onnx.Gemm"(%r, %w, %b) {transB = 1 : si64} : (tensor<?x2048xf32>, tensor<1000x2048xf32>, tensor<1000xf32>) -> tensor<?x1000xf32>
  return %y : tensor<?x1000xf32>
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// A dynamic batch may be padded up to a compiled batch size only when no op
// lets one sample read another. The analysis accepts an allow-list of ONNX ops
// that keep the batch axis apart and rejects everything else that touches a
// batched value.

// RUN: hip-mlir-opt %s --split-input-file --verify-diagnostics \
// RUN:   --hip-check-batch-independence | FileCheck %s

// A detector head: QDQ conv, concatenation of channels, a reshape that keeps
// the rows, transpose, softmax over the last axis, slices of channels.
// CHECK: module attributes {hip.batch_independent = true}
func.func @main_graph(%x: tensor<?x8x4x4xf32> {onnx.name = "x"}) -> (tensor<?x16x8xf32> {onnx.name = "y"}) {
  %s = "onnx.Constant"() {value = dense<0.125> : tensor<f32>} : () -> tensor<f32>
  %z = "onnx.Constant"() {value = dense<0> : tensor<i8>} : () -> tensor<i8>
  %w = "onnx.Constant"() {value = dense<0.5> : tensor<8x8x3x3xf32>} : () -> tensor<8x8x3x3xf32>
  %none = "onnx.NoValue"() {value} : () -> none
  %q = "onnx.QuantizeLinear"(%x, %s, %z) : (tensor<?x8x4x4xf32>, tensor<f32>, tensor<i8>) -> tensor<?x8x4x4xi8>
  %dq = "onnx.DequantizeLinear"(%q, %s, %z) : (tensor<?x8x4x4xi8>, tensor<f32>, tensor<i8>) -> tensor<?x8x4x4xf32>
  %c = "onnx.Conv"(%dq, %w, %none) {pads = [1, 1, 1, 1]} : (tensor<?x8x4x4xf32>, tensor<8x8x3x3xf32>, none) -> tensor<?x8x4x4xf32>
  %sig = "onnx.Sigmoid"(%c) : (tensor<?x8x4x4xf32>) -> tensor<?x8x4x4xf32>
  %m = "onnx.Mul"(%c, %sig) : (tensor<?x8x4x4xf32>, tensor<?x8x4x4xf32>) -> tensor<?x8x4x4xf32>
  %cat = "onnx.Concat"(%m, %c) {axis = 1 : si64} : (tensor<?x8x4x4xf32>, tensor<?x8x4x4xf32>) -> tensor<?x16x4x4xf32>
  %shape = "onnx.Constant"() {value = dense<[0, 16, -1]> : tensor<3xi64>} : () -> tensor<3xi64>
  %r = "onnx.Reshape"(%cat, %shape) : (tensor<?x16x4x4xf32>, tensor<3xi64>) -> tensor<?x16x16xf32>
  %t = "onnx.Transpose"(%r) {perm = [0, 2, 1]} : (tensor<?x16x16xf32>) -> tensor<?x16x16xf32>
  %sm = "onnx.Softmax"(%t) {axis = -1 : si64} : (tensor<?x16x16xf32>) -> tensor<?x16x16xf32>
  %st = "onnx.Constant"() {value = dense<0> : tensor<1xi64>} : () -> tensor<1xi64>
  %en = "onnx.Constant"() {value = dense<8> : tensor<1xi64>} : () -> tensor<1xi64>
  %ax = "onnx.Constant"() {value = dense<2> : tensor<1xi64>} : () -> tensor<1xi64>
  %y = "onnx.Slice"(%sm, %st, %en, %ax) : (tensor<?x16x16xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<?x16x8xf32>
  return %y : tensor<?x16x8xf32>
}

// -----

// A classifier tail: global pool, flatten, Gemm; a Reshape whose shape is
// built from Shape(x) as PyTorch exports it. MorphiZen ends the graph with
// onnx.Return.
// CHECK: module attributes {hip.batch_independent = true}
func.func @main_graph(%x: tensor<?x16x4x4xf32> {onnx.name = "x"}) -> (tensor<?x10xf32> {onnx.name = "y"}) {
  %p = "onnx.GlobalAveragePool"(%x) : (tensor<?x16x4x4xf32>) -> tensor<?x16x1x1xf32>
  %sh = "onnx.Shape"(%p) : (tensor<?x16x1x1xf32>) -> tensor<4xi64>
  %i0 = "onnx.Constant"() {value = dense<0> : tensor<i64>} : () -> tensor<i64>
  %g = "onnx.Gather"(%sh, %i0) {axis = 0 : si64} : (tensor<4xi64>, tensor<i64>) -> tensor<i64>
  %a0 = "onnx.Constant"() {value = dense<0> : tensor<1xi64>} : () -> tensor<1xi64>
  %u = "onnx.Unsqueeze"(%g, %a0) : (tensor<i64>, tensor<1xi64>) -> tensor<1xi64>
  %c16 = "onnx.Constant"() {value = dense<16> : tensor<1xi64>} : () -> tensor<1xi64>
  %s = "onnx.Concat"(%u, %c16) {axis = 0 : si64} : (tensor<1xi64>, tensor<1xi64>) -> tensor<2xi64>
  %f = "onnx.Reshape"(%p, %s) : (tensor<?x16x1x1xf32>, tensor<2xi64>) -> tensor<?x16xf32>
  %w = "onnx.Constant"() {value = dense<0.5> : tensor<10x16xf32>} : () -> tensor<10x16xf32>
  %b = "onnx.Constant"() {value = dense<0.5> : tensor<10xf32>} : () -> tensor<10xf32>
  %y = "onnx.Gemm"(%f, %w, %b) {transB = 1 : si64} : (tensor<?x16xf32>, tensor<10x16xf32>, tensor<10xf32>) -> tensor<?x10xf32>
  "onnx.Return"(%y) : (tensor<?x10xf32>) -> ()
}

// -----

// A Reshape whose result type leaves the row dynamic: the constant shape
// [0, 80, -1] still keeps each sample's 80x16 elements in its own row.
// CHECK: module attributes {hip.batch_independent = true}
func.func @main_graph(%x: tensor<?x80x4x4xf32> {onnx.name = "x"}) -> (tensor<?x80x?xf32> {onnx.name = "y"}) {
  %s = "onnx.Constant"() {value = dense<[0, 80, -1]> : tensor<3xi64>} : () -> tensor<3xi64>
  %y = "onnx.Reshape"(%x, %s) {allowzero = 0 : si64} : (tensor<?x80x4x4xf32>, tensor<3xi64>) -> tensor<?x80x?xf32>
  return %y : tensor<?x80x?xf32>
}

// -----

// CHECK: module attributes {hip.batch_independent = false}
// expected-remark @below {{not batch-independent: onnx.Softmax: normalizes over the batch axis}}
module {
func.func @main_graph(%x: tensor<?x10xf32> {onnx.name = "x"}) -> (tensor<?x10xf32> {onnx.name = "y"}) {
  %y = "onnx.Softmax"(%x) {axis = 0 : si64} : (tensor<?x10xf32>) -> tensor<?x10xf32>
  return %y : tensor<?x10xf32>
}
}

// -----

// CHECK: module attributes {hip.batch_independent = false}
// expected-remark @below {{not batch-independent: onnx.ReduceSum: reduces over the batch axis}}
module {
func.func @main_graph(%x: tensor<?x10xf32> {onnx.name = "x"}) -> (tensor<1x10xf32> {onnx.name = "y"}) {
  %a = "onnx.Constant"() {value = dense<0> : tensor<1xi64>} : () -> tensor<1xi64>
  %y = "onnx.ReduceSum"(%x, %a) : (tensor<?x10xf32>, tensor<1xi64>) -> tensor<1x10xf32>
  return %y : tensor<1x10xf32>
}
}

// -----

// CHECK: module attributes {hip.batch_independent = false}
// expected-remark @below {{not batch-independent: onnx.Concat: concatenates along the batch axis}}
module {
func.func @main_graph(%x: tensor<?x10xf32> {onnx.name = "x"}) -> (tensor<?x10xf32> {onnx.name = "y"}) {
  %y = "onnx.Concat"(%x, %x) {axis = 0 : si64} : (tensor<?x10xf32>, tensor<?x10xf32>) -> tensor<?x10xf32>
  return %y : tensor<?x10xf32>
}
}

// -----

// A Reshape that folds the batch into another dim.
// CHECK: module attributes {hip.batch_independent = false}
// expected-remark @below {{not batch-independent: onnx.Reshape: the result's dim 0 is not the batch}}
module {
func.func @main_graph(%x: tensor<?x10xf32> {onnx.name = "x"}) -> (tensor<?xf32> {onnx.name = "y"}) {
  %s = "onnx.Constant"() {value = dense<[1, -1]> : tensor<2xi64>} : () -> tensor<2xi64>
  %r = "onnx.Reshape"(%x, %s) : (tensor<?x10xf32>, tensor<2xi64>) -> tensor<1x?xf32>
  %s2 = "onnx.Constant"() {value = dense<[-1]> : tensor<1xi64>} : () -> tensor<1xi64>
  %y = "onnx.Reshape"(%r, %s2) : (tensor<1x?xf32>, tensor<1xi64>) -> tensor<?xf32>
  return %y : tensor<?xf32>
}
}

// -----

// The batch size used as data: padding would change it.
// CHECK: module attributes {hip.batch_independent = false}
// expected-remark @below {{not batch-independent: onnx.Mul: uses the batch size as data}}
module {
func.func @main_graph(%x: tensor<?x10xf32> {onnx.name = "x"}) -> (tensor<?x10xf32> {onnx.name = "y"}) {
  %sh = "onnx.Shape"(%x) : (tensor<?x10xf32>) -> tensor<2xi64>
  %c = "onnx.Cast"(%sh) {to = 1 : si64} : (tensor<2xi64>) -> tensor<2xf32>
  %y = "onnx.Mul"(%x, %c) : (tensor<?x10xf32>, tensor<2xf32>) -> tensor<?x10xf32>
  return %y : tensor<?x10xf32>
}
}

// -----

// Gemm with A transposed contracts over the batch.
// CHECK: module attributes {hip.batch_independent = false}
// expected-remark @below {{not batch-independent: onnx.Gemm: the batch is not the rows of A}}
module {
func.func @main_graph(%x: tensor<?x10xf32> {onnx.name = "x"}) -> (tensor<10x10xf32> {onnx.name = "y"}) {
  %y = "onnx.Gemm"(%x, %x) {transA = 1 : si64} : (tensor<?x10xf32>, tensor<?x10xf32>) -> tensor<10x10xf32>
  return %y : tensor<10x10xf32>
}
}

// -----

// An op the analysis does not know.
// CHECK: module attributes {hip.batch_independent = false}
// expected-remark @below {{not batch-independent: onnx.TopK: not on the batch-independent op list}}
module {
func.func @main_graph(%x: tensor<?x10xf32> {onnx.name = "x"}) -> (tensor<?x2xf32> {onnx.name = "y"}) {
  %k = "onnx.Constant"() {value = dense<2> : tensor<1xi64>} : () -> tensor<1xi64>
  %y, %i = "onnx.TopK"(%x, %k) {axis = -1 : si64} : (tensor<?x10xf32>, tensor<1xi64>) -> (tensor<?x2xf32>, tensor<?x2xi64>)
  return %y : tensor<?x2xf32>
}
}

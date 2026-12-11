// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hipdnn-pipeline | FileCheck %s
// RUN: hip-mlir-opt %s --hipdnn-pipeline | FileCheck %s --check-prefix=UNFUSED

// Self-attention written out as primitives over [B, S, N*H] projections, as
// PyTorch exports a diffusers attention block (B=1, S=64, N=2, H=40, with
// H^-1/4 on Q and on K^T), becomes one MultiHeadAttention call through the
// complete compilation pipeline.

// CHECK: module attributes {
// CHECK-SAME: hipdnn.input_count = 3
// CHECK-SAME: hipdnn.output_count = 1
// CHECK-DAG: llvm.func @wrap_multi_head_attention
// CHECK-DAG: llvm.call @wrap_multi_head_attention
// CHECK-DAG: llvm.func @inference_init
// CHECK-DAG: llvm.func @inference_compute
// CHECK-DAG: llvm.func @inference_cleanup

// Nothing of the chain is left: no softmax, GEMM, transpose or elementwise
// wrapper anywhere in the module.
// UNFUSED-NOT: @hip_softmax_typed
// UNFUSED-NOT: @wrap_hipblasLtMatmul
// UNFUSED-NOT: @wrap_transpose
// UNFUSED-NOT: @wrap_elementwise
module {
  func.func @main_graph(
      %q: tensor<1x64x80xf16> {onnx.name = "q"},
      %k: tensor<1x64x80xf16> {onnx.name = "k"},
      %v: tensor<1x64x80xf16> {onnx.name = "v"})
      -> (tensor<1x64x80xf16> {onnx.name = "output"}) {
    %split = "onnx.Constant"() {value = dense<[1, -1, 2, 40]> : tensor<4xi64>}
        : () -> tensor<4xi64>
    %merge = "onnx.Constant"() {value = dense<[1, 64, 80]> : tensor<3xi64>}
        : () -> tensor<3xi64>
    %c = "onnx.Constant"() {value = dense<0.397705078125> : tensor<1xf16>}
        : () -> tensor<1xf16>
    %qr = "onnx.Reshape"(%q, %split) {allowzero = 0 : si64}
        : (tensor<1x64x80xf16>, tensor<4xi64>) -> tensor<1x64x2x40xf16>
    %qt = "onnx.Transpose"(%qr) {perm = [0, 2, 1, 3]}
        : (tensor<1x64x2x40xf16>) -> tensor<1x2x64x40xf16>
    %qs = "onnx.Mul"(%qt, %c)
        : (tensor<1x2x64x40xf16>, tensor<1xf16>) -> tensor<1x2x64x40xf16>
    %kr = "onnx.Reshape"(%k, %split) {allowzero = 0 : si64}
        : (tensor<1x64x80xf16>, tensor<4xi64>) -> tensor<1x64x2x40xf16>
    %kt = "onnx.Transpose"(%kr) {perm = [0, 2, 3, 1]}
        : (tensor<1x64x2x40xf16>) -> tensor<1x2x40x64xf16>
    %ks = "onnx.Mul"(%kt, %c)
        : (tensor<1x2x40x64xf16>, tensor<1xf16>) -> tensor<1x2x40x64xf16>
    %vr = "onnx.Reshape"(%v, %split) {allowzero = 0 : si64}
        : (tensor<1x64x80xf16>, tensor<4xi64>) -> tensor<1x64x2x40xf16>
    %vt = "onnx.Transpose"(%vr) {perm = [0, 2, 1, 3]}
        : (tensor<1x64x2x40xf16>) -> tensor<1x2x64x40xf16>
    %s = "onnx.MatMul"(%qs, %ks)
        : (tensor<1x2x64x40xf16>, tensor<1x2x40x64xf16>) -> tensor<1x2x64x64xf16>
    %p = "onnx.Softmax"(%s) {axis = -1 : si64}
        : (tensor<1x2x64x64xf16>) -> tensor<1x2x64x64xf16>
    %o = "onnx.MatMul"(%p, %vt)
        : (tensor<1x2x64x64xf16>, tensor<1x2x64x40xf16>) -> tensor<1x2x64x40xf16>
    %ot = "onnx.Transpose"(%o) {perm = [0, 2, 1, 3]}
        : (tensor<1x2x64x40xf16>) -> tensor<1x64x2x40xf16>
    %output = "onnx.Reshape"(%ot, %merge) {allowzero = 0 : si64}
        : (tensor<1x64x2x40xf16>, tensor<3xi64>) -> tensor<1x64x80xf16>
    "onnx.Return"(%output) : (tensor<1x64x80xf16>) -> ()
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}

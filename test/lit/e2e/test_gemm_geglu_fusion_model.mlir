// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hipdnn-pipeline | FileCheck %s

// A biased Gemm whose output is split into complementary halves, exact GELU
// on the second half, and a gating multiply becomes one GEMM + GEGLU call
// through the complete compilation pipeline.

// CHECK: module attributes {
// CHECK-SAME: hipdnn.input_count = 3
// CHECK-SAME: hipdnn.output_count = 1
// CHECK-DAG: llvm.func @wrap_gemm_geglu
// CHECK-DAG: llvm.call @wrap_gemm_geglu
// CHECK-DAG: llvm.call @hipdnn_ep_op_state_construct_gemm
// CHECK-DAG: llvm.func @inference_compute
// CHECK-NOT: llvm.func @wrap_gemm(
// CHECK-NOT: llvm.func @wrap_geglu
// CHECK-NOT: llvm.func @wrap_erf
module {
  func.func @main_graph(
      %hidden: tensor<32x64xf16> {onnx.name = "hidden"},
      %weight: tensor<64x256xf16> {onnx.name = "weight"},
      %bias: tensor<256xf16> {onnx.name = "bias"})
      -> (tensor<32x128xf16> {onnx.name = "output"}) {
    %projection = "onnx.Gemm"(%hidden, %weight, %bias)
        {onnx_node_name = "projection.Gemm"}
        : (tensor<32x64xf16>, tensor<64x256xf16>, tensor<256xf16>)
          -> tensor<32x256xf16>
    %c0 = "onnx.Constant"() {value = dense<0> : tensor<1xi64>}
        : () -> tensor<1xi64>
    %c128 = "onnx.Constant"() {value = dense<128> : tensor<1xi64>}
        : () -> tensor<1xi64>
    %c256 = "onnx.Constant"() {value = dense<256> : tensor<1xi64>}
        : () -> tensor<1xi64>
    %axis = "onnx.Constant"() {value = dense<-1> : tensor<1xi64>}
        : () -> tensor<1xi64>
    %sqrt2 = "onnx.Constant"() {value = dense<1.4140625> : tensor<f16>}
        : () -> tensor<f16>
    %one = "onnx.Constant"() {value = dense<1.0> : tensor<f16>}
        : () -> tensor<f16>
    %half = "onnx.Constant"() {value = dense<0.5> : tensor<f16>}
        : () -> tensor<f16>
    %value = "onnx.Slice"(%projection, %c0, %c128, %axis)
        : (tensor<32x256xf16>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>) -> tensor<32x128xf16>
    %gate = "onnx.Slice"(%projection, %c128, %c256, %axis)
        : (tensor<32x256xf16>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>) -> tensor<32x128xf16>
    %scaled = "onnx.Div"(%gate, %sqrt2)
        : (tensor<32x128xf16>, tensor<f16>) -> tensor<32x128xf16>
    %erf = "onnx.Erf"(%scaled)
        : (tensor<32x128xf16>) -> tensor<32x128xf16>
    %plus_one = "onnx.Add"(%erf, %one)
        : (tensor<32x128xf16>, tensor<f16>) -> tensor<32x128xf16>
    %gate_product = "onnx.Mul"(%gate, %plus_one)
        : (tensor<32x128xf16>, tensor<32x128xf16>) -> tensor<32x128xf16>
    %gelu = "onnx.Mul"(%gate_product, %half)
        : (tensor<32x128xf16>, tensor<f16>) -> tensor<32x128xf16>
    %output = "onnx.Mul"(%value, %gelu)
        : (tensor<32x128xf16>, tensor<32x128xf16>) -> tensor<32x128xf16>
    "onnx.Return"(%output) : (tensor<32x128xf16>) -> ()
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}

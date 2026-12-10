// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hipdnn-pipeline | FileCheck %s

// A projection followed by complementary slices, exact GELU on the second
// half, and a gating multiply becomes a GEGLU call through the complete
// compilation pipeline.

// CHECK: module attributes {
// CHECK-SAME: hipdnn.input_count = 2
// CHECK-SAME: hipdnn.output_count = 1
// CHECK-DAG: llvm.func @wrap_geglu
// CHECK-DAG: llvm.call @wrap_geglu
// CHECK-DAG: llvm.func @inference_init
// CHECK-DAG: llvm.func @inference_compute
// CHECK-DAG: llvm.func @inference_cleanup
// CHECK-DAG: llvm.func @inference_get_metadata_json
// CHECK-NOT: llvm.func @wrap_erf
// CHECK-NOT: llvm.func @wrap_elementwise
module {
  func.func @main_graph(
      %hidden: tensor<2x16x32xf16> {onnx.name = "hidden"},
      %weight: tensor<32x64xf16> {onnx.name = "weight"})
      -> (tensor<2x16x32xf16> {onnx.name = "output"}) {
    %projection = "onnx.MatMul"(%hidden, %weight)
        {onnx_node_name = "projection.MatMul"}
        : (tensor<2x16x32xf16>, tensor<32x64xf16>) -> tensor<2x16x64xf16>
    %c0 = "onnx.Constant"() {value = dense<0> : tensor<1xi64>}
        : () -> tensor<1xi64>
    %c32 = "onnx.Constant"() {value = dense<32> : tensor<1xi64>}
        : () -> tensor<1xi64>
    %c64 = "onnx.Constant"() {value = dense<64> : tensor<1xi64>}
        : () -> tensor<1xi64>
    %axis = "onnx.Constant"() {value = dense<-1> : tensor<1xi64>}
        : () -> tensor<1xi64>
    %sqrt2 = "onnx.Constant"() {value = dense<1.4140625> : tensor<f16>}
        : () -> tensor<f16>
    %one = "onnx.Constant"() {value = dense<1.0> : tensor<f16>}
        : () -> tensor<f16>
    %half = "onnx.Constant"() {value = dense<0.5> : tensor<f16>}
        : () -> tensor<f16>
    %value = "onnx.Slice"(%projection, %c0, %c32, %axis)
        : (tensor<2x16x64xf16>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>) -> tensor<2x16x32xf16>
    %gate = "onnx.Slice"(%projection, %c32, %c64, %axis)
        : (tensor<2x16x64xf16>, tensor<1xi64>, tensor<1xi64>,
           tensor<1xi64>) -> tensor<2x16x32xf16>
    %scaled = "onnx.Div"(%gate, %sqrt2)
        : (tensor<2x16x32xf16>, tensor<f16>) -> tensor<2x16x32xf16>
    %erf = "onnx.Erf"(%scaled)
        : (tensor<2x16x32xf16>) -> tensor<2x16x32xf16>
    %plus_one = "onnx.Add"(%erf, %one)
        : (tensor<2x16x32xf16>, tensor<f16>) -> tensor<2x16x32xf16>
    %gate_product = "onnx.Mul"(%gate, %plus_one)
        : (tensor<2x16x32xf16>, tensor<2x16x32xf16>)
          -> tensor<2x16x32xf16>
    %gelu = "onnx.Mul"(%gate_product, %half)
        : (tensor<2x16x32xf16>, tensor<f16>) -> tensor<2x16x32xf16>
    %output = "onnx.Mul"(%value, %gelu)
        : (tensor<2x16x32xf16>, tensor<2x16x32xf16>)
          -> tensor<2x16x32xf16>
    "onnx.Return"(%output) : (tensor<2x16x32xf16>) -> ()
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}

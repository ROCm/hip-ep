// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hipdnn-pipeline | FileCheck %s

// The runtime gets the actual bias extents, not expanded score extents.
// CHECK: %[[INFO:.*]] = llvm.alloca %{{.*}} x !llvm.array<5 x i64>
// CHECK: llvm.call @wrap_multi_head_attention({{.*}}, %[[INFO]]) :
module {
  func.func @main_graph(
      %q: tensor<2x4x64xf16> {onnx.name = "q"},
      %k: tensor<2x6x64xf16> {onnx.name = "k"},
      %v: tensor<2x6x64xf16> {onnx.name = "v"},
      %bias: tensor<1x1x4x6xf16> {onnx.name = "attention_bias"})
      -> (tensor<2x4x64xf16> {onnx.name = "output"}) {
    %none = "onnx.NoValue"() {value} : () -> none
    %out = "onnx.Custom"(%q, %k, %v, %none, %none, %bias)
        {function_name = "MultiHeadAttention", domain_name = "com.microsoft",
         num_heads = 4 : si64}
        : (tensor<2x4x64xf16>, tensor<2x6x64xf16>, tensor<2x6x64xf16>,
           none, none, tensor<1x1x4x6xf16>) -> tensor<2x4x64xf16>
    "onnx.Return"(%out) : (tensor<2x4x64xf16>) -> ()
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// Two f32 attentions in pieces whose scores (32.3 MiB) do not fit the cache of
// gfx1151. A rocMLIR kernel takes the one with a head of 128, the limit of
// that arch, and not the one with a head of 129. Read by
// test_rocmlir_provider_dumps.cpp and check_rocmlir_compiler_attention.cmake.

module {
  func.func @main_graph(%q: tensor<1x2912x128xf32> {onnx.name = "q"}, %k: tensor<1x128x2912xf32> {onnx.name = "k"}, %v: tensor<1x2912x128xf32> {onnx.name = "v"}, %wq: tensor<1x2912x129xf32> {onnx.name = "wq"}, %wk: tensor<1x129x2912xf32> {onnx.name = "wk"}, %wv: tensor<1x2912x129xf32> {onnx.name = "wv"}) -> (tensor<1x2912x128xf32> {onnx.name = "y"}, tensor<1x2912x129xf32> {onnx.name = "wy"}) {
    %s = "onnx.MatMul"(%q, %k) : (tensor<1x2912x128xf32>, tensor<1x128x2912xf32>) -> tensor<1x2912x2912xf32>
    %p = "onnx.Softmax"(%s) {axis = -1 : si64} : (tensor<1x2912x2912xf32>) -> tensor<1x2912x2912xf32>
    %y = "onnx.MatMul"(%p, %v) : (tensor<1x2912x2912xf32>, tensor<1x2912x128xf32>) -> tensor<1x2912x128xf32>
    %ws = "onnx.MatMul"(%wq, %wk) : (tensor<1x2912x129xf32>, tensor<1x129x2912xf32>) -> tensor<1x2912x2912xf32>
    %wp = "onnx.Softmax"(%ws) {axis = -1 : si64} : (tensor<1x2912x2912xf32>) -> tensor<1x2912x2912xf32>
    %wy = "onnx.MatMul"(%wp, %wv) : (tensor<1x2912x2912xf32>, tensor<1x2912x129xf32>) -> tensor<1x2912x129xf32>
    "onnx.Return"(%y, %wy) : (tensor<1x2912x128xf32>, tensor<1x2912x129xf32>) -> ()
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}

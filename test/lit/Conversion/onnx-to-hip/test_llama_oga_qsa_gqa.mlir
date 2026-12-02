// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s
// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip --one-shot-bufferize="bufferize-function-boundaries" | FileCheck %s --check-prefix=BUFFER
// CHECK: "hip.llama_oga_qsa_gqa"
// CHECK-NOT: "onnx.Custom"
// BUFFER: "hip.llama_oga_qsa_gqa"
// BUFFER-SAME: memref<640x4096xbf16
// BUFFER-NOT: tensor<
module {
  func.func @main_graph(%q: tensor<1x?x4096xf16>, %k: tensor<1x?x1024xf16>,
      %hidden: tensor<1x?x4096xf16>, %kv: tensor<1x8x?x128xf16>,
      %len: tensor<1x1xi32>, %cap: tensor<i32>, %w: tensor<640x4096xbf16>,
      %n: tensor<128xbf16>, %rope: tensor<65536x64xf32>,
      %pos: tensor<1x?xi64>, %aux: tensor<1x?x128xbf16>, %nativepast: tensor<1xi32>) ->
      (tensor<1x?x4096xf16>, tensor<1x8x?x128xf16>, tensor<1x8x?x128xf16>, tensor<1x?x128xbf16>) {
    %r:4 = "onnx.Custom"(%q, %k, %k, %kv, %kv, %len, %cap, %hidden, %w, %n, %n, %rope, %rope, %pos, %aux, %nativepast)
      {function_name = "LlamaOgaQsaGroupQueryAttention", domain_name = "com.amd"} :
      (tensor<1x?x4096xf16>, tensor<1x?x1024xf16>, tensor<1x?x1024xf16>,
       tensor<1x8x?x128xf16>, tensor<1x8x?x128xf16>, tensor<1x1xi32>, tensor<i32>,
       tensor<1x?x4096xf16>, tensor<640x4096xbf16>, tensor<128xbf16>, tensor<128xbf16>,
       tensor<65536x64xf32>, tensor<65536x64xf32>, tensor<1x?xi64>, tensor<1x?x128xbf16>, tensor<1xi32>) ->
      (tensor<1x?x4096xf16>, tensor<1x8x?x128xf16>, tensor<1x8x?x128xf16>, tensor<1x?x128xbf16>)
    return %r#0, %r#1, %r#2, %r#3 : tensor<1x?x4096xf16>, tensor<1x8x?x128xf16>, tensor<1x8x?x128xf16>, tensor<1x?x128xbf16>
  }
}

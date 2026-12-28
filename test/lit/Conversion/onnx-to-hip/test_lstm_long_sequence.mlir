// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// An LSTM is unrolled whatever its sequence length: left unconverted, it would
// move the whole partition to the CPU EP. Above 256 steps the conversion warns
// that the unrolled steps are launch bound; at 256 it is silent.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip %s 2>&1 | FileCheck %s --implicit-check-not=warning:

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // CHECK: warning: convert-onnx-to-hip: unrolling an LSTM of 257 steps and 1 direction(s)
  // CHECK-LABEL: func.func @test_lstm_257_steps
  // CHECK-NOT: onnx.LSTM
  func.func @test_lstm_257_steps(%x: tensor<257x1x2xf32>) -> tensor<1x1x1xf32> {
    %w = "onnx.Constant"() {value = dense<0.5> : tensor<1x4x2xf32>} : () -> tensor<1x4x2xf32>
    %r = "onnx.Constant"() {value = dense<0.25> : tensor<1x4x1xf32>} : () -> tensor<1x4x1xf32>
    %none = "onnx.NoValue"() {value} : () -> none
    %y, %yh, %yc = "onnx.LSTM"(%x, %w, %r, %none, %none, %none, %none) {hidden_size = 1 : si64}
        : (tensor<257x1x2xf32>, tensor<1x4x2xf32>, tensor<1x4x1xf32>, none, none, none, none)
        -> (none, tensor<1x1x1xf32>, none)
    return %yh : tensor<1x1x1xf32>
  }

  // CHECK-LABEL: func.func @test_lstm_256_steps
  // CHECK-NOT: onnx.LSTM
  func.func @test_lstm_256_steps(%x: tensor<256x1x2xf32>) -> tensor<1x1x1xf32> {
    %w = "onnx.Constant"() {value = dense<0.5> : tensor<1x4x2xf32>} : () -> tensor<1x4x2xf32>
    %r = "onnx.Constant"() {value = dense<0.25> : tensor<1x4x1xf32>} : () -> tensor<1x4x1xf32>
    %none = "onnx.NoValue"() {value} : () -> none
    %y, %yh, %yc = "onnx.LSTM"(%x, %w, %r, %none, %none, %none, %none) {hidden_size = 1 : si64}
        : (tensor<256x1x2xf32>, tensor<1x4x2xf32>, tensor<1x4x1xf32>, none, none, none, none)
        -> (none, tensor<1x1x1xf32>, none)
    return %yh : tensor<1x1x1xf32>
  }
}

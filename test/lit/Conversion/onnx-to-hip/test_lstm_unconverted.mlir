// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The onnx.LSTM forms the unrolled lowering does not implement. Each is left
// as it is rather than lowered to something that computes a different
// function. The node is not handed to another execution provider: the
// leftover onnx.LSTM fails bufferization, and the whole hip-ep partition falls
// back to the CPU EP. The converted forms are in test_lstm.mlir.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s --implicit-check-not=hip.gemm

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  func.func @test_lstm_sequence_lens_unconverted(%x: tensor<2x3x2xf32>, %w: tensor<1x4x2xf32>,
                                                 %r: tensor<1x4x1xf32>, %lens: tensor<3xi32>)
      -> tensor<2x1x3x1xf32> {
    // CHECK-LABEL: func.func @test_lstm_sequence_lens_unconverted
    // CHECK: onnx.LSTM
    %none = "onnx.NoValue"() {value} : () -> none
    %y, %yh, %yc = "onnx.LSTM"(%x, %w, %r, %none, %lens) {hidden_size = 1 : si64}
        : (tensor<2x3x2xf32>, tensor<1x4x2xf32>, tensor<1x4x1xf32>, none, tensor<3xi32>)
        -> (tensor<2x1x3x1xf32>, none, none)
    return %y : tensor<2x1x3x1xf32>
  }

  func.func @test_lstm_peepholes_unconverted(%x: tensor<2x3x2xf32>, %w: tensor<1x4x2xf32>,
                                             %r: tensor<1x4x1xf32>, %p: tensor<1x3xf32>)
      -> tensor<2x1x3x1xf32> {
    // CHECK-LABEL: func.func @test_lstm_peepholes_unconverted
    // CHECK: onnx.LSTM
    %none = "onnx.NoValue"() {value} : () -> none
    %y, %yh, %yc = "onnx.LSTM"(%x, %w, %r, %none, %none, %none, %none, %p) {hidden_size = 1 : si64}
        : (tensor<2x3x2xf32>, tensor<1x4x2xf32>, tensor<1x4x1xf32>, none, none, none, none, tensor<1x3xf32>)
        -> (tensor<2x1x3x1xf32>, none, none)
    return %y : tensor<2x1x3x1xf32>
  }

  func.func @test_lstm_activations_unconverted(%x: tensor<2x3x2xf32>, %w: tensor<1x4x2xf32>,
                                               %r: tensor<1x4x1xf32>) -> tensor<2x1x3x1xf32> {
    // CHECK-LABEL: func.func @test_lstm_activations_unconverted
    // CHECK: onnx.LSTM
    %y, %yh, %yc = "onnx.LSTM"(%x, %w, %r) {activations = ["HardSigmoid", "Tanh", "Tanh"], hidden_size = 1 : si64}
        : (tensor<2x3x2xf32>, tensor<1x4x2xf32>, tensor<1x4x1xf32>)
        -> (tensor<2x1x3x1xf32>, none, none)
    return %y : tensor<2x1x3x1xf32>
  }

  func.func @test_lstm_clip_unconverted(%x: tensor<2x3x2xf32>, %w: tensor<1x4x2xf32>,
                                        %r: tensor<1x4x1xf32>) -> tensor<2x1x3x1xf32> {
    // CHECK-LABEL: func.func @test_lstm_clip_unconverted
    // CHECK: onnx.LSTM
    %y, %yh, %yc = "onnx.LSTM"(%x, %w, %r) {clip = 3.0 : f32, hidden_size = 1 : si64}
        : (tensor<2x3x2xf32>, tensor<1x4x2xf32>, tensor<1x4x1xf32>)
        -> (tensor<2x1x3x1xf32>, none, none)
    return %y : tensor<2x1x3x1xf32>
  }

  func.func @test_lstm_input_forget_unconverted(%x: tensor<2x3x2xf32>, %w: tensor<1x4x2xf32>,
                                                %r: tensor<1x4x1xf32>) -> tensor<2x1x3x1xf32> {
    // CHECK-LABEL: func.func @test_lstm_input_forget_unconverted
    // CHECK: onnx.LSTM
    %y, %yh, %yc = "onnx.LSTM"(%x, %w, %r) {hidden_size = 1 : si64, input_forget = 1 : si64}
        : (tensor<2x3x2xf32>, tensor<1x4x2xf32>, tensor<1x4x1xf32>)
        -> (tensor<2x1x3x1xf32>, none, none)
    return %y : tensor<2x1x3x1xf32>
  }

  func.func @test_lstm_batch_major_unconverted(%x: tensor<3x2x2xf32>, %w: tensor<1x4x2xf32>,
                                               %r: tensor<1x4x1xf32>) -> tensor<3x2x1x1xf32> {
    // CHECK-LABEL: func.func @test_lstm_batch_major_unconverted
    // CHECK: onnx.LSTM
    %y, %yh, %yc = "onnx.LSTM"(%x, %w, %r) {hidden_size = 1 : si64, layout = 1 : si64}
        : (tensor<3x2x2xf32>, tensor<1x4x2xf32>, tensor<1x4x1xf32>)
        -> (tensor<3x2x1x1xf32>, none, none)
    return %y : tensor<3x2x1x1xf32>
  }

  // The recurrence is unrolled at compile time, so a sequence length known
  // only at run time cannot be lowered.
  func.func @test_lstm_dynamic_sequence_unconverted(%x: tensor<?x3x2xf32>, %w: tensor<1x4x2xf32>,
                                                    %r: tensor<1x4x1xf32>) -> tensor<?x1x3x1xf32> {
    // CHECK-LABEL: func.func @test_lstm_dynamic_sequence_unconverted
    // CHECK: onnx.LSTM
    %y, %yh, %yc = "onnx.LSTM"(%x, %w, %r) {hidden_size = 1 : si64}
        : (tensor<?x3x2xf32>, tensor<1x4x2xf32>, tensor<1x4x1xf32>)
        -> (tensor<?x1x3x1xf32>, none, none)
    return %y : tensor<?x1x3x1xf32>
  }

  // The emitted elementwise primitives have no f64 runtime path.
  func.func @test_lstm_f64_unconverted(%x: tensor<2x3x2xf64>, %w: tensor<1x4x2xf64>,
                                       %r: tensor<1x4x1xf64>) -> tensor<2x1x3x1xf64> {
    // CHECK-LABEL: func.func @test_lstm_f64_unconverted
    // CHECK: onnx.LSTM
    %y, %yh, %yc = "onnx.LSTM"(%x, %w, %r) {hidden_size = 1 : si64}
        : (tensor<2x3x2xf64>, tensor<1x4x2xf64>, tensor<1x4x1xf64>)
        -> (tensor<2x1x3x1xf64>, none, none)
    return %y : tensor<2x1x3x1xf64>
  }
}

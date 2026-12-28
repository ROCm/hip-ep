// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s

// onnx.LogSoftmax over the last axis is hip.miopen.softmax with log_output
// set, which computes x - max - log(sum(exp(x - max))) in one kernel; an f64
// one is decomposed into those ops instead. Log(Softmax(x)) over the last axis
// is the same log softmax. Any other axis, and a missing axis on a rank other
// than 2, is left unconverted
// (lib/Conversion/OnnxToHip/LogSoftmaxConversion.cpp).

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @last_axis
  // CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<2x8x1000xf16>)
  // CHECK: %[[Y:.*]] = hip.miopen.softmax(%[[CTX]]) ins(%[[X]] : tensor<2x8x1000xf16>) outs(%{{.*}} : tensor<2x8x1000xf16>) {log_output = true}
  // CHECK-NOT: hip.exp
  // CHECK: return %[[Y]]
  func.func @last_axis(%x: tensor<2x8x1000xf16>) -> tensor<2x8x1000xf16> {
    %y = "onnx.LogSoftmax"(%x) {axis = -1 : si64} : (tensor<2x8x1000xf16>) -> tensor<2x8x1000xf16>
    return %y : tensor<2x8x1000xf16>
  }

  // f64, which the softmax kernels do not take: the decomposition.
  // CHECK-LABEL: func.func @last_axis_f64
  // CHECK-NOT: hip.miopen.softmax
  // CHECK: hip.reduce_max
  // CHECK: hip.exp
  // CHECK: hip.reduce_sum
  // CHECK: hip.log
  func.func @last_axis_f64(%x: tensor<2x16xf64>) -> tensor<2x16xf64> {
    %y = "onnx.LogSoftmax"(%x) {axis = -1 : si64} : (tensor<2x16xf64>) -> tensor<2x16xf64>
    return %y : tensor<2x16xf64>
  }

  // Log of a last-axis Softmax read only by the Log: one log softmax.
  // CHECK-LABEL: func.func @log_of_softmax
  // CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<3x50xf32>)
  // CHECK: %[[Y:.*]] = hip.miopen.softmax(%[[CTX]]) ins(%[[X]] : tensor<3x50xf32>) outs(%{{.*}} : tensor<3x50xf32>) {log_output = true}
  // CHECK-NOT: hip.log
  // CHECK: return %[[Y]]
  func.func @log_of_softmax(%x: tensor<3x50xf32>) -> tensor<3x50xf32> {
    %p = "onnx.Softmax"(%x) {axis = -1 : si64} : (tensor<3x50xf32>) -> tensor<3x50xf32>
    %y = "onnx.Log"(%p) : (tensor<3x50xf32>) -> tensor<3x50xf32>
    return %y : tensor<3x50xf32>
  }

  // KEEP: the probabilities are also returned.
  // CHECK-LABEL: func.func @log_of_softmax_read_twice
  // CHECK: hip.miopen.softmax
  // CHECK-NOT: log_output
  // CHECK: hip.log
  func.func @log_of_softmax_read_twice(%x: tensor<3x50xf32>) -> (tensor<3x50xf32>, tensor<3x50xf32>) {
    %p = "onnx.Softmax"(%x) {axis = -1 : si64} : (tensor<3x50xf32>) -> tensor<3x50xf32>
    %y = "onnx.Log"(%p) : (tensor<3x50xf32>) -> tensor<3x50xf32>
    return %y, %p : tensor<3x50xf32>, tensor<3x50xf32>
  }

  // A positive axis that is the last one, with a dynamic batch.
  // CHECK-LABEL: func.func @last_axis_dynamic_batch
  // CHECK: hip.miopen.softmax(%{{.*}}) ins(%{{.*}} : tensor<?x1000xf32>) outs(%{{.*}} : tensor<?x1000xf32>) {log_output = true}
  // CHECK-NOT: onnx.LogSoftmax
  func.func @last_axis_dynamic_batch(%x: tensor<?x1000xf32>) -> tensor<?x1000xf32> {
    %y = "onnx.LogSoftmax"(%x) {axis = 1 : si64} : (tensor<?x1000xf32>) -> tensor<?x1000xf32>
    return %y : tensor<?x1000xf32>
  }

  // Without an axis the default is 1 before opset 13 and -1 from it: for rank
  // 2 both are the last axis.
  // CHECK-LABEL: func.func @default_axis_rank2
  // CHECK: hip.miopen.softmax
  // CHECK-SAME: log_output = true
  // CHECK-NOT: onnx.LogSoftmax
  func.func @default_axis_rank2(%x: tensor<4x1000xf32>) -> tensor<4x1000xf32> {
    %y = "onnx.LogSoftmax"(%x) : (tensor<4x1000xf32>) -> tensor<4x1000xf32>
    return %y : tensor<4x1000xf32>
  }

  // KEEP: axis 1 of rank 3 flattens two axes before opset 13 and is one axis
  // from it.
  // CHECK-LABEL: func.func @middle_axis
  // CHECK: "onnx.LogSoftmax"
  func.func @middle_axis(%x: tensor<2x8x1000xf32>) -> tensor<2x8x1000xf32> {
    %y = "onnx.LogSoftmax"(%x) {axis = 1 : si64} : (tensor<2x8x1000xf32>) -> tensor<2x8x1000xf32>
    return %y : tensor<2x8x1000xf32>
  }

  // KEEP: no axis on rank 3, where the two defaults differ.
  // CHECK-LABEL: func.func @default_axis_rank3
  // CHECK: "onnx.LogSoftmax"
  func.func @default_axis_rank3(%x: tensor<2x8x1000xf32>) -> tensor<2x8x1000xf32> {
    %y = "onnx.LogSoftmax"(%x) : (tensor<2x8x1000xf32>) -> tensor<2x8x1000xf32>
    return %y : tensor<2x8x1000xf32>
  }

  // A half-precision row of any length is the kernel, which accumulates in
  // fp32: the sum of exponentials does not leave the range of the result type.
  // CHECK-LABEL: func.func @long_f16_row
  // CHECK-NOT: hip.exp
  // CHECK: hip.miopen.softmax(%{{.*}}) ins(%{{.*}} : tensor<1x70000xf16>)
  // CHECK-SAME: log_output = true
  // CHECK-NOT: hip.exp
  func.func @long_f16_row(%x: tensor<1x70000xf16>) -> tensor<1x70000xf16> {
    %y = "onnx.LogSoftmax"(%x) {axis = -1 : si64} : (tensor<1x70000xf16>) -> tensor<1x70000xf16>
    return %y : tensor<1x70000xf16>
  }
}

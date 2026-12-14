// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s

// onnx.LogSoftmax over the last axis is decomposed to
// x - max - log(sum(exp(x - max)))
// (lib/Conversion/OnnxToHip/LogSoftmaxConversion.cpp). Any other axis, and a
// missing axis on a rank other than 2, is left unconverted.

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @last_axis
  // CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<2x8x1000xf16>)
  // CHECK: %[[M:.*]] = hip.reduce_max(%[[CTX]]) ins(%[[X]], %{{.*}} : tensor<2x8x1000xf16>, tensor<1xi64>) outs(%{{.*}} : tensor<2x8x1xf16>) {reduced_axes = array<i64: 2>} : tensor<2x8x1xf16>
  // CHECK: %[[D:.*]] = hip.sub(%[[CTX]]) ins(%[[X]], %[[M]] : tensor<2x8x1000xf16>, tensor<2x8x1xf16>)
  // CHECK: %[[E:.*]] = hip.exp(%[[CTX]]) ins(%[[D]] : tensor<2x8x1000xf16>)
  // CHECK: %[[S:.*]] = hip.reduce_sum(%[[CTX]]) ins(%[[E]], %{{.*}} : tensor<2x8x1000xf16>, tensor<1xi64>) outs(%{{.*}} : tensor<2x8x1xf16>) {reduced_axes = array<i64: 2>} : tensor<2x8x1xf16>
  // CHECK: %[[L:.*]] = hip.log(%[[CTX]]) ins(%[[S]] : tensor<2x8x1xf16>)
  // CHECK: %[[Y:.*]] = hip.sub(%[[CTX]]) ins(%[[D]], %[[L]] : tensor<2x8x1000xf16>, tensor<2x8x1xf16>)
  // CHECK: return %[[Y]]
  func.func @last_axis(%x: tensor<2x8x1000xf16>) -> tensor<2x8x1000xf16> {
    %y = "onnx.LogSoftmax"(%x) {axis = -1 : si64} : (tensor<2x8x1000xf16>) -> tensor<2x8x1000xf16>
    return %y : tensor<2x8x1000xf16>
  }

  // A positive axis that is the last one, with a dynamic batch.
  // CHECK-LABEL: func.func @last_axis_dynamic_batch
  // CHECK: hip.reduce_max(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<?x1000xf32>, tensor<1xi64>) outs(%{{.*}} : tensor<?x1xf32>) {reduced_axes = array<i64: 1>} : tensor<?x1xf32>
  // CHECK: hip.exp
  // CHECK: hip.reduce_sum
  // CHECK: hip.log
  // CHECK-NOT: onnx.LogSoftmax
  func.func @last_axis_dynamic_batch(%x: tensor<?x1000xf32>) -> tensor<?x1000xf32> {
    %y = "onnx.LogSoftmax"(%x) {axis = 1 : si64} : (tensor<?x1000xf32>) -> tensor<?x1000xf32>
    return %y : tensor<?x1000xf32>
  }

  // Without an axis the default is 1 before opset 13 and -1 from it: for rank
  // 2 both are the last axis.
  // CHECK-LABEL: func.func @default_axis_rank2
  // CHECK: hip.reduce_max
  // CHECK: hip.log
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

  // A half-precision row too long for its sum of exponentials to stay finite
  // in f16 is summed in f32; the logarithm is cast back.
  // CHECK-LABEL: func.func @long_f16_row
  // CHECK: %[[E:.*]] = hip.exp(%{{.*}}) ins(%{{.*}} : tensor<1x70000xf16>)
  // CHECK: %[[W:.*]] = hip.cast(%{{.*}}) ins(%[[E]] : tensor<1x70000xf16>) outs(%{{.*}} : tensor<1x70000xf32>)
  // CHECK: %[[S:.*]] = hip.reduce_sum(%{{.*}}) ins(%[[W]], %{{.*}} : tensor<1x70000xf32>, tensor<1xi64>) outs(%{{.*}} : tensor<1x1xf32>)
  // CHECK: %[[L:.*]] = hip.log(%{{.*}}) ins(%[[S]] : tensor<1x1xf32>)
  // CHECK: %[[N:.*]] = hip.cast(%{{.*}}) ins(%[[L]] : tensor<1x1xf32>) outs(%{{.*}} : tensor<1x1xf16>)
  // CHECK: hip.sub(%{{.*}}) ins(%{{.*}}, %[[N]] : tensor<1x70000xf16>, tensor<1x1xf16>)
  func.func @long_f16_row(%x: tensor<1x70000xf16>) -> tensor<1x70000xf16> {
    %y = "onnx.LogSoftmax"(%x) {axis = -1 : si64} : (tensor<1x70000xf16>) -> tensor<1x70000xf16>
    return %y : tensor<1x70000xf16>
  }
}

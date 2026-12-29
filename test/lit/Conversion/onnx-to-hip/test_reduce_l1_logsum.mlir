// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s

// onnx.ReduceL1, onnx.ReduceLogSum and onnx.ReduceLogSumExp are decomposed to
// ops that have HIP converters
// (lib/Conversion/OnnxToHip/ReduceL1LogSumConversion.cpp).

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // ReduceL1: the sum of magnitudes. Axes as an operand (opset 18).
  // CHECK-LABEL: func.func @reduce_l1
  // CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<2x8x16xf32>)
  // CHECK: %[[A:.*]] = hip.abs(%[[CTX]]) ins(%[[X]] : tensor<2x8x16xf32>)
  // CHECK: %[[Y:.*]] = hip.reduce_sum(%[[CTX]]) ins(%[[A]], %{{.*}} : tensor<2x8x16xf32>, tensor<1xi64>) outs(%{{.*}} : tensor<2x8xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 2>} : tensor<2x8xf32>
  // CHECK: return %[[Y]]
  func.func @reduce_l1(%x: tensor<2x8x16xf32>) -> tensor<2x8xf32> {
    %axes = "onnx.Constant"() {value = dense<[-1]> : tensor<1xi64>} : () -> tensor<1xi64>
    %y = "onnx.ReduceL1"(%x, %axes) {keepdims = 0 : si64} : (tensor<2x8x16xf32>, tensor<1xi64>) -> tensor<2x8xf32>
    return %y : tensor<2x8xf32>
  }

  // ReduceLogSum: the log of the sum. Axes as an attribute (opset 13).
  // CHECK-LABEL: func.func @reduce_log_sum
  // CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<2x8x16xf32>)
  // CHECK: %[[S:.*]] = hip.reduce_sum(%[[CTX]]) ins(%[[X]], %{{.*}} : tensor<2x8x16xf32>, tensor<2xi64>) outs(%{{.*}} : tensor<2x1x1xf32>) {reduced_axes = array<i64: 1, 2>} : tensor<2x1x1xf32>
  // CHECK: %[[Y:.*]] = hip.log(%[[CTX]]) ins(%[[S]] : tensor<2x1x1xf32>)
  // CHECK: return %[[Y]]
  func.func @reduce_log_sum(%x: tensor<2x8x16xf32>) -> tensor<2x1x1xf32> {
    %y = "onnx.ReduceLogSum"(%x) {axes = [1, 2], keepdims = 1 : si64} : (tensor<2x8x16xf32>) -> tensor<2x1x1xf32>
    return %y : tensor<2x1x1xf32>
  }

  // ReduceLogSumExp with keepdims: log(sum(exp(x - max))) + max, with one
  // maximum for both uses.
  // CHECK-LABEL: func.func @reduce_log_sum_exp_keepdims
  // CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<2x8x16xf16>)
  // CHECK: %[[RM:.*]] = hip.reduce_max(%[[CTX]]) ins(%[[X]], %{{.*}} : tensor<2x8x16xf16>, tensor<1xi64>) outs(%{{.*}} : tensor<2x8x1xf16>) {reduced_axes = array<i64: 2>} : tensor<2x8x1xf16>
  // The maximum clipped to the finite range, so that an infinite one does
  // not make x - max a NaN.
  // CHECK-DAG: %[[LO:.*]] = hip.constant {{{.*}}value = dense<-6.550400e+04> : tensor<f16>}
  // CHECK-DAG: %[[HI:.*]] = hip.constant {{{.*}}value = dense<6.550400e+04> : tensor<f16>}
  // CHECK: %[[C0:.*]] = hip.max(%[[CTX]]) ins(%[[RM]], %[[LO]] : tensor<2x8x1xf16>, tensor<f16>)
  // CHECK: %[[M:.*]] = hip.min(%[[CTX]]) ins(%[[C0]], %[[HI]] : tensor<2x8x1xf16>, tensor<f16>)
  // CHECK: %[[D:.*]] = hip.sub(%[[CTX]]) ins(%[[X]], %[[M]] : tensor<2x8x16xf16>, tensor<2x8x1xf16>)
  // CHECK: %[[E:.*]] = hip.exp(%[[CTX]]) ins(%[[D]] : tensor<2x8x16xf16>)
  // CHECK: %[[S:.*]] = hip.reduce_sum(%[[CTX]]) ins(%[[E]], %{{.*}} : tensor<2x8x16xf16>, tensor<1xi64>) outs(%{{.*}} : tensor<2x8x1xf16>) {reduced_axes = array<i64: 2>} : tensor<2x8x1xf16>
  // CHECK: %[[L:.*]] = hip.log(%[[CTX]]) ins(%[[S]] : tensor<2x8x1xf16>)
  // CHECK: %[[Y:.*]] = hip.add(%[[CTX]]) ins(%[[L]], %[[M]] : tensor<2x8x1xf16>, tensor<2x8x1xf16>)
  // CHECK-NOT: hip.reduce_max
  // CHECK: return %[[Y]]
  func.func @reduce_log_sum_exp_keepdims(%x: tensor<2x8x16xf16>) -> tensor<2x8x1xf16> {
    %axes = "onnx.Constant"() {value = dense<[2]> : tensor<1xi64>} : () -> tensor<1xi64>
    %y = "onnx.ReduceLogSumExp"(%x, %axes) {keepdims = 1 : si64} : (tensor<2x8x16xf16>, tensor<1xi64>) -> tensor<2x8x1xf16>
    return %y : tensor<2x8x1xf16>
  }

  // Without keepdims the maximum that is subtracted keeps the axis and the
  // one that is added back does not.
  // CHECK-LABEL: func.func @reduce_log_sum_exp_no_keepdims
  // CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<2x8x16xf32>)
  // CHECK: hip.reduce_max(%[[CTX]]) ins(%[[X]], %{{.*}}) outs(%{{.*}} : tensor<2x1x16xf32>) {reduced_axes = array<i64: 1>} : tensor<2x1x16xf32>
  // CHECK: hip.max(
  // CHECK: %[[MK:.*]] = hip.min(%[[CTX]]) ins(%{{.*}}, %{{.*}} : tensor<2x1x16xf32>, tensor<f32>)
  // CHECK: %[[D:.*]] = hip.sub(%[[CTX]]) ins(%[[X]], %[[MK]] : tensor<2x8x16xf32>, tensor<2x1x16xf32>)
  // CHECK: %[[E:.*]] = hip.exp(%[[CTX]]) ins(%[[D]] :
  // CHECK: %[[S:.*]] = hip.reduce_sum(%[[CTX]]) ins(%[[E]], %{{.*}}) outs(%{{.*}} : tensor<2x16xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<2x16xf32>
  // CHECK: %[[L:.*]] = hip.log(%[[CTX]]) ins(%[[S]] :
  // CHECK: hip.reduce_max(%[[CTX]]) ins(%[[X]], %{{.*}}) outs(%{{.*}} : tensor<2x16xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 1>} : tensor<2x16xf32>
  // CHECK: hip.max(
  // CHECK: %[[M:.*]] = hip.min(%[[CTX]]) ins(%{{.*}}, %{{.*}} : tensor<2x16xf32>, tensor<f32>)
  // CHECK: %[[Y:.*]] = hip.add(%[[CTX]]) ins(%[[L]], %[[M]] : tensor<2x16xf32>, tensor<2x16xf32>)
  // CHECK: return %[[Y]]
  func.func @reduce_log_sum_exp_no_keepdims(%x: tensor<2x8x16xf32>) -> tensor<2x16xf32> {
    %y = "onnx.ReduceLogSumExp"(%x) {axes = [1], keepdims = 0 : si64} : (tensor<2x8x16xf32>) -> tensor<2x16xf32>
    return %y : tensor<2x16xf32>
  }

  // KEEP: without keepdims and with axes computed at run time, the shape of
  // the maximum to subtract is not known.
  // CHECK-LABEL: func.func @reduce_log_sum_exp_runtime_axes
  // CHECK: "onnx.ReduceLogSumExp"
  func.func @reduce_log_sum_exp_runtime_axes(%x: tensor<2x8x16xf32>, %axes: tensor<1xi64>) -> tensor<?x?xf32> {
    %y = "onnx.ReduceLogSumExp"(%x, %axes) {keepdims = 0 : si64} : (tensor<2x8x16xf32>, tensor<1xi64>) -> tensor<?x?xf32>
    return %y : tensor<?x?xf32>
  }

  // Half-precision slices too long for their sum of exponentials to stay
  // finite in f16 are summed in f32; the logarithm is cast back.
  // CHECK-LABEL: func.func @reduce_log_sum_exp_long_f16_slice
  // CHECK: %[[E:.*]] = hip.exp(%{{.*}}) ins(%{{.*}} : tensor<2x300x300xf16>)
  // CHECK: %[[W:.*]] = hip.cast(%{{.*}}) ins(%[[E]] : tensor<2x300x300xf16>) outs(%{{.*}} : tensor<2x300x300xf32>)
  // CHECK: %[[S:.*]] = hip.reduce_sum(%{{.*}}) ins(%[[W]], %{{.*}} : tensor<2x300x300xf32>, tensor<2xi64>) outs(%{{.*}} : tensor<2x1x1xf32>)
  // CHECK: %[[L:.*]] = hip.log(%{{.*}}) ins(%[[S]] : tensor<2x1x1xf32>)
  // CHECK: %[[N:.*]] = hip.cast(%{{.*}}) ins(%[[L]] : tensor<2x1x1xf32>) outs(%{{.*}} : tensor<2x1x1xf16>)
  // CHECK: hip.add(%{{.*}}) ins(%[[N]], %{{.*}} : tensor<2x1x1xf16>, tensor<2x1x1xf16>)
  func.func @reduce_log_sum_exp_long_f16_slice(%x: tensor<2x300x300xf16>) -> tensor<2x1x1xf16> {
    %axes = "onnx.Constant"() {value = dense<[1, 2]> : tensor<2xi64>} : () -> tensor<2xi64>
    %y = "onnx.ReduceLogSumExp"(%x, %axes) {keepdims = 1 : si64} : (tensor<2x300x300xf16>, tensor<2xi64>) -> tensor<2x1x1xf16>
    return %y : tensor<2x1x1xf16>
  }
}

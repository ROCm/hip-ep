// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip --hip-fusion-transform %s | FileCheck %s

// Two ONNX reductions of one kind in a row become one hip.reduce_* over both
// axes (lib/Dialect/Hip/Transforms/fusion_pattern/reduce_chain_fusion.cpp). A
// single ONNX reduction over axes that are not one run is converted to a chain
// and stays one.

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // CHECK-LABEL: func.func @max_over_width_then_height
  // CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[X:[^:, ]+]]: tensor<8x64x7x7xf32>)
  // CHECK: hip.reduce_max(%[[CTX]]) ins(%[[X]], %{{.*}} : tensor<8x64x7x7xf32>, tensor<2xi64>) outs(%{{.*}} : tensor<8x64xf32>) {keepdims = 0 : i64, reduced_axes = array<i64: 2, 3>} : tensor<8x64xf32>
  // CHECK-NOT: hip.reduce_max
  func.func @max_over_width_then_height(%x: tensor<8x64x7x7xf32>) -> tensor<8x64xf32> {
    %a = "onnx.Constant"() {value = dense<[3]> : tensor<1xi64>} : () -> tensor<1xi64>
    %b = "onnx.Constant"() {value = dense<[2]> : tensor<1xi64>} : () -> tensor<1xi64>
    %t = "onnx.ReduceMax"(%x, %a) {keepdims = 0 : si64} : (tensor<8x64x7x7xf32>, tensor<1xi64>) -> tensor<8x64x7xf32>
    %y = "onnx.ReduceMax"(%t, %b) {keepdims = 0 : si64} : (tensor<8x64x7xf32>, tensor<1xi64>) -> tensor<8x64xf32>
    return %y : tensor<8x64xf32>
  }

  // CHECK-LABEL: func.func @mean_keepdims
  // CHECK: hip.reduce_mean(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<8x64x7x7xf32>, tensor<2xi64>) outs(%{{.*}} : tensor<8x64x1x1xf32>) {reduced_axes = array<i64: 2, 3>} : tensor<8x64x1x1xf32>
  // CHECK-NOT: hip.reduce_mean
  func.func @mean_keepdims(%x: tensor<8x64x7x7xf32>) -> tensor<8x64x1x1xf32> {
    %a = "onnx.Constant"() {value = dense<[2]> : tensor<1xi64>} : () -> tensor<1xi64>
    %b = "onnx.Constant"() {value = dense<[-1]> : tensor<1xi64>} : () -> tensor<1xi64>
    %t = "onnx.ReduceMean"(%x, %a) {keepdims = 1 : si64} : (tensor<8x64x7x7xf32>, tensor<1xi64>) -> tensor<8x64x1x7xf32>
    %y = "onnx.ReduceMean"(%t, %b) {keepdims = 1 : si64} : (tensor<8x64x1x7xf32>, tensor<1xi64>) -> tensor<8x64x1x1xf32>
    return %y : tensor<8x64x1x1xf32>
  }

  // KEEP: one ReduceSum over axes 0 and 2, which the conversion writes as two
  // reductions because one kernel reduces one run of axes.
  // CHECK-LABEL: func.func @sum_over_two_runs
  // CHECK: %[[T:.*]] = hip.reduce_sum(%{{.*}}) ins(%{{.*}}) outs(%{{.*}}) {keepdims = 0 : i64, reduced_axes = array<i64: 2>}
  // CHECK: hip.reduce_sum(%{{.*}}) ins(%[[T]], %{{.*}}) outs(%{{.*}}) {keepdims = 0 : i64, reduced_axes = array<i64: 0>}
  func.func @sum_over_two_runs(%x: tensor<8x64x7x7xf32>) -> tensor<64x7xf32> {
    %a = "onnx.Constant"() {value = dense<[0, 2]> : tensor<2xi64>} : () -> tensor<2xi64>
    %y = "onnx.ReduceSum"(%x, %a) {keepdims = 0 : si64} : (tensor<8x64x7x7xf32>, tensor<2xi64>) -> tensor<64x7xf32>
    return %y : tensor<64x7xf32>
  }
}

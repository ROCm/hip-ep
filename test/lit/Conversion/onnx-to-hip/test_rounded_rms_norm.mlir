// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s

!x = tensor<?x?x?x?xf16>
!wide = tensor<?x?x?x?xf32>
!row = tensor<?x?x?x1xf32>
!h = tensor<?x8xf16>
!f = tensor<?x8xf32>
!r = tensor<?x1xf32>

module {
  // The graph annotates the transpose result with a symbolic last dimension.
  // Its permutation and the positive Reshape entry, not gain, prove width 8.
  // CHECK-LABEL: func.func @main_graph
  // CHECK-SAME: %[[GAIN:[^ ]+]]: tensor<8xf16>
  // CHECK: %[[X:.*]] = hip.transpose
  // CHECK-NOT: hip.cast
  // CHECK-NOT: hip.reduce_mean
  // CHECK: %[[ONE:.*]] = hip.constant {{.*}}dense<1.000000e+00> : tensor<8xf16>
  // CHECK: %[[N:.*]] = hip.rms_norm({{.*}}) ins(%[[X]], %[[ONE]] :
  // CHECK-SAME: axis = -1 : i64, epsilon = {{.*}}E-7 : f32, stash_type = 1 : i64
  // CHECK: %[[Y:.*]] = hip.mul({{.*}}) ins(%[[N]], %[[GAIN]] :
  // CHECK: return %[[Y]]
  func.func @main_graph(%input: tensor<2x?x24xf16>, %gain: tensor<8xf16>) -> !x {
    %shape = "onnx.Constant"() {value = dense<[2, -1, 3, 8]> : tensor<4xi64>} : () -> tensor<4xi64>
    %shaped = "onnx.Reshape"(%input, %shape) : (tensor<2x?x24xf16>, tensor<4xi64>) -> !x
    %x = "onnx.Transpose"(%shaped) {perm = [0, 2, 1, 3]} : (!x) -> !x
    %a = "onnx.Cast"(%x) {to = f32} : (!x) -> !wide
    %two = "onnx.Constant"() {value = dense<2.0> : tensor<f32>} : () -> tensor<f32>
    %sq = "onnx.Pow"(%a, %two) : (!wide, tensor<f32>) -> !wide
    %m = "onnx.ReduceMean"(%sq) {axes = [-1], keepdims = 1 : si64} : (!wide) -> !row
    %eps = "onnx.Constant"() {value = dense<1.0e-6> : tensor<f32>} : () -> tensor<f32>
    %p = "onnx.Add"(%m, %eps) : (!row, tensor<f32>) -> !row
    %s = "onnx.Sqrt"(%p) : (!row) -> !row
    %one = "onnx.Constant"() {value = dense<1.0> : tensor<f32>} : () -> tensor<f32>
    %inv = "onnx.Div"(%one, %s) : (tensor<f32>, !row) -> !row
    %b = "onnx.Cast"(%x) {to = f32} : (!x) -> !wide
    %n = "onnx.Mul"(%b, %inv) : (!wide, !row) -> !wide
    %rounded = "onnx.Cast"(%n) {to = f16} : (!wide) -> !x
    %y = "onnx.Mul"(%rounded, %gain) : (!x, tensor<8xf16>) -> !x
    return %y : !x
  }

  // A shared widening, square Mul, positive last axis as an input (opset
  // >=18), commuted products, and no gain are also valid.
  // CHECK-LABEL: func.func @shared_cast
  // CHECK-NOT: hip.cast
  // CHECK-NOT: hip.reduce_mean
  // CHECK: %[[Y:.*]] = hip.rms_norm
  // CHECK-SAME: epsilon = 2.500000e-01 : f32
  // CHECK: return %[[Y]]
  func.func @shared_cast(%x: !h) -> !h {
    %a = "onnx.Cast"(%x) {to = f32} : (!h) -> !f
    %sq = "onnx.Mul"(%a, %a) : (!f, !f) -> !f
    %axes = "onnx.Constant"() {value = dense<1> : tensor<1xi64>} : () -> tensor<1xi64>
    %m = "onnx.ReduceMean"(%sq, %axes) : (!f, tensor<1xi64>) -> !r
    %eps = "onnx.Constant"() {value = dense<0.25> : tensor<f32>} : () -> tensor<f32>
    %p = "onnx.Add"(%eps, %m) : (tensor<f32>, !r) -> !r
    %s = "onnx.Sqrt"(%p) : (!r) -> !r
    %one = "onnx.Constant"() {value = dense<1.0> : tensor<f32>} : () -> tensor<f32>
    %inv = "onnx.Div"(%one, %s) : (tensor<f32>, !r) -> !r
    %n = "onnx.Mul"(%inv, %a) : (!r, !f) -> !f
    %y = "onnx.Cast"(%n) {to = f16} : (!f) -> !h
    return %y : !h
  }

  // The mean is observable; do not duplicate the reduction.
  // CHECK-LABEL: func.func @shared_mean
  // CHECK: %[[M:.*]] = hip.reduce_mean
  // CHECK-NOT: hip.rms_norm
  // CHECK: return %{{.*}}, %[[M]]
  func.func @shared_mean(%x: !h) -> (!h, !r) {
    %a = "onnx.Cast"(%x) {to = f32} : (!h) -> !f
    %sq = "onnx.Mul"(%a, %a) : (!f, !f) -> !f
    %m = "onnx.ReduceMean"(%sq) {axes = [-1]} : (!f) -> !r
    %eps = "onnx.Constant"() {value = dense<0.25> : tensor<f32>} : () -> tensor<f32>
    %p = "onnx.Add"(%eps, %m) : (tensor<f32>, !r) -> !r
    %s = "onnx.Sqrt"(%p) : (!r) -> !r
    %one = "onnx.Constant"() {value = dense<1.0> : tensor<f32>} : () -> tensor<f32>
    %inv = "onnx.Div"(%one, %s) : (tensor<f32>, !r) -> !r
    %n = "onnx.Mul"(%inv, %a) : (!r, !f) -> !f
    %y = "onnx.Cast"(%n) {to = f16} : (!f) -> !h
    return %y, %m : !h, !r
  }

  // A gain length of 8 is not a width proof: %x's width could be 1.
  // CHECK-LABEL: func.func @unknown_width
  // CHECK: hip.reduce_mean
  // CHECK-NOT: hip.rms_norm
  // CHECK: return
  func.func @unknown_width(%x: !x, %gain: tensor<8xf16>) -> !x {
    %a = "onnx.Cast"(%x) {to = f32} : (!x) -> !wide
    %sq = "onnx.Mul"(%a, %a) : (!wide, !wide) -> !wide
    %m = "onnx.ReduceMean"(%sq) {axes = [-1]} : (!wide) -> !row
    %eps = "onnx.Constant"() {value = dense<0.25> : tensor<f32>} : () -> tensor<f32>
    %p = "onnx.Add"(%m, %eps) : (!row, tensor<f32>) -> !row
    %s = "onnx.Sqrt"(%p) : (!row) -> !row
    %one = "onnx.Constant"() {value = dense<1.0> : tensor<f32>} : () -> tensor<f32>
    %inv = "onnx.Div"(%one, %s) : (tensor<f32>, !row) -> !row
    %n = "onnx.Mul"(%a, %inv) : (!wide, !row) -> !wide
    %round = "onnx.Cast"(%n) {to = f16} : (!wide) -> !x
    %y = "onnx.Mul"(%round, %gain) : (!x, tensor<8xf16>) -> !x
    return %y : !x
  }

  // Absent axes means all axes, not the last axis.
  // CHECK-LABEL: func.func @absent_axes
  // CHECK: hip.reduce_mean
  // CHECK-NOT: hip.rms_norm
  // CHECK: return
  func.func @absent_axes(%x: !h) -> !h {
    %a = "onnx.Cast"(%x) {to = f32} : (!h) -> !f
    %sq = "onnx.Mul"(%a, %a) : (!f, !f) -> !f
    %m = "onnx.ReduceMean"(%sq) : (!f) -> tensor<1x1xf32>
    %eps = "onnx.Constant"() {value = dense<0.25> : tensor<f32>} : () -> tensor<f32>
    %p = "onnx.Add"(%m, %eps) : (tensor<1x1xf32>, tensor<f32>) -> tensor<1x1xf32>
    %s = "onnx.Sqrt"(%p) : (tensor<1x1xf32>) -> tensor<1x1xf32>
    %one = "onnx.Constant"() {value = dense<1.0> : tensor<f32>} : () -> tensor<f32>
    %inv = "onnx.Div"(%one, %s) : (tensor<f32>, tensor<1x1xf32>) -> tensor<1x1xf32>
    %n = "onnx.Mul"(%a, %inv) : (!f, tensor<1x1xf32>) -> !f
    %y = "onnx.Cast"(%n) {to = f16} : (!f) -> !h
    return %y : !h
  }

  // Equal types do not mean the two widening casts read the same value.
  // CHECK-LABEL: func.func @different_sources
  // CHECK: hip.reduce_mean
  // CHECK-NOT: hip.rms_norm
  // CHECK: return
  func.func @different_sources(%x: !h, %z: !h) -> !h {
    %a = "onnx.Cast"(%x) {to = f32} : (!h) -> !f
    %sq = "onnx.Mul"(%a, %a) : (!f, !f) -> !f
    %m = "onnx.ReduceMean"(%sq) {axes = [-1]} : (!f) -> !r
    %eps = "onnx.Constant"() {value = dense<1.0e-6> : tensor<f32>} : () -> tensor<f32>
    %p = "onnx.Add"(%m, %eps) : (!r, tensor<f32>) -> !r
    %s = "onnx.Sqrt"(%p) : (!r) -> !r
    %one = "onnx.Constant"() {value = dense<1.0> : tensor<f32>} : () -> tensor<f32>
    %inv = "onnx.Div"(%one, %s) : (tensor<f32>, !r) -> !r
    %b = "onnx.Cast"(%z) {to = f32} : (!h) -> !f
    %n = "onnx.Mul"(%b, %inv) : (!f, !r) -> !f
    %y = "onnx.Cast"(%n) {to = f16} : (!f) -> !h
    return %y : !h
  }
}

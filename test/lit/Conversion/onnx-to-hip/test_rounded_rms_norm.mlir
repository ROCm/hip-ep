// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s
// RUN: hip-mlir-opt %s --onnx-to-hip-pipeline --hip-to-llvm-pipeline | FileCheck %s --check-prefix=LLVM

!h = tensor<?x64xf16>
!w = tensor<?x64xf32>
!g = tensor<64xf16>
!r = tensor<?x1xf32>

func.func @main_graph(%x: tensor<1xf16>) -> tensor<1xf16> {
  return %x : tensor<1xf16>
}

// CHECK-LABEL: @rounded(
// CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<?x64xf16>, %[[G:.*]]: tensor<64xf16>
// CHECK: %[[Y:.*]] = hip.rounded_rms_norm(%[[CTX]]) ins(%[[X]], %[[G]]
// CHECK-SAME: epsilon = 9.99999997E-7 : f32
// CHECK-NEXT: return %[[Y]]
// LLVM: llvm.call @wrap_rounded_rms_norm({{.*}}) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, f32) -> i32
func.func @rounded(%x: !h, %gain: !g) -> !h {
  %two = "onnx.Constant"() {value = dense<2.0> : tensor<f32>} : () -> tensor<f32>
  %eps = "onnx.Constant"() {value = dense<1.0e-6> : tensor<f32>} : () -> tensor<f32>
  %a = "onnx.Cast"(%x) {to = f32} : (!h) -> !w
  %p = "onnx.Pow"(%a, %two) : (!w, tensor<f32>) -> !w
  %m = "onnx.ReduceMean"(%p) {axes = [-1], keepdims = 1 : si64} : (!w) -> !r
  %e = "onnx.Add"(%eps, %m) : (tensor<f32>, !r) -> !r
  %s = "onnx.Sqrt"(%e) : (!r) -> !r
  %n = "onnx.Div"(%a, %s) : (!w, !r) -> !w
  %h = "onnx.Cast"(%n) {to = f16} : (!w) -> !h
  %y = "onnx.Mul"(%gain, %h) : (!g, !h) -> !h
  return %y : !h
}

// An externally visible rounded intermediate cannot be eliminated.
// CHECK-LABEL: @shared(
// CHECK-NOT: hip.rounded_rms_norm
// CHECK: return
func.func @shared(%x: !h, %gain: !g) -> (!h, !h) {
  %eps = "onnx.Constant"() {value = dense<1.0e-6> : tensor<f32>} : () -> tensor<f32>
  %a = "onnx.Cast"(%x) {to = f32} : (!h) -> !w
  %p = "onnx.Mul"(%a, %a) : (!w, !w) -> !w
  %m = "onnx.ReduceMean"(%p) {axes = [-1]} : (!w) -> !r
  %e = "onnx.Add"(%m, %eps) : (!r, tensor<f32>) -> !r
  %s = "onnx.Sqrt"(%e) : (!r) -> !r
  %n = "onnx.Div"(%a, %s) : (!w, !r) -> !w
  %h = "onnx.Cast"(%n) {to = f16} : (!w) -> !h
  %y = "onnx.Mul"(%h, %gain) : (!h, !g) -> !h
  return %y, %h : !h, !h
}

// CHECK-LABEL: @wrong_axis(
// CHECK-NOT: hip.rounded_rms_norm
// CHECK: return
func.func @wrong_axis(%x: !h, %gain: !g) -> !h {
  %eps = "onnx.Constant"() {value = dense<1.0e-6> : tensor<f32>} : () -> tensor<f32>
  %a = "onnx.Cast"(%x) {to = f32} : (!h) -> !w
  %p = "onnx.Mul"(%a, %a) : (!w, !w) -> !w
  %m = "onnx.ReduceMean"(%p) {axes = [0]} : (!w) -> tensor<1x64xf32>
  %e = "onnx.Add"(%m, %eps) : (tensor<1x64xf32>, tensor<f32>) -> tensor<1x64xf32>
  %s = "onnx.Sqrt"(%e) : (tensor<1x64xf32>) -> tensor<1x64xf32>
  %n = "onnx.Div"(%a, %s) : (!w, tensor<1x64xf32>) -> !w
  %h = "onnx.Cast"(%n) {to = f16} : (!w) -> !h
  %y = "onnx.Mul"(%h, %gain) : (!h, !g) -> !h
  return %y : !h
}

// A runtime epsilon is not the scalar attribute the kernel accepts.
// CHECK-LABEL: @dynamic_epsilon(
// CHECK-NOT: hip.rounded_rms_norm
// CHECK: return
func.func @dynamic_epsilon(%x: !h, %gain: !g, %eps: tensor<f32>) -> !h {
  %a = "onnx.Cast"(%x) {to = f32} : (!h) -> !w
  %p = "onnx.Mul"(%a, %a) : (!w, !w) -> !w
  %m = "onnx.ReduceMean"(%p) {axes = [-1]} : (!w) -> !r
  %e = "onnx.Add"(%m, %eps) : (!r, tensor<f32>) -> !r
  %s = "onnx.Sqrt"(%e) : (!r) -> !r
  %n = "onnx.Div"(%a, %s) : (!w, !r) -> !w
  %h = "onnx.Cast"(%n) {to = f16} : (!w) -> !h
  %y = "onnx.Mul"(%h, %gain) : (!h, !g) -> !h
  return %y : !h
}

// A gain multiplied in FP32 before the only narrowing cast has different
// semantics. Do not select the rounded-before-gain kernel for this graph.
// CHECK-LABEL: @late_round(
// CHECK-NOT: hip.rounded_rms_norm
// CHECK: return
func.func @late_round(%x: !h, %gain: tensor<64xf32>) -> !h {
  %eps = "onnx.Constant"() {value = dense<1.0e-6> : tensor<f32>} : () -> tensor<f32>
  %a = "onnx.Cast"(%x) {to = f32} : (!h) -> !w
  %p = "onnx.Mul"(%a, %a) : (!w, !w) -> !w
  %m = "onnx.ReduceMean"(%p) {axes = [-1]} : (!w) -> !r
  %e = "onnx.Add"(%m, %eps) : (!r, tensor<f32>) -> !r
  %s = "onnx.Sqrt"(%e) : (!r) -> !r
  %n = "onnx.Div"(%a, %s) : (!w, !r) -> !w
  %scaled = "onnx.Mul"(%n, %gain) : (!w, tensor<64xf32>) -> !w
  %y = "onnx.Cast"(%scaled) {to = f16} : (!w) -> !h
  return %y : !h
}

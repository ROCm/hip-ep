// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
// RUN: split-file %s %t
// RUN: cat %t/common %t/joint | hip-mlir-opt --convert-onnx-to-hip | FileCheck %s --check-prefix=JOINT
// RUN: cat %t/common %t/shared | hip-mlir-opt --convert-onnx-to-hip | FileCheck %s --check-prefix=MISS
// RUN: cat %t/common %t/mixed | hip-mlir-opt --convert-onnx-to-hip | FileCheck %s --check-prefix=MISS
// RUN: cat %t/common %t/dynamic | hip-mlir-opt --convert-onnx-to-hip | FileCheck %s --check-prefix=MISS
// RUN: cat %t/common %t/channel | hip-mlir-opt --convert-onnx-to-hip | FileCheck %s --check-prefix=MISS
// RUN: cat %t/common %t/branched | hip-mlir-opt --convert-onnx-to-hip | FileCheck %s --check-prefix=MISS
// RUN: cat %t/common %t/result_fanout | hip-mlir-opt --convert-onnx-to-hip | FileCheck %s --check-prefix=MISS
// RUN: cat %t/common %t/transpose | hip-mlir-opt --convert-onnx-to-hip | FileCheck %s --check-prefix=MISS
// RUN: cat %t/common %t/dynamic_rows | hip-mlir-opt --convert-onnx-to-hip | FileCheck %s --check-prefix=MISS
//
// JOINT-LABEL: func.func @main_graph(
// JOINT-SAME: %[[X:arg[0-9]+]]: tensor<2x64xf16>, %[[A:arg[0-9]+]]: tensor<64xf16>, %[[B:arg[0-9]+]]: tensor<64xf16>
// JOINT: %[[R:[0-9]+]] = hip.rounded_rms_norm({{.*}}) ins(%[[X]], %[[B]], %[[S:[a-zA-Z0-9_]+]] :
// JOINT: %[[Q:[0-9]+]] = hip.rounded_rms_norm({{.*}}) ins(%[[X]], %[[A]], %[[S]] :
// JOINT: tensor.insert_slice %[[Q]] into
// JOINT: tensor.insert_slice %[[R]] into
// JOINT-NOT: hip.mul
// JOINT: return
// MISS-LABEL: func.func @main_graph(
// MISS: hip.rounded_rms_norm({{.*}}) ins(%{{[a-zA-Z0-9_]+}}, %{{[a-zA-Z0-9_]+}} :
// MISS-NOT: hip.rounded_rms_norm({{.*}}) ins(%{{[a-zA-Z0-9_]+}}, %{{[a-zA-Z0-9_]+}}, %
// MISS: hip.mul
// MISS: return
//
//--- common
!t = tensor<2x64xf16>
!g = tensor<64xf16>
!z = tensor<4x64xf16>
//--- joint
func.func @main_graph(%ctx: !hip.context, %x: !t, %a: !g, %b: !g) -> !z {
  %s = arith.constant dense<0.353515625> : tensor<1xf16>
  %e = tensor.empty() : !t
  %r = hip.rounded_rms_norm(%ctx) ins(%x, %b : !t, !g) outs(%e : !t) {epsilon = 1.0e-6 : f32} : !t
  %q = hip.rounded_rms_norm(%ctx) ins(%x, %a : !t, !g) outs(%e : !t) {epsilon = 1.0e-6 : f32} : !t
  %c = "onnx.Concat"(%q, %r) {axis = 0 : si64} : (!t, !t) -> !z
  %y = "onnx.Mul"(%s, %c) : (tensor<1xf16>, !z) -> !z
  return %y : !z
}
//--- shared
func.func @main_graph(%ctx: !hip.context, %x: !t, %a: !g, %b: !g) -> (!z, !t) {
  %s = arith.constant dense<0.5> : tensor<f16>
  %e = tensor.empty() : !t
  %r = hip.rounded_rms_norm(%ctx) ins(%x, %a : !t, !g) outs(%e : !t) {epsilon = 1.0e-6 : f32} : !t
  %q = hip.rounded_rms_norm(%ctx) ins(%x, %b : !t, !g) outs(%e : !t) {epsilon = 1.0e-6 : f32} : !t
  %c = "onnx.Concat"(%r, %q) {axis = 0 : si64} : (!t, !t) -> !z
  %y = "onnx.Mul"(%c, %s) : (!z, tensor<f16>) -> !z
  return %y, %q : !z, !t
}
//--- mixed
func.func @main_graph(%ctx: !hip.context, %x: !t, %a: !g) -> !z {
  %s = arith.constant dense<0.5> : tensor<f16>
  %e = tensor.empty() : !t
  %r = hip.rounded_rms_norm(%ctx) ins(%x, %a : !t, !g) outs(%e : !t) {epsilon = 1.0e-6 : f32} : !t
  %c = "onnx.Concat"(%r, %x) {axis = 0 : si64} : (!t, !t) -> !z
  %y = "onnx.Mul"(%c, %s) : (!z, tensor<f16>) -> !z
  return %y : !z
}
//--- dynamic
func.func @main_graph(%ctx: !hip.context, %x: !t, %a: !g, %s: tensor<1xf16>) -> !t {
  %e = tensor.empty() : !t
  %r = hip.rounded_rms_norm(%ctx) ins(%x, %a : !t, !g) outs(%e : !t) {epsilon = 1.0e-6 : f32} : !t
  %y = "onnx.Mul"(%r, %s) : (!t, tensor<1xf16>) -> !t
  return %y : !t
}
//--- channel
func.func @main_graph(%ctx: !hip.context, %x: !t, %a: !g) -> !t {
  %s = arith.constant dense<0.5> : tensor<2x1xf16>
  %e = tensor.empty() : !t
  %r = hip.rounded_rms_norm(%ctx) ins(%x, %a : !t, !g) outs(%e : !t) {epsilon = 1.0e-6 : f32} : !t
  %y = "onnx.Mul"(%r, %s) : (!t, tensor<2x1xf16>) -> !t
  return %y : !t
}
//--- branched
func.func @main_graph(%ctx: !hip.context, %x: !t, %a: !g) -> (!t, !t) {
  %s = arith.constant dense<0.5> : tensor<f16>
  %t = arith.constant dense<0.25> : tensor<f16>
  %e = tensor.empty() : !t
  %r = hip.rounded_rms_norm(%ctx) ins(%x, %a : !t, !g) outs(%e : !t) {epsilon = 1.0e-6 : f32} : !t
  %y = "onnx.Mul"(%r, %s) : (!t, tensor<f16>) -> !t
  %z = "onnx.Mul"(%t, %r) : (tensor<f16>, !t) -> !t
  return %y, %z : !t, !t
}
//--- result_fanout
func.func @main_graph(%ctx: !hip.context, %x: !t, %a: !g) -> (!t, !t) {
  %s = arith.constant dense<0.5> : tensor<f16>
  %e = tensor.empty() : !t
  %r = hip.rounded_rms_norm(%ctx) ins(%x, %a : !t, !g) outs(%e : !t) {epsilon = 1.0e-6 : f32} : !t
  %y = "onnx.Mul"(%r, %s) : (!t, tensor<f16>) -> !t
  return %y, %y : !t, !t
}
//--- transpose
!sq = tensor<64x64xf16>
func.func @main_graph(%ctx: !hip.context, %x: !sq, %a: !g) -> !sq {
  %s = arith.constant dense<0.5> : tensor<f16>
  %e = tensor.empty() : !sq
  %r = hip.rounded_rms_norm(%ctx) ins(%x, %a : !sq, !g) outs(%e : !sq) {epsilon = 1.0e-6 : f32} : !sq
  %v = "onnx.Transpose"(%r) {perm = [1, 0]} : (!sq) -> !sq
  %y = "onnx.Mul"(%v, %s) : (!sq, tensor<f16>) -> !sq
  return %y : !sq
}
//--- dynamic_rows
!d = tensor<?x64xf16>
func.func @main_graph(%ctx: !hip.context, %x: !d, %a: !g, %e: !d) -> !d {
  %s = arith.constant dense<0.5> : tensor<f16>
  %r = hip.rounded_rms_norm(%ctx) ins(%x, %a : !d, !g) outs(%e : !d) {epsilon = 1.0e-6 : f32} : !d
  %y = "onnx.Mul"(%r, %s) : (!d, tensor<f16>) -> !d
  return %y : !d
}

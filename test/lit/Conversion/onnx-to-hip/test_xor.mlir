// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s

module {
  func.func @main_graph(%arg0: tensor<4xi1>) -> tensor<4xi1> {
    return %arg0 : tensor<4xi1>
  }

  // Xor(A, B) decomposes into Not(Equal(A, B)), each lowered to its own hip.*
  // op. The original onnx.Xor must disappear: a surviving onnx op fails
  // bufferization with "op was not bufferized".
  func.func @xor_static(%a: tensor<3x4xi1>, %b: tensor<3x4xi1>) -> tensor<3x4xi1> {
    %r = "onnx.Xor"(%a, %b) : (tensor<3x4xi1>, tensor<3x4xi1>) -> tensor<3x4xi1>
    return %r : tensor<3x4xi1>
  }

  // CHECK-LABEL: func.func @xor_static
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[A:.*]]: tensor<3x4xi1>, %[[B:.*]]: tensor<3x4xi1>)
  // CHECK-NOT: onnx.Xor
  // CHECK: hip.equal(%[[CTX]]) ins(%[[A]], %[[B]] : tensor<3x4xi1>, tensor<3x4xi1>) outs({{.*}} : tensor<3x4xi1>)
  // CHECK: hip.not(%[[CTX]]) ins({{.*}} : tensor<3x4xi1>) outs({{.*}} : tensor<3x4xi1>)

  // Booleans reach this pass as ui8 once the front end has legalized them
  // (hip.less produces ui8). A rank-0 operand broadcasts, as in the
  // bodypose_decode model (`/Xor`, `/Xor_1`).
  func.func @xor_ui8_scalar(%a: tensor<1x6xui8>, %b: tensor<ui8>) -> tensor<1x6xui8> {
    %r = "onnx.Xor"(%a, %b) : (tensor<1x6xui8>, tensor<ui8>) -> tensor<1x6xui8>
    return %r : tensor<1x6xui8>
  }

  // CHECK-LABEL: func.func @xor_ui8_scalar
  // CHECK-NOT: onnx.Xor
  // CHECK: hip.equal({{.*}}) ins({{.*}}, {{.*}} : tensor<1x6xui8>, tensor<ui8>) outs({{.*}} : tensor<1x6xui8>)
  // CHECK: hip.not({{.*}}) ins({{.*}} : tensor<1x6xui8>) outs({{.*}} : tensor<1x6xui8>)

  func.func @xor_broadcast(%a: tensor<3x4xi1>, %b: tensor<4xi1>) -> tensor<3x4xi1> {
    %r = "onnx.Xor"(%a, %b) : (tensor<3x4xi1>, tensor<4xi1>) -> tensor<3x4xi1>
    return %r : tensor<3x4xi1>
  }

  // CHECK-LABEL: func.func @xor_broadcast
  // CHECK-NOT: onnx.Xor
  // CHECK: hip.equal({{.*}}) ins({{.*}}, {{.*}} : tensor<3x4xi1>, tensor<4xi1>) outs({{.*}} : tensor<3x4xi1>)
  // CHECK: hip.not({{.*}}) ins({{.*}} : tensor<3x4xi1>) outs({{.*}} : tensor<3x4xi1>)

  func.func @xor_dynamic(%a: tensor<?x?xi1>, %b: tensor<?x?xi1>) -> tensor<?x?xi1> {
    %r = "onnx.Xor"(%a, %b) : (tensor<?x?xi1>, tensor<?x?xi1>) -> tensor<?x?xi1>
    return %r : tensor<?x?xi1>
  }

  // CHECK-LABEL: func.func @xor_dynamic
  // CHECK-NOT: onnx.Xor
  // CHECK: tensor.empty
  // CHECK: hip.equal({{.*}}) ins({{.*}}, {{.*}} : tensor<?x?xi1>, tensor<?x?xi1>) outs({{.*}} : tensor<?x?xi1>)
  // CHECK: hip.not({{.*}}) ins({{.*}} : tensor<?x?xi1>) outs({{.*}} : tensor<?x?xi1>)
}

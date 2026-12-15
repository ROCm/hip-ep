// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s

module {
  func.func @main_graph(%x: tensor<1x3xbf16>) -> tensor<1x3xbf16> {
    // CHECK-LABEL: func.func @main_graph
    %y = "onnx.Softmax"(%x) {axis = -1 : si64} : (tensor<1x3xbf16>) -> tensor<1x3xbf16>
    // CHECK: hip.miopen.softmax({{.*}}) ins({{.*}} : tensor<1x3xbf16>)
    return %y : tensor<1x3xbf16>
  }
}

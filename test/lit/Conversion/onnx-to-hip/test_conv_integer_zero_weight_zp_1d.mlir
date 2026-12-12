// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip=conv-integer-quant-conv | FileCheck %s

// A constant weight zero point sitting at its rebase offset (0 for i8) adds
// nothing, so a 1D ConvInteger must not pay for a correction convolution. The
// rank-3 zero point is checked before the 1D expansion wraps it in an
// expand_shape that would hide the constant.
module {
  func.func @main_graph(%x: tensor<1x1x4xi8>, %w: tensor<2x1x2xi8>)
      -> (tensor<1x2x3xi32>) {
    %none = "onnx.NoValue"() {value} : () -> none
    %wz = "onnx.Constant"() {value = dense<0> : tensor<2x1x1xi8>}
        : () -> tensor<2x1x1xi8>
    %y = "onnx.ConvInteger"(%x, %w, %none, %wz) {
      kernel_shape = [2], strides = [1], dilations = [1], pads = [0, 0],
      group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<1x1x4xi8>, tensor<2x1x2xi8>, none, tensor<2x1x1xi8>)
        -> tensor<1x2x3xi32>
    return %y : tensor<1x2x3xi32>
  }

  // CHECK-LABEL: func.func @main_graph
  // CHECK: hip.quant_conv
  // CHECK-NOT: hip.quant_conv
  // CHECK-NOT: hip.sub
}

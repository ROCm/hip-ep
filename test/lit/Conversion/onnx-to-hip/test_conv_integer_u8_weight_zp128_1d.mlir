// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip=conv-integer-quant-conv | FileCheck %s

// A uint8 weight whose constant zero point is 128 sits at its rebase offset, so
// the 1D lowering drops the correction convolution. It must do that by seeing
// the explicit constant, not by treating the zero point as omitted: an omitted
// uint8 zero point is materialized as 0, which rebases to -128 and would add a
// wrong correction (x=2, w=129, w_zp=128 would give 258, not 2).
module {
  func.func @main_graph(%x: tensor<1x1x4xi8>, %w: tensor<2x1x1xui8>)
      -> (tensor<1x2x4xi32>) {
    %none = "onnx.NoValue"() {value} : () -> none
    %wz = "onnx.Constant"() {value = dense<128> : tensor<2x1x1xui8>}
        : () -> tensor<2x1x1xui8>
    %y = "onnx.ConvInteger"(%x, %w, %none, %wz) {
      kernel_shape = [1], strides = [1], dilations = [1], pads = [0, 0],
      group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<1x1x4xi8>, tensor<2x1x1xui8>, none, tensor<2x1x1xui8>)
        -> tensor<1x2x4xi32>
    return %y : tensor<1x2x4xi32>
  }

  // CHECK-LABEL: func.func @main_graph
  // The explicit 128 constant stays; nothing recreates a 0 zero point.
  // CHECK-NOT: dense<0> : tensor<ui8>
  // CHECK: hip.quant_conv
  // CHECK-NOT: hip.quant_conv
  // CHECK-NOT: hip.sub
}

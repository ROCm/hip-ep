// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip=conv-integer-quant-conv | FileCheck %s

module {
  func.func @main_graph(
      %x: tensor<3x2x4x4xi8>, %w: tensor<2x2x3x3xi8>, %xzp: tensor<i8>,
      %xe: tensor<0x2x4x4xi8>, %we: tensor<0x2x3x3xi8>,
      %xs: tensor<1x2x4x4xi8>) -> (
        tensor<3x2x4x4xi32>, tensor<0x2x4x4xi32>, tensor<1x0x4x4xi32>) {
    %batched = "onnx.ConvInteger"(%x, %w, %xzp) {
      kernel_shape = [3, 3], strides = [1, 1], dilations = [1, 1],
      pads = [1, 1, 1, 1], group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<3x2x4x4xi8>, tensor<2x2x3x3xi8>, tensor<i8>)
        -> tensor<3x2x4x4xi32>
    %empty_batch = "onnx.ConvInteger"(%xe, %w) {
      kernel_shape = [3, 3], strides = [1, 1], dilations = [1, 1],
      pads = [1, 1, 1, 1], group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<0x2x4x4xi8>, tensor<2x2x3x3xi8>) -> tensor<0x2x4x4xi32>
    %empty_channels = "onnx.ConvInteger"(%xs, %we) {
      kernel_shape = [3, 3], strides = [1, 1], dilations = [1, 1],
      pads = [1, 1, 1, 1], group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<1x2x4x4xi8>, tensor<0x2x3x3xi8>) -> tensor<1x0x4x4xi32>
    return %batched, %empty_batch, %empty_channels :
        tensor<3x2x4x4xi32>, tensor<0x2x4x4xi32>, tensor<1x0x4x4xi32>
  }

  // CHECK-LABEL: func.func @main_graph

  // x_zero_point is the same for every image. It is broadcast to a single
  // image, its correction convolution runs on that image alone, and the
  // subtraction broadcasts the result over the batch of three.
  // CHECK: hip.expand
  // CHECK-SAME: tensor<1x2x4x4xi8>
  // CHECK: hip.quant_conv
  // CHECK-SAME: ins({{.*}} : tensor<3x2x4x4xi8>, tensor<2x2x3x3xi8>)
  // CHECK: hip.quant_conv
  // CHECK-SAME: ins({{.*}} : tensor<1x2x4x4xi8>, tensor<2x2x3x3xi8>)
  // CHECK-SAME: outs({{.*}} : tensor<1x2x4x4xi32>)
  // CHECK: hip.sub
  // CHECK-SAME: ins({{.*}} : tensor<3x2x4x4xi32>, tensor<1x2x4x4xi32>)
  // CHECK-NOT: hip.quant_conv

  // A zero extent gives zero-sized tensors the TOSA lowering of
  // hip.quant_conv cannot represent, so an empty batch and an empty output
  // channel axis both stay on hip.conv.
  // CHECK: hip.conv
  // CHECK-SAME: tensor<0x2x4x4xf32>
  // CHECK: hip.conv
  // CHECK-SAME: tensor<1x0x4x4xf32>
  // CHECK-NOT: hip.quant_conv
}

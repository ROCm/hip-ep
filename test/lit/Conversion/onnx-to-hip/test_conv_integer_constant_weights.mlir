// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip=conv-integer-quant-conv --split-input-file | FileCheck %s

// Constant uint8 weights with a constant weight zero point and a runtime input
// zero point. w8 = w - 128 is folded; the weight zero point (120, rebased -8)
// becomes a one-output-channel window-sum quant_conv times -8; the input zero
// point multiplies D = sum_c (w - 120) per output channel ([60, -30]). Two
// quant_convs in all, instead of four plus two broadcast zero points.

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.constant {{.*}}dense<{{\[\[\[\[}}2]], {{\[\[}}12]], {{\[\[}}22]]], {{\[\[\[}}-28]], {{\[\[}}-18]], {{\[\[}}-8]]]]> : tensor<2x3x1x1xi8>
// CHECK: hip.quant_conv
// CHECK-SAME: tensor<2x3x1x1xi8>
// CHECK: hip.constant {{.*}}dense<1> : tensor<1x3x1x1xi8>
// CHECK: hip.quant_conv
// CHECK-SAME: tensor<1x3x1x1xi8>
// CHECK-SAME: tensor<1x1x2x2xi32>
// CHECK: hip.constant {{.*}}dense<-8> : tensor<1x1x1x1xi32>
// CHECK: hip.mul
// CHECK: hip.sub
// CHECK-NOT: hip.expand
// CHECK: hip.constant {{.*}}dense<{{\[\[\[\[}}60]], {{\[\[}}-30]]]]> : tensor<1x2x1x1xi32>
// CHECK: hip.cast
// CHECK-SAME: tensor<1xi32>
// CHECK: hip.sub
// CHECK: hip.mul
// CHECK-SAME: tensor<1x2x1x1xi32>
// CHECK: hip.sub
// CHECK-NOT: hip.quant_conv
// CHECK: return

module {
  func.func @main_graph(%x: tensor<1x3x2x2xui8>, %xzp: tensor<ui8>)
      -> tensor<1x2x2x2xi32> {
    %w = "onnx.Constant"() {value = dense<[[[[130]], [[140]], [[150]]],
                                           [[[100]], [[110]], [[120]]]]>
        : tensor<2x3x1x1xui8>} : () -> tensor<2x3x1x1xui8>
    %wzp = "onnx.Constant"() {value = dense<120> : tensor<ui8>}
        : () -> tensor<ui8>
    %y = "onnx.ConvInteger"(%x, %w, %xzp, %wzp) {
      kernel_shape = [1, 1], strides = [1, 1], dilations = [1, 1],
      group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<1x3x2x2xui8>, tensor<2x3x1x1xui8>, tensor<ui8>, tensor<ui8>)
        -> tensor<1x2x2x2xi32>
    return %y : tensor<1x2x2x2xi32>
  }
}

// -----

// A padded 3x3 window: D counts the valid taps at each output position
// (corners 4, edges 6, center 9) times w - wzp = 1. The weight zero point is
// the rebase offset, so there is no window-sum convolution.

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.quant_conv
// CHECK-NOT: hip.quant_conv
// CHECK: hip.constant {{.*}}dense<{{\[\[\[\[}}4, 6, 4], [6, 9, 6], [4, 6, 4]]]]> : tensor<1x1x3x3xi32>
// CHECK-NOT: hip.quant_conv
// CHECK: hip.mul
// CHECK-SAME: tensor<1x1x3x3xi32>
// CHECK: hip.sub
// CHECK: return

module {
  func.func @main_graph(%x: tensor<1x1x3x3xui8>, %xzp: tensor<ui8>)
      -> tensor<1x1x3x3xi32> {
    %w = "onnx.Constant"() {value = dense<129> : tensor<1x1x3x3xui8>}
        : () -> tensor<1x1x3x3xui8>
    %wzp = "onnx.Constant"() {value = dense<128> : tensor<ui8>}
        : () -> tensor<ui8>
    %y = "onnx.ConvInteger"(%x, %w, %xzp, %wzp) {
      kernel_shape = [3, 3], strides = [1, 1], dilations = [1, 1],
      pads = [1, 1, 1, 1], group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<1x1x3x3xui8>, tensor<1x1x3x3xui8>, tensor<ui8>, tensor<ui8>)
        -> tensor<1x1x3x3xi32>
    return %y : tensor<1x1x3x3xi32>
  }
}

// -----

// A per-channel weight zero point keeps the four-convolution form.

// CHECK-LABEL: func.func @main_graph
// CHECK-COUNT-4: hip.quant_conv

module {
  func.func @main_graph(%x: tensor<1x1x2x2xui8>, %xzp: tensor<ui8>)
      -> tensor<1x2x2x2xi32> {
    %w = "onnx.Constant"() {value = dense<7> : tensor<2x1x1x1xui8>}
        : () -> tensor<2x1x1x1xui8>
    %wzp = "onnx.Constant"() {value = dense<[1, 2]> : tensor<2xui8>}
        : () -> tensor<2xui8>
    %y = "onnx.ConvInteger"(%x, %w, %xzp, %wzp) {
      kernel_shape = [1, 1], strides = [1, 1], dilations = [1, 1],
      group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<1x1x2x2xui8>, tensor<2x1x1x1xui8>, tensor<ui8>, tensor<2xui8>)
        -> tensor<1x2x2x2xi32>
    return %y : tensor<1x2x2x2xi32>
  }
}

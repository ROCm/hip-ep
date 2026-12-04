// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip=conv-integer-quant-conv --split-input-file | FileCheck %s
// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip=conv-integer-quant-conv --split-input-file \
// RUN:   | FileCheck %s --check-prefix=SHARE --implicit-check-not="dense<1> : tensor<1x3x3x3xi8>"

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

// -----

// The input zero point comes from a DynamicQuantizeLinear of a Relu output,
// so it is 0 (rebased -128) at compile time: zx8 * D folds to one constant,
// -128 * [60, -30] = [-7680, 3840], with no zero-point cast or multiply. The
// quantized bytes reach both quant_convs unchanged (hip.quant_conv reads ui8
// as x - 128), so no rebase op sits between the quantize and the convs.

// CHECK-LABEL: func.func @main_graph
// CHECK: %[[Y:.*]] = hip.quantize_linear
// CHECK-NOT: hip.cast
// CHECK: hip.quant_conv({{.*}}) ins(%[[Y]], %{{.*}} : tensor<1x3x2x2xui8>, tensor<2x3x1x1xi8>)
// CHECK: hip.quant_conv({{.*}}) ins(%[[Y]], %{{.*}} : tensor<1x3x2x2xui8>, tensor<1x3x1x1xi8>)
// CHECK: hip.constant {{.*}}dense<{{\[\[\[\[}}-7680]], {{\[\[}}3840]]]]> : tensor<1x2x1x1xi32>
// CHECK-NOT: hip.cast
// CHECK-NOT: hip.mul{{.*}}tensor<1x2x1x1xi32>
// CHECK: hip.sub
// CHECK: return

module {
  func.func @main_graph(%a: tensor<1x3x2x2xf32>) -> tensor<1x2x2x2xi32> {
    %x = "onnx.Relu"(%a) : (tensor<1x3x2x2xf32>) -> tensor<1x3x2x2xf32>
    %q, %s, %z = "onnx.DynamicQuantizeLinear"(%x)
        : (tensor<1x3x2x2xf32>)
          -> (tensor<1x3x2x2xui8>, tensor<f32>, tensor<ui8>)
    %w = "onnx.Constant"() {value = dense<[[[[130]], [[140]], [[150]]],
                                           [[[100]], [[110]], [[120]]]]>
        : tensor<2x3x1x1xui8>} : () -> tensor<2x3x1x1xui8>
    %wzp = "onnx.Constant"() {value = dense<120> : tensor<ui8>}
        : () -> tensor<ui8>
    %y = "onnx.ConvInteger"(%q, %w, %z, %wzp) {
      kernel_shape = [1, 1], strides = [1, 1], dilations = [1, 1],
      group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<1x3x2x2xui8>, tensor<2x3x1x1xui8>, tensor<ui8>, tensor<ui8>)
        -> tensor<1x2x2x2xi32>
    return %y : tensor<1x2x2x2xi32>
  }
}

// -----

// Two convolutions read one input through the same 3x3 window with different
// weight zero points: they share one window-sum quant_conv, each scaling it by
// its own rebased zero point (-28 and +2). A 1x1 convolution of the same input
// has a different window and gets its own.

// CHECK-LABEL: func.func @main_graph
// CHECK-DAG: dense<1> : tensor<1x3x1x1xi8>
// CHECK-DAG: dense<-28> : tensor<1x1x1x1xi32>
// CHECK-DAG: dense<2> : tensor<1x1x1x1xi32>
// CHECK: return
// SHARE: dense<1> : tensor<1x3x3x3xi8>

module {
  func.func @main_graph(%x: tensor<1x3x4x4xui8>)
      -> (tensor<1x2x4x4xi32>, tensor<1x2x4x4xi32>, tensor<1x2x4x4xi32>) {
    %w = "onnx.Constant"() {value = dense<7> : tensor<2x3x3x3xui8>}
        : () -> tensor<2x3x3x3xui8>
    %w1 = "onnx.Constant"() {value = dense<9> : tensor<2x3x1x1xui8>}
        : () -> tensor<2x3x1x1xui8>
    %z = "onnx.Constant"() {value = dense<0> : tensor<ui8>} : () -> tensor<ui8>
    %wzp0 = "onnx.Constant"() {value = dense<100> : tensor<ui8>}
        : () -> tensor<ui8>
    %wzp1 = "onnx.Constant"() {value = dense<130> : tensor<ui8>}
        : () -> tensor<ui8>
    %a = "onnx.ConvInteger"(%x, %w, %z, %wzp0) {
      kernel_shape = [3, 3], strides = [1, 1], dilations = [1, 1],
      pads = [1, 1, 1, 1], group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<1x3x4x4xui8>, tensor<2x3x3x3xui8>, tensor<ui8>, tensor<ui8>)
        -> tensor<1x2x4x4xi32>
    %b = "onnx.ConvInteger"(%x, %w, %z, %wzp1) {
      kernel_shape = [3, 3], strides = [1, 1], dilations = [1, 1],
      pads = [1, 1, 1, 1], group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<1x3x4x4xui8>, tensor<2x3x3x3xui8>, tensor<ui8>, tensor<ui8>)
        -> tensor<1x2x4x4xi32>
    %c = "onnx.ConvInteger"(%x, %w1, %z, %wzp0) {
      kernel_shape = [1, 1], strides = [1, 1], dilations = [1, 1],
      group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<1x3x4x4xui8>, tensor<2x3x1x1xui8>, tensor<ui8>, tensor<ui8>)
        -> tensor<1x2x4x4xi32>
    return %a, %b, %c : tensor<1x2x4x4xi32>, tensor<1x2x4x4xi32>, tensor<1x2x4x4xi32>
  }
}

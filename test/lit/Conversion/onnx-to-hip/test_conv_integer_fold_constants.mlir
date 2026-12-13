// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip=conv-integer-quant-conv --split-input-file | FileCheck %s

// A constant weight and constant zero points are folded when ConvInteger
// lowers to hip.quant_conv. The uint8 weight is rebased to an int8 constant,
// the weight zero point is rebased and broadcast to the weight's shape as a
// constant, and the terms built from x_zero_point alone,
// -conv(xzp, w) + conv(xzp, wzp), become one [1, M, Ho, Wo] i32 constant.
// Only conv(x, w) and conv(x, wzp) depend on the input, so two convolutions
// remain and none of hip.cast / hip.sub / hip.expand is emitted.
//
// The constant is computed per output position because padding thins the
// window near an edge. For x_zp = 130 (rebased 2), w = [[130, 125], [140,
// 128]] and [[120, 128], [133, 129]] (rebased [[2, -3], [12, 0]] and
// [[-8, 0], [5, 1]]), w_zp = [126, 131] (rebased [-2, 3]), pads [1, 1, 0, 0]
// and a 3x3 input, output channel 0 is [[-4, -32, -32], [-2, -38, -38],
// [-2, -38, -38]] and channel 1 is [[4, 0, 0], [10, 28, 28], [10, 28, 28]].

module {
  func.func @main_graph(%x: tensor<1x1x3x3xui8>) -> tensor<1x2x3x3xi32> {
    %w = hip.constant {value = dense<[[[[130, 125], [140, 128]]], [[[120, 128], [133, 129]]]]> : tensor<2x1x2x2xui8>} : tensor<2x1x2x2xui8>
    %xzp = hip.constant {value = dense<130> : tensor<ui8>} : tensor<ui8>
    %wzp = hip.constant {value = dense<[126, 131]> : tensor<2xui8>} : tensor<2xui8>
    %y = "onnx.ConvInteger"(%x, %w, %xzp, %wzp) {
      kernel_shape = [2, 2], strides = [1, 1], dilations = [1, 1],
      pads = [1, 1, 0, 0], group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<1x1x3x3xui8>, tensor<2x1x2x2xui8>, tensor<ui8>, tensor<2xui8>)
        -> tensor<1x2x3x3xi32>
    return %y : tensor<1x2x3x3xi32>
  }
}

// CHECK-LABEL: func.func @main_graph
// No runtime rebase, broadcast or cast of the weight or its zero point.
// CHECK-NOT: hip.cast
// CHECK-NOT: hip.expand
// CHECK-NOT: hip.sub
// The rebased weight [[2, -3], [12, 0]], [[-8, 0], [5, 1]] as int8.
// CHECK: hip.constant {value = dense<{{\[\[\[\[}}2, -3], [12, 0]]], {{\[\[}}[-8, 0], [5, 1]]]]> : tensor<2x1x2x2xi8>}
// The rebased weight zero point, per output channel, over the weight shape.
// CHECK: hip.constant {value = dense<{{\[\[\[\[}}-2, -2], [-2, -2]]], {{\[\[}}[3, 3], [3, 3]]]]> : tensor<2x1x2x2xi8>}
// CHECK: hip.quant_conv
// CHECK-SAME: tensor<1x1x3x3xui8>, tensor<2x1x2x2xi8>
// CHECK: hip.quant_conv
// CHECK-SAME: tensor<1x1x3x3xui8>, tensor<2x1x2x2xi8>
// The folded correction, one image broadcast over the batch.
// CHECK: hip.sub
// CHECK: hip.constant {value = dense<{{\[\[\[\[}}-4, -32, -32], [-2, -38, -38], [-2, -38, -38]], {{\[\[}}4, 0, 0], [10, 28, 28], [10, 28, 28]]]]> : tensor<1x2x3x3xi32>}
// CHECK: hip.add
// CHECK-NOT: hip.quant_conv

// -----

// A graph-input x_zero_point cannot fold: both of its terms stay correction
// convolutions. The constant weight and weight zero point are still rebased
// once, so there is no runtime cast or broadcast of them.
module {
  func.func @main_graph(%x: tensor<1x1x3x3xui8>, %xzp: tensor<ui8>)
      -> tensor<1x2x3x3xi32> {
    %w = hip.constant {value = dense<[[[[130, 125], [140, 128]]], [[[120, 128], [133, 129]]]]> : tensor<2x1x2x2xui8>} : tensor<2x1x2x2xui8>
    %wzp = hip.constant {value = dense<[126, 131]> : tensor<2xui8>} : tensor<2xui8>
    %y = "onnx.ConvInteger"(%x, %w, %xzp, %wzp) {
      kernel_shape = [2, 2], strides = [1, 1], dilations = [1, 1],
      pads = [1, 1, 0, 0], group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<1x1x3x3xui8>, tensor<2x1x2x2xui8>, tensor<ui8>, tensor<2xui8>)
        -> tensor<1x2x3x3xi32>
    return %y : tensor<1x2x3x3xi32>
  }
}

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.cast
// CHECK: hip.constant {value = dense<{{.*}}> : tensor<2x1x2x2xi8>}
// CHECK: hip.constant {value = dense<{{.*}}> : tensor<2x1x2x2xi8>}
// CHECK: hip.quant_conv
// CHECK: hip.quant_conv
// CHECK: hip.sub
// CHECK: hip.expand
// CHECK: hip.quant_conv
// CHECK: hip.sub
// CHECK: hip.quant_conv
// CHECK: hip.add
// CHECK-NOT: hip.quant_conv

// -----

// A weight that is a function argument keeps conv(x_zp, w) as a convolution;
// the product of the two constant zero points still folds. The only
// correction constant is conv(x_zp', w_zp') = (130 - 128) * (126 - 128) * 1
// = -4 at every position of a 1x1 convolution.
module {
  func.func @main_graph(%x: tensor<1x1x2x2xui8>, %w: tensor<1x1x1x1xui8>)
      -> tensor<1x1x2x2xi32> {
    %xzp = hip.constant {value = dense<130> : tensor<ui8>} : tensor<ui8>
    %wzp = hip.constant {value = dense<126> : tensor<ui8>} : tensor<ui8>
    %y = "onnx.ConvInteger"(%x, %w, %xzp, %wzp) {
      kernel_shape = [1, 1], strides = [1, 1], dilations = [1, 1],
      group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<1x1x2x2xui8>, tensor<1x1x1x1xui8>, tensor<ui8>, tensor<ui8>)
        -> tensor<1x1x2x2xi32>
    return %y : tensor<1x1x2x2xi32>
  }
}

// CHECK-LABEL: func.func @main_graph
// The weight is cast and rebased at runtime, since it is not a constant. Its
// zero point (126 - 128) is a constant over the weight's shape.
// CHECK: hip.cast
// CHECK: hip.constant {value = dense<-2> : tensor<1x1x1x1xi8>}
// CHECK: hip.quant_conv
// CHECK: hip.quant_conv
// CHECK: hip.sub
// CHECK: hip.expand
// CHECK: hip.quant_conv
// CHECK: hip.sub
// CHECK: hip.constant {value = dense<-4> : tensor<1x1x2x2xi32>}
// CHECK: hip.add
// CHECK-NOT: hip.quant_conv

// -----

// A rank-3 constant weight folds into a rank-4 constant, with the spatial 1
// the 1D lowering inserts. The correction is [1, M, 1, L].
module {
  func.func @main_graph(%x: tensor<1x1x4xui8>) -> tensor<1x1x4xi32> {
    %w = hip.constant {value = dense<[[[130, 126, 129]]]> : tensor<1x1x3xui8>} : tensor<1x1x3xui8>
    %xzp = hip.constant {value = dense<131> : tensor<ui8>} : tensor<ui8>
    %y = "onnx.ConvInteger"(%x, %w, %xzp) {
      kernel_shape = [3], strides = [1], dilations = [1], pads = [1, 1],
      group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<1x1x4xui8>, tensor<1x1x3xui8>, tensor<ui8>)
        -> tensor<1x1x4xi32>
    return %y : tensor<1x1x4xi32>
  }
}

// x_zp' = 3 and w' = [2, -2, 1]. Window 0 sees taps 1, 2 (-2 + 1), window 1
// and 2 see all three (1), and window 3 sees taps 0, 1 (2 - 2): the
// correction -conv(x_zp', w') is -3 * [-1, 1, 1, 0] = [3, -3, -3, 0]. The
// omitted w_zp is a numeric 0, which rebases to -128, so conv(x, w_zp) is a
// convolution, and conv(x_zp', w_zp') = 3 * -128 * [2, 3, 3, 2] is folded in
// as well: [3, -3, -3, 0] + [-768, -1152, -1152, -768].
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.cast
// CHECK: hip.constant {value = dense<{{\[\[\[\[}}2, -2, 1]]]]> : tensor<1x1x1x3xi8>}
// CHECK: hip.constant {value = dense<-128> : tensor<1x1x1x3xi8>}
// CHECK: hip.quant_conv
// CHECK: hip.quant_conv
// CHECK: hip.sub
// CHECK: hip.constant {value = dense<{{\[\[\[\[}}-765, -1155, -1155, -768]]]]> : tensor<1x1x1x4xi32>}
// CHECK: hip.add
// CHECK: tensor.collapse_shape
// CHECK-NOT: hip.quant_conv
// -----

// A correction past the folding limit stays at run time. The result image
// here is 128 * 1024 * 1024 elements, above kMaxFoldedIntegerElements
// (2^26), so x_zero_point's term is a correction convolution and no i32
// constant is built for it, even though the weight and x_zero_point are
// constant. The weight is small and still folds.
module {
  func.func @main_graph(%x: tensor<1x1x1024x1024xi8>)
      -> tensor<1x128x1024x1024xi32> {
    %w = hip.constant {value = dense<1> : tensor<128x1x1x1xi8>} : tensor<128x1x1x1xi8>
    %xzp = hip.constant {value = dense<3> : tensor<i8>} : tensor<i8>
    %y = "onnx.ConvInteger"(%x, %w, %xzp) {
      kernel_shape = [1, 1], strides = [1, 1], dilations = [1, 1],
      pads = [0, 0, 0, 0], group = 1 : i64, auto_pad = "NOTSET"
    } : (tensor<1x1x1024x1024xi8>, tensor<128x1x1x1xi8>, tensor<i8>)
        -> tensor<1x128x1024x1024xi32>
    return %y : tensor<1x128x1024x1024xi32>
  }
}

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.quant_conv
// CHECK: hip.quant_conv
// CHECK: hip.sub
// CHECK-NOT: tensor<1x128x1024x1024xi32>}

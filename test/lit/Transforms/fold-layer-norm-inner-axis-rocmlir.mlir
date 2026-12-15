// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// A LayerNorm over the channels of an NCHW tensor, written as primitives
// between two convolutions (LayerNorm2d). hip-fold-layer-norm replaces the
// chain by transpose -> hip.layer_norm -> transpose, and the rocMLIR fusion
// takes the two transposes into the conv kernels as views: the first conv
// writes the channels last, the second reads them so. Three launches are
// left of the seven the unfolded chain needs.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip --hip-fold-layer-norm %s | FileCheck %s
// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip --hip-fold-layer-norm --hip-rocmlir-fusion %s | FileCheck %s --check-prefix=RMT
// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip --hip-rocmlir-fusion %s | FileCheck %s --check-prefix=UNFOLDED

// CHECK-LABEL: func.func @main_graph
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %{{.*}}: tensor<1x64x32x32xf16>, %{{.*}}: tensor<256x64x1x1xf16>, %{{.*}}: tensor<256x256x3x3xf16>, %[[G:.*]]: tensor<256x1x1xf16>, %[[B:.*]]: tensor<256x1x1xf16>)
// CHECK: %[[C0:.*]] = hip.conv(%[[CTX]])
// CHECK-NOT: hip.reduce_mean
// CHECK: %[[T:.*]] = hip.transpose(%[[CTX]]) ins(%[[C0]] : tensor<1x256x32x32xf16>) outs(%{{.*}} : tensor<1x32x32x256xf16>) {perm = [0, 2, 3, 1]}
// CHECK-DAG: %[[GV:.*]] = tensor.collapse_shape %[[G]] {{\[}}[0, 1, 2]] : tensor<256x1x1xf16> into tensor<256xf16>
// CHECK-DAG: %[[BV:.*]] = tensor.collapse_shape %[[B]] {{\[}}[0, 1, 2]] : tensor<256x1x1xf16> into tensor<256xf16>
// CHECK: %[[N:.*]] = hip.layer_norm(%[[CTX]]) ins(%[[T]], %[[GV]], %[[BV]] : tensor<1x32x32x256xf16>, tensor<256xf16>, tensor<256xf16>)
// CHECK: %[[U:.*]] = hip.transpose(%[[CTX]]) ins(%[[N]] : tensor<1x32x32x256xf16>) outs(%{{.*}} : tensor<1x256x32x32xf16>) {perm = [0, 3, 1, 2]}
// CHECK: hip.conv(%[[CTX]]) ins(%[[U]],

// RMT-LABEL: func.func @main_graph
// RMT-NOT: hip.reduce_mean
// RMT-NOT: hip.transpose
// RMT: %[[C0:.*]] = hip.rocmlir(%{{.*}}) @mlir_conv_transpose_{{[0-9]+}}
// RMT-SAME: outs(%{{.*}} : tensor<1x32x32x256xf16>)
// RMT-NOT: hip.transpose
// RMT-NOT: hip.rocmlir
// RMT: %[[N:.*]] = hip.layer_norm(%{{.*}}) ins(%[[C0]],
// RMT-NOT: hip.transpose
// RMT-NOT: hip.rocmlir
// RMT: %[[C1:.*]] = hip.rocmlir(%{{.*}}) @mlir_transpose_conv_{{[0-9]+}} ins(%[[N]],
// RMT-NOT: hip.transpose
// RMT-NOT: hip.rocmlir
// RMT: return %[[C1]]

// Without the fold the chain stays two reductions and three elementwise
// kernels between the two conv kernels.
// UNFOLDED-LABEL: func.func @main_graph
// UNFOLDED-NOT: hip.layer_norm
// UNFOLDED: hip.rocmlir
// UNFOLDED: hip.reduce_mean
// UNFOLDED: hip.rocmlir
// UNFOLDED: hip.reduce_mean
// UNFOLDED: hip.rocmlir
// UNFOLDED: hip.rocmlir
// UNFOLDED: hip.rocmlir
// UNFOLDED: return

module {
  func.func @main_graph(%x: tensor<1x64x32x32xf16>, %w0: tensor<256x64x1x1xf16>, %w1: tensor<256x256x3x3xf16>, %g: tensor<256x1x1xf16>, %b: tensor<256x1x1xf16>) -> tensor<1x256x32x32xf16> {
    %none = "onnx.NoValue"() {value} : () -> none
    %c0 = "onnx.Conv"(%x, %w0, %none) {auto_pad = "NOTSET", dilations = [1, 1], group = 1 : si64, kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]} : (tensor<1x64x32x32xf16>, tensor<256x64x1x1xf16>, none) -> tensor<1x256x32x32xf16>
    %two = "onnx.Constant"() {value = dense<2.0> : tensor<f16>} : () -> tensor<f16>
    %eps = "onnx.Constant"() {value = dense<9.99999997E-7> : tensor<f16>} : () -> tensor<f16>
    %mean = "onnx.ReduceMean"(%c0) {axes = [1], keepdims = 1 : si64} : (tensor<1x256x32x32xf16>) -> tensor<1x1x32x32xf16>
    %d = "onnx.Sub"(%c0, %mean) : (tensor<1x256x32x32xf16>, tensor<1x1x32x32xf16>) -> tensor<1x256x32x32xf16>
    %sq = "onnx.Pow"(%d, %two) : (tensor<1x256x32x32xf16>, tensor<f16>) -> tensor<1x256x32x32xf16>
    %var = "onnx.ReduceMean"(%sq) {axes = [1], keepdims = 1 : si64} : (tensor<1x256x32x32xf16>) -> tensor<1x1x32x32xf16>
    %ve = "onnx.Add"(%var, %eps) : (tensor<1x1x32x32xf16>, tensor<f16>) -> tensor<1x1x32x32xf16>
    %s = "onnx.Sqrt"(%ve) : (tensor<1x1x32x32xf16>) -> tensor<1x1x32x32xf16>
    %n = "onnx.Div"(%d, %s) : (tensor<1x256x32x32xf16>, tensor<1x1x32x32xf16>) -> tensor<1x256x32x32xf16>
    %m = "onnx.Mul"(%g, %n) : (tensor<256x1x1xf16>, tensor<1x256x32x32xf16>) -> tensor<1x256x32x32xf16>
    %y = "onnx.Add"(%m, %b) : (tensor<1x256x32x32xf16>, tensor<256x1x1xf16>) -> tensor<1x256x32x32xf16>
    %c1 = "onnx.Conv"(%y, %w1, %none) {auto_pad = "NOTSET", dilations = [1, 1], group = 1 : si64, kernel_shape = [3, 3], pads = [1, 1, 1, 1], strides = [1, 1]} : (tensor<1x256x32x32xf16>, tensor<256x256x3x3xf16>, none) -> tensor<1x256x32x32xf16>
    return %c1 : tensor<1x256x32x32xf16>
  }
}

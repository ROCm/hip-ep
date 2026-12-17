// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// A Resize whose `sizes` are built from Shape ops (the exporter pattern
// Concat(Slice(Shape(x)), Concat(Unsqueeze(Gather(Shape(y)))))) takes each size
// from the host shape entry behind it. A device readback of the one-element
// slice would hide that entry from folding.
// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip \
// RUN:   | FileCheck %s --check-prefix=CONV

// With the batch fixed, those entries fold to constants and the Resize and the
// add that reads it get static types, so a convolution behind them keeps its
// rocMLIR kernel. Batch 1 matters: a broadcast against a dynamic batch dim
// cannot refine it to 1.
// RUN: hip-mlir-opt %s --hip-specialize-main-graph-inputs="input-shapes=x:1x48x64x128,y:1x48x128x256" \
// RUN:   --hip-add-context-arg --convert-onnx-to-hip --canonicalize \
// RUN:   | FileCheck %s --check-prefix=SPEC

// CONV-LABEL: func.func @main_graph
// CONV-NOT: hip.readback_scalar
// CONV: hip.resize

// SPEC-LABEL: func.func @main_graph
// SPEC-NOT: hip.readback_scalar
// SPEC: hip.resize(%{{.*}}) ins(%{{.*}} : tensor<1x48x64x128xf32>) outs(%{{.*}} : tensor<1x48x128x256xf32>)
// SPEC-SAME: : tensor<1x48x128x256xf32>
// SPEC: hip.add(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x48x128x256xf32>, tensor<1x48x128x256xf32>)
// SPEC-SAME: -> tensor<1x48x128x256xf32>

module {
  func.func @main_graph(%x: tensor<?x48x64x128xf32> {onnx.name = "x"},
                        %y: tensor<?x48x128x256xf32> {onnx.name = "y"})
      -> (tensor<?x48x128x256xf32> {onnx.name = "out"}) {
    %c0 = "onnx.Constant"() {value = dense<0> : tensor<1xi64>} : () -> tensor<1xi64>
    %c2v = "onnx.Constant"() {value = dense<2> : tensor<1xi64>} : () -> tensor<1xi64>
    %c2 = "onnx.Constant"() {value = dense<2> : tensor<i64>} : () -> tensor<i64>
    %c3 = "onnx.Constant"() {value = dense<3> : tensor<i64>} : () -> tensor<i64>
    %e0 = "onnx.Constant"() {value = dense<> : tensor<0xf32>} : () -> tensor<0xf32>
    %e1 = "onnx.Constant"() {value = dense<> : tensor<0xf32>} : () -> tensor<0xf32>
    %sy = "onnx.Shape"(%y) : (tensor<?x48x128x256xf32>) -> tensor<4xi64>
    %g2 = "onnx.Gather"(%sy, %c2) {axis = 0 : si64} : (tensor<4xi64>, tensor<i64>) -> tensor<i64>
    %u2 = "onnx.Unsqueeze"(%g2) {axes = [0]} : (tensor<i64>) -> tensor<1xi64>
    %g3 = "onnx.Gather"(%sy, %c3) {axis = 0 : si64} : (tensor<4xi64>, tensor<i64>) -> tensor<i64>
    %u3 = "onnx.Unsqueeze"(%g3) {axes = [0]} : (tensor<i64>) -> tensor<1xi64>
    %hw = "onnx.Concat"(%u2, %u3) {axis = 0 : si64} : (tensor<1xi64>, tensor<1xi64>) -> tensor<2xi64>
    %sx = "onnx.Shape"(%x) : (tensor<?x48x64x128xf32>) -> tensor<4xi64>
    %nc = "onnx.Slice"(%sx, %c0, %c2v, %c0) : (tensor<4xi64>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<2xi64>
    %sizes = "onnx.Concat"(%nc, %hw) {axis = 0 : si64} : (tensor<2xi64>, tensor<2xi64>) -> tensor<4xi64>
    %r = "onnx.Resize"(%x, %e0, %e1, %sizes) {coordinate_transformation_mode = "pytorch_half_pixel", cubic_coeff_a = -7.500000e-01 : f32, exclude_outside = 0 : si64, extrapolation_value = 0.000000e+00 : f32, mode = "linear", nearest_mode = "floor"} : (tensor<?x48x64x128xf32>, tensor<0xf32>, tensor<0xf32>, tensor<4xi64>) -> tensor<?x?x?x?xf32>
    %a = "onnx.Add"(%y, %r) : (tensor<?x48x128x256xf32>, tensor<?x?x?x?xf32>) -> tensor<?x48x128x256xf32>
    return %a : tensor<?x48x128x256xf32>
  }
}

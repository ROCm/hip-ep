// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// com.microsoft QLinearAdd / QLinearMul / QLinearConcat /
// QLinearGlobalAveragePool / QLinearAveragePool / QLinearLeakyRelu arrive as
// onnx.Custom. They
// decompose into
// DequantizeLinear + the float op + QuantizeLinear, and --hip-fusion-transform
// then fuses per-tensor Add and Mul to hip.qadd / hip.qmul and a global
// average pool to hip.reduce_mean with quantized I/O. Absent zero points are
// onnx.NoValue and fuse as zp 0.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip --hip-fusion-transform %s | FileCheck %s

module {
  func.func @main_graph(%arg0: tensor<1x8xi8>) -> tensor<1x8xi8> {
    return %arg0 : tensor<1x8xi8>
  }

  func.func @qlinear_add(%a: tensor<1x8xi8>, %b: tensor<1x8xi8>) -> tensor<1x8xi8> {
    // CHECK-LABEL: func.func @qlinear_add
    %a_scale = "onnx.Constant"() {value = dense<0.1> : tensor<f32>} : () -> tensor<f32>
    %a_zp = "onnx.Constant"() {value = dense<-5> : tensor<i8>} : () -> tensor<i8>
    %b_scale = "onnx.Constant"() {value = dense<0.05> : tensor<f32>} : () -> tensor<f32>
    %b_zp = "onnx.Constant"() {value = dense<3> : tensor<i8>} : () -> tensor<i8>
    %c_scale = "onnx.Constant"() {value = dense<0.2> : tensor<f32>} : () -> tensor<f32>
    %c_zp = "onnx.Constant"() {value = dense<7> : tensor<i8>} : () -> tensor<i8>
    %c = "onnx.Custom"(%a, %a_scale, %a_zp, %b, %b_scale, %b_zp, %c_scale, %c_zp) {
      domain_name = "com.microsoft", function_name = "QLinearAdd"
    } : (tensor<1x8xi8>, tensor<f32>, tensor<i8>, tensor<1x8xi8>, tensor<f32>, tensor<i8>, tensor<f32>, tensor<i8>) -> tensor<1x8xi8>

    // CHECK: hip.qadd
    // CHECK-SAME: lhs_scale = 1.000000e-01
    // CHECK-SAME: lhs_zp = -5
    // CHECK-SAME: output_scale = 2.000000e-01
    // CHECK-SAME: output_zp = 7
    // CHECK-SAME: rhs_scale = 5.000000e-02
    // CHECK-SAME: rhs_zp = 3
    // CHECK-NOT: onnx.Custom
    return %c : tensor<1x8xi8>
  }

  // Optional zero points are omitted (onnx.NoValue) and mean 0.
  func.func @qlinear_add_default_zp(%a: tensor<4xi8>, %b: tensor<4xi8>) -> tensor<4xi8> {
    // CHECK-LABEL: func.func @qlinear_add_default_zp
    %none = "onnx.NoValue"() {value} : () -> none
    %a_scale = "onnx.Constant"() {value = dense<0.25> : tensor<f32>} : () -> tensor<f32>
    %b_scale = "onnx.Constant"() {value = dense<0.5> : tensor<f32>} : () -> tensor<f32>
    %c_scale = "onnx.Constant"() {value = dense<0.125> : tensor<f32>} : () -> tensor<f32>
    %c = "onnx.Custom"(%a, %a_scale, %none, %b, %b_scale, %none, %c_scale, %none) {
      domain_name = "com.microsoft", function_name = "QLinearAdd"
    } : (tensor<4xi8>, tensor<f32>, none, tensor<4xi8>, tensor<f32>, none, tensor<f32>, none) -> tensor<4xi8>

    // CHECK: hip.qadd
    // CHECK-SAME: lhs_zp = 0
    // CHECK-SAME: output_zp = 0
    // CHECK-SAME: rhs_zp = 0
    // CHECK-NOT: onnx.Custom
    return %c : tensor<4xi8>
  }

  func.func @qlinear_mul(%a: tensor<1x4xui8>, %b: tensor<4xui8>) -> tensor<1x4xui8> {
    // CHECK-LABEL: func.func @qlinear_mul
    %a_scale = "onnx.Constant"() {value = dense<0.25> : tensor<f32>} : () -> tensor<f32>
    %a_zp = "onnx.Constant"() {value = dense<12> : tensor<ui8>} : () -> tensor<ui8>
    %b_scale = "onnx.Constant"() {value = dense<0.5> : tensor<f32>} : () -> tensor<f32>
    %b_zp = "onnx.Constant"() {value = dense<9> : tensor<ui8>} : () -> tensor<ui8>
    %c_scale = "onnx.Constant"() {value = dense<0.125> : tensor<f32>} : () -> tensor<f32>
    %c_zp = "onnx.Constant"() {value = dense<4> : tensor<ui8>} : () -> tensor<ui8>
    %c = "onnx.Custom"(%a, %a_scale, %a_zp, %b, %b_scale, %b_zp, %c_scale, %c_zp) {
      domain_name = "com.microsoft", function_name = "QLinearMul"
    } : (tensor<1x4xui8>, tensor<f32>, tensor<ui8>, tensor<4xui8>, tensor<f32>, tensor<ui8>, tensor<f32>, tensor<ui8>) -> tensor<1x4xui8>

    // CHECK: hip.qmul
    // CHECK-SAME: tensor<1x4xui8>, tensor<4xui8>
    // CHECK-SAME: lhs_zp = 12
    // CHECK-SAME: output_zp = 4
    // CHECK-SAME: rhs_zp = 9
    // CHECK-NOT: onnx.Custom
    return %c : tensor<1x4xui8>
  }

  func.func @qlinear_concat(%a: tensor<1x2xui8>, %b: tensor<1x3xui8>) -> tensor<1x5xui8> {
    // CHECK-LABEL: func.func @qlinear_concat
    %y_scale = "onnx.Constant"() {value = dense<0.1> : tensor<f32>} : () -> tensor<f32>
    %y_zp = "onnx.Constant"() {value = dense<1> : tensor<ui8>} : () -> tensor<ui8>
    %a_scale = "onnx.Constant"() {value = dense<0.2> : tensor<f32>} : () -> tensor<f32>
    %a_zp = "onnx.Constant"() {value = dense<2> : tensor<ui8>} : () -> tensor<ui8>
    %b_scale = "onnx.Constant"() {value = dense<0.3> : tensor<f32>} : () -> tensor<f32>
    %b_zp = "onnx.Constant"() {value = dense<3> : tensor<ui8>} : () -> tensor<ui8>
    %y = "onnx.Custom"(%y_scale, %y_zp, %a, %a_scale, %a_zp, %b, %b_scale, %b_zp) {
      axis = 1 : si64, domain_name = "com.microsoft", function_name = "QLinearConcat"
    } : (tensor<f32>, tensor<ui8>, tensor<1x2xui8>, tensor<f32>, tensor<ui8>, tensor<1x3xui8>, tensor<f32>, tensor<ui8>) -> tensor<1x5xui8>

    // CHECK-NOT: onnx.Custom
    // CHECK-NOT: onnx.Concat
    // CHECK: hip.dequantize_linear
    // CHECK: tensor.insert_slice
    // CHECK: hip.quantize_linear
    return %y : tensor<1x5xui8>
  }

  // Inputs may be int8 and uint8 independently of the output.
  func.func @qlinear_concat_mixed(%a: tensor<1x2xi8>, %b: tensor<1x3xui8>) -> tensor<1x5xui8> {
    // CHECK-LABEL: func.func @qlinear_concat_mixed
    %y_scale = "onnx.Constant"() {value = dense<0.1> : tensor<f32>} : () -> tensor<f32>
    %y_zp = "onnx.Constant"() {value = dense<1> : tensor<ui8>} : () -> tensor<ui8>
    %a_scale = "onnx.Constant"() {value = dense<0.2> : tensor<f32>} : () -> tensor<f32>
    %a_zp = "onnx.Constant"() {value = dense<-4> : tensor<i8>} : () -> tensor<i8>
    %b_scale = "onnx.Constant"() {value = dense<0.3> : tensor<f32>} : () -> tensor<f32>
    %b_zp = "onnx.Constant"() {value = dense<3> : tensor<ui8>} : () -> tensor<ui8>
    %y = "onnx.Custom"(%y_scale, %y_zp, %a, %a_scale, %a_zp, %b, %b_scale, %b_zp) {
      axis = 1 : si64, domain_name = "com.microsoft", function_name = "QLinearConcat"
    } : (tensor<f32>, tensor<ui8>, tensor<1x2xi8>, tensor<f32>, tensor<i8>, tensor<1x3xui8>, tensor<f32>, tensor<ui8>) -> tensor<1x5xui8>

    // CHECK-NOT: onnx.Custom
    // CHECK: hip.dequantize_linear
    // CHECK: tensor.insert_slice
    // CHECK: hip.quantize_linear
    return %y : tensor<1x5xui8>
  }

  func.func @qlinear_gap(%x: tensor<1x8x4x4xi8>) -> tensor<1x8x1x1xi8> {
    // CHECK-LABEL: func.func @qlinear_gap
    %x_scale = "onnx.Constant"() {value = dense<0.1> : tensor<f32>} : () -> tensor<f32>
    %x_zp = "onnx.Constant"() {value = dense<-2> : tensor<i8>} : () -> tensor<i8>
    %y_scale = "onnx.Constant"() {value = dense<0.05> : tensor<f32>} : () -> tensor<f32>
    %y_zp = "onnx.Constant"() {value = dense<1> : tensor<i8>} : () -> tensor<i8>
    %y = "onnx.Custom"(%x, %x_scale, %x_zp, %y_scale, %y_zp) {
      channels_last = 0 : si64, domain_name = "com.microsoft", function_name = "QLinearGlobalAveragePool"
    } : (tensor<1x8x4x4xi8>, tensor<f32>, tensor<i8>, tensor<f32>, tensor<i8>) -> tensor<1x8x1x1xi8>

    // The three become hip.reduce_mean over the spatial dims with quantized
    // I/O.
    // CHECK-NOT: onnx.Custom
    // CHECK-NOT: hip.dequantize_linear
    // CHECK: hip.reduce_mean
    // CHECK-SAME: qdq_input_scale = 1.000000e-01 : f32, qdq_input_zp = -2 : i64, qdq_output_scale = 5.000000e-02 : f32, qdq_output_zp = 1 : i64, reduced_axes = array<i64: 2, 3>
    // CHECK-NOT: hip.quantize_linear
    return %y : tensor<1x8x1x1xi8>
  }

  // Dynamic spatial result dims must become static 1s on the pool, not a
  // copy of the input extents.
  func.func @qlinear_gap_dynamic(%x: tensor<1x8x?x?xi8>) -> tensor<1x8x?x?xi8> {
    // CHECK-LABEL: func.func @qlinear_gap_dynamic
    %x_scale = "onnx.Constant"() {value = dense<0.1> : tensor<f32>} : () -> tensor<f32>
    %x_zp = "onnx.Constant"() {value = dense<-2> : tensor<i8>} : () -> tensor<i8>
    %y_scale = "onnx.Constant"() {value = dense<0.05> : tensor<f32>} : () -> tensor<f32>
    %y_zp = "onnx.Constant"() {value = dense<1> : tensor<i8>} : () -> tensor<i8>
    %y = "onnx.Custom"(%x, %x_scale, %x_zp, %y_scale, %y_zp) {
      channels_last = 0 : si64, domain_name = "com.microsoft", function_name = "QLinearGlobalAveragePool"
    } : (tensor<1x8x?x?xi8>, tensor<f32>, tensor<i8>, tensor<f32>, tensor<i8>) -> tensor<1x8x?x?xi8>

    // CHECK-NOT: onnx.Custom
    // CHECK: hip.global_pool
    // CHECK-SAME: tensor<1x8x1x1xf32>
    // CHECK-NOT: tensor<1x8x?x?xf32>
    return %y : tensor<1x8x?x?xi8>
  }

  // NHWC input. Transpose to NCHW, pool, transpose back, then quantize.
  func.func @qlinear_gap_channels_last(%x: tensor<1x4x4x8xui8>) -> tensor<1x1x1x8xui8> {
    // CHECK-LABEL: func.func @qlinear_gap_channels_last
    %x_scale = "onnx.Constant"() {value = dense<0.1> : tensor<f32>} : () -> tensor<f32>
    %x_zp = "onnx.Constant"() {value = dense<2> : tensor<ui8>} : () -> tensor<ui8>
    %y_scale = "onnx.Constant"() {value = dense<0.05> : tensor<f32>} : () -> tensor<f32>
    %y_zp = "onnx.Constant"() {value = dense<1> : tensor<ui8>} : () -> tensor<ui8>
    %y = "onnx.Custom"(%x, %x_scale, %x_zp, %y_scale, %y_zp) {
      channels_last = 1 : si64, domain_name = "com.microsoft", function_name = "QLinearGlobalAveragePool"
    } : (tensor<1x4x4x8xui8>, tensor<f32>, tensor<ui8>, tensor<f32>, tensor<ui8>) -> tensor<1x1x1x8xui8>

    // CHECK-NOT: onnx.Custom
    // CHECK: hip.transpose
    // CHECK: hip.global_pool
    // CHECK: hip.transpose
    // CHECK: hip.quantize_linear
    return %y : tensor<1x1x1x8xui8>
  }

  // Overlapping window, so this stays hip.pool rather than the
  // kernel==stride reshape/reduce decomposition.
  func.func @qlinear_avgpool(%x: tensor<1x4x5x5xui8>) -> tensor<1x4x3x3xui8> {
    // CHECK-LABEL: func.func @qlinear_avgpool
    %x_scale = "onnx.Constant"() {value = dense<0.1> : tensor<f32>} : () -> tensor<f32>
    %x_zp = "onnx.Constant"() {value = dense<2> : tensor<ui8>} : () -> tensor<ui8>
    %y_scale = "onnx.Constant"() {value = dense<0.05> : tensor<f32>} : () -> tensor<f32>
    %y_zp = "onnx.Constant"() {value = dense<1> : tensor<ui8>} : () -> tensor<ui8>
    %y = "onnx.Custom"(%x, %x_scale, %x_zp, %y_scale, %y_zp) {
      channels_last = 0 : si64, count_include_pad = 1 : si64,
      kernel_shape = [3, 3], pads = [0, 0, 0, 0], strides = [1, 1],
      domain_name = "com.microsoft", function_name = "QLinearAveragePool"
    } : (tensor<1x4x5x5xui8>, tensor<f32>, tensor<ui8>, tensor<f32>, tensor<ui8>) -> tensor<1x4x3x3xui8>

    // The dequantize and the quantize of the decomposition move into the
    // pool kernel (hip-fusion-transform, QdqKernelIo.pdll).
    // CHECK-NOT: onnx.Custom
    // CHECK-NOT: hip.dequantize_linear
    // CHECK: hip.pool(%{{.*}}) ins(%{{.*}} : tensor<1x4x5x5xui8>) outs(%{{.*}} : tensor<1x4x3x3xui8>)
    // CHECK-SAME: count_include_pad = 1
    // CHECK-SAME: kernel_shape = [3, 3]
    // CHECK-SAME: pool_mode = 0
    // CHECK-SAME: qdq_input_scale = 1.000000e-01 : f32, qdq_input_zp = 2 : i64, qdq_output_scale = 5.000000e-02 : f32, qdq_output_zp = 1 : i64
    // CHECK-NOT: hip.quantize_linear
    return %y : tensor<1x4x3x3xui8>
  }

  func.func @qlinear_avgpool_channels_last(%x: tensor<1x5x5x4xi8>) -> tensor<1x3x3x4xi8> {
    // CHECK-LABEL: func.func @qlinear_avgpool_channels_last
    %x_scale = "onnx.Constant"() {value = dense<0.1> : tensor<f32>} : () -> tensor<f32>
    %x_zp = "onnx.Constant"() {value = dense<-2> : tensor<i8>} : () -> tensor<i8>
    %y_scale = "onnx.Constant"() {value = dense<0.05> : tensor<f32>} : () -> tensor<f32>
    %y_zp = "onnx.Constant"() {value = dense<1> : tensor<i8>} : () -> tensor<i8>
    %y = "onnx.Custom"(%x, %x_scale, %x_zp, %y_scale, %y_zp) {
      channels_last = 1 : si64, kernel_shape = [3, 3], strides = [1, 1],
      domain_name = "com.microsoft", function_name = "QLinearAveragePool"
    } : (tensor<1x5x5x4xi8>, tensor<f32>, tensor<i8>, tensor<f32>, tensor<i8>) -> tensor<1x3x3x4xi8>

    // CHECK-NOT: onnx.Custom
    // CHECK: hip.transpose
    // CHECK: hip.pool
    // CHECK: hip.transpose
    // CHECK: hip.quantize_linear
    return %y : tensor<1x3x3x4xi8>
  }

  // Omitted strides are 1, not the kernel size. Kernel 2 on a 4-wide input
  // is an overlapping window (output 3), so this stays hip.pool.
  func.func @qlinear_avgpool_default_strides(%x: tensor<1x1x4x4xui8>)
      -> tensor<1x1x3x3xui8> {
    // CHECK-LABEL: func.func @qlinear_avgpool_default_strides
    %x_scale = "onnx.Constant"() {value = dense<0.1> : tensor<f32>} : () -> tensor<f32>
    %x_zp = "onnx.Constant"() {value = dense<0> : tensor<ui8>} : () -> tensor<ui8>
    %y_scale = "onnx.Constant"() {value = dense<0.1> : tensor<f32>} : () -> tensor<f32>
    %y_zp = "onnx.Constant"() {value = dense<0> : tensor<ui8>} : () -> tensor<ui8>
    %y = "onnx.Custom"(%x, %x_scale, %x_zp, %y_scale, %y_zp) {
      kernel_shape = [2, 2],
      domain_name = "com.microsoft", function_name = "QLinearAveragePool"
    } : (tensor<1x1x4x4xui8>, tensor<f32>, tensor<ui8>, tensor<f32>, tensor<ui8>) -> tensor<1x1x3x3xui8>

    // CHECK-NOT: onnx.Custom
    // CHECK: hip.pool
    // CHECK-SAME: kernel_shape = [2, 2]
    // CHECK-SAME: pool_mode = 0
    // CHECK-SAME: strides = [1, 1]
    return %y : tensor<1x1x3x3xui8>
  }

  // Trailing y_zero_point is optional.
  func.func @qlinear_avgpool_no_y_zp(%x: tensor<1x4x5x5xui8>) -> tensor<1x4x3x3xui8> {
    // CHECK-LABEL: func.func @qlinear_avgpool_no_y_zp
    %x_scale = "onnx.Constant"() {value = dense<0.1> : tensor<f32>} : () -> tensor<f32>
    %x_zp = "onnx.Constant"() {value = dense<2> : tensor<ui8>} : () -> tensor<ui8>
    %y_scale = "onnx.Constant"() {value = dense<0.05> : tensor<f32>} : () -> tensor<f32>
    %y = "onnx.Custom"(%x, %x_scale, %x_zp, %y_scale) {
      kernel_shape = [3, 3], strides = [1, 1],
      domain_name = "com.microsoft", function_name = "QLinearAveragePool"
    } : (tensor<1x4x5x5xui8>, tensor<f32>, tensor<ui8>, tensor<f32>) -> tensor<1x4x3x3xui8>

    // CHECK-NOT: onnx.Custom
    // CHECK: hip.pool
    // CHECK-SAME: qdq_output_scale = 5.000000e-02 : f32, qdq_output_zp = 0 : i64
    // CHECK-NOT: hip.quantize_linear
    return %y : tensor<1x4x3x3xui8>
  }

  func.func @qlinear_leaky_relu(%x: tensor<1x8xi8>) -> tensor<1x8xi8> {
    // CHECK-LABEL: func.func @qlinear_leaky_relu
    %x_scale = "onnx.Constant"() {value = dense<0.5> : tensor<f32>} : () -> tensor<f32>
    %x_zp = "onnx.Constant"() {value = dense<0> : tensor<i8>} : () -> tensor<i8>
    %y_scale = "onnx.Constant"() {value = dense<0.25> : tensor<f32>} : () -> tensor<f32>
    %y_zp = "onnx.Constant"() {value = dense<1> : tensor<i8>} : () -> tensor<i8>
    %y = "onnx.Custom"(%x, %x_scale, %x_zp, %y_scale, %y_zp) {
      alpha = 0.25 : f32, domain_name = "com.microsoft", function_name = "QLinearLeakyRelu"
    } : (tensor<1x8xi8>, tensor<f32>, tensor<i8>, tensor<f32>, tensor<i8>) -> tensor<1x8xi8>

    // CHECK-NOT: onnx.Custom
    // CHECK: hip.dequantize_linear
    // CHECK: hip.leaky_relu
    // CHECK-SAME: alpha = 2.500000e-01
    // CHECK: hip.quantize_linear
    return %y : tensor<1x8xi8>
  }

  // Trailing Y_zero_point is optional. QuantizeLinear is emitted without it.
  func.func @qlinear_leaky_relu_no_y_zp(%x: tensor<1x8xi8>) -> tensor<1x8xi8> {
    // CHECK-LABEL: func.func @qlinear_leaky_relu_no_y_zp
    %x_scale = "onnx.Constant"() {value = dense<0.5> : tensor<f32>} : () -> tensor<f32>
    %x_zp = "onnx.Constant"() {value = dense<0> : tensor<i8>} : () -> tensor<i8>
    %y_scale = "onnx.Constant"() {value = dense<0.25> : tensor<f32>} : () -> tensor<f32>
    %y = "onnx.Custom"(%x, %x_scale, %x_zp, %y_scale) {
      alpha = 0.25 : f32, domain_name = "com.microsoft", function_name = "QLinearLeakyRelu"
    } : (tensor<1x8xi8>, tensor<f32>, tensor<i8>, tensor<f32>) -> tensor<1x8xi8>

    // CHECK-NOT: onnx.Custom
    // CHECK: hip.dequantize_linear
    // CHECK: hip.leaky_relu
    // CHECK: hip.quantize_linear
    return %y : tensor<1x8xi8>
  }

  // com.microsoft QLinearSigmoid, 5 operands: X, x_scale, x_zp, y_scale, y_zp.
  // Decomposed to DequantizeLinear, Sigmoid, QuantizeLinear, as LeakyRelu is.
  func.func @qlinear_sigmoid(%x: tensor<1x768xui8>) -> tensor<1x768xui8> {
    // CHECK-LABEL: func.func @qlinear_sigmoid
    %x_scale = "onnx.Constant"() {value = dense<0.5> : tensor<f32>} : () -> tensor<f32>
    %x_zp = "onnx.Constant"() {value = dense<128> : tensor<ui8>} : () -> tensor<ui8>
    %y_scale = "onnx.Constant"() {value = dense<0.00390625> : tensor<f32>} : () -> tensor<f32>
    %y_zp = "onnx.Constant"() {value = dense<0> : tensor<ui8>} : () -> tensor<ui8>
    %y = "onnx.Custom"(%x, %x_scale, %x_zp, %y_scale, %y_zp) {
      domain_name = "com.microsoft", function_name = "QLinearSigmoid"
    } : (tensor<1x768xui8>, tensor<f32>, tensor<ui8>, tensor<f32>, tensor<ui8>) -> tensor<1x768xui8>

    // CHECK-NOT: onnx.Custom
    // CHECK: hip.dequantize_linear
    // CHECK: hip.sigmoid
    // CHECK: hip.quantize_linear
    return %y : tensor<1x768xui8>
  }

  // Dynamic input with an unranked result, as MaskRCNN-12-int8 produces.
  // Sigmoid keeps the input shape, so the decomposition must not depend on
  // the result being ranked.
  func.func @qlinear_sigmoid_dynamic_unranked(%x: tensor<?x?xui8>) -> tensor<*xui8> {
    // CHECK-LABEL: func.func @qlinear_sigmoid_dynamic_unranked
    %x_scale = "onnx.Constant"() {value = dense<0.5> : tensor<f32>} : () -> tensor<f32>
    %x_zp = "onnx.Constant"() {value = dense<128> : tensor<ui8>} : () -> tensor<ui8>
    %y_scale = "onnx.Constant"() {value = dense<0.00390625> : tensor<f32>} : () -> tensor<f32>
    %y_zp = "onnx.Constant"() {value = dense<0> : tensor<ui8>} : () -> tensor<ui8>
    %y = "onnx.Custom"(%x, %x_scale, %x_zp, %y_scale, %y_zp) {
      domain_name = "com.microsoft", function_name = "QLinearSigmoid"
    } : (tensor<?x?xui8>, tensor<f32>, tensor<ui8>, tensor<f32>, tensor<ui8>) -> tensor<*xui8>

    // CHECK-NOT: onnx.Custom
    // CHECK: hip.dequantize_linear
    // CHECK: hip.sigmoid
    // CHECK: hip.quantize_linear
    return %y : tensor<*xui8>
  }
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s

module {
  func.func @main_graph(%arg0: tensor<1x1x2x2xf32>) -> tensor<1x1x2x2xf32> {
    return %arg0 : tensor<1x1x2x2xf32>
  }

  // Rank-4 f32 input, per-tensor uint8 quantize. Axis 0 is in range.
  func.func @dql_rank4(%x: tensor<1x3x8x8xf32>)
      -> (tensor<1x3x8x8xui8>, tensor<f32>, tensor<ui8>) {
    %y, %scale, %zp = "onnx.DynamicQuantizeLinear"(%x)
        : (tensor<1x3x8x8xf32>)
          -> (tensor<1x3x8x8xui8>, tensor<f32>, tensor<ui8>)
    return %y, %scale, %zp
        : tensor<1x3x8x8xui8>, tensor<f32>, tensor<ui8>
  }

  // 192 elements leave fewer than 256 rows for a two-step range, so each of
  // max and min is one reduction over the input viewed as [192]. The scale is
  // span / 255 from multiplies and adds (no hip.div), the zero point divides
  // by the scale, and the scale / zero-point math stays on one-element
  // vectors so the rocMLIR fusion can take it. The quantize divides on the
  // HIP kernel (hip.exact_quantize). Only the results are reshaped to the
  // rank-0 ONNX types.
  // CHECK-LABEL: func.func @dql_rank4
  // CHECK: tensor.reshape %{{.*}} : (tensor<1x3x8x8xf32>, tensor<1xindex>) -> tensor<192xf32>
  // CHECK: hip.reduce_max({{.*}}) ins(%{{.*}}, %{{.*}} : tensor<192xf32>, tensor<1xi64>) outs(%{{.*}} : tensor<1xf32>)
  // CHECK-NOT: hip.reduce_max
  // CHECK: hip.reduce_min({{.*}}) ins(%{{.*}}, %{{.*}} : tensor<192xf32>, tensor<1xi64>) outs(%{{.*}} : tensor<1xf32>)
  // CHECK-NOT: hip.reduce_min
  // CHECK: hip.min{{.*}} : tensor<1xf32>
  // CHECK: hip.max{{.*}} : tensor<1xf32>
  // CHECK: hip.sub
  // CHECK: hip.mul
  // CHECK: hip.mul
  // CHECK: hip.sub
  // CHECK: hip.add
  // CHECK: hip.mul
  // CHECK: hip.add
  // CHECK: hip.equal{{.*}} : tensor<1xi1>
  // CHECK: hip.where
  // CHECK: hip.div
  // CHECK: hip.cast{{.*}} {to = 2 : i64} : tensor<1xui8>
  // CHECK: hip.quantize_linear({{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x3x8x8xf32>, tensor<1xf32>) zero_point(%{{.*}} : tensor<1xui8>)
  // CHECK-SAME: axis = 0
  // CHECK-SAME: hip.exact_quantize
  // CHECK: tensor.reshape %{{.*}} : (tensor<1xf32>, tensor<0xindex>) -> tensor<f32>
  // CHECK: tensor.reshape %{{.*}} : (tensor<1xui8>, tensor<0xindex>) -> tensor<ui8>
  // CHECK-NOT: onnx.DynamicQuantizeLinear

  // 8192 elements: the range is the input viewed as [256, 32] (the longest
  // run of trailing axes that leaves at least 256 rows), then the 256
  // partials.
  func.func @dql_two_step(%x: tensor<1x8x32x32xf32>)
      -> (tensor<1x8x32x32xui8>, tensor<f32>, tensor<ui8>) {
    %y, %scale, %zp = "onnx.DynamicQuantizeLinear"(%x)
        : (tensor<1x8x32x32xf32>)
          -> (tensor<1x8x32x32xui8>, tensor<f32>, tensor<ui8>)
    return %y, %scale, %zp
        : tensor<1x8x32x32xui8>, tensor<f32>, tensor<ui8>
  }

  // CHECK-LABEL: func.func @dql_two_step
  // CHECK: tensor.reshape %{{.*}} : (tensor<1x8x32x32xf32>, tensor<2xindex>) -> tensor<256x32xf32>
  // CHECK: hip.reduce_max({{.*}}) ins(%{{.*}}, %{{.*}} : tensor<256x32xf32>, tensor<1xi64>) outs(%{{.*}} : tensor<256xf32>)
  // CHECK: hip.reduce_max({{.*}}) ins(%{{.*}}, %{{.*}} : tensor<256xf32>, tensor<1xi64>) outs(%{{.*}} : tensor<1xf32>)
  // CHECK-NOT: hip.reduce_max
  // CHECK: hip.reduce_min({{.*}}) ins(%{{.*}}, %{{.*}} : tensor<256x32xf32>, tensor<1xi64>) outs(%{{.*}} : tensor<256xf32>)
  // CHECK: hip.reduce_min({{.*}}) ins(%{{.*}}, %{{.*}} : tensor<256xf32>, tensor<1xi64>) outs(%{{.*}} : tensor<1xf32>)
  // CHECK-NOT: hip.reduce_min
  // CHECK: hip.quantize_linear

  // A Relu output is non-negative: no min reduction, no max(x_max, 0), no
  // zero-point division; the zero point is the constant 0.
  func.func @dql_after_relu(%a: tensor<1x8x32x32xf32>)
      -> (tensor<1x8x32x32xui8>, tensor<f32>, tensor<ui8>) {
    %x = "onnx.Relu"(%a) : (tensor<1x8x32x32xf32>) -> tensor<1x8x32x32xf32>
    %y, %scale, %zp = "onnx.DynamicQuantizeLinear"(%x)
        : (tensor<1x8x32x32xf32>)
          -> (tensor<1x8x32x32xui8>, tensor<f32>, tensor<ui8>)
    return %y, %scale, %zp
        : tensor<1x8x32x32xui8>, tensor<f32>, tensor<ui8>
  }

  // CHECK-LABEL: func.func @dql_after_relu
  // CHECK: hip.reduce_max({{.*}}) ins(%{{.*}}, %{{.*}} : tensor<256x32xf32>
  // CHECK: hip.reduce_max({{.*}}) ins(%{{.*}}, %{{.*}} : tensor<256xf32>
  // CHECK-NOT: hip.reduce_min
  // CHECK-NOT: hip.div
  // CHECK: %[[ZP:.*]] = hip.constant {{.*}}dense<0> : tensor<1xui8>
  // CHECK-NOT: hip.div
  // CHECK: hip.quantize_linear({{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x8x32x32xf32>, tensor<1xf32>) zero_point(%[[ZP]] : tensor<1xui8>)
  // CHECK-SAME: hip.exact_quantize
  // CHECK: tensor.reshape %[[ZP]]
  // CHECK-NOT: onnx.DynamicQuantizeLinear

  // A concatenation of max-pooled Relu outputs is non-negative too.
  func.func @dql_after_concat(%a: tensor<1x4x8x8xf32>, %b: tensor<1x4x8x8xf32>)
      -> (tensor<1x8x4x4xui8>, tensor<f32>, tensor<ui8>) {
    %ra = "onnx.Relu"(%a) : (tensor<1x4x8x8xf32>) -> tensor<1x4x8x8xf32>
    %pa = "onnx.MaxPool"(%ra) {kernel_shape = [2, 2], strides = [2, 2]}
        : (tensor<1x4x8x8xf32>) -> tensor<1x4x4x4xf32>
    %rb = "onnx.Relu"(%b) : (tensor<1x4x8x8xf32>) -> tensor<1x4x8x8xf32>
    %pb = "onnx.AveragePool"(%rb) {kernel_shape = [2, 2], strides = [2, 2]}
        : (tensor<1x4x8x8xf32>) -> tensor<1x4x4x4xf32>
    %x = "onnx.Concat"(%pa, %pb) {axis = 1 : si64}
        : (tensor<1x4x4x4xf32>, tensor<1x4x4x4xf32>) -> tensor<1x8x4x4xf32>
    %y, %scale, %zp = "onnx.DynamicQuantizeLinear"(%x)
        : (tensor<1x8x4x4xf32>)
          -> (tensor<1x8x4x4xui8>, tensor<f32>, tensor<ui8>)
    return %y, %scale, %zp
        : tensor<1x8x4x4xui8>, tensor<f32>, tensor<ui8>
  }

  // CHECK-LABEL: func.func @dql_after_concat
  // CHECK-NOT: hip.reduce_min
  // CHECK: hip.constant {{.*}}dense<0> : tensor<1xui8>
  // CHECK: hip.quantize_linear
  // CHECK-SAME: hip.exact_quantize
  // CHECK: return

  // The ConvInteger scale product Mul(y_scale, w_scale) of two rank-0 values
  // is computed on tensor<1xf32> (a rank-0 op never joins a rocMLIR kernel),
  // with the weight scale as a one-element constant.
  func.func @dql_scale_mul(%a: tensor<1x8x32x32xf32>)
      -> (tensor<1x8x32x32xui8>, tensor<f32>) {
    %x = "onnx.Relu"(%a) : (tensor<1x8x32x32xf32>) -> tensor<1x8x32x32xf32>
    %y, %scale, %zp = "onnx.DynamicQuantizeLinear"(%x)
        : (tensor<1x8x32x32xf32>)
          -> (tensor<1x8x32x32xui8>, tensor<f32>, tensor<ui8>)
    %ws = "onnx.Constant"() {value = dense<3.500000e-03> : tensor<f32>}
        : () -> tensor<f32>
    %m = "onnx.Mul"(%scale, %ws) : (tensor<f32>, tensor<f32>) -> tensor<f32>
    return %y, %m : tensor<1x8x32x32xui8>, tensor<f32>
  }

  // CHECK-LABEL: func.func @dql_scale_mul
  // CHECK: hip.quantize_linear
  // CHECK-DAG: %[[WS:.*]] = hip.constant {{.*}}dense<3.500000e-03> : tensor<1xf32>
  // CHECK: hip.mul({{.*}}) ins(%{{.*}}, %[[WS]] : tensor<1xf32>, tensor<1xf32>)
  // CHECK: tensor.reshape %{{.*}} : (tensor<1xf32>, tensor<0xindex>) -> tensor<f32>
  // CHECK-NOT: onnx.Mul
  // CHECK: return

  // The importer types a scale that nothing reads as none (no value_info).
  // The op still lowers; the dropped result is not replaced. It used to stay
  // an onnx op, and one-shot-bufferize then failed on it.
  func.func @dql_none_scale(%x: tensor<1x3x9x9xf32>)
      -> (tensor<1x3x9x9xui8>, tensor<ui8>) {
    %y, %scale, %zp = "onnx.DynamicQuantizeLinear"(%x)
        : (tensor<1x3x9x9xf32>) -> (tensor<1x3x9x9xui8>, none, tensor<ui8>)
    return %y, %zp : tensor<1x3x9x9xui8>, tensor<ui8>
  }

  // CHECK-LABEL: func.func @dql_none_scale
  // CHECK: hip.quantize_linear
  // CHECK-NOT: onnx.DynamicQuantizeLinear
  // CHECK: return

  func.func @dql_rank1_scale(%x: tensor<1x1x2x2xf32>)
      -> (tensor<1x1x2x2xui8>, tensor<1xf32>, tensor<1xui8>) {
    %y, %scale, %zp = "onnx.DynamicQuantizeLinear"(%x)
        : (tensor<1x1x2x2xf32>)
          -> (tensor<1x1x2x2xui8>, tensor<1xf32>, tensor<1xui8>)
    return %y, %scale, %zp
        : tensor<1x1x2x2xui8>, tensor<1xf32>, tensor<1xui8>
  }

  // A degenerate `tensor<1xf32>` scale result is the one-element math itself.
  // CHECK-LABEL: func.func @dql_rank1_scale
  // CHECK: hip.quantize_linear
  // CHECK-NOT: tensor.reshape
  // CHECK-NOT: onnx.DynamicQuantizeLinear
  // CHECK: return

  // Non-f32 input is not this op. Leave it for a later pattern.
  func.func @dql_f16_rejected(%x: tensor<1x1x2x2xf16>)
      -> (tensor<1x1x2x2xui8>, tensor<f32>, tensor<ui8>) {
    %y, %scale, %zp = "onnx.DynamicQuantizeLinear"(%x)
        : (tensor<1x1x2x2xf16>)
          -> (tensor<1x1x2x2xui8>, tensor<f32>, tensor<ui8>)
    return %y, %scale, %zp
        : tensor<1x1x2x2xui8>, tensor<f32>, tensor<ui8>
  }

  // CHECK-LABEL: func.func @dql_f16_rejected
  // CHECK: onnx.DynamicQuantizeLinear

  // Rank 1 makes axis 1 out of range. Axis 0 stays legal.
  func.func @dql_rank1(%x: tensor<4xf32>)
      -> (tensor<4xui8>, tensor<f32>, tensor<ui8>) {
    %y, %scale, %zp = "onnx.DynamicQuantizeLinear"(%x)
        : (tensor<4xf32>) -> (tensor<4xui8>, tensor<f32>, tensor<ui8>)
    return %y, %scale, %zp : tensor<4xui8>, tensor<f32>, tensor<ui8>
  }

  // A rank-1 input of four elements folds once, keeping the axis (keepdims
  // is the default, so it is not printed).
  // CHECK-LABEL: func.func @dql_rank1
  // CHECK: hip.reduce_min({{.*}}) ins(%{{.*}}, %{{.*}} : tensor<4xf32>, tensor<1xi64>) outs(%{{.*}} : tensor<1xf32>) {reduced_axes = array<i64: 0>} : tensor<1xf32>
  // CHECK: hip.quantize_linear
  // CHECK-SAME: axis = 0
  // CHECK-NOT: onnx.DynamicQuantizeLinear
}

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

  // The range folds one axis at a time down to tensor<1xf32> (the unit batch
  // axis is not reduced), and the scale / zero-point math stays on
  // one-element vectors so the rocMLIR fusion can take it. Only the results
  // are reshaped to the rank-0 ONNX types.
  // CHECK-LABEL: func.func @dql_rank4
  // CHECK: hip.reduce_min{{.*}} : tensor<1x3x8xf32>
  // CHECK: hip.reduce_min{{.*}} : tensor<1x3xf32>
  // CHECK: hip.reduce_min{{.*}} : tensor<1xf32>
  // CHECK-NOT: hip.reduce_min
  // CHECK: hip.reduce_max
  // CHECK: hip.min{{.*}} : tensor<1xf32>
  // CHECK: hip.equal{{.*}} : tensor<1xi1>
  // CHECK: hip.cast{{.*}} {to = 2 : i64} : tensor<1xui8>
  // CHECK: hip.quantize_linear({{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x3x8x8xf32>, tensor<1xf32>) zero_point(%{{.*}} : tensor<1xui8>)
  // CHECK-SAME: axis = 0
  // CHECK: tensor.reshape %{{.*}} : (tensor<1xf32>, tensor<0xindex>) -> tensor<f32>
  // CHECK: tensor.reshape %{{.*}} : (tensor<1xui8>, tensor<0xindex>) -> tensor<ui8>
  // CHECK-NOT: onnx.DynamicQuantizeLinear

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
  // A degenerate `tensor<1xf32>` scale is reshaped from the rank-0 math.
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

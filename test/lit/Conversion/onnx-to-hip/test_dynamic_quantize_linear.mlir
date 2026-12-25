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

  // CHECK-LABEL: func.func @dql_rank4
  // CHECK: hip.reduce_min
  // CHECK: hip.reduce_max
  // CHECK: hip.quantize_linear
  // CHECK-SAME: axis = 0
  // CHECK-NOT: onnx.DynamicQuantizeLinear

  // A degenerate `tensor<1xf32>` scale is reshaped from the rank-0 math.
  func.func @dql_rank1_scale(%x: tensor<1x1x2x2xf32>)
      -> (tensor<1x1x2x2xui8>, tensor<1xf32>, tensor<1xui8>) {
    %y, %scale, %zp = "onnx.DynamicQuantizeLinear"(%x)
        : (tensor<1x1x2x2xf32>)
          -> (tensor<1x1x2x2xui8>, tensor<1xf32>, tensor<1xui8>)
    return %y, %scale, %zp
        : tensor<1x1x2x2xui8>, tensor<1xf32>, tensor<1xui8>
  }

  // CHECK-LABEL: func.func @dql_rank1_scale
  // CHECK: hip.quantize_linear
  // CHECK: tensor.reshape
  // CHECK-NOT: onnx.DynamicQuantizeLinear

  // A producer refined axes 0 and 3. Axis 1 is still dynamic on both sides.
  func.func @dql_refined_input(%x: tensor<2x?x4x8xf32>)
      -> (tensor<?x?x4x?xui8>, tensor<f32>, tensor<ui8>) {
    %y, %scale, %zp = "onnx.DynamicQuantizeLinear"(%x)
        : (tensor<2x?x4x8xf32>) -> (tensor<?x?x4x?xui8>, tensor<f32>, tensor<ui8>)
    return %y, %scale, %zp : tensor<?x?x4x?xui8>, tensor<f32>, tensor<ui8>
  }

  // CHECK-LABEL: func.func @dql_refined_input
  // CHECK-SAME: %[[X:[a-zA-Z0-9_]+]]: tensor<2x?x4x8xf32>
  // CHECK-DAG: %[[I0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[I1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[I3:.*]] = arith.constant 3 : index
  // CHECK: %[[D0:.*]] = tensor.dim %[[X]], %[[I0]]
  // CHECK: %[[D1:.*]] = tensor.dim %[[X]], %[[I1]]
  // CHECK: %[[D3:.*]] = tensor.dim %[[X]], %[[I3]]
  // CHECK: %[[INIT:.*]] = tensor.empty(%[[D0]], %[[D1]], %[[D3]]) : tensor<?x?x4x?xui8>
  // CHECK: hip.quantize_linear{{.*}}outs(%[[INIT]] : tensor<?x?x4x?xui8>)
  // CHECK-NOT: onnx.DynamicQuantizeLinear

  func.func @dql_conflicting_extent(%x: tensor<2x8xf32>)
      -> (tensor<?x4xui8>, tensor<f32>, tensor<ui8>) {
    %y, %scale, %zp = "onnx.DynamicQuantizeLinear"(%x)
        : (tensor<2x8xf32>) -> (tensor<?x4xui8>, tensor<f32>, tensor<ui8>)
    return %y, %scale, %zp : tensor<?x4xui8>, tensor<f32>, tensor<ui8>
  }

  // CHECK-LABEL: func.func @dql_conflicting_extent
  // CHECK: onnx.DynamicQuantizeLinear

  func.func @dql_unproven_extent(%x: tensor<2x?xf32>)
      -> (tensor<?x4xui8>, tensor<f32>, tensor<ui8>) {
    %y, %scale, %zp = "onnx.DynamicQuantizeLinear"(%x)
        : (tensor<2x?xf32>) -> (tensor<?x4xui8>, tensor<f32>, tensor<ui8>)
    return %y, %scale, %zp : tensor<?x4xui8>, tensor<f32>, tensor<ui8>
  }

  // CHECK-LABEL: func.func @dql_unproven_extent
  // CHECK: onnx.DynamicQuantizeLinear

  func.func @dql_wrong_rank(%x: tensor<2x8xf32>)
      -> (tensor<?xui8>, tensor<f32>, tensor<ui8>) {
    %y, %scale, %zp = "onnx.DynamicQuantizeLinear"(%x)
        : (tensor<2x8xf32>) -> (tensor<?xui8>, tensor<f32>, tensor<ui8>)
    return %y, %scale, %zp : tensor<?xui8>, tensor<f32>, tensor<ui8>
  }

  // CHECK-LABEL: func.func @dql_wrong_rank
  // CHECK: onnx.DynamicQuantizeLinear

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

  // CHECK-LABEL: func.func @dql_rank1
  // CHECK: hip.quantize_linear
  // CHECK-SAME: axis = 0
  // CHECK-NOT: onnx.DynamicQuantizeLinear
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// A non-last-axis onnx.Softmax is moved to the last axis with a Transpose on
// each side when the importer recorded onnx_since_version >= 13 (single-axis
// semantics), then lowers through hip.miopen.softmax. Without that record, or
// for opset < 13 where `axis` flattens [axis:], it stays as onnx.Softmax.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // YOLO DFL head: Softmax over the 16 bins on axis 1.
  // CHECK-LABEL: func.func @dfl_axis1_opset13
  // CHECK-SAME: %[[X:arg[0-9]+]]: tensor<1x16x4x8400xf32>)
  // CHECK: %[[T:[0-9]+]] = hip.transpose({{.*}}) ins(%[[X]] : {{.*}}perm = [0, 3, 2, 1]{{.*}}: tensor<1x8400x4x16xf32>
  // CHECK: %[[S:[0-9]+]] = hip.miopen.softmax({{.*}}) ins(%[[T]] : tensor<1x8400x4x16xf32>)
  // CHECK: %[[Y:[0-9]+]] = hip.transpose({{.*}}) ins(%[[S]] : {{.*}}perm = [0, 3, 2, 1]{{.*}}: tensor<1x16x4x8400xf32>
  // CHECK: return %[[Y]]
  // CHECK-NOT: onnx.Softmax
  func.func @dfl_axis1_opset13(%x: tensor<1x16x4x8400xf32>) -> tensor<1x16x4x8400xf32> {
    %y = "onnx.Softmax"(%x) {axis = 1 : si64, onnx_since_version = 13 : si64}
        : (tensor<1x16x4x8400xf32>) -> tensor<1x16x4x8400xf32>
    return %y : tensor<1x16x4x8400xf32>
  }

  // Negative axis, rank 3, f16.
  // CHECK-LABEL: func.func @axis_neg2_opset13
  // CHECK: hip.transpose{{.*}}perm = [0, 2, 1]{{.*}}: tensor<2x64x8xf16>
  // CHECK: hip.miopen.softmax
  // CHECK: hip.transpose{{.*}}perm = [0, 2, 1]{{.*}}: tensor<2x8x64xf16>
  func.func @axis_neg2_opset13(%x: tensor<2x8x64xf16>) -> tensor<2x8x64xf16> {
    %y = "onnx.Softmax"(%x) {axis = -2 : si64, onnx_since_version = 13 : si64}
        : (tensor<2x8x64xf16>) -> tensor<2x8x64xf16>
    return %y : tensor<2x8x64xf16>
  }

  // Dynamic batch and anchor dims: the rewrite only permutes dims.
  // CHECK-LABEL: func.func @dynamic_axis1_opset13
  // CHECK: hip.transpose{{.*}}perm = [0, 3, 2, 1]{{.*}}: tensor<?x?x4x16xf32>
  // CHECK: hip.miopen.softmax
  // CHECK: hip.transpose{{.*}}perm = [0, 3, 2, 1]{{.*}}: tensor<?x16x4x?xf32>
  func.func @dynamic_axis1_opset13(%x: tensor<?x16x4x?xf32>) -> tensor<?x16x4x?xf32> {
    %y = "onnx.Softmax"(%x) {axis = 1 : si64, onnx_since_version = 13 : si64}
        : (tensor<?x16x4x?xf32>) -> tensor<?x16x4x?xf32>
    return %y : tensor<?x16x4x?xf32>
  }

  // No onnx_since_version (opset unknown): left as is.
  // CHECK-LABEL: func.func @axis1_no_opset
  // CHECK: onnx.Softmax
  // CHECK-NOT: hip.miopen.softmax
  func.func @axis1_no_opset(%x: tensor<1x16x4x8xf32>) -> tensor<1x16x4x8xf32> {
    %y = "onnx.Softmax"(%x) {axis = 1 : si64}
        : (tensor<1x16x4x8xf32>) -> tensor<1x16x4x8xf32>
    return %y : tensor<1x16x4x8xf32>
  }

  // Opset 11: axis = 1 flattens [1:], not expressible by one transpose.
  // CHECK-LABEL: func.func @axis1_opset11
  // CHECK: onnx.Softmax
  // CHECK-NOT: hip.miopen.softmax
  func.func @axis1_opset11(%x: tensor<1x16x4x8400xf32>) -> tensor<1x16x4x8400xf32> {
    %y = "onnx.Softmax"(%x) {axis = 1 : si64, onnx_since_version = 11 : si64}
        : (tensor<1x16x4x8400xf32>) -> tensor<1x16x4x8400xf32>
    return %y : tensor<1x16x4x8400xf32>
  }
}

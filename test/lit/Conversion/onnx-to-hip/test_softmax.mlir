// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify onnx.Softmax converts to hip.miopen.softmax only when it normalizes
// over the requested axis, using the imported schema version when needed.
//
// Assertions:
// - an explicit last axis (positive or negative) converts, for f16/bf16/f32
// - a missing axis converts on rank 2, where the opset < 13 default (1) and
//   the opset >= 13 default (-1) agree
// - explicit axes with static trailing singleton dims convert through reshapes
// - schema 13+ non-last axes convert through transposes
// - old/unknown schemas with nonunit suffixes, invalid axes, and ambiguous
//   defaults stay as onnx.Softmax
// ============================================================================

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s

module {
  // CHECK-LABEL: func.func @main_graph
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[IN:.*]]: tensor<2x8x64xf16>)
  // CHECK: %[[INIT:.*]] = tensor.empty() : tensor<2x8x64xf16>
  // CHECK: hip.miopen.softmax(%[[CTX]]) ins(%[[IN]] : tensor<2x8x64xf16>) outs(%[[INIT]] : tensor<2x8x64xf16>)
  // CHECK-NOT: onnx.Softmax
  func.func @main_graph(%x: tensor<2x8x64xf16>) -> tensor<2x8x64xf16> {
    %y = "onnx.Softmax"(%x) {axis = 2 : si64} : (tensor<2x8x64xf16>) -> tensor<2x8x64xf16>
    return %y : tensor<2x8x64xf16>
  }

  // CHECK-LABEL: func.func @axis_last_negative_bf16
  // CHECK: hip.miopen.softmax({{.*}}) ins({{.*}} : tensor<1x4x16x1500xbf16>)
  // CHECK-NOT: onnx.Softmax
  func.func @axis_last_negative_bf16(%x: tensor<1x4x16x1500xbf16>) -> tensor<1x4x16x1500xbf16> {
    %y = "onnx.Softmax"(%x) {axis = -1 : si64} : (tensor<1x4x16x1500xbf16>) -> tensor<1x4x16x1500xbf16>
    return %y : tensor<1x4x16x1500xbf16>
  }

  // CHECK-LABEL: func.func @axis_default_rank2
  // CHECK: hip.miopen.softmax({{.*}}) ins({{.*}} : tensor<1x1000xf32>)
  // CHECK-NOT: onnx.Softmax
  func.func @axis_default_rank2(%x: tensor<1x1000xf32>) -> tensor<1x1000xf32> {
    %y = "onnx.Softmax"(%x) : (tensor<1x1000xf32>) -> tensor<1x1000xf32>
    return %y : tensor<1x1000xf32>
  }

  // CHECK-LABEL: func.func @axis_dynamic_last
  // CHECK: hip.miopen.softmax({{.*}}) ins({{.*}} : tensor<?x?x4096xf16>)
  func.func @axis_dynamic_last(%x: tensor<?x?x4096xf16>) -> tensor<?x?x4096xf16> {
    %y = "onnx.Softmax"(%x) {axis = 2 : si64} : (tensor<?x?x4096xf16>) -> tensor<?x?x4096xf16>
    return %y : tensor<?x?x4096xf16>
  }

  // CHECK-LABEL: func.func @axis_trailing_singleton_dynamic
  // CHECK: %[[FLAT:.*]] = tensor.collapse_shape %{{.*}} {{\[}}[0], [1], [2, 3]] : tensor<?x?x2x1xf32> into tensor<?x?x2xf32>
  // CHECK: %[[SOFTMAX:.*]] = hip.miopen.softmax({{.*}}) ins(%[[FLAT]] : tensor<?x?x2xf32>)
  // CHECK: tensor.expand_shape %[[SOFTMAX]] {{\[}}[0], [1], [2, 3]] {{.*}} : tensor<?x?x2xf32> into tensor<?x?x2x1xf32>
  // CHECK-NOT: onnx.Softmax
  func.func @axis_trailing_singleton_dynamic(%x: tensor<?x?x2x1xf32>) -> tensor<?x?x2x1xf32> {
    %y = "onnx.Softmax"(%x) {axis = 2 : si64} : (tensor<?x?x2x1xf32>) -> tensor<?x?x2x1xf32>
    return %y : tensor<?x?x2x1xf32>
  }

  // CHECK-LABEL: func.func @axis_negative_trailing_singletons
  // CHECK: tensor.collapse_shape {{.*}} : tensor<2x8x1x1xf16> into tensor<2x8xf16>
  // CHECK: hip.miopen.softmax({{.*}}) ins({{.*}} : tensor<2x8xf16>)
  // CHECK: tensor.expand_shape {{.*}} : tensor<2x8xf16> into tensor<2x8x1x1xf16>
  // CHECK-NOT: onnx.Softmax
  func.func @axis_negative_trailing_singletons(%x: tensor<2x8x1x1xf16>) -> tensor<2x8x1x1xf16> {
    %y = "onnx.Softmax"(%x) {axis = -3 : si64} : (tensor<2x8x1x1xf16>) -> tensor<2x8x1x1xf16>
    return %y : tensor<2x8x1x1xf16>
  }

  // CHECK-LABEL: func.func @axis_zero_dynamic
  // CHECK: tensor.collapse_shape {{.*}} : tensor<?x1x1xbf16> into tensor<?xbf16>
  // CHECK: hip.miopen.softmax({{.*}}) ins({{.*}} : tensor<?xbf16>)
  // CHECK: tensor.expand_shape {{.*}} : tensor<?xbf16> into tensor<?x1x1xbf16>
  // CHECK-NOT: onnx.Softmax
  func.func @axis_zero_dynamic(%x: tensor<?x1x1xbf16>) -> tensor<?x1x1xbf16> {
    %y = "onnx.Softmax"(%x) {axis = 0 : si64} : (tensor<?x1x1xbf16>) -> tensor<?x1x1xbf16>
    return %y : tensor<?x1x1xbf16>
  }

  // CHECK-LABEL: func.func @axis_dynamic_trailing_dim
  // CHECK: "onnx.Softmax"
  // CHECK-NOT: hip.miopen.softmax
  func.func @axis_dynamic_trailing_dim(%x: tensor<2x8x?x1xf32>) -> tensor<2x8x?x1xf32> {
    %y = "onnx.Softmax"(%x) {axis = 1 : si64} : (tensor<2x8x?x1xf32>) -> tensor<2x8x?x1xf32>
    return %y : tensor<2x8x?x1xf32>
  }

  // CHECK-LABEL: func.func @axis_out_of_range
  // CHECK: "onnx.Softmax"
  // CHECK-NOT: hip.miopen.softmax
  func.func @axis_out_of_range(%x: tensor<2x1x1xf32>) -> tensor<2x1x1xf32> {
    %y = "onnx.Softmax"(%x) {axis = 3 : si64} : (tensor<2x1x1xf32>) -> tensor<2x1x1xf32>
    return %y : tensor<2x1x1xf32>
  }

  // CHECK-LABEL: func.func @axis_negative_out_of_range
  // CHECK: "onnx.Softmax"
  // CHECK-NOT: hip.miopen.softmax
  func.func @axis_negative_out_of_range(%x: tensor<2x1x1xf32>) -> tensor<2x1x1xf32> {
    %y = "onnx.Softmax"(%x) {axis = -4 : si64} : (tensor<2x1x1xf32>) -> tensor<2x1x1xf32>
    return %y : tensor<2x1x1xf32>
  }

  // CHECK-LABEL: func.func @axis_modern_non_last
  // CHECK: %[[TRANS:.*]] = hip.transpose({{.*}}) ins({{.*}} : tensor<?x?x2x4xf32>) {{.*}}perm = [0, 1, 3, 2]
  // CHECK: %[[PROBS:.*]] = hip.miopen.softmax({{.*}}) ins(%[[TRANS]] : tensor<?x?x4x2xf32>)
  // CHECK: hip.transpose({{.*}}) ins(%[[PROBS]] : tensor<?x?x4x2xf32>) {{.*}}perm = [0, 1, 3, 2]
  // CHECK-NOT: onnx.Softmax
  // CHECK-NOT: onnx.Transpose
  func.func @axis_modern_non_last(%x: tensor<?x?x2x4xf32>) -> tensor<?x?x2x4xf32> {
    %y = "onnx.Softmax"(%x) {axis = -2 : si64, onnx.since_version = 13 : i64} : (tensor<?x?x2x4xf32>) -> tensor<?x?x2x4xf32>
    return %y : tensor<?x?x2x4xf32>
  }

  // CHECK-LABEL: func.func @axis_modern_dynamic_trailing
  // CHECK: hip.transpose({{.*}}) ins({{.*}} : tensor<2x?x?xf32>) {{.*}}perm = [0, 2, 1]
  // CHECK: hip.miopen.softmax({{.*}}) ins({{.*}} : tensor<2x?x?xf32>)
  // CHECK: hip.transpose({{.*}}) ins({{.*}} : tensor<2x?x?xf32>) {{.*}}perm = [0, 2, 1]
  // CHECK-NOT: onnx.Softmax
  func.func @axis_modern_dynamic_trailing(%x: tensor<2x?x?xf32>) -> tensor<2x?x?xf32> {
    %y = "onnx.Softmax"(%x) {axis = 1 : si64, onnx.since_version = 13 : i64} : (tensor<2x?x?xf32>) -> tensor<2x?x?xf32>
    return %y : tensor<2x?x?xf32>
  }

  // CHECK-LABEL: func.func @axis_modern_default
  // CHECK: hip.miopen.softmax({{.*}}) ins({{.*}} : tensor<2x3x1xf32>)
  // CHECK-NOT: onnx.Softmax
  func.func @axis_modern_default(%x: tensor<2x3x1xf32>) -> tensor<2x3x1xf32> {
    %y = "onnx.Softmax"(%x) {onnx.since_version = 13 : i64} : (tensor<2x3x1xf32>) -> tensor<2x3x1xf32>
    return %y : tensor<2x3x1xf32>
  }

  // CHECK-LABEL: func.func @axis_old_default
  // CHECK: tensor.collapse_shape {{.*}} : tensor<2x3x1xf32> into tensor<2x3xf32>
  // CHECK: hip.miopen.softmax({{.*}}) ins({{.*}} : tensor<2x3xf32>)
  // CHECK: tensor.expand_shape {{.*}} : tensor<2x3xf32> into tensor<2x3x1xf32>
  // CHECK-NOT: onnx.Softmax
  func.func @axis_old_default(%x: tensor<2x3x1xf32>) -> tensor<2x3x1xf32> {
    %y = "onnx.Softmax"(%x) {onnx.since_version = 11 : i64} : (tensor<2x3x1xf32>) -> tensor<2x3x1xf32>
    return %y : tensor<2x3x1xf32>
  }

  // CHECK-LABEL: func.func @axis_old_non_last
  // CHECK: "onnx.Softmax"
  // CHECK-NOT: hip.miopen.softmax
  func.func @axis_old_non_last(%x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
    %y = "onnx.Softmax"(%x) {axis = 1 : si64, onnx.since_version = 11 : i64} : (tensor<2x3x4xf32>) -> tensor<2x3x4xf32>
    return %y : tensor<2x3x4xf32>
  }

  // CHECK-LABEL: func.func @axis_modern_transpose_rank_unsupported
  // CHECK: "onnx.Softmax"
  // CHECK-NOT: hip.miopen.softmax
  func.func @axis_modern_transpose_rank_unsupported(%x: tensor<2x2x2x2x2x2x2x2x2xf32>) -> tensor<2x2x2x2x2x2x2x2x2xf32> {
    %y = "onnx.Softmax"(%x) {axis = 7 : si64, onnx.since_version = 13 : i64} : (tensor<2x2x2x2x2x2x2x2x2xf32>) -> tensor<2x2x2x2x2x2x2x2x2xf32>
    return %y : tensor<2x2x2x2x2x2x2x2x2xf32>
  }

  // CHECK-LABEL: func.func @axis_not_last
  // CHECK: "onnx.Softmax"
  // CHECK-NOT: hip.miopen.softmax
  func.func @axis_not_last(%x: tensor<2x8x64xf16>) -> tensor<2x8x64xf16> {
    %y = "onnx.Softmax"(%x) {axis = 1 : si64} : (tensor<2x8x64xf16>) -> tensor<2x8x64xf16>
    return %y : tensor<2x8x64xf16>
  }

  // CHECK-LABEL: func.func @axis_default_rank3
  // CHECK: "onnx.Softmax"
  // CHECK-NOT: hip.miopen.softmax
  func.func @axis_default_rank3(%x: tensor<2x8x64xf32>) -> tensor<2x8x64xf32> {
    %y = "onnx.Softmax"(%x) : (tensor<2x8x64xf32>) -> tensor<2x8x64xf32>
    return %y : tensor<2x8x64xf32>
  }

  // Before opset 11 the default axis 1 on rank-1 data flattens to [N, 1], a
  // softmax over one element; from opset 13 it is the only axis.
  // CHECK-LABEL: func.func @axis_default_rank1
  // CHECK: "onnx.Softmax"
  // CHECK-NOT: hip.miopen.softmax
  func.func @axis_default_rank1(%x: tensor<64xf32>) -> tensor<64xf32> {
    %y = "onnx.Softmax"(%x) : (tensor<64xf32>) -> tensor<64xf32>
    return %y : tensor<64xf32>
  }
}

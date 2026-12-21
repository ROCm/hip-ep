// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify onnx.Softmax converts to hip.miopen.softmax over any in-range axis,
// with the axis normalized to [0, rank) and carried on the op.
//
// Assertions:
// - a last axis (positive or negative) converts, for f16/bf16/f32
// - a middle axis (positive or negative) converts with its normalized index
// - a missing axis converts as the last axis (the opset 13 default)
// - an op the importer marks `legacy_axis_flatten` (opset < 13, where `axis`
//   starts a flattened suffix) converts only for the last axis; its default
//   axis is 1, and any other axis stays as onnx.Softmax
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

  // CHECK-LABEL: func.func @axis_middle
  // CHECK: hip.miopen.softmax(%{{.*}}) ins({{.*}} : tensor<2x8x64xf16>) outs({{.*}} : tensor<2x8x64xf16>) {axis = 1 : i64}
  // CHECK-NOT: onnx.Softmax
  func.func @axis_middle(%x: tensor<2x8x64xf16>) -> tensor<2x8x64xf16> {
    %y = "onnx.Softmax"(%x) {axis = 1 : si64} : (tensor<2x8x64xf16>) -> tensor<2x8x64xf16>
    return %y : tensor<2x8x64xf16>
  }

  // CHECK-LABEL: func.func @axis_middle_negative
  // CHECK: hip.miopen.softmax({{.*}}) ins({{.*}} : tensor<1x30x512x512xf32>) outs({{.*}} : tensor<1x30x512x512xf32>) {axis = 1 : i64}
  // CHECK-NOT: onnx.Softmax
  func.func @axis_middle_negative(%x: tensor<1x30x512x512xf32>) -> tensor<1x30x512x512xf32> {
    %y = "onnx.Softmax"(%x) {axis = -3 : si64} : (tensor<1x30x512x512xf32>) -> tensor<1x30x512x512xf32>
    return %y : tensor<1x30x512x512xf32>
  }

  // No marker means the opset 13 meaning, whose default axis is the last one.
  // CHECK-LABEL: func.func @axis_default_rank3
  // CHECK: hip.miopen.softmax({{.*}}) ins({{.*}} : tensor<2x8x64xf32>) outs({{.*}} : tensor<2x8x64xf32>) {axis = 2 : i64}
  // CHECK-NOT: onnx.Softmax
  func.func @axis_default_rank3(%x: tensor<2x8x64xf32>) -> tensor<2x8x64xf32> {
    %y = "onnx.Softmax"(%x) : (tensor<2x8x64xf32>) -> tensor<2x8x64xf32>
    return %y : tensor<2x8x64xf32>
  }

  // CHECK-LABEL: func.func @axis_default_rank1
  // CHECK: hip.miopen.softmax({{.*}}) ins({{.*}} : tensor<64xf32>) outs({{.*}} : tensor<64xf32>) {axis = 0 : i64}
  // CHECK-NOT: onnx.Softmax
  func.func @axis_default_rank1(%x: tensor<64xf32>) -> tensor<64xf32> {
    %y = "onnx.Softmax"(%x) : (tensor<64xf32>) -> tensor<64xf32>
    return %y : tensor<64xf32>
  }

  // Before opset 13 the axis names where the flattened suffix starts, so only
  // the last axis means the same as a single-dimension softmax.
  // CHECK-LABEL: func.func @legacy_last_axis
  // CHECK: hip.miopen.softmax({{.*}}) ins({{.*}} : tensor<2x8x64xf32>) outs({{.*}} : tensor<2x8x64xf32>) {axis = 2 : i64}
  // CHECK-NOT: onnx.Softmax
  func.func @legacy_last_axis(%x: tensor<2x8x64xf32>) -> tensor<2x8x64xf32> {
    %y = "onnx.Softmax"(%x) {axis = 2 : si64, legacy_axis_flatten = 1 : i64} : (tensor<2x8x64xf32>) -> tensor<2x8x64xf32>
    return %y : tensor<2x8x64xf32>
  }

  // CHECK-LABEL: func.func @legacy_middle_axis
  // CHECK: "onnx.Softmax"
  // CHECK-NOT: hip.miopen.softmax
  func.func @legacy_middle_axis(%x: tensor<2x8x64xf32>) -> tensor<2x8x64xf32> {
    %y = "onnx.Softmax"(%x) {axis = 1 : si64, legacy_axis_flatten = 1 : i64} : (tensor<2x8x64xf32>) -> tensor<2x8x64xf32>
    return %y : tensor<2x8x64xf32>
  }

  // The legacy default axis is 1, which on rank 3 is a middle axis and on
  // rank 2 is the last one.
  // CHECK-LABEL: func.func @legacy_default_rank3
  // CHECK: "onnx.Softmax"
  // CHECK-NOT: hip.miopen.softmax
  func.func @legacy_default_rank3(%x: tensor<2x8x64xf32>) -> tensor<2x8x64xf32> {
    %y = "onnx.Softmax"(%x) {legacy_axis_flatten = 1 : i64} : (tensor<2x8x64xf32>) -> tensor<2x8x64xf32>
    return %y : tensor<2x8x64xf32>
  }

  // CHECK-LABEL: func.func @legacy_default_rank2
  // CHECK: hip.miopen.softmax({{.*}}) ins({{.*}} : tensor<7x1000xf32>) outs({{.*}} : tensor<7x1000xf32>) {axis = 1 : i64}
  // CHECK-NOT: onnx.Softmax
  func.func @legacy_default_rank2(%x: tensor<7x1000xf32>) -> tensor<7x1000xf32> {
    %y = "onnx.Softmax"(%x) {legacy_axis_flatten = 1 : i64} : (tensor<7x1000xf32>) -> tensor<7x1000xf32>
    return %y : tensor<7x1000xf32>
  }

  // The legacy default axis 1 does not exist on rank-1 data.
  // CHECK-LABEL: func.func @legacy_default_rank1
  // CHECK: "onnx.Softmax"
  // CHECK-NOT: hip.miopen.softmax
  func.func @legacy_default_rank1(%x: tensor<64xf32>) -> tensor<64xf32> {
    %y = "onnx.Softmax"(%x) {legacy_axis_flatten = 1 : i64} : (tensor<64xf32>) -> tensor<64xf32>
    return %y : tensor<64xf32>
  }
}

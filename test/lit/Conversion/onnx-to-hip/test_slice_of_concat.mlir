// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip --hip-fold-extract-slices %s | FileCheck %s

// An ONNX Slice or Split that reads back operands of a Concat reads the
// operands after conversion (lib/Dialect/Hip/Transforms/FoldExtractSlices.cpp).

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // The Slice reads the middle operand; the Concat has no other reader.
  // CHECK-LABEL: func.func @slice_middle_operand
  // CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %{{[^:, ]+}}: tensor<2x8x4x4xf32>, %[[B:[^:, ]+]]: tensor<2x16x4x4xf32>, %{{[^:, ]+}}: tensor<2x8x4x4xf32>)
  // CHECK-NOT: tensor.insert_slice
  // CHECK-NOT: tensor.extract_slice
  // CHECK: hip.sigmoid(%[[CTX]]) ins(%[[B]] : tensor<2x16x4x4xf32>)
  func.func @slice_middle_operand(%a: tensor<2x8x4x4xf32>, %b: tensor<2x16x4x4xf32>, %c: tensor<2x8x4x4xf32>) -> tensor<2x16x4x4xf32> {
    %cat = "onnx.Concat"(%a, %b, %c) {axis = 1 : si64} : (tensor<2x8x4x4xf32>, tensor<2x16x4x4xf32>, tensor<2x8x4x4xf32>) -> tensor<2x32x4x4xf32>
    %starts = "onnx.Constant"() {value = dense<[8]> : tensor<1xi64>} : () -> tensor<1xi64>
    %ends = "onnx.Constant"() {value = dense<[24]> : tensor<1xi64>} : () -> tensor<1xi64>
    %axes = "onnx.Constant"() {value = dense<[1]> : tensor<1xi64>} : () -> tensor<1xi64>
    %s = "onnx.Slice"(%cat, %starts, %ends, %axes) : (tensor<2x32x4x4xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<2x16x4x4xf32>
    %y = "onnx.Sigmoid"(%s) : (tensor<2x16x4x4xf32>) -> tensor<2x16x4x4xf32>
    return %y : tensor<2x16x4x4xf32>
  }

  // A Split that undoes the Concat. The Concat is also a graph output and
  // stays for it.
  // CHECK-LABEL: func.func @split_undoes_concat
  // CHECK-SAME: (%[[CTX:[^:, ]+]]: !hip.context, %[[A:[^:, ]+]]: tensor<1x2x512xf16>, %[[B:[^:, ]+]]: tensor<1x2x128xf16>)
  // CHECK: %[[CAT:.*]] = tensor.insert_slice %[[B]] into
  // CHECK-NOT: tensor.extract_slice
  // CHECK: return %[[A]], %[[B]], %[[CAT]]
  func.func @split_undoes_concat(%a: tensor<1x2x512xf16>, %b: tensor<1x2x128xf16>) -> (tensor<1x2x512xf16>, tensor<1x2x128xf16>, tensor<1x2x640xf16>) {
    %cat = "onnx.Concat"(%a, %b) {axis = -1 : si64} : (tensor<1x2x512xf16>, tensor<1x2x128xf16>) -> tensor<1x2x640xf16>
    %sizes = "onnx.Constant"() {value = dense<[512, 128]> : tensor<2xi64>} : () -> tensor<2xi64>
    %p, %q = "onnx.Split"(%cat, %sizes) {axis = -1 : si64} : (tensor<1x2x640xf16>, tensor<2xi64>) -> (tensor<1x2x512xf16>, tensor<1x2x128xf16>)
    return %p, %q, %cat : tensor<1x2x512xf16>, tensor<1x2x128xf16>, tensor<1x2x640xf16>
  }

  // KEEP: the Slice reads the end of one operand and the start of the next.
  // CHECK-LABEL: func.func @slice_across_operands
  // CHECK: tensor.insert_slice
  // CHECK: tensor.extract_slice %{{.*}}[0, 4, 0, 0] [2, 8, 4, 4] [1, 1, 1, 1]
  func.func @slice_across_operands(%a: tensor<2x8x4x4xf32>, %b: tensor<2x16x4x4xf32>) -> tensor<2x8x4x4xf32> {
    %cat = "onnx.Concat"(%a, %b) {axis = 1 : si64} : (tensor<2x8x4x4xf32>, tensor<2x16x4x4xf32>) -> tensor<2x24x4x4xf32>
    %starts = "onnx.Constant"() {value = dense<[4]> : tensor<1xi64>} : () -> tensor<1xi64>
    %ends = "onnx.Constant"() {value = dense<[12]> : tensor<1xi64>} : () -> tensor<1xi64>
    %axes = "onnx.Constant"() {value = dense<[1]> : tensor<1xi64>} : () -> tensor<1xi64>
    %s = "onnx.Slice"(%cat, %starts, %ends, %axes) : (tensor<2x24x4x4xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<2x8x4x4xf32>
    return %s : tensor<2x8x4x4xf32>
  }
}

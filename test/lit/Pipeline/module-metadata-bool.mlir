// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
//===----------------------------------------------------------------------===//
// Pipeline test: element sizes in the module metadata round up to whole bytes.
// An i1 or i4 element occupies one byte in a runtime buffer.
//===----------------------------------------------------------------------===//

// RUN: hip-mlir-opt --split-input-file --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s

// Bool inputs and outputs have element size 1.
// CHECK-LABEL: module @bool_io attributes {
// CHECK-SAME: hipdnn.input_count = 2 : i64
// CHECK-SAME: hipdnn.input_element_sizes = array<i64: 4, 1>
// CHECK-SAME: hipdnn.input_shapes = [array<i64: 2, 3>, array<i64: 6>]
// CHECK-SAME: hipdnn.output_count = 2 : i64
// CHECK-SAME: hipdnn.output_element_sizes = array<i64: 1, 4>
// CHECK-SAME: hipdnn.output_shapes = [array<i64: 6>, array<i64: 2, 3>]
module @bool_io {
  func.func @main_graph(%arg0: tensor<2x3xf32>, %arg1: tensor<6xi1>) -> (tensor<6xi1>, tensor<2x3xf32>) {
    "onnx.Return"(%arg1, %arg0) {onnx_node_name = "/Return"} : (tensor<6xi1>, tensor<2x3xf32>) -> ()
  }
}

// -----

// Sub-byte integers also round up to one byte.
// CHECK-LABEL: module @sub_byte_io attributes {
// CHECK-SAME: hipdnn.input_count = 1 : i64
// CHECK-SAME: hipdnn.input_element_sizes = array<i64: 1>
// CHECK-SAME: hipdnn.input_shapes = [array<i64: 8>]
// CHECK-SAME: hipdnn.output_count = 1 : i64
// CHECK-SAME: hipdnn.output_element_sizes = array<i64: 1>
// CHECK-SAME: hipdnn.output_shapes = [array<i64: 8>]
module @sub_byte_io {
  func.func @main_graph(%arg0: tensor<8xi4>) -> tensor<8xi4> {
    "onnx.Return"(%arg0) {onnx_node_name = "/Return"} : (tensor<8xi4>) -> ()
  }
}

// Licensed under the MIT License.
// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s

// CHECK: module attributes {
// CHECK-SAME: hipdnn.input_count = 1 : i64
// CHECK-SAME: hipdnn.input_element_sizes = array<i64: 1>
// CHECK-SAME: hipdnn.output_count = 1 : i64
// CHECK-SAME: hipdnn.output_element_sizes = array<i64: 1>

module {
  func.func @main_graph(%arg0: tensor<i1>) -> tensor<i1> {
    "onnx.Return"(%arg0) {onnx_node_name = "/Return"} : (tensor<i1>) -> ()
  }
}

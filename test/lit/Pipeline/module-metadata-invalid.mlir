// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
//===----------------------------------------------------------------------===//
// Pipeline test: convert-onnx-to-hip rejects graph inputs and outputs that
// have no static rank or no int/float element type, because it cannot record
// their hipdnn.* module metadata.
//===----------------------------------------------------------------------===//

// RUN: hip-mlir-opt --split-input-file --verify-diagnostics --hip-add-context-arg --convert-onnx-to-hip %s

// An unranked input has no rank to record.
module {
  // expected-error@+1 {{non-tensor input type in @main_graph: 'tensor<*xf32>'}}
  func.func @main_graph(%arg0: tensor<*xf32>) -> tensor<2xf32> {
    %0 = "onnx.Identity"(%arg0) {onnx_node_name = "/Identity"} : (tensor<*xf32>) -> tensor<2xf32>
    "onnx.Return"(%0) {onnx_node_name = "/Return"} : (tensor<2xf32>) -> ()
  }
}

// -----

// An input element type must be an int or a float.
module {
  // expected-error@+1 {{unsupported element type in @main_graph input: 'index'}}
  func.func @main_graph(%arg0: tensor<2xindex>) -> tensor<2xf32> {
    %0 = "onnx.Identity"(%arg0) {onnx_node_name = "/Identity"} : (tensor<2xindex>) -> tensor<2xf32>
    "onnx.Return"(%0) {onnx_node_name = "/Return"} : (tensor<2xf32>) -> ()
  }
}

// -----

// An unranked output has no rank to record.
module {
  // expected-error@+1 {{non-tensor output type in @main_graph: 'tensor<*xf32>'}}
  func.func @main_graph(%arg0: tensor<2xf32>) -> tensor<*xf32> {
    %0 = "onnx.Identity"(%arg0) {onnx_node_name = "/Identity"} : (tensor<2xf32>) -> tensor<*xf32>
    "onnx.Return"(%0) {onnx_node_name = "/Return"} : (tensor<*xf32>) -> ()
  }
}

// -----

// An output element type must be an int or a float.
module {
  // expected-error@+1 {{unsupported element type in @main_graph output: 'index'}}
  func.func @main_graph(%arg0: tensor<2xf32>) -> tensor<2xindex> {
    %0 = "onnx.Identity"(%arg0) {onnx_node_name = "/Identity"} : (tensor<2xf32>) -> tensor<2xindex>
    "onnx.Return"(%0) {onnx_node_name = "/Return"} : (tensor<2xindex>) -> ()
  }
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hipdnn-pipeline | FileCheck %s --implicit-check-not=onnx.Bitwise --implicit-check-not=hip.bitwise

// CHECK: llvm.func @wrap_bitwise
// The calls are in the private main_graph function, which precedes the public
// inference interface functions in the emitted module.
// CHECK-COUNT-4: llvm.call @wrap_bitwise
// CHECK: llvm.func @inference_init
// CHECK: llvm.func @inference_compute
// CHECK: llvm.func @inference_cleanup
// CHECK: llvm.func @inference_get_metadata_json
module {
  func.func @main_graph(%a: tensor<2x1xui64> {onnx.name = "a"},
                        %b: tensor<3xui64> {onnx.name = "b"})
      -> (tensor<2x3xui64> {onnx.name = "output"}) {
    %0 = "onnx.BitwiseAnd"(%a, %b) : (tensor<2x1xui64>, tensor<3xui64>) -> tensor<2x3xui64>
    %1 = "onnx.BitwiseOr"(%0, %b) : (tensor<2x3xui64>, tensor<3xui64>) -> tensor<2x3xui64>
    %2 = "onnx.BitwiseXor"(%1, %a) : (tensor<2x3xui64>, tensor<2x1xui64>) -> tensor<2x3xui64>
    %3 = "onnx.BitwiseNot"(%2) : (tensor<2x3xui64>) -> tensor<2x3xui64>
    "onnx.Return"(%3) : (tensor<2x3xui64>) -> ()
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}

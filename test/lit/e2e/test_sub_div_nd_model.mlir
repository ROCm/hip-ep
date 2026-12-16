// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hipdnn-pipeline | FileCheck %s --implicit-check-not=hip.sub --implicit-check-not=hip.div

// The calls are in the private main_graph function, before the public ABI.
// CHECK: llvm.func @wrap_elementwise_nd
// CHECK-COUNT-2: llvm.call @wrap_elementwise_nd
// CHECK: llvm.func @inference_init
// CHECK: llvm.func @inference_compute
// CHECK: llvm.func @inference_cleanup
// CHECK: llvm.func @inference_get_metadata_json
module {
  func.func @main_graph(
      %a: tensor<?x?x64x32x1xf32> {onnx.name = "a"},
      %b: tensor<1x?x1x32x1xf32> {onnx.name = "b"},
      %x: tensor<?x?x64x32x1xi32> {onnx.name = "x"},
      %y: tensor<1x?x1x32x1xi32> {onnx.name = "y"})
      -> (tensor<?x?x64x32x1xf32> {onnx.name = "sub_out"},
          tensor<?x?x64x32x1xi32> {onnx.name = "div_out"}) {
    %sub = "onnx.Sub"(%a, %b) : (tensor<?x?x64x32x1xf32>, tensor<1x?x1x32x1xf32>) -> tensor<?x?x64x32x1xf32>
    %div = "onnx.Div"(%x, %y) : (tensor<?x?x64x32x1xi32>, tensor<1x?x1x32x1xi32>) -> tensor<?x?x64x32x1xi32>
    "onnx.Return"(%sub, %div) : (tensor<?x?x64x32x1xf32>, tensor<?x?x64x32x1xi32>) -> ()
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}

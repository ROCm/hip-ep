// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// A small external initializer (location / offset / size) read by one If
// branch is sunk into that branch only. It must still lower to an external
// constant there and be externalized like any other weight.

// RUN: hip-mlir-opt --hip-add-context-arg --onnx-if-outline --convert-onnx-to-hip \
// RUN:   --hip-externalize-constants='externalize-min-num-elements=1 skip-constant-data=true' \
// RUN:   %s | FileCheck %s

module {
  func.func @main_graph(%cond: tensor<i1>, %x: tensor<4xf32>) -> tensor<4xf32> {
    %w = "onnx.Constant"() {location = "weights.bin", offset = 0 : i64, size = 16 : i64} : () -> tensor<4xf32>
    %res = "onnx.If"(%cond) ({
    ^bb0():
      %a = "onnx.Add"(%x, %w) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
      "onnx.Yield"(%a) : (tensor<4xf32>) -> ()
    }, {
    ^bb0():
      %r = "onnx.Relu"(%x) : (tensor<4xf32>) -> tensor<4xf32>
      "onnx.Yield"(%r) : (tensor<4xf32>) -> ()
    }) : (tensor<i1>) -> tensor<4xf32>
    return %res : tensor<4xf32>
  }
}

// The weight is externalized once, from its file.
// CHECK: hipdnn.constant_file_paths = ["weights.bin", ""]
// CHECK-DAG: memref.global "private" @[[G:hip_ext_constant_[0-9]+]] : memref<4xf32> {{.*}}offset = 0 : i64, size = 16 : i64
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: @[[G]]
// CHECK-LABEL: func.func private @main_graph_if_then_n0
// CHECK: @[[G]]
// CHECK: hip.add
// CHECK-LABEL: func.func private @main_graph_if_else_n1
// CHECK-NOT: @[[G]]
// CHECK: return

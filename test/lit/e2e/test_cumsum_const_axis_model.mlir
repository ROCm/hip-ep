// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// A graph-constant CumSum axis, as in Flash-Next's last_real_token
// `CumSum(ones, 0)` once per decode step, is recorded on hip.cumsum and
// lowers to wrap_cumsum_static: the runtime never copies the axis back, which
// would synchronize the stream.

// RUN: hip-mlir-opt %s --hipdnn-pipeline | FileCheck %s

// CHECK-NOT: @wrap_cumsum(
// CHECK: llvm.func @wrap_cumsum_static
// CHECK-NOT: @wrap_cumsum(
// CHECK: llvm.call @wrap_cumsum_static
// CHECK-NOT: @wrap_cumsum(
module {
  func.func @main_graph(%arg0: tensor<?xi32> {onnx.name = "x"}) -> (tensor<?xi32> {onnx.name = "output"}) {
    %axis = "onnx.Constant"() {value = dense<0> : tensor<i64>} : () -> tensor<i64>
    %0 = "onnx.CumSum"(%arg0, %axis) {onnx_node_name = "cumsum_node", exclusive = 0 : si64, reverse = 0 : si64} : (tensor<?xi32>, tensor<i64>) -> tensor<?xi32>
    "onnx.Return"(%0) : (tensor<?xi32>) -> ()
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}

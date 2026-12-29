// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s

module {
  func.func @main_graph(%arg0: tensor<3x4xf32>) -> tensor<3x4xf32> {
    return %arg0 : tensor<3x4xf32>
  }

  func.func @topk_axis1_static(
      %x: tensor<3x4xf32>, %k: tensor<i64>) -> (tensor<3x2xf32>, tensor<3x2xi64>) {
    %values, %indices = "onnx.TopK"(%x, %k) {
      axis = 1 : si64,
      largest = 1 : si64,
      sorted = 1 : si64
    } : (tensor<3x4xf32>, tensor<i64>) -> (tensor<3x2xf32>, tensor<3x2xi64>)
    return %values, %indices : tensor<3x2xf32>, tensor<3x2xi64>
  }

  // CHECK-LABEL: func.func @topk_axis1_static
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<3x4xf32>, %[[K:.*]]: tensor<i64>)
  // CHECK: tensor.empty() : tensor<3x2xf32>
  // CHECK: tensor.empty() : tensor<3x2xi64>
  // CHECK: hip.top_k(%[[CTX]]) ins(%[[X]], %[[K]] : tensor<3x4xf32>, tensor<i64>) outs({{.*}}, {{.*}} : tensor<3x2xf32>, tensor<3x2xi64>) {axis = 1 : i64} : tensor<3x2xf32>, tensor<3x2xi64>
  // CHECK-NOT: onnx.TopK

  func.func @topk_last_axis_f16(
      %x: tensor<2x5xf16>, %k: tensor<1xi64>) -> (tensor<2x3xf16>, tensor<2x3xi64>) {
    %values, %indices = "onnx.TopK"(%x, %k) {axis = -1 : si64}
        : (tensor<2x5xf16>, tensor<1xi64>) -> (tensor<2x3xf16>, tensor<2x3xi64>)
    return %values, %indices : tensor<2x3xf16>, tensor<2x3xi64>
  }

  // CHECK-LABEL: func.func @topk_last_axis_f16
  // CHECK: hip.top_k(%{{.*}}) ins({{.*}} : tensor<2x5xf16>, tensor<1xi64>) outs({{.*}}, {{.*}} : tensor<2x3xf16>, tensor<2x3xi64>) {axis = 1 : i64} : tensor<2x3xf16>, tensor<2x3xi64>

  func.func @topk_dynamic(
      %x: tensor<?x?xf32>, %k: tensor<1xi64>) -> (tensor<?x?xf32>, tensor<?x?xi64>) {
    %values, %indices = "onnx.TopK"(%x, %k) {axis = 1 : si64}
        : (tensor<?x?xf32>, tensor<1xi64>) -> (tensor<?x?xf32>, tensor<?x?xi64>)
    return %values, %indices : tensor<?x?xf32>, tensor<?x?xi64>
  }

  // CHECK-LABEL: func.func @topk_dynamic
  // CHECK-SAME: (%[[CTX3:.*]]: !hip.context, %[[X3:.*]]: tensor<?x?xf32>, %[[K3:.*]]: tensor<1xi64>)
  // CHECK: %[[C0:.*]] = arith.constant 0 : index
  // CHECK: %{{.*}} = tensor.dim %[[X3]], %[[C0]] : tensor<?x?xf32>
  // CHECK: hip.readback_scalar(%[[CTX3]], %{{.*}} : tensor<1xi64>) -> i64
  // CHECK: tensor.empty({{.*}}, {{.*}}) : tensor<?x?xf32>
  // CHECK: tensor.empty({{.*}}, {{.*}}) : tensor<?x?xi64>
  // CHECK: hip.top_k(%[[CTX3]]) ins(%[[X3]], %[[K3]] : tensor<?x?xf32>, tensor<1xi64>) outs({{.*}}, {{.*}} : tensor<?x?xf32>, tensor<?x?xi64>) {axis = 1 : i64} : tensor<?x?xf32>, tensor<?x?xi64>

  // largest/sorted arrive as si64 from the ONNX importer; 0 must reach hip.top_k.
  func.func @topk_smallest_unsorted(
      %x: tensor<3x8xf32>, %k: tensor<1xi64>) -> (tensor<3x3xf32>, tensor<3x3xi64>) {
    %values, %indices = "onnx.TopK"(%x, %k) {
      axis = 1 : si64,
      largest = 0 : si64,
      sorted = 0 : si64
    } : (tensor<3x8xf32>, tensor<1xi64>) -> (tensor<3x3xf32>, tensor<3x3xi64>)
    return %values, %indices : tensor<3x3xf32>, tensor<3x3xi64>
  }

  // CHECK-LABEL: func.func @topk_smallest_unsorted
  // CHECK: hip.top_k(%{{.*}}) ins({{.*}}) outs({{.*}}) {axis = 1 : i64, largest = false, sorted = false}

  // ---------------------------------------------------------------------
  // K inputs. A constant K reaches hip.top_k as `k_value`, so the runtime
  // launches without reading K back from the device (which synchronizes the
  // stream). Any other K leaves `k_value` off and the runtime reads it.
  // ---------------------------------------------------------------------

  // Rank-0 constant K, static result.
  func.func @topk_const_k_scalar(%x: tensor<3x8xf32>)
      -> (tensor<3x5xf32>, tensor<3x5xi64>) {
    %k = "onnx.Constant"() {value = dense<5> : tensor<i64>} : () -> tensor<i64>
    %values, %indices = "onnx.TopK"(%x, %k) {axis = 1 : si64}
        : (tensor<3x8xf32>, tensor<i64>) -> (tensor<3x5xf32>, tensor<3x5xi64>)
    return %values, %indices : tensor<3x5xf32>, tensor<3x5xi64>
  }

  // CHECK-LABEL: func.func @topk_const_k_scalar
  // CHECK: hip.top_k(%{{.*}}) ins({{.*}}) outs({{.*}}) {axis = 1 : i64, k_value = 5 : i64}
  // CHECK-NOT: hip.readback_scalar

  // 1-element constant K, the form ONNX exporters write.
  func.func @topk_const_k_vector(%x: tensor<2x5xf16>)
      -> (tensor<2x3xf16>, tensor<2x3xi64>) {
    %k = "onnx.Constant"() {value = dense<[3]> : tensor<1xi64>} : () -> tensor<1xi64>
    %values, %indices = "onnx.TopK"(%x, %k) {axis = -1 : si64}
        : (tensor<2x5xf16>, tensor<1xi64>) -> (tensor<2x3xf16>, tensor<2x3xi64>)
    return %values, %indices : tensor<2x3xf16>, tensor<2x3xi64>
  }

  // CHECK-LABEL: func.func @topk_const_k_vector
  // CHECK: hip.top_k(%{{.*}}) ins({{.*}}) outs({{.*}}) {axis = 1 : i64, k_value = 3 : i64}

  // Constant K with a dynamic result extent: the extent is built from the
  // constant, not read back, and K is still passed as a compile-time value.
  func.func @topk_const_k_dynamic_result(%x: tensor<?x?xf32>)
      -> (tensor<?x?xf32>, tensor<?x?xi64>) {
    %k = "onnx.Constant"() {value = dense<[4]> : tensor<1xi64>} : () -> tensor<1xi64>
    %values, %indices = "onnx.TopK"(%x, %k) {axis = 1 : si64}
        : (tensor<?x?xf32>, tensor<1xi64>) -> (tensor<?x?xf32>, tensor<?x?xi64>)
    return %values, %indices : tensor<?x?xf32>, tensor<?x?xi64>
  }

  // CHECK-LABEL: func.func @topk_const_k_dynamic_result
  // CHECK-NOT: hip.readback_scalar
  // CHECK: hip.top_k(%{{.*}}) ins({{.*}}) outs({{.*}}) {axis = 1 : i64, k_value = 4 : i64}

  // A constant written as arith.constant is a compile-time K too.
  func.func @topk_arith_const_k(%x: tensor<3x8xf32>)
      -> (tensor<3x2xf32>, tensor<3x2xi64>) {
    %k = arith.constant dense<2> : tensor<i64>
    %values, %indices = "onnx.TopK"(%x, %k) {axis = 1 : si64}
        : (tensor<3x8xf32>, tensor<i64>) -> (tensor<3x2xf32>, tensor<3x2xi64>)
    return %values, %indices : tensor<3x2xf32>, tensor<3x2xi64>
  }

  // CHECK-LABEL: func.func @topk_arith_const_k
  // CHECK: hip.top_k(%{{.*}}) ins({{.*}}) outs({{.*}}) {axis = 1 : i64, k_value = 2 : i64}

  // K equal to the axis size is an ordinary constant.
  func.func @topk_const_k_full_axis(%x: tensor<4x6xf32>)
      -> (tensor<4x6xf32>, tensor<4x6xi64>) {
    %k = "onnx.Constant"() {value = dense<6> : tensor<i64>} : () -> tensor<i64>
    %values, %indices = "onnx.TopK"(%x, %k) {axis = 1 : si64}
        : (tensor<4x6xf32>, tensor<i64>) -> (tensor<4x6xf32>, tensor<4x6xi64>)
    return %values, %indices : tensor<4x6xf32>, tensor<4x6xi64>
  }

  // CHECK-LABEL: func.func @topk_const_k_full_axis
  // CHECK: hip.top_k(%{{.*}}) ins({{.*}}) outs({{.*}}) {axis = 1 : i64, k_value = 6 : i64}

  // K is a function input with a dynamic length: nothing is known.
  func.func @topk_unknown_k_dynamic_length(%x: tensor<3x8xf32>, %k: tensor<?xi64>)
      -> (tensor<3x?xf32>, tensor<3x?xi64>) {
    %values, %indices = "onnx.TopK"(%x, %k) {axis = 1 : si64}
        : (tensor<3x8xf32>, tensor<?xi64>) -> (tensor<3x?xf32>, tensor<3x?xi64>)
    return %values, %indices : tensor<3x?xf32>, tensor<3x?xi64>
  }

  // CHECK-LABEL: func.func @topk_unknown_k_dynamic_length
  // CHECK: hip.top_k(%{{.*}}) ins({{.*}}) outs({{.*}}) {axis = 1 : i64} :

  // K is computed from a constant by another op: not a constant carrier, so
  // the runtime reads it.
  func.func @topk_unknown_k_computed(%x: tensor<3x8xf32>)
      -> (tensor<3x2xf32>, tensor<3x2xi64>) {
    %c = "onnx.Constant"() {value = dense<[-2]> : tensor<1xi64>} : () -> tensor<1xi64>
    %k = "onnx.Neg"(%c) : (tensor<1xi64>) -> tensor<1xi64>
    %values, %indices = "onnx.TopK"(%x, %k) {axis = 1 : si64}
        : (tensor<3x8xf32>, tensor<1xi64>) -> (tensor<3x2xf32>, tensor<3x2xi64>)
    return %values, %indices : tensor<3x2xf32>, tensor<3x2xi64>
  }

  // CHECK-LABEL: func.func @topk_unknown_k_computed
  // CHECK: hip.top_k(%{{.*}}) ins({{.*}}) outs({{.*}}) {axis = 1 : i64} :

  // A constant that disagrees with the static result extent is not trusted as
  // the compile-time K; the runtime reads whatever the tensor holds.
  func.func @topk_const_k_disagrees_with_result(%x: tensor<3x8xf32>)
      -> (tensor<3x2xf32>, tensor<3x2xi64>) {
    %k = "onnx.Constant"() {value = dense<5> : tensor<i64>} : () -> tensor<i64>
    %values, %indices = "onnx.TopK"(%x, %k) {axis = 1 : si64}
        : (tensor<3x8xf32>, tensor<i64>) -> (tensor<3x2xf32>, tensor<3x2xi64>)
    return %values, %indices : tensor<3x2xf32>, tensor<3x2xi64>
  }

  // CHECK-LABEL: func.func @topk_const_k_disagrees_with_result
  // CHECK: hip.top_k(%{{.*}}) ins({{.*}}) outs({{.*}}) {axis = 1 : i64} :

  // A negative constant is not a valid K and never becomes `k_value`.
  func.func @topk_const_k_negative(%x: tensor<?x?xf32>)
      -> (tensor<?x?xf32>, tensor<?x?xi64>) {
    %k = "onnx.Constant"() {value = dense<[-1]> : tensor<1xi64>} : () -> tensor<1xi64>
    %values, %indices = "onnx.TopK"(%x, %k) {axis = 1 : si64}
        : (tensor<?x?xf32>, tensor<1xi64>) -> (tensor<?x?xf32>, tensor<?x?xi64>)
    return %values, %indices : tensor<?x?xf32>, tensor<?x?xi64>
  }

  // CHECK-LABEL: func.func @topk_const_k_negative
  // CHECK: hip.top_k(%{{.*}}) ins({{.*}}) outs({{.*}}) {axis = 1 : i64} :
}

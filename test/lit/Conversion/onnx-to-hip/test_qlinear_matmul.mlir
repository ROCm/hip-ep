// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// onnx.QLinearMatMul -> hip.qlinear_matmul
//
// uint8 [1, K] times int8 [K, N], with scalar scales and zero points, and the
// same product when B's scale and zero point have one value per column. Rank
// other than 2, a B scale whose length is neither 1 nor N, a dynamic b, and
// dynamic scale shapes stay onnx.QLinearMatMul. A dynamic M or K on a converts,
// since the runtime reads it from the memref. A rank-1 tensor of one element is
// still per-tensor.
//
// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s

module {
  func.func @main_graph(%arg0: tensor<1xf32>) -> tensor<1xf32> {
    return %arg0 : tensor<1xf32>
  }

  // CHECK-LABEL: func.func @qlinear_matmul_row
  // CHECK: hip.qlinear_matmul
  // CHECK-SAME: tensor<1x4xui8>
  // CHECK-SAME: tensor<4x3xi8>
  // CHECK-SAME: tensor<1x3xui8>
  // CHECK-NOT: onnx.QLinearMatMul
  func.func @qlinear_matmul_row(
      %a: tensor<1x4xui8>, %as: tensor<f32>, %az: tensor<ui8>,
      %b: tensor<4x3xi8>, %bs: tensor<f32>, %bz: tensor<i8>,
      %ys: tensor<f32>, %yz: tensor<ui8>) -> tensor<1x3xui8> {
    %y = "onnx.QLinearMatMul"(%a, %as, %az, %b, %bs, %bz, %ys, %yz)
        : (tensor<1x4xui8>, tensor<f32>, tensor<ui8>, tensor<4x3xi8>,
           tensor<f32>, tensor<i8>, tensor<f32>, tensor<ui8>) -> tensor<1x3xui8>
    return %y : tensor<1x3xui8>
  }

  // CHECK-LABEL: func.func @qlinear_matmul_matrix
  // CHECK: hip.qlinear_matmul
  // CHECK-NOT: onnx.QLinearMatMul
  func.func @qlinear_matmul_matrix(
      %a: tensor<2x4xui8>, %as: tensor<f32>, %az: tensor<ui8>,
      %b: tensor<4x3xi8>, %bs: tensor<f32>, %bz: tensor<i8>,
      %ys: tensor<f32>, %yz: tensor<ui8>) -> tensor<2x3xui8> {
    %y = "onnx.QLinearMatMul"(%a, %as, %az, %b, %bs, %bz, %ys, %yz)
        : (tensor<2x4xui8>, tensor<f32>, tensor<ui8>, tensor<4x3xi8>,
           tensor<f32>, tensor<i8>, tensor<f32>, tensor<ui8>) -> tensor<2x3xui8>
    return %y : tensor<2x3xui8>
  }

  // CHECK-LABEL: func.func @qlinear_matmul_rank3_rejected
  // CHECK: onnx.QLinearMatMul
  // CHECK-NOT: hip.qlinear_matmul
  func.func @qlinear_matmul_rank3_rejected(
      %a: tensor<1x2x4xui8>, %as: tensor<f32>, %az: tensor<ui8>,
      %b: tensor<1x4x3xi8>, %bs: tensor<f32>, %bz: tensor<i8>,
      %ys: tensor<f32>, %yz: tensor<ui8>) -> tensor<1x2x3xui8> {
    %y = "onnx.QLinearMatMul"(%a, %as, %az, %b, %bs, %bz, %ys, %yz)
        : (tensor<1x2x4xui8>, tensor<f32>, tensor<ui8>, tensor<1x4x3xi8>,
           tensor<f32>, tensor<i8>, tensor<f32>, tensor<ui8>) -> tensor<1x2x3xui8>
    return %y : tensor<1x2x3xui8>
  }

  // CHECK-LABEL: func.func @qlinear_matmul_unit_scale
  // CHECK: hip.qlinear_matmul
  // CHECK-NOT: onnx.QLinearMatMul
  func.func @qlinear_matmul_unit_scale(
      %a: tensor<1x4xui8>, %as: tensor<1xf32>, %az: tensor<1xui8>,
      %b: tensor<4x3xi8>, %bs: tensor<1xf32>, %bz: tensor<1xi8>,
      %ys: tensor<1xf32>, %yz: tensor<1xui8>) -> tensor<1x3xui8> {
    %y = "onnx.QLinearMatMul"(%a, %as, %az, %b, %bs, %bz, %ys, %yz)
        : (tensor<1x4xui8>, tensor<1xf32>, tensor<1xui8>, tensor<4x3xi8>,
           tensor<1xf32>, tensor<1xi8>, tensor<1xf32>, tensor<1xui8>)
        -> tensor<1x3xui8>
    return %y : tensor<1x3xui8>
  }

  // CHECK-LABEL: func.func @qlinear_matmul_dynamic_scale_rejected
  // CHECK: onnx.QLinearMatMul
  // CHECK-NOT: hip.qlinear_matmul
  func.func @qlinear_matmul_dynamic_scale_rejected(
      %a: tensor<1x4xui8>, %as: tensor<?xf32>, %az: tensor<ui8>,
      %b: tensor<4x3xi8>, %bs: tensor<f32>, %bz: tensor<i8>,
      %ys: tensor<f32>, %yz: tensor<ui8>) -> tensor<1x3xui8> {
    %y = "onnx.QLinearMatMul"(%a, %as, %az, %b, %bs, %bz, %ys, %yz)
        : (tensor<1x4xui8>, tensor<?xf32>, tensor<ui8>, tensor<4x3xi8>,
           tensor<f32>, tensor<i8>, tensor<f32>, tensor<ui8>) -> tensor<1x3xui8>
    return %y : tensor<1x3xui8>
  }

  // CHECK-LABEL: func.func @qlinear_matmul_per_column
  // CHECK: hip.qlinear_matmul
  // CHECK-SAME: tensor<3xf32>
  // CHECK-SAME: tensor<3xi8>
  // CHECK-NOT: onnx.QLinearMatMul
  func.func @qlinear_matmul_per_column(
      %a: tensor<1x4xui8>, %as: tensor<f32>, %az: tensor<ui8>,
      %b: tensor<4x3xi8>, %bs: tensor<3xf32>, %bz: tensor<3xi8>,
      %ys: tensor<f32>, %yz: tensor<ui8>) -> tensor<1x3xui8> {
    %y = "onnx.QLinearMatMul"(%a, %as, %az, %b, %bs, %bz, %ys, %yz)
        : (tensor<1x4xui8>, tensor<f32>, tensor<ui8>, tensor<4x3xi8>,
           tensor<3xf32>, tensor<3xi8>, tensor<f32>, tensor<ui8>) -> tensor<1x3xui8>
    return %y : tensor<1x3xui8>
  }

  // CHECK-LABEL: func.func @qlinear_matmul_b_scale_length_rejected
  // CHECK: onnx.QLinearMatMul
  // CHECK-NOT: hip.qlinear_matmul
  func.func @qlinear_matmul_b_scale_length_rejected(
      %a: tensor<1x4xui8>, %as: tensor<f32>, %az: tensor<ui8>,
      %b: tensor<4x3xi8>, %bs: tensor<2xf32>, %bz: tensor<i8>,
      %ys: tensor<f32>, %yz: tensor<ui8>) -> tensor<1x3xui8> {
    %y = "onnx.QLinearMatMul"(%a, %as, %az, %b, %bs, %bz, %ys, %yz)
        : (tensor<1x4xui8>, tensor<f32>, tensor<ui8>, tensor<4x3xi8>,
           tensor<2xf32>, tensor<i8>, tensor<f32>, tensor<ui8>) -> tensor<1x3xui8>
    return %y : tensor<1x3xui8>
  }

  // A dynamic M, the rows of a and of the output, converts: the runtime reads
  // it from the memref. This is the box-head shape a detector produces.
  // CHECK-LABEL: func.func @qlinear_matmul_dynamic_m
  // CHECK: hip.qlinear_matmul
  // CHECK-SAME: tensor<?x4xui8>
  // CHECK-SAME: tensor<?x3xui8>
  // CHECK-NOT: onnx.QLinearMatMul
  func.func @qlinear_matmul_dynamic_m(
      %a: tensor<?x4xui8>, %as: tensor<f32>, %az: tensor<ui8>,
      %b: tensor<4x3xi8>, %bs: tensor<f32>, %bz: tensor<i8>,
      %ys: tensor<f32>, %yz: tensor<ui8>) -> tensor<?x3xui8> {
    %y = "onnx.QLinearMatMul"(%a, %as, %az, %b, %bs, %bz, %ys, %yz)
        : (tensor<?x4xui8>, tensor<f32>, tensor<ui8>, tensor<4x3xi8>,
           tensor<f32>, tensor<i8>, tensor<f32>, tensor<ui8>) -> tensor<?x3xui8>
    return %y : tensor<?x3xui8>
  }

  // A dynamic K on a alone also converts, since b's rows give K statically.
  // CHECK-LABEL: func.func @qlinear_matmul_dynamic_k
  // CHECK: hip.qlinear_matmul
  // CHECK-NOT: onnx.QLinearMatMul
  func.func @qlinear_matmul_dynamic_k(
      %a: tensor<?x?xui8>, %as: tensor<f32>, %az: tensor<ui8>,
      %b: tensor<4x3xi8>, %bs: tensor<f32>, %bz: tensor<i8>,
      %ys: tensor<f32>, %yz: tensor<ui8>) -> tensor<?x3xui8> {
    %y = "onnx.QLinearMatMul"(%a, %as, %az, %b, %bs, %bz, %ys, %yz)
        : (tensor<?x?xui8>, tensor<f32>, tensor<ui8>, tensor<4x3xi8>,
           tensor<f32>, tensor<i8>, tensor<f32>, tensor<ui8>) -> tensor<?x3xui8>
    return %y : tensor<?x3xui8>
  }

  // A dynamic b stays onnx.QLinearMatMul: its shape sets N and K.
  // CHECK-LABEL: func.func @qlinear_matmul_dynamic_b_rejected
  // CHECK: onnx.QLinearMatMul
  // CHECK-NOT: hip.qlinear_matmul
  func.func @qlinear_matmul_dynamic_b_rejected(
      %a: tensor<1x4xui8>, %as: tensor<f32>, %az: tensor<ui8>,
      %b: tensor<?x3xi8>, %bs: tensor<f32>, %bz: tensor<i8>,
      %ys: tensor<f32>, %yz: tensor<ui8>) -> tensor<1x3xui8> {
    %y = "onnx.QLinearMatMul"(%a, %as, %az, %b, %bs, %bz, %ys, %yz)
        : (tensor<1x4xui8>, tensor<f32>, tensor<ui8>, tensor<?x3xi8>,
           tensor<f32>, tensor<i8>, tensor<f32>, tensor<ui8>) -> tensor<1x3xui8>
    return %y : tensor<1x3xui8>
  }

  // A static output M with a dynamic a M stays onnx.QLinearMatMul: the init
  // buffer takes M from a, so the two could not agree at run time.
  // CHECK-LABEL: func.func @qlinear_matmul_dynamic_a_static_result_rejected
  // CHECK: onnx.QLinearMatMul
  // CHECK-NOT: hip.qlinear_matmul
  func.func @qlinear_matmul_dynamic_a_static_result_rejected(
      %a: tensor<?x4xui8>, %as: tensor<f32>, %az: tensor<ui8>,
      %b: tensor<4x3xi8>, %bs: tensor<f32>, %bz: tensor<i8>,
      %ys: tensor<f32>, %yz: tensor<ui8>) -> tensor<2x3xui8> {
    %y = "onnx.QLinearMatMul"(%a, %as, %az, %b, %bs, %bz, %ys, %yz)
        : (tensor<?x4xui8>, tensor<f32>, tensor<ui8>, tensor<4x3xi8>,
           tensor<f32>, tensor<i8>, tensor<f32>, tensor<ui8>) -> tensor<2x3xui8>
    return %y : tensor<2x3xui8>
  }
}

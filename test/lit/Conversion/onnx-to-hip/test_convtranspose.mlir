// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify ONNX ConvTranspose is correctly lowered to hip.conv_transpose in
// tensor-first mode.
//
// Test cases:
// 1. convtranspose_basic   — standard deconv with bias (3x3 kernel, stride 1)
// 2. convtranspose_stride2 — strided deconv (stride 2)
// 3. convtranspose_dynamic — dynamic batch dim (tensor.dim + tensor.empty)
// 4. convtranspose_output_shape_* — pads derived from output_shape: an even
//    total split evenly, an odd total with the extra row at the head, and
//    with auto_pad = SAME_UPPER at the tail; a pads attribute set alongside
//    is replaced, one spatial dim, and an output_shape that also lists N and
//    C reads its trailing entries
// 5. Declined, the onnx.ConvTranspose stays: an input rank that differs from
//    the weight rank, and output_shape with a dynamic input spatial extent
//
// Cases 1-4 assert:
// - context argument prepended
// - tensor.empty() for output init (no hip.alloc)
// - all ConvTranspose attributes forwarded (kernel_shape, strides, pads,
//   dilations, output_padding, group)
// ============================================================================

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-onnx-to-hip | FileCheck %s

module {
  // Dummy entry point required by generateModuleMetadata.
  func.func @main_graph(%arg0: tensor<1x1x3x3xf32>) -> tensor<1x1x3x3xf32> {
    return %arg0 : tensor<1x1x3x3xf32>
  }

  // --------------------------------------------------------------------------
  // 1. Basic transposed conv with bias
  // --------------------------------------------------------------------------
  func.func @convtranspose_basic(%input: tensor<1x1x3x3xf32>, %weights: tensor<1x2x3x3xf32>, %bias: tensor<2xf32>) -> tensor<1x2x5x5xf32> {
    %output = "onnx.ConvTranspose"(%input, %weights, %bias) {
      kernel_shape = [3, 3],
      strides = [1, 1],
      pads = [0, 0, 0, 0],
      dilations = [1, 1],
      output_padding = [0, 0],
      group = 1 : i64
    } : (tensor<1x1x3x3xf32>, tensor<1x2x3x3xf32>, tensor<2xf32>) -> tensor<1x2x5x5xf32>
    return %output : tensor<1x2x5x5xf32>
  }

  // CHECK-LABEL: func.func @convtranspose_basic
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[IN:.*]]: tensor<1x1x3x3xf32>, %[[W:.*]]: tensor<1x2x3x3xf32>, %[[B:.*]]: tensor<2xf32>) -> tensor<1x2x5x5xf32>
  // CHECK-NOT: onnx.ConvTranspose
  // CHECK: tensor.empty() : tensor<1x2x5x5xf32>
  // CHECK: hip.conv_transpose(%[[CTX]]) ins(%[[IN]], %[[W]], %[[B]] : tensor<1x1x3x3xf32>, tensor<1x2x3x3xf32>, tensor<2xf32>) outs({{.*}} : tensor<1x2x5x5xf32>) {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], output_padding = [0, 0], pads = [0, 0, 0, 0], strides = [1, 1]}
  // CHECK-NOT: hip.alloc

  // --------------------------------------------------------------------------
  // 2. Strided transposed conv (stride=2)
  // --------------------------------------------------------------------------
  func.func @convtranspose_stride2(%input: tensor<1x1x3x3xf32>, %weights: tensor<1x2x3x3xf32>, %bias: tensor<2xf32>) -> tensor<1x2x7x7xf32> {
    %output = "onnx.ConvTranspose"(%input, %weights, %bias) {
      kernel_shape = [3, 3],
      strides = [2, 2],
      pads = [0, 0, 0, 0],
      dilations = [1, 1],
      output_padding = [0, 0],
      group = 1 : i64
    } : (tensor<1x1x3x3xf32>, tensor<1x2x3x3xf32>, tensor<2xf32>) -> tensor<1x2x7x7xf32>
    return %output : tensor<1x2x7x7xf32>
  }

  // CHECK-LABEL: func.func @convtranspose_stride2
  // CHECK-SAME: !hip.context
  // CHECK-NOT: onnx.ConvTranspose
  // CHECK: tensor.empty() : tensor<1x2x7x7xf32>
  // CHECK: hip.conv_transpose({{.*}}) ins({{.*}}) outs({{.*}}) {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], output_padding = [0, 0], pads = [0, 0, 0, 0], strides = [2, 2]}
  // CHECK-NOT: hip.alloc

  // --------------------------------------------------------------------------
  // 3. Dynamic batch dim — output init uses tensor.dim + tensor.empty(%dim)
  // --------------------------------------------------------------------------
  func.func @convtranspose_dynamic(%input: tensor<?x1x3x3xf32>, %weights: tensor<1x2x3x3xf32>) -> tensor<?x2x5x5xf32> {
    %output = "onnx.ConvTranspose"(%input, %weights) {
      kernel_shape = [3, 3],
      strides = [1, 1],
      pads = [0, 0, 0, 0],
      dilations = [1, 1],
      output_padding = [0, 0],
      group = 1 : i64
    } : (tensor<?x1x3x3xf32>, tensor<1x2x3x3xf32>) -> tensor<?x2x5x5xf32>
    return %output : tensor<?x2x5x5xf32>
  }

  // CHECK-LABEL: func.func @convtranspose_dynamic
  // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[IN:.*]]: tensor<?x1x3x3xf32>, %[[W:.*]]: tensor<1x2x3x3xf32>)
  // CHECK-NOT: onnx.ConvTranspose
  // CHECK-DAG: %[[C0:.*]] = arith.constant 0 : index
  // CHECK: %[[DIM0:.*]] = tensor.dim %[[IN]], %[[C0]] : tensor<?x1x3x3xf32>
  // CHECK: %[[INIT:.*]] = tensor.empty(%[[DIM0]]) : tensor<?x2x5x5xf32>
  // CHECK: hip.conv_transpose(%[[CTX]]) ins(%[[IN]], %[[W]] : tensor<?x1x3x3xf32>, tensor<1x2x3x3xf32>) outs(%[[INIT]] : tensor<?x2x5x5xf32>)
  // CHECK-NOT: hip.alloc

  // --------------------------------------------------------------------------
  // 4. output_shape without pads: the full result is 2 * (3 - 1) + k, and the
  //    pads trim it to output_shape.
  // --------------------------------------------------------------------------
  // k4: full 8, output 6, total 2 -> [1, 1].
  func.func @convtranspose_output_shape_even(%input: tensor<1x1x3x3xf32>, %weights: tensor<1x2x4x4xf32>) -> tensor<1x2x6x6xf32> {
    %output = "onnx.ConvTranspose"(%input, %weights) {
      kernel_shape = [4, 4],
      strides = [2, 2],
      output_shape = [6, 6]
    } : (tensor<1x1x3x3xf32>, tensor<1x2x4x4xf32>) -> tensor<1x2x6x6xf32>
    return %output : tensor<1x2x6x6xf32>
  }

  // CHECK-LABEL: func.func @convtranspose_output_shape_even
  // CHECK: hip.conv_transpose({{.*}}) ins({{.*}}) outs({{.*}}) {dilations = [1, 1], group = 1 : i64, kernel_shape = [4, 4], output_padding = [0, 0], pads = [1, 1, 1, 1], strides = [2, 2]}

  // k3: full 7, output 6, total 1 -> head 1, tail 0.
  func.func @convtranspose_output_shape_odd(%input: tensor<1x1x3x3xf32>, %weights: tensor<1x2x3x3xf32>) -> tensor<1x2x6x6xf32> {
    %output = "onnx.ConvTranspose"(%input, %weights) {
      kernel_shape = [3, 3],
      strides = [2, 2],
      output_shape = [6, 6]
    } : (tensor<1x1x3x3xf32>, tensor<1x2x3x3xf32>) -> tensor<1x2x6x6xf32>
    return %output : tensor<1x2x6x6xf32>
  }

  // CHECK-LABEL: func.func @convtranspose_output_shape_odd
  // CHECK: hip.conv_transpose({{.*}}) ins({{.*}}) outs({{.*}}) {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], output_padding = [0, 0], pads = [1, 1, 0, 0], strides = [2, 2]}

  // SAME_UPPER puts the odd row at the tail: head 0, tail 1.
  func.func @convtranspose_output_shape_same_upper(%input: tensor<1x1x3x3xf32>, %weights: tensor<1x2x3x3xf32>) -> tensor<1x2x6x6xf32> {
    %output = "onnx.ConvTranspose"(%input, %weights) {
      auto_pad = "SAME_UPPER",
      kernel_shape = [3, 3],
      strides = [2, 2],
      output_shape = [6, 6]
    } : (tensor<1x1x3x3xf32>, tensor<1x2x3x3xf32>) -> tensor<1x2x6x6xf32>
    return %output : tensor<1x2x6x6xf32>
  }

  // CHECK-LABEL: func.func @convtranspose_output_shape_same_upper
  // CHECK: hip.conv_transpose({{.*}}) ins({{.*}}) outs({{.*}}) {dilations = [1, 1], group = 1 : i64, kernel_shape = [3, 3], output_padding = [0, 0], pads = [0, 0, 1, 1], strides = [2, 2]}

  // output_shape takes priority over a pads attribute: [0, 0, 0, 0] becomes
  // the derived [1, 1, 1, 1].
  func.func @convtranspose_output_shape_overrides_pads(%input: tensor<1x1x3x3xf32>, %weights: tensor<1x2x4x4xf32>) -> tensor<1x2x6x6xf32> {
    %output = "onnx.ConvTranspose"(%input, %weights) {
      kernel_shape = [4, 4],
      strides = [2, 2],
      pads = [0, 0, 0, 0],
      output_shape = [6, 6]
    } : (tensor<1x1x3x3xf32>, tensor<1x2x4x4xf32>) -> tensor<1x2x6x6xf32>
    return %output : tensor<1x2x6x6xf32>
  }

  // CHECK-LABEL: func.func @convtranspose_output_shape_overrides_pads
  // CHECK: hip.conv_transpose({{.*}}) ins({{.*}}) outs({{.*}}) {dilations = [1, 1], group = 1 : i64, kernel_shape = [4, 4], output_padding = [0, 0], pads = [1, 1, 1, 1], strides = [2, 2]}

  // One spatial dim: full 2 * (3 - 1) + 4 = 8, output 6, total 2 -> [1, 1].
  func.func @convtranspose_output_shape_1d(%input: tensor<1x1x3xf32>, %weights: tensor<1x2x4xf32>) -> tensor<1x2x6xf32> {
    %output = "onnx.ConvTranspose"(%input, %weights) {
      kernel_shape = [4],
      strides = [2],
      output_shape = [6]
    } : (tensor<1x1x3xf32>, tensor<1x2x4xf32>) -> tensor<1x2x6xf32>
    return %output : tensor<1x2x6xf32>
  }

  // CHECK-LABEL: func.func @convtranspose_output_shape_1d
  // CHECK: hip.conv_transpose({{.*}}) ins({{.*}}) outs({{.*}}) {dilations = [1], group = 1 : i64, kernel_shape = [4], output_padding = [0], pads = [1, 1], strides = [2]}

  // An output_shape of N, C, H, W gives the same pads as its H, W.
  func.func @convtranspose_output_shape_nchw(%input: tensor<1x1x3x3xf32>, %weights: tensor<1x2x4x4xf32>) -> tensor<1x2x6x6xf32> {
    %output = "onnx.ConvTranspose"(%input, %weights) {
      kernel_shape = [4, 4],
      strides = [2, 2],
      output_shape = [1, 2, 6, 6]
    } : (tensor<1x1x3x3xf32>, tensor<1x2x4x4xf32>) -> tensor<1x2x6x6xf32>
    return %output : tensor<1x2x6x6xf32>
  }

  // CHECK-LABEL: func.func @convtranspose_output_shape_nchw
  // CHECK: hip.conv_transpose({{.*}}) ins({{.*}}) outs({{.*}}) {dilations = [1, 1], group = 1 : i64, kernel_shape = [4, 4], output_padding = [0, 0], pads = [1, 1, 1, 1], strides = [2, 2]}

  // --------------------------------------------------------------------------
  // 5. Declined. A dynamic input extent cannot give the pads statically.
  // --------------------------------------------------------------------------
  func.func @convtranspose_output_shape_dynamic_input(%input: tensor<1x1x?x?xf32>, %weights: tensor<1x2x4x4xf32>) -> tensor<1x2x6x6xf32> {
    %output = "onnx.ConvTranspose"(%input, %weights) {
      kernel_shape = [4, 4],
      strides = [2, 2],
      output_shape = [6, 6]
    } : (tensor<1x1x?x?xf32>, tensor<1x2x4x4xf32>) -> tensor<1x2x6x6xf32>
    return %output : tensor<1x2x6x6xf32>
  }

  // CHECK-LABEL: func.func @convtranspose_output_shape_dynamic_input
  // CHECK: onnx.ConvTranspose
  // CHECK-NOT: hip.conv_transpose
  // CHECK: return

  // Rank-3 input with rank-4 weights: the weights give two spatial dims,
  // which the input does not have.
  func.func @convtranspose_rank_mismatch(%input: tensor<1x1x3xf32>, %weights: tensor<1x2x3x3xf32>) -> tensor<1x2x6x6xf32> {
    %output = "onnx.ConvTranspose"(%input, %weights) {
      kernel_shape = [3, 3],
      strides = [2, 2],
      output_shape = [6, 6]
    } : (tensor<1x1x3xf32>, tensor<1x2x3x3xf32>) -> tensor<1x2x6x6xf32>
    return %output : tensor<1x2x6x6xf32>
  }

  // CHECK-LABEL: func.func @convtranspose_rank_mismatch
  // CHECK: onnx.ConvTranspose
  // CHECK-NOT: hip.conv_transpose
}

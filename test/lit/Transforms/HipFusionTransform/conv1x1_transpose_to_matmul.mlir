// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// A 1x1 conv read through a transpose to channels-last becomes one batched
// hip.matmul that reads both operands transposed and adds the conv's bias in
// its epilogue. The transpose and the conv are both gone.
//
// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// CHECK-LABEL: func.func @conv1x1_to_channels_last
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x8x4x4xf16>, %[[W:.*]]: tensor<6x8x1x1xf16>, %[[B:.*]]: tensor<6xf16>)
// CHECK-NOT:     hip.conv
// CHECK-DAG:     %[[XS:.*]] = tensor.collapse_shape %[[X]] {{\[}}[0], [1], [2, 3]] : tensor<2x8x4x4xf16> into tensor<2x8x16xf16>
// CHECK-DAG:     %[[WF:.*]] = tensor.collapse_shape %[[W]] {{\[}}[0], [1, 2, 3]] : tensor<6x8x1x1xf16> into tensor<6x8xf16>
// CHECK:         %[[MM:.*]] = hip.matmul(%[[CTX]]) ins(%[[XS]], %[[WF]], %[[B]] : tensor<2x8x16xf16>, tensor<6x8xf16>, tensor<6xf16>) outs(%{{.*}} : tensor<2x16x6xf16>) {transA = 1 : i64, transB = 1 : i64} : tensor<2x16x6xf16>
// CHECK:         %[[Y:.*]] = tensor.expand_shape %[[MM]] {{\[}}[0], [1, 2], [3]] output_shape [2, 4, 4, 6] : tensor<2x16x6xf16> into tensor<2x4x4x6xf16>
// CHECK-NOT:     hip.transpose
// CHECK:         return %[[Y]]
func.func @conv1x1_to_channels_last(%ctx: !hip.context,
                                    %x: tensor<2x8x4x4xf16>,
                                    %w: tensor<6x8x1x1xf16>,
                                    %b: tensor<6xf16>) -> tensor<2x4x4x6xf16> {
  %e0 = tensor.empty() : tensor<2x6x4x4xf16>
  %y = hip.conv(%ctx) ins(%x, %w, %b : tensor<2x8x4x4xf16>, tensor<6x8x1x1xf16>, tensor<6xf16>)
      outs(%e0 : tensor<2x6x4x4xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<2x6x4x4xf16>
  %e1 = tensor.empty() : tensor<2x4x4x6xf16>
  %t = hip.transpose(%ctx) ins(%y : tensor<2x6x4x4xf16>)
      outs(%e1 : tensor<2x4x4x6xf16>) {perm = [0, 2, 3, 1]} : tensor<2x4x4x6xf16>
  return %t : tensor<2x4x4x6xf16>
}

// -----

// A dynamic batch is read off the input once and restated on the matmul init
// and the output reshape. Without a bias the matmul has two inputs.
// CHECK-LABEL: func.func @dynamic_batch_no_bias
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<?x8x4x4xf32>, %[[W:.*]]: tensor<6x8x1x1xf32>)
// CHECK:         %[[D:.*]] = tensor.dim %[[X]], %{{.*}} : tensor<?x8x4x4xf32>
// CHECK:         %[[MM:.*]] = hip.matmul(%[[CTX]]) ins(%{{.*}}, %{{.*}} : tensor<?x8x16xf32>, tensor<6x8xf32>) outs(%{{.*}} : tensor<?x16x6xf32>) {transA = 1 : i64, transB = 1 : i64} : tensor<?x16x6xf32>
// CHECK:         tensor.expand_shape %[[MM]] {{\[}}[0], [1, 2], [3]] output_shape [%[[D]], 4, 4, 6] : tensor<?x16x6xf32> into tensor<?x4x4x6xf32>
// CHECK-NOT:     hip.transpose
func.func @dynamic_batch_no_bias(%ctx: !hip.context,
                                 %x: tensor<?x8x4x4xf32>,
                                 %w: tensor<6x8x1x1xf32>) -> tensor<?x4x4x6xf32> {
  %c0 = arith.constant 0 : index
  %n = tensor.dim %x, %c0 : tensor<?x8x4x4xf32>
  %e0 = tensor.empty(%n) : tensor<?x6x4x4xf32>
  %y = hip.conv(%ctx) ins(%x, %w : tensor<?x8x4x4xf32>, tensor<6x8x1x1xf32>)
      outs(%e0 : tensor<?x6x4x4xf32>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<?x6x4x4xf32>
  %e1 = tensor.empty(%n) : tensor<?x4x4x6xf32>
  %t = hip.transpose(%ctx) ins(%y : tensor<?x6x4x4xf32>)
      outs(%e1 : tensor<?x4x4x6xf32>) {perm = [0, 2, 3, 1]} : tensor<?x4x4x6xf32>
  return %t : tensor<?x4x4x6xf32>
}

// -----

// One spatial axis needs no flattening: the input feeds the matmul as is and
// the matmul result is already the transpose's.
// CHECK-LABEL: func.func @conv1d
// CHECK-SAME:    (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x8x5xf16>, %[[W:.*]]: tensor<6x8x1xf16>, %[[B:.*]]: tensor<6xf16>)
// CHECK:         %[[WF:.*]] = tensor.collapse_shape %[[W]] {{\[}}[0], [1, 2]] : tensor<6x8x1xf16> into tensor<6x8xf16>
// CHECK:         %[[MM:.*]] = hip.matmul(%[[CTX]]) ins(%[[X]], %[[WF]], %[[B]] : tensor<2x8x5xf16>, tensor<6x8xf16>, tensor<6xf16>) outs(%{{.*}} : tensor<2x5x6xf16>) {transA = 1 : i64, transB = 1 : i64} : tensor<2x5x6xf16>
// CHECK-NOT:     tensor.expand_shape
// CHECK:         return %[[MM]]
func.func @conv1d(%ctx: !hip.context, %x: tensor<2x8x5xf16>,
                  %w: tensor<6x8x1xf16>, %b: tensor<6xf16>) -> tensor<2x5x6xf16> {
  %e0 = tensor.empty() : tensor<2x6x5xf16>
  %y = hip.conv(%ctx) ins(%x, %w, %b : tensor<2x8x5xf16>, tensor<6x8x1xf16>, tensor<6xf16>)
      outs(%e0 : tensor<2x6x5xf16>)
      {kernel_shape = [1], strides = [1], pads = [0, 0], dilations = [1],
       group = 1 : i64} : tensor<2x6x5xf16>
  %e1 = tensor.empty() : tensor<2x5x6xf16>
  %t = hip.transpose(%ctx) ins(%y : tensor<2x6x5xf16>)
      outs(%e1 : tensor<2x5x6xf16>) {perm = [0, 2, 1]} : tensor<2x5x6xf16>
  return %t : tensor<2x5x6xf16>
}

// -----

// A 3x3 kernel mixes neighbouring positions, so it is not a GEMM over C.
// CHECK-LABEL: func.func @kernel_3x3_stays
// CHECK:         hip.conv
// CHECK:         hip.transpose
// CHECK-NOT:     hip.matmul
func.func @kernel_3x3_stays(%ctx: !hip.context, %x: tensor<2x8x4x4xf16>,
                            %w: tensor<6x8x3x3xf16>) -> tensor<2x4x4x6xf16> {
  %e0 = tensor.empty() : tensor<2x6x4x4xf16>
  %y = hip.conv(%ctx) ins(%x, %w : tensor<2x8x4x4xf16>, tensor<6x8x3x3xf16>)
      outs(%e0 : tensor<2x6x4x4xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<2x6x4x4xf16>
  %e1 = tensor.empty() : tensor<2x4x4x6xf16>
  %t = hip.transpose(%ctx) ins(%y : tensor<2x6x4x4xf16>)
      outs(%e1 : tensor<2x4x4x6xf16>) {perm = [0, 2, 3, 1]} : tensor<2x4x4x6xf16>
  return %t : tensor<2x4x4x6xf16>
}

// -----

// The conv's channels-first result has a second reader, which would keep the
// conv alive next to the matmul.
// CHECK-LABEL: func.func @conv_with_other_reader_stays
// CHECK:         hip.conv
// CHECK:         hip.transpose
// CHECK-NOT:     hip.matmul
func.func @conv_with_other_reader_stays(%ctx: !hip.context,
                                        %x: tensor<2x8x4x4xf16>,
                                        %w: tensor<6x8x1x1xf16>)
    -> (tensor<2x4x4x6xf16>, tensor<2x6x4x4xf16>) {
  %e0 = tensor.empty() : tensor<2x6x4x4xf16>
  %y = hip.conv(%ctx) ins(%x, %w : tensor<2x8x4x4xf16>, tensor<6x8x1x1xf16>)
      outs(%e0 : tensor<2x6x4x4xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<2x6x4x4xf16>
  %e1 = tensor.empty() : tensor<2x4x4x6xf16>
  %t = hip.transpose(%ctx) ins(%y : tensor<2x6x4x4xf16>)
      outs(%e1 : tensor<2x4x4x6xf16>) {perm = [0, 2, 3, 1]} : tensor<2x4x4x6xf16>
  return %t, %y : tensor<2x4x4x6xf16>, tensor<2x6x4x4xf16>
}

// -----

// Only the move of the channel axis to the end matches the matmul's output.
// CHECK-LABEL: func.func @other_permutation_stays
// CHECK:         hip.conv
// CHECK:         hip.transpose
// CHECK-NOT:     hip.matmul
func.func @other_permutation_stays(%ctx: !hip.context, %x: tensor<2x8x4x5xf16>,
                                   %w: tensor<6x8x1x1xf16>) -> tensor<2x6x5x4xf16> {
  %e0 = tensor.empty() : tensor<2x6x4x5xf16>
  %y = hip.conv(%ctx) ins(%x, %w : tensor<2x8x4x5xf16>, tensor<6x8x1x1xf16>)
      outs(%e0 : tensor<2x6x4x5xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<2x6x4x5xf16>
  %e1 = tensor.empty() : tensor<2x6x5x4xf16>
  %t = hip.transpose(%ctx) ins(%y : tensor<2x6x4x5xf16>)
      outs(%e1 : tensor<2x6x5x4xf16>) {perm = [0, 1, 3, 2]} : tensor<2x6x5x4xf16>
  return %t : tensor<2x6x5x4xf16>
}

// -----

// hip.matmul reads 2-byte elements as f16, so a bf16 conv keeps its own path.
// CHECK-LABEL: func.func @bf16_stays
// CHECK:         hip.conv
// CHECK:         hip.transpose
// CHECK-NOT:     hip.matmul
func.func @bf16_stays(%ctx: !hip.context, %x: tensor<2x8x4x4xbf16>,
                      %w: tensor<6x8x1x1xbf16>) -> tensor<2x4x4x6xbf16> {
  %e0 = tensor.empty() : tensor<2x6x4x4xbf16>
  %y = hip.conv(%ctx) ins(%x, %w : tensor<2x8x4x4xbf16>, tensor<6x8x1x1xbf16>)
      outs(%e0 : tensor<2x6x4x4xbf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<2x6x4x4xbf16>
  %e1 = tensor.empty() : tensor<2x4x4x6xbf16>
  %t = hip.transpose(%ctx) ins(%y : tensor<2x6x4x4xbf16>)
      outs(%e1 : tensor<2x4x4x6xbf16>) {perm = [0, 2, 3, 1]} : tensor<2x4x4x6xbf16>
  return %t : tensor<2x4x4x6xbf16>
}

// -----

// A strided 1x1 conv subsamples its input, which a reshape cannot express.
// CHECK-LABEL: func.func @strided_stays
// CHECK:         hip.conv
// CHECK:         hip.transpose
// CHECK-NOT:     hip.matmul
func.func @strided_stays(%ctx: !hip.context, %x: tensor<2x8x4x4xf16>,
                         %w: tensor<6x8x1x1xf16>) -> tensor<2x2x2x6xf16> {
  %e0 = tensor.empty() : tensor<2x6x2x2xf16>
  %y = hip.conv(%ctx) ins(%x, %w : tensor<2x8x4x4xf16>, tensor<6x8x1x1xf16>)
      outs(%e0 : tensor<2x6x2x2xf16>)
      {kernel_shape = [1, 1], strides = [2, 2], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<2x6x2x2xf16>
  %e1 = tensor.empty() : tensor<2x2x2x6xf16>
  %t = hip.transpose(%ctx) ins(%y : tensor<2x6x2x2xf16>)
      outs(%e1 : tensor<2x2x2x6xf16>) {perm = [0, 2, 3, 1]} : tensor<2x2x2x6xf16>
  return %t : tensor<2x2x2x6xf16>
}

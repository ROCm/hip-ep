// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// Overlapping windows along each row (llama.cpp keeping a convolution's
// state after each of a step's last tokens): GGML [3, 2, C, 1] whose
// columns and windows both step by an element, from column 1 - window w
// is columns 1 + w to 3 + w. Each of the three columns of the windows is a
// slice of the rows; the slices stacked.

#rows = #ggml.layout<ne = [6, 2, 1, 1], nb = [4, 24, 48, 48], offset = 0>
#windows = #ggml.layout<ne = [3, 2, 2, 1], nb = [4, 4, 24, 48], offset = 4>

// CHECK-LABEL: func.func @windows(
// CHECK-COUNT-3: tensor.extract_slice %{{.*}}[0, 0, 0, %{{.*}}] [1, 1, 2, 2] [1, 1, 1, 1]
// CHECK: tensor.concat dim(3)
// CHECK-SAME: -> tensor<1x2x2x3xf32>
// CHECK-NOT: ggml.
func.func @windows(%x: tensor<1x1x2x6xf32, #rows>) -> tensor<1x2x2x3xf32, #windows> {
  %w = ggml.view %x : (tensor<1x1x2x6xf32, #rows>) -> tensor<1x2x2x3xf32, #windows>
  return %w : tensor<1x2x2x3xf32, #windows>
}

// -----

// A dense run of a dense input, read as other extents than any of the
// input's (the states a gated delta rule packs after its attention rows,
// read as heads): the elements from its offset on.

#packed = #ggml.layout<ne = [8, 4, 1, 1], nb = [4, 32, 128, 128], offset = 0>
#heads = #ggml.layout<ne = [4, 4, 1, 1], nb = [4, 16, 64, 64], offset = 32>

// CHECK-LABEL: func.func @range(
// CHECK: tensor.collapse_shape
// CHECK-SAME: into tensor<32xf32>
// CHECK: tensor.extract_slice %{{.*}}[8] [16] [1] : tensor<32xf32> to tensor<16xf32>
// CHECK: tensor.expand_shape
// CHECK-SAME: into tensor<1x1x4x4xf32>
func.func @range(%x: tensor<1x1x4x8xf32, #packed>) -> tensor<1x1x4x4xf32, #heads> {
  %h = ggml.view %x : (tensor<1x1x4x8xf32, #packed>) -> tensor<1x1x4x4xf32, #heads>
  return %h : tensor<1x1x4x4xf32, #heads>
}

// -----

// The last three of T + 3 columns of each row (llama.cpp publishing a
// convolution's state), at an offset as varying as T: a slice from the
// columns before them.

#tokens = #ggml.layout<ne = [1*s0, 1, 1, 1], nb = [4, 4*s0, 4*s0, 4*s0], offset = 0>
#rows = #ggml.layout<ne = [1*s0 + 3, 2, 1, 1], nb = [4, 4*s0 + 12, 8*s0 + 24, 8*s0 + 24], offset = 0>
#tail = #ggml.layout<ne = [3, 2, 1, 1], nb = [4, 4*s0 + 12, 8*s0 + 24, 8*s0 + 24], offset = 4*s0>

module attributes {ggml.symbols = [{inputs = [{dimension = 0 : i64, input = "tokens", scale = 1 : i64}], maximum = 64 : i64, minimum = 1 : i64, name = "s0", type = "index"}]} {
// CHECK-LABEL: func.func @trailing(
// CHECK: %[[COLUMNS:.*]] = tensor.dim %{{.*}}, %c3
// CHECK: %[[FROM:.*]] = arith.subi %[[COLUMNS]], %c3
// CHECK: tensor.extract_slice %{{.*}}[0, 0, 0, %[[FROM]]] [1, 1, 2, 3] [1, 1, 1, 1]
func.func @trailing(%t: tensor<1x1x1x?xi32, #tokens> {ggml.source_name = "tokens"},
                    %x: tensor<1x1x2x?xf32, #rows>) -> tensor<1x1x2x3xf32, #tail> {
  %v = ggml.view %x : (tensor<1x1x2x?xf32, #rows>) -> tensor<1x1x2x3xf32, #tail>
  return %v : tensor<1x1x2x3xf32, #tail>
}
}

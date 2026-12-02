// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// Overlapping windows along each row (llama.cpp keeping a convolution's
// state after each of a step's last tokens): GGML [3, 2, C, 1] whose
// columns and windows both step by an element, from column 1 - window w
// is columns 1 + w to 3 + w. No slice reads windows that overlap: the
// elements are gathered.

#rows = #ggml.layout<ne = [6, 2, 1, 1], nb = [4, 24, 48, 48], offset = 0>
#windows = #ggml.layout<ne = [3, 2, 2, 1], nb = [4, 4, 24, 48], offset = 4>

// CHECK-LABEL: func.func @windows(
// CHECK-SAME: %[[CTX:[a-z0-9]+]]: !hip.context, %[[X:[a-z0-9]+]]: tensor<1x1x2x6xf32>
// CHECK: %[[OUT:.*]] = tensor.empty() : tensor<1x2x2x3xf32>
// CHECK: hip.strided_gather(%[[CTX]]) ins(%[[X]] : tensor<1x1x2x6xf32>) offset(%c1) strides(%c0, %c6, %c1, %c1) outs(%[[OUT]] : tensor<1x2x2x3xf32>)
// CHECK-NOT: ggml.
func.func @windows(%x: tensor<1x1x2x6xf32, #rows>) -> tensor<1x2x2x3xf32, #windows> {
  %w = ggml.view %x : (tensor<1x1x2x6xf32, #rows>) -> tensor<1x2x2x3xf32, #windows>
  return %w : tensor<1x2x2x3xf32, #windows>
}

// -----

// A dense run of a dense input, read as other extents than any of the
// input's (the states a gated delta rule packs after its attention rows,
// read as heads): its dimensions run end to end, so it is the input's
// elements from its offset on.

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
// convolution's state), at an offset as varying as T: a slice of the rows
// from column T, T read off the input that carries it.

#tokens = #ggml.layout<ne = [1*s0, 1, 1, 1], nb = [4, 4*s0, 4*s0, 4*s0], offset = 0>
#rows = #ggml.layout<ne = [1*s0 + 3, 2, 1, 1], nb = [4, 4*s0 + 12, 8*s0 + 24, 8*s0 + 24], offset = 0>
#tail = #ggml.layout<ne = [3, 2, 1, 1], nb = [4, 4*s0 + 12, 8*s0 + 24, 8*s0 + 24], offset = 4*s0>

module attributes {ggml.symbols = [{inputs = [{dimension = 0 : i64, input = "tokens", scale = 1 : i64}], maximum = 64 : i64, minimum = 1 : i64, name = "s0", type = "index"}]} {
// CHECK-LABEL: func.func @trailing(
// CHECK-SAME: %[[T:[a-z0-9]+]]: tensor<1x1x1x?xi32>, %[[X:[a-z0-9]+]]: tensor<1x1x2x?xf32>
// CHECK: %[[TOKENS:.*]] = tensor.dim %[[T]], %c3
// CHECK: tensor.extract_slice %[[X]][0, 0, 0, %[[TOKENS]]] [1, 1, 2, 3] [1, 1, 1, 1] : tensor<1x1x2x?xf32> to tensor<2x3xf32>
func.func @trailing(%t: tensor<1x1x1x?xi32, #tokens> {ggml.source_name = "tokens"},
                    %x: tensor<1x1x2x?xf32, #rows>) -> tensor<1x1x2x3xf32, #tail> {
  %v = ggml.view %x : (tensor<1x1x2x?xf32, #rows>) -> tensor<1x1x2x3xf32, #tail>
  return %v : tensor<1x1x2x3xf32, #tail>
}
}

// -----

// The last token's row of T (llama.cpp's output rows): row T - 1 of the
// input.

#hidden = #ggml.layout<ne = [4, 1*s0, 1, 1], nb = [4, 16, 16*s0, 16*s0], offset = 0>
#last = #ggml.layout<ne = [4, 1, 1, 1], nb = [4, 16, 16, 16], offset = 16*s0 + -16>

module attributes {ggml.symbols = [{inputs = [{dimension = 1 : i64, input = "hidden", scale = 1 : i64}], maximum = 64 : i64, minimum = 1 : i64, name = "s0", type = "index"}]} {
// CHECK-LABEL: func.func @last_row(
// CHECK-SAME: %[[H:[a-z0-9]+]]: tensor<1x1x?x4xf32>
// CHECK: %[[T:.*]] = tensor.dim %[[H]], %c2
// CHECK: %[[LAST:.*]] = arith.addi %[[T]], %c-1
// CHECK: tensor.extract_slice %[[H]][0, 0, %[[LAST]], 0] [1, 1, 1, 4] [1, 1, 1, 1] : tensor<1x1x?x4xf32> to tensor<4xf32>
// CHECK: tensor.expand_shape {{.*}} into tensor<1x1x1x4xf32>
func.func @last_row(%h: tensor<1x1x?x4xf32, #hidden> {ggml.source_name = "hidden"})
    -> tensor<1x1x1x4xf32, #last> {
  %v = ggml.view %h : (tensor<1x1x?x4xf32, #hidden>) -> tensor<1x1x1x4xf32, #last>
  return %v : tensor<1x1x1x4xf32, #last>
}
}

// -----

// A view whose strides do not decrease outwards reads the input transposed:
// gathered, an element of the result per stride.

#matrix = #ggml.layout<ne = [4, 2, 1, 1], nb = [4, 16, 32, 32], offset = 0>
#transposed = #ggml.layout<ne = [2, 4, 1, 1], nb = [16, 4, 32, 32], offset = 0>

// CHECK-LABEL: func.func @transposed(
// CHECK: hip.strided_gather({{.*}}) ins({{.*}} : tensor<1x1x2x4xf32>) offset(%c0) strides(%c0, %c0, %c1, %c4) outs({{.*}} : tensor<1x1x4x2xf32>)
func.func @transposed(%x: tensor<1x1x2x4xf32, #matrix>) -> tensor<1x1x4x2xf32, #transposed> {
  %v = ggml.view %x : (tensor<1x1x2x4xf32, #matrix>) -> tensor<1x1x4x2xf32, #transposed>
  return %v : tensor<1x1x4x2xf32, #transposed>
}


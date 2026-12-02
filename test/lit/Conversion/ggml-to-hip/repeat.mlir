// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// Dimensions of one repeated: a broadcast.

#one = #ggml.layout<ne = [1, 4, 3, 1], nb = [4, 4, 16, 48], offset = 0>
#many = #ggml.layout<ne = [8, 4, 3, 1], nb = [4, 32, 128, 384], offset = 0>

// CHECK-LABEL: func.func @broadcast(
// CHECK: hip.expand
// CHECK-SAME: : tensor<1x3x4x8xf32>
// CHECK-NOT: hip.tile
// CHECK-NOT: ggml.
func.func @broadcast(%x: tensor<1x3x4x1xf32, #one>) -> tensor<1x3x4x8xf32, #many> {
  %r = ggml.repeat %x : (tensor<1x3x4x1xf32, #one>) -> tensor<1x3x4x8xf32, #many>
  return %r : tensor<1x3x4x8xf32, #many>
}

// -----

// A dimension of more than one repeated: a tiling.

#two = #ggml.layout<ne = [2, 3, 1, 1], nb = [4, 8, 24, 24], offset = 0>
#six = #ggml.layout<ne = [6, 3, 1, 1], nb = [4, 24, 72, 72], offset = 0>

// CHECK-LABEL: func.func @tile(
// CHECK: %[[COUNTS:.*]] = arith.constant dense<[1, 1, 1, 3]> : tensor<4xi64>
// CHECK: hip.tile
// CHECK-NOT: ggml.
func.func @tile(%x: tensor<1x1x3x2xf32, #two>) -> tensor<1x1x3x6xf32, #six> {
  %r = ggml.repeat %x : (tensor<1x1x3x2xf32, #two>) -> tensor<1x1x3x6xf32, #six>
  return %r : tensor<1x1x3x6xf32, #six>
}

// -----

// The step's tokens, repeated once, beside a broadcast group.

#row = #ggml.layout<ne = [1, 4, 1*s0, 1], nb = [4, 4, 16, 16*s0], offset = 0>
#rows = #ggml.layout<ne = [16, 4, 1*s0, 1], nb = [4, 64, 256, 256*s0], offset = 0>

module attributes {ggml.symbols = [{inputs = [{dimension = 2 : i64, input = "x", scale = 1 : i64}], maximum = 64 : i64, minimum = 1 : i64, name = "s0", type = "index"}]} {
// CHECK-LABEL: func.func @symbolic_tokens(
// CHECK: %[[TOKENS:.*]] = tensor.dim %{{.*}}, %c1
// CHECK: tensor.empty(%[[TOKENS]]) : tensor<1x?x4x16xf32>
// CHECK: hip.expand
// CHECK-NOT: ggml.
func.func @symbolic_tokens(%x: tensor<1x?x4x1xf32, #row> {ggml.source_name = "x"})
    -> tensor<1x?x4x16xf32, #rows> {
  %r = ggml.repeat %x : (tensor<1x?x4x1xf32, #row>) -> tensor<1x?x4x16xf32, #rows>
  return %r : tensor<1x?x4x16xf32, #rows>
}
}

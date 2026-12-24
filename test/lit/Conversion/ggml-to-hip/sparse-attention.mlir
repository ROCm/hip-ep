// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// The indexer's score of a key for a token: its heads' rectified dot products
// weighted and summed, plus the mask. One stream is hip.lightning_indexer,
// its f16 mask read as it is; several are two products of matrices around a
// ReLU.

#q = #ggml.layout<ne = [4, 2, 3, 1], nb = [4, 16, 32, 96], offset = 0>
#k = #ggml.layout<ne = [4, 1, 5, 1], nb = [4, 16, 16, 80], offset = 0>
#w = #ggml.layout<ne = [2, 3, 1, 1], nb = [4, 8, 24, 24], offset = 0>
#mask = #ggml.layout<ne = [5, 3, 1, 1], nb = [2, 10, 30, 30], offset = 0>
#scores = #ggml.layout<ne = [5, 3, 1, 1], nb = [4, 20, 60, 60], offset = 0>

// CHECK-LABEL: func.func @indexer(
// CHECK: hip.lightning_indexer
// CHECK-SAME: ins(%{{.*}} : tensor<1x3x2x4xf32>, tensor<1x5x1x4xf32>, tensor<1x1x3x2xf32>, tensor<1x1x3x5xf16>)
// CHECK-SAME: outs(%{{.*}} : tensor<1x1x3x5xf32>)
// CHECK-NOT: hip.matmul
// CHECK-NOT: ggml.
func.func @indexer(%q: tensor<1x3x2x4xf32, #q>, %k: tensor<1x5x1x4xf32, #k>,
                   %w: tensor<1x1x3x2xf32, #w>,
                   %mask: tensor<1x1x3x5xf16, #mask>)
    -> tensor<1x1x3x5xf32, #scores> {
  %s = ggml.lightning_indexer %q, %k, %w, %mask
    : (tensor<1x3x2x4xf32, #q>, tensor<1x5x1x4xf32, #k>,
       tensor<1x1x3x2xf32, #w>, tensor<1x1x3x5xf16, #mask>)
      -> tensor<1x1x3x5xf32, #scores>
  return %s : tensor<1x1x3x5xf32, #scores>
}

// -----

#q2 = #ggml.layout<ne = [4, 2, 3, 2], nb = [4, 16, 32, 96], offset = 0>
#k2 = #ggml.layout<ne = [4, 1, 5, 2], nb = [4, 16, 16, 80], offset = 0>
#w2 = #ggml.layout<ne = [2, 3, 1, 2], nb = [4, 8, 24, 24], offset = 0>
#mask2 = #ggml.layout<ne = [5, 3, 1, 2], nb = [2, 10, 30, 30], offset = 0>
#scores2 = #ggml.layout<ne = [5, 3, 1, 2], nb = [4, 20, 60, 60], offset = 0>

// CHECK-LABEL: func.func @indexer_streams(
// CHECK: hip.matmul
// CHECK-SAME: tensor<2x6x4xf32>, tensor<2x5x4xf32>
// CHECK-SAME: {transB = 1 : i64}
// CHECK: hip.leaky_relu
// CHECK: hip.matmul
// CHECK-SAME: tensor<2x3x1x2xf32>, tensor<2x3x2x5xf32>
// CHECK: hip.cast
// CHECK-SAME: tensor<2x1x3x5xf16>
// CHECK: hip.add
// CHECK-SAME: -> tensor<2x1x3x5xf32>
// CHECK-NOT: ggml.
func.func @indexer_streams(%q: tensor<2x3x2x4xf32, #q2>, %k: tensor<2x5x1x4xf32, #k2>,
                           %w: tensor<2x1x3x2xf32, #w2>,
                           %mask: tensor<2x1x3x5xf16, #mask2>)
    -> tensor<2x1x3x5xf32, #scores2> {
  %s = ggml.lightning_indexer %q, %k, %w, %mask
    : (tensor<2x3x2x4xf32, #q2>, tensor<2x5x1x4xf32, #k2>,
       tensor<2x1x3x2xf32, #w2>, tensor<2x1x3x5xf16, #mask2>)
      -> tensor<2x1x3x5xf32, #scores2>
  return %s : tensor<2x1x3x5xf32, #scores2>
}

// -----

// The picked cells of each row keep the mask's value, the others become minus
// infinity: one hip.top_k_mask over the rows.

#mask = #ggml.layout<ne = [8, 1, 1, 1], nb = [2, 16, 16, 16], offset = 0>
#picks = #ggml.layout<ne = [3, 2, 1, 1], nb = [4, 12, 24, 24], offset = 0>
#masked = #ggml.layout<ne = [8, 2, 1, 1], nb = [2, 16, 32, 32], offset = 0>

// CHECK-LABEL: func.func @picks(
// CHECK: hip.top_k_mask
// CHECK-SAME: ins(%{{.*}}, %{{.*}} : tensor<1x8xf16>, tensor<2x3xi32>)
// CHECK-NOT: score
// CHECK-SAME: outs(%{{.*}} : tensor<2x8xf16>)
// CHECK: tensor.reshape
// CHECK-SAME: -> tensor<1x1x2x8xf16>
// CHECK-NOT: ggml.
func.func @picks(%mask: tensor<1x1x1x8xf16, #mask>,
                 %picks: tensor<1x1x2x3xi32, #picks>)
    -> tensor<1x1x2x8xf16, #masked> {
  %r = ggml.top_k_mask %mask, %picks
    : (tensor<1x1x1x8xf16, #mask>, tensor<1x1x2x3xi32, #picks>)
      -> tensor<1x1x2x8xf16, #masked>
  return %r : tensor<1x1x2x8xf16, #masked>
}

// -----

// Picks of blocks of two cells, live where their score is above minus
// infinity, and a cell more each row: the scores, blocks and extra cells as
// rows.

#mask = #ggml.layout<ne = [8, 1, 1, 1], nb = [2, 16, 16, 16], offset = 0>
#picks = #ggml.layout<ne = [3, 2, 1, 1], nb = [4, 12, 24, 24], offset = 0>
#blocks = #ggml.layout<ne = [2, 4, 1, 1], nb = [4, 8, 32, 32], offset = 0>
#extra = #ggml.layout<ne = [1, 2, 1, 1], nb = [4, 4, 8, 8], offset = 0>
#masked = #ggml.layout<ne = [8, 2, 1, 1], nb = [2, 16, 32, 32], offset = 0>

// CHECK-LABEL: func.func @blocks(
// CHECK: hip.top_k_mask
// CHECK-SAME: score(%{{.*}} : tensor<2x3xf32>)
// CHECK-SAME: blocks(%{{.*}} : tensor<4x2xi32>)
// CHECK-SAME: extra(%{{.*}} : tensor<2x1xi32>)
// CHECK-SAME: outs(%{{.*}} : tensor<2x8xf16>)
// CHECK: tensor.reshape
// CHECK-SAME: -> tensor<1x1x2x8xf16>
// CHECK-NOT: ggml.
func.func @blocks(%mask: tensor<1x1x1x8xf16, #mask>,
                  %picks: tensor<1x1x2x3xi32, #picks>,
                  %score: tensor<1x1x2x3xf32, #picks>,
                  %blocks: tensor<1x1x4x2xi32, #blocks>,
                  %extra: tensor<1x1x2x1xi32, #extra>)
    -> tensor<1x1x2x8xf16, #masked> {
  %r = ggml.top_k_mask %mask, %picks score %score blocks %blocks extra %extra
    : (tensor<1x1x1x8xf16, #mask>, tensor<1x1x2x3xi32, #picks>,
       tensor<1x1x2x3xf32, #picks>, tensor<1x1x4x2xi32, #blocks>,
       tensor<1x1x2x1xi32, #extra>)
      -> tensor<1x1x2x8xf16, #masked>
  return %r : tensor<1x1x2x8xf16, #masked>
}

// -----

// As many rows as the step has, and blocks of as many members as they have.

#mask = #ggml.layout<ne = [8, 1, 1, 1], nb = [2, 16, 16, 16], offset = 0>
#picks = #ggml.layout<ne = [3, 1*s0, 1, 1], nb = [4, 12, 12*s0, 12*s0], offset = 0>
#blocks = #ggml.layout<ne = [1*s1, 4, 1, 1], nb = [4, 4*s1, 16*s1, 16*s1], offset = 0>
#masked = #ggml.layout<ne = [8, 1*s0, 1, 1], nb = [2, 16, 16*s0, 16*s0], offset = 0>

module attributes {ggml.symbols = [{inputs = [{dimension = 1 : i64, input = "picks", scale = 1 : i64}], maximum = 64 : i64, minimum = 1 : i64, name = "s0", type = "index"}, {inputs = [{dimension = 0 : i64, input = "blocks", scale = 1 : i64}], maximum = 64 : i64, minimum = 1 : i64, name = "s1", type = "index"}, {maximum = 4096 : i64, minimum = 1 : i64, name = "s0_s1", product = ["s0", "s1"], type = "index"}]} {
// CHECK-LABEL: func.func @dynamic_rows(
// CHECK: hip.top_k_mask
// CHECK-SAME: blocks(%{{.*}} : tensor<4x?xi32>)
// CHECK-SAME: outs(%{{.*}} : tensor<?x8xf16>)
func.func @dynamic_rows(%mask: tensor<1x1x1x8xf16, #mask>,
                        %picks: tensor<1x1x?x3xi32, #picks> {ggml.source_name = "picks"},
                        %blocks: tensor<1x1x4x?xi32, #blocks> {ggml.source_name = "blocks"})
    -> tensor<1x1x?x8xf16, #masked> {
  %r = ggml.top_k_mask %mask, %picks blocks %blocks
    : (tensor<1x1x1x8xf16, #mask>, tensor<1x1x?x3xi32, #picks>,
       tensor<1x1x4x?xi32, #blocks>) -> tensor<1x1x?x8xf16, #masked>
  return %r : tensor<1x1x?x8xf16, #masked>
}
}

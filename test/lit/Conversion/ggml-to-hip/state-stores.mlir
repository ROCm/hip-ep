// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// Writes into a state (ggml.store), and a result that is part of a tensor.

// A store whose span is all of the state at every size (extents fixed, dense
// from the state's first byte): the state is the value, reinterpreted.

#cell = #ggml.layout<ne = [8, 1, 1, 1], nb = [4, 32, 32, 32], offset = 0>
#rows = #ggml.layout<ne = [4, 2, 1, 1], nb = [4, 16, 32, 32], offset = 0>

// CHECK-LABEL: func.func @whole_store(
// CHECK: %[[SUM:.*]] = hip.add
// CHECK: %[[STATE:.*]] = tensor.reshape %[[SUM]]
// CHECK-NOT: hip.tensor_scatter
// CHECK: return %[[STATE]]
func.func @whole_store(%state: tensor<1x1x1x8xf32, #cell>, %x: tensor<1x1x2x4xf32, #rows>)
    -> tensor<1x1x1x8xf32, #cell> {
  %y = ggml.add %x, %x
    : (tensor<1x1x2x4xf32, #rows>, tensor<1x1x2x4xf32, #rows>) -> tensor<1x1x2x4xf32, #rows>
  %s = ggml.store %state, %y
    : (tensor<1x1x1x8xf32, #cell>, tensor<1x1x2x4xf32, #rows>) -> tensor<1x1x1x8xf32, #cell>
  return %s : tensor<1x1x1x8xf32, #cell>
}

// -----

// Part of a row of the state (a speculative step's pending inputs, written
// into some of a cell's): the state as rows as wide as tile the span, the
// span's row written from the one its offset names.

#cell = #ggml.layout<ne = [16, 1, 1, 1], nb = [4, 64, 64, 64], offset = 0>
#part = #ggml.layout<ne = [4, 1, 1, 1], nb = [4, 16, 16, 16], offset = 16>
#x = #ggml.layout<ne = [4, 1, 1, 1], nb = [4, 16, 16, 16], offset = 0>

// CHECK-LABEL: func.func @span_store(
// CHECK-SAME: %[[STATE:[^:]+]]: tensor<1x1x1x16xf32>
// CHECK: %[[ROW:.*]] = hip.constant {value = dense<1> : tensor<1xi64>}
// CHECK: %[[FLAT:.*]] = tensor.collapse_shape %[[STATE]] {{\[}}[0, 1, 2, 3]] : tensor<1x1x1x16xf32> into tensor<16xf32>
// CHECK: %[[ROWS:.*]] = tensor.expand_shape %[[FLAT]] {{\[}}[0, 1, 2]] output_shape [1, 4, 4]
// CHECK: hip.tensor_scatter(%{{.*}}) ins(%[[ROWS]], %{{.*}} : tensor<1x4x4xf32>, tensor<1x1x4xf32>) offsets(%[[ROW]] : tensor<1xi64>)
// CHECK-SAME: {axis = 1 : i64
func.func @span_store(%state: tensor<1x1x1x16xf32, #cell>, %x: tensor<1x1x1x4xf32, #x>)
    -> tensor<1x1x1x16xf32, #cell> {
  %v = ggml.view %state
    : (tensor<1x1x1x16xf32, #cell>) -> tensor<1x1x1x4xf32, #part>
  %w = ggml.cpy %x, %v
    : (tensor<1x1x1x4xf32, #x>, tensor<1x1x1x4xf32, #part>) -> tensor<1x1x1x4xf32, #part>
  %s = ggml.store %state, %w
    : (tensor<1x1x1x16xf32, #cell>, tensor<1x1x1x4xf32, #part>) -> tensor<1x1x1x16xf32, #cell>
  return %s : tensor<1x1x1x16xf32, #cell>
}

// -----

// Two stores into one state (a step's pending gates and betas, each into its
// own rows of one cache): the first written over the state, the second into
// what the first wrote, in place - not a second scatter over a copy of it.

#cell = #ggml.layout<ne = [16, 1, 1, 1], nb = [4, 64, 64, 64], offset = 0>
#first = #ggml.layout<ne = [4, 1, 1, 1], nb = [4, 16, 16, 16], offset = 0>
#second = #ggml.layout<ne = [4, 1, 1, 1], nb = [4, 16, 16, 16], offset = 32>
#x = #ggml.layout<ne = [4, 1, 1, 1], nb = [4, 16, 16, 16], offset = 0>

// CHECK-LABEL: func.func @chained_stores(
// CHECK: %[[FIRST:.*]] = hip.tensor_scatter
// CHECK-NOT: hip.tensor_scatter
// CHECK: tensor.insert_slice %{{.*}} into %{{.*}}[0, 2, 0] [1, 1, 4] [1, 1, 1]
// CHECK-NOT: hip.tensor_scatter
// CHECK: return
func.func @chained_stores(%state: tensor<1x1x1x16xf32, #cell>,
                          %g: tensor<1x1x1x4xf32, #x>, %b: tensor<1x1x1x4xf32, #x>)
    -> tensor<1x1x1x16xf32, #cell> {
  %v = ggml.view %state
    : (tensor<1x1x1x16xf32, #cell>) -> tensor<1x1x1x4xf32, #first>
  %w = ggml.cpy %g, %v
    : (tensor<1x1x1x4xf32, #x>, tensor<1x1x1x4xf32, #first>) -> tensor<1x1x1x4xf32, #first>
  %s = ggml.store %state, %w
    : (tensor<1x1x1x16xf32, #cell>, tensor<1x1x1x4xf32, #first>) -> tensor<1x1x1x16xf32, #cell>
  %u = ggml.view %state
    : (tensor<1x1x1x16xf32, #cell>) -> tensor<1x1x1x4xf32, #second>
  %y = ggml.cpy %b, %u
    : (tensor<1x1x1x4xf32, #x>, tensor<1x1x1x4xf32, #second>) -> tensor<1x1x1x4xf32, #second>
  %t = ggml.store %s, %y
    : (tensor<1x1x1x16xf32, #cell>, tensor<1x1x1x4xf32, #second>) -> tensor<1x1x1x16xf32, #cell>
  return %t : tensor<1x1x1x16xf32, #cell>
}

// -----

// A result that is part of a larger tensor: a copy of its own, its bytes not
// those of the larger tensor's buffer.

#rows = #ggml.layout<ne = [4, 2, 1, 1], nb = [4, 16, 32, 32], offset = 0>
#last = #ggml.layout<ne = [4, 1, 1, 1], nb = [4, 16, 16, 16], offset = 16>

// CHECK-LABEL: func.func @returned_part(
// CHECK: %[[PART:.*]] = tensor.extract_slice
// CHECK: %[[ROW:.*]] = tensor.expand_shape %[[PART]]
// CHECK: %[[COPY:.*]] = bufferization.alloc_tensor() copy(%[[ROW]])
// CHECK: return %[[COPY]]
func.func @returned_part(%x: tensor<1x1x2x4xf32, #rows>) -> tensor<1x1x1x4xf32, #last> {
  %y = ggml.add %x, %x
    : (tensor<1x1x2x4xf32, #rows>, tensor<1x1x2x4xf32, #rows>) -> tensor<1x1x2x4xf32, #rows>
  %v = ggml.view %y : (tensor<1x1x2x4xf32, #rows>) -> tensor<1x1x1x4xf32, #last>
  return %v : tensor<1x1x1x4xf32, #last>
}

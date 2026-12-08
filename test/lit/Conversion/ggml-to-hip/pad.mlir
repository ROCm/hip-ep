// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// A row of zeros after the last (llama.cpp's sampling pads its logits so that
// a chain without a row of its own reads one): the input inserted at the
// start of zeros as large as the result.

#logits = #ggml.layout<ne = [6, 3, 1, 1], nb = [4, 24, 72, 72], offset = 0>
#padded = #ggml.layout<ne = [6, 4, 1, 1], nb = [4, 24, 96, 96], offset = 0>

// CHECK-LABEL: func.func @pad_row(
// CHECK: %[[ZEROS:.*]] = hip.expand
// CHECK-SAME: outs(%{{.*}} : tensor<1x1x4x6xf32>)
// CHECK: tensor.insert_slice %{{.*}} into %[[ZEROS]][0, 0, 0, 0] [1, 1, 3, 6] [1, 1, 1, 1]
// CHECK-NOT: ggml.
func.func @pad_row(%logits: tensor<1x1x3x6xf32, #logits>)
    -> tensor<1x1x4x6xf32, #padded> {
  %padded = ggml.pad %logits {padding = [0, 0, 0, 1, 0, 0, 0, 0]}
    : (tensor<1x1x3x6xf32, #logits>) -> tensor<1x1x4x6xf32, #padded>
  return %padded : tensor<1x1x4x6xf32, #padded>
}

// -----

// Zeros before and after: the input lands past the leading ones.

#input = #ggml.layout<ne = [2, 2, 1, 1], nb = [4, 8, 16, 16], offset = 0>
#output = #ggml.layout<ne = [5, 3, 1, 1], nb = [4, 20, 60, 60], offset = 0>

// CHECK-LABEL: func.func @pad_both_sides(
// CHECK: tensor.insert_slice %{{.*}} into %{{.*}}[0, 0, 1, 1] [1, 1, 2, 2] [1, 1, 1, 1]
func.func @pad_both_sides(%input: tensor<1x1x2x2xf32, #input>)
    -> tensor<1x1x3x5xf32, #output> {
  %padded = ggml.pad %input {padding = [1, 2, 1, 0, 0, 0, 0, 0]}
    : (tensor<1x1x2x2xf32, #input>) -> tensor<1x1x3x5xf32, #output>
  return %padded : tensor<1x1x3x5xf32, #output>
}

// -----

// Any element type: the zeros are of the input's, and hip.expand copies them.

#half = #ggml.layout<ne = [6, 3, 1, 1], nb = [2, 12, 36, 36], offset = 0>
#half_padded = #ggml.layout<ne = [6, 4, 1, 1], nb = [2, 12, 48, 48], offset = 0>

// CHECK-LABEL: func.func @pad_f16(
// CHECK: %[[ZERO:.*]] = hip.constant {value = dense<0.000000e+00> : tensor<1x1x1x1xf16>}
// CHECK: hip.expand
// CHECK-SAME: ins(%[[ZERO]],
// CHECK-SAME: outs(%{{.*}} : tensor<1x1x4x6xf16>)
// CHECK: tensor.insert_slice %{{.*}} into %{{.*}}[0, 0, 0, 0] [1, 1, 3, 6] [1, 1, 1, 1]
func.func @pad_f16(%input: tensor<1x1x3x6xf16, #half>)
    -> tensor<1x1x4x6xf16, #half_padded> {
  %padded = ggml.pad %input {padding = [0, 0, 0, 1, 0, 0, 0, 0]}
    : (tensor<1x1x3x6xf16, #half>) -> tensor<1x1x4x6xf16, #half_padded>
  return %padded : tensor<1x1x4x6xf16, #half_padded>
}

// -----

#ids = #ggml.layout<ne = [2, 2, 1, 1], nb = [4, 8, 16, 16], offset = 0>
#ids_padded = #ggml.layout<ne = [3, 2, 1, 1], nb = [4, 12, 24, 24], offset = 0>

// CHECK-LABEL: func.func @pad_i32(
// CHECK: %[[ZERO:.*]] = hip.constant {value = dense<0> : tensor<1x1x1x1xi32>}
// CHECK: hip.expand
// CHECK-SAME: ins(%[[ZERO]],
// CHECK-SAME: outs(%{{.*}} : tensor<1x1x2x3xi32>)
// CHECK: tensor.insert_slice %{{.*}} into %{{.*}}[0, 0, 0, 1] [1, 1, 2, 2] [1, 1, 1, 1]
func.func @pad_i32(%input: tensor<1x1x2x2xi32, #ids>)
    -> tensor<1x1x2x3xi32, #ids_padded> {
  %padded = ggml.pad %input {padding = [1, 0, 0, 0, 0, 0, 0, 0]}
    : (tensor<1x1x2x2xi32, #ids>) -> tensor<1x1x2x3xi32, #ids_padded>
  return %padded : tensor<1x1x2x3xi32, #ids_padded>
}

// -----

// As many rows as the step has, and one more.

#logits = #ggml.layout<ne = [6, 1*s0, 1, 1], nb = [4, 24, 24*s0, 24*s0], offset = 0>
#padded = #ggml.layout<ne = [6, 1*s0 + 1, 1, 1], nb = [4, 24, 24*s0 + 24, 24*s0 + 24], offset = 0>

module attributes {ggml.symbols = [{inputs = [{dimension = 1 : i64, input = "logits", scale = 1 : i64}], maximum = 64 : i64, minimum = 1 : i64, name = "s0", type = "index"}]} {
// CHECK-LABEL: func.func @pad_symbolic_rows(
// CHECK: %[[ROWS:.*]] = tensor.dim %{{.*}}, %c2
// CHECK: %[[PADDED:.*]] = arith.addi %[[ROWS]], %c1
// CHECK: hip.expand
// CHECK-SAME: outs(%{{.*}} : tensor<1x1x?x6xf32>)
// CHECK: tensor.insert_slice %{{.*}} into %{{.*}}[0, 0, 0, 0] [1, 1, %[[ROWS]], 6] [1, 1, 1, 1]
// CHECK-NOT: ggml.
func.func @pad_symbolic_rows(%logits: tensor<1x1x?x6xf32, #logits> {ggml.source_name = "logits"})
    -> tensor<1x1x?x6xf32, #padded> {
  %padded = ggml.pad %logits {padding = [0, 0, 0, 1, 0, 0, 0, 0]}
    : (tensor<1x1x?x6xf32, #logits>) -> tensor<1x1x?x6xf32, #padded>
  return %padded : tensor<1x1x?x6xf32, #padded>
}
}

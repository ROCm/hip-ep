// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: split-file %s %t
// RUN: hip-mlir-opt %t/multi.mlir --split-input-file --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s
// RUN: hip-mlir-opt %t/rows-in-blocks.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=ROWS-IN-BLOCKS
// RUN: hip-mlir-opt %t/blocks-in-rows.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=BLOCKS-IN-ROWS
// RUN: hip-mlir-opt %t/same-extents.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=SAME-EXTENTS
// RUN: not hip-mlir-opt %t/non-dividing-factor.mlir --hip-add-context-arg --convert-ggml-to-hip 2>&1 | FileCheck %s --check-prefix=NON-DIVIDING
// RUN: not hip-mlir-opt %t/nonzero-offset.mlir --hip-add-context-arg --convert-ggml-to-hip 2>&1 | FileCheck %s --check-prefix=NONZERO-OFFSET
// RUN: not hip-mlir-opt %t/strided-identity.mlir --hip-add-context-arg --convert-ggml-to-hip 2>&1 | FileCheck %s --check-prefix=STRIDED-IDENTITY

//--- rows-in-blocks.mlir
// A run of rows, four a block, split into the blocks (a sparse attention's
// keys pooled): the blocks are the rows over four. The result is sized by that
// value, not a shape tensor: a collapse and an expansion, which bufferize to
// views rather than a memref.reshape whose extents the host reads back from a
// buffer.

#rows = #ggml.layout<ne = [8, 4*s0, 1, 1], nb = [4, 32, 128*s0, 128*s0], offset = 0>
#blocks = #ggml.layout<ne = [8, 4, 1*s0, 1], nb = [4, 32, 128, 128*s0], offset = 0>

module attributes {ggml.symbols = [{inputs = [{dimension = 1 : i64, input = "rows", scale = 4 : i64}], maximum = 64 : i64, minimum = 1 : i64, name = "s0", type = "index"}]} {
// ROWS-IN-BLOCKS-LABEL: func.func @rows_in_blocks(
// ROWS-IN-BLOCKS-SAME: %[[ROWS:[^:]+]]: tensor<1x1x?x8xf32>
// ROWS-IN-BLOCKS-DAG: %[[C2:.*]] = arith.constant 2 : index
// ROWS-IN-BLOCKS-DAG: %[[C4:.*]] = arith.constant 4 : index
// ROWS-IN-BLOCKS: %[[EXTENT:.*]] = tensor.dim %[[ROWS]], %[[C2]]
// ROWS-IN-BLOCKS: %[[BLOCKS:.*]] = arith.divui %[[EXTENT]], %[[C4]]
// ROWS-IN-BLOCKS: %[[FLAT:.*]] = tensor.collapse_shape %[[ROWS]] {{\[}}[0, 1, 2, 3]]
// ROWS-IN-BLOCKS-SAME: tensor<1x1x?x8xf32> into tensor<?xf32>
// ROWS-IN-BLOCKS: tensor.expand_shape %[[FLAT]] {{\[}}[0, 1, 2, 3]] output_shape [1, %[[BLOCKS]], 4, 8]
// ROWS-IN-BLOCKS-SAME: tensor<?xf32> into tensor<1x?x4x8xf32>
// ROWS-IN-BLOCKS-NOT: tensor.reshape
// ROWS-IN-BLOCKS-NOT: ggml.
func.func @rows_in_blocks(%rows: tensor<1x1x?x8xf32, #rows> {ggml.source_name = "rows"})
    -> tensor<1x?x4x8xf32, #blocks> {
  %blocks = ggml.reshape %rows
    : (tensor<1x1x?x8xf32, #rows>) -> tensor<1x?x4x8xf32, #blocks>
  return %blocks : tensor<1x?x4x8xf32, #blocks>
}
}

//--- blocks-in-rows.mlir
// The blocks run together into rows (the hyper-connection streams of a step's
// tokens read as rows): the rows are the blocks times four.

#blocks = #ggml.layout<ne = [8, 4, 1*s0, 1], nb = [4, 32, 128, 128*s0], offset = 0>
#rows = #ggml.layout<ne = [8, 4*s0, 1, 1], nb = [4, 32, 128*s0, 128*s0], offset = 0>

module attributes {ggml.symbols = [{inputs = [{dimension = 2 : i64, input = "blocks", scale = 1 : i64}], maximum = 64 : i64, minimum = 1 : i64, name = "s0", type = "index"}]} {
// BLOCKS-IN-ROWS-LABEL: func.func @blocks_in_rows(
// BLOCKS-IN-ROWS-SAME: %[[BLOCKS:[^:]+]]: tensor<1x?x4x8xf32>
// BLOCKS-IN-ROWS-DAG: %[[C1:.*]] = arith.constant 1 : index
// BLOCKS-IN-ROWS-DAG: %[[C4:.*]] = arith.constant 4 : index
// BLOCKS-IN-ROWS: %[[EXTENT:.*]] = tensor.dim %[[BLOCKS]], %[[C1]]
// BLOCKS-IN-ROWS: %[[ROWS:.*]] = arith.muli %[[EXTENT]], %[[C4]]
// BLOCKS-IN-ROWS: %[[FLAT:.*]] = tensor.collapse_shape %[[BLOCKS]] {{\[}}[0, 1, 2, 3]]
// BLOCKS-IN-ROWS: tensor.expand_shape %[[FLAT]] {{\[}}[0, 1, 2, 3]] output_shape [1, 1, %[[ROWS]], 8]
// BLOCKS-IN-ROWS-NOT: ggml.
func.func @blocks_in_rows(%blocks: tensor<1x?x4x8xf32, #blocks> {ggml.source_name = "blocks"})
    -> tensor<1x1x?x8xf32, #rows> {
  %rows = ggml.reshape %blocks
    : (tensor<1x?x4x8xf32, #blocks>) -> tensor<1x1x?x8xf32, #rows>
  return %rows : tensor<1x1x?x8xf32, #rows>
}
}

//--- same-extents.mlir
// The same two varying extents (a mask of the cells by the step's rows): the
// same elements.

#mask = #ggml.layout<ne = [1*s0, 1*s1, 1, 1], nb = [2, 2*s0, 2*s0_s1, 2*s0_s1], offset = 0>

module attributes {ggml.symbols = [{inputs = [{dimension = 0 : i64, input = "mask", scale = 1 : i64}], maximum = 64 : i64, minimum = 1 : i64, name = "s0", type = "index"}, {inputs = [{dimension = 1 : i64, input = "mask", scale = 1 : i64}], maximum = 64 : i64, minimum = 1 : i64, name = "s1", type = "index"}, {maximum = 4096 : i64, minimum = 1 : i64, name = "s0_s1", product = ["s0", "s1"], type = "index"}]} {
// SAME-EXTENTS-LABEL: func.func @same_extents(
// SAME-EXTENTS-SAME: %[[MASK:[^:]+]]: tensor<1x1x?x?xf16>
// SAME-EXTENTS-NOT: tensor.reshape
// SAME-EXTENTS: return %[[MASK]]
func.func @same_extents(%mask: tensor<1x1x?x?xf16, #mask> {ggml.source_name = "mask"})
    -> tensor<1x1x?x?xf16, #mask> {
  %r = ggml.reshape %mask
    : (tensor<1x1x?x?xf16, #mask>) -> tensor<1x1x?x?xf16, #mask>
  return %r : tensor<1x1x?x?xf16, #mask>
}
}

//--- non-dividing-factor.mlir
// 3*s0 -> 2*s0 does not divide evenly, so lowering must reject it.

#src = #ggml.layout<ne = [4, 3*s0, 1, 1], nb = [4, 16, 48*s0, 48*s0], offset = 0>
#dst = #ggml.layout<ne = [6, 2*s0, 1, 1], nb = [4, 24, 48*s0, 48*s0], offset = 0>

module attributes {ggml.symbols = [{inputs = [{dimension = 1 : i64, input = "src", scale = 3 : i64}], maximum = 64 : i64, minimum = 1 : i64, name = "s0", type = "index"}]} {
// NON-DIVIDING: failed to legalize operation 'ggml.reshape'
func.func @non_dividing(%src: tensor<1x1x?x4xf32, #src> {ggml.source_name = "src"})
    -> tensor<1x1x?x6xf32, #dst> {
  %r = ggml.reshape %src
    : (tensor<1x1x?x4xf32, #src>) -> tensor<1x1x?x6xf32, #dst>
  return %r : tensor<1x1x?x6xf32, #dst>
}
}

//--- nonzero-offset.mlir
// Dynamic extents with a nonzero offset are not supported by the factor split.

#src = #ggml.layout<ne = [8, 4*s0 + 4, 1, 1], nb = [4, 32, 128*s0 + 128, 128*s0 + 128], offset = 0>
#dst = #ggml.layout<ne = [8, 4, 1*s0 + 1, 1], nb = [4, 32, 128, 128*s0 + 128], offset = 0>

module attributes {ggml.symbols = [{inputs = [{dimension = 1 : i64, input = "src", scale = 4 : i64}], maximum = 64 : i64, minimum = 1 : i64, name = "s0", type = "index"}]} {
// NONZERO-OFFSET: failed to legalize operation 'ggml.reshape'
func.func @nonzero_offset(%src: tensor<1x1x?x8xf32, #src> {ggml.source_name = "src"})
    -> tensor<1x?x4x8xf32, #dst> {
  %r = ggml.reshape %src
    : (tensor<1x1x?x8xf32, #src>) -> tensor<1x?x4x8xf32, #dst>
  return %r : tensor<1x?x4x8xf32, #dst>
}
}

//--- strided-identity.mlir
// An identity-shaped reshape of a non-dense view must still be rejected.

#buf = #ggml.layout<ne = [2*s0, 1*s1, 1, 1], nb = [2, 4*s0, 4*s0_s1, 4*s0_s1], offset = 0>
#strided = #ggml.layout<ne = [1*s0, 1*s1, 1, 1], nb = [2, 4*s0, 4*s0_s1, 4*s0_s1], offset = 0>
#dense = #ggml.layout<ne = [1*s0, 1*s1, 1, 1], nb = [2, 2*s0, 2*s0_s1, 2*s0_s1], offset = 0>

module attributes {ggml.symbols = [{inputs = [{dimension = 0 : i64, input = "buf", scale = 2 : i64}], maximum = 64 : i64, minimum = 1 : i64, name = "s0", type = "index"}, {inputs = [{dimension = 1 : i64, input = "buf", scale = 1 : i64}], maximum = 64 : i64, minimum = 1 : i64, name = "s1", type = "index"}, {maximum = 4096 : i64, minimum = 1 : i64, name = "s0_s1", product = ["s0", "s1"], type = "index"}]} {
// STRIDED-IDENTITY: failed to legalize operation 'ggml.reshape'
func.func @strided_identity(%buf: tensor<1x1x?x?xf16, #buf> {ggml.source_name = "buf"})
    -> tensor<1x1x?x?xf16, #dense> {
  %v = ggml.view %buf
    : (tensor<1x1x?x?xf16, #buf>) -> tensor<1x1x?x?xf16, #strided>
  %r = ggml.reshape %v
    : (tensor<1x1x?x?xf16, #strided>) -> tensor<1x1x?x?xf16, #dense>
  return %r : tensor<1x1x?x?xf16, #dense>
}
}

//--- multi.mlir

// Two varying extents moved inward ([1, B, N, 1] rows of one column read as
// B rows of N): each of the result's varying extents the input's.

#columns = #ggml.layout<ne = [1, 1*s1, 1*s0, 1], nb = [4, 4, 4*s1, 4*s0_s1], offset = 0>
#rows = #ggml.layout<ne = [1*s1, 1*s0, 1, 1], nb = [4, 4*s1, 4*s0_s1, 4*s0_s1], offset = 0>

module attributes {ggml.symbols = [{inputs = [{dimension = 2 : i64, input = "x", scale = 1 : i64}], maximum = 64 : i64, minimum = 1 : i64, name = "s0", type = "index"}, {inputs = [{dimension = 1 : i64, input = "x", scale = 1 : i64}], maximum = 1024 : i64, minimum = 1 : i64, name = "s1", type = "index"}, {maximum = 65536 : i64, minimum = 1 : i64, name = "s0_s1", product = ["s0", "s1"], type = "index"}]} {
// CHECK-LABEL: func.func @varying_inward(
// CHECK-SAME: %[[X:[^:]+]]: tensor<1x?x?x1xf32>
// CHECK-DAG: %[[B:.*]] = tensor.dim %[[X]], %c1
// CHECK-DAG: %[[N:.*]] = tensor.dim %[[X]], %c2
// CHECK: %[[FLAT:.*]] = tensor.collapse_shape %[[X]] {{\[}}[0, 1, 2, 3]]
// CHECK: tensor.expand_shape %[[FLAT]] {{\[}}[0, 1, 2, 3]] output_shape [1, 1, %[[B]], %[[N]]]
// CHECK-SAME: into tensor<1x1x?x?xf32>
// CHECK-NOT: tensor.reshape
// CHECK-NOT: ggml.
func.func @varying_inward(%x: tensor<1x?x?x1xf32, #columns> {ggml.source_name = "x"})
    -> tensor<1x1x?x?xf32, #rows> {
  %r = ggml.reshape %x
    : (tensor<1x?x?x1xf32, #columns>) -> tensor<1x1x?x?xf32, #rows>
  return %r : tensor<1x1x?x?xf32, #rows>
}
}

// -----

// An image's patches read as its tokens: the tokens' extent is the declared
// product of the columns and the rows, computed from them.

#image = #ggml.layout<ne = [8, 1*s0, 1*s1, 1], nb = [4, 32, 32*s0, 32*s0_s1], offset = 0>
#tokens = #ggml.layout<ne = [8, 1*s0_s1, 1, 1], nb = [4, 32, 32*s0_s1, 32*s0_s1], offset = 0>

module attributes {ggml.symbols = [{inputs = [{dimension = 1 : i64, input = "x", scale = 1 : i64}], maximum = 64 : i64, minimum = 1 : i64, name = "s0", type = "index"}, {inputs = [{dimension = 2 : i64, input = "x", scale = 1 : i64}], maximum = 64 : i64, minimum = 1 : i64, name = "s1", type = "index"}, {maximum = 4096 : i64, minimum = 1 : i64, name = "s0_s1", product = ["s0", "s1"], type = "index"}]} {
// CHECK-LABEL: func.func @image_tokens(
// CHECK-SAME: %[[X:[^:]+]]: tensor<1x?x?x8xf32>
// CHECK: %[[TOKENS:.*]] = arith.muli
// CHECK: %[[FLAT:.*]] = tensor.collapse_shape %[[X]] {{\[}}[0, 1, 2, 3]]
// CHECK: tensor.expand_shape %[[FLAT]] {{\[}}[0, 1, 2, 3]] output_shape [1, 1, %[[TOKENS]], 8]
// CHECK-SAME: into tensor<1x1x?x8xf32>
// CHECK-NOT: tensor.reshape
// CHECK-NOT: ggml.
func.func @image_tokens(%x: tensor<1x?x?x8xf32, #image> {ggml.source_name = "x"})
    -> tensor<1x1x?x8xf32, #tokens> {
  %t = ggml.reshape %x
    : (tensor<1x?x?x8xf32, #image>) -> tensor<1x1x?x8xf32, #tokens>
  return %t : tensor<1x1x?x8xf32, #tokens>
}
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: split-file %s %t
// RUN: hip-mlir-opt %t/derive.mlir --ggml-symbolize-shapes | FileCheck %s --check-prefix=DERIVE
// RUN: not hip-mlir-opt %t/contradiction.mlir --ggml-symbolize-shapes 2>&1 | FileCheck %s --check-prefix=CONTRADICTION
// RUN: not hip-mlir-opt %t/no-seed.mlir --ggml-symbolize-shapes 2>&1 | FileCheck %s --check-prefix=NO-SEED
// RUN: hip-mlir-opt %t/sliced.mlir --ggml-symbolize-shapes | FileCheck %s --check-prefix=SLICED
// RUN: hip-mlir-opt %t/nested.mlir --ggml-symbolize-shapes | FileCheck %s --check-prefix=NESTED
// RUN: hip-mlir-opt %t/top-k-whole.mlir --ggml-symbolize-shapes | FileCheck %s --check-prefix=TOP-K-WHOLE
// RUN: hip-mlir-opt %t/one-element.mlir --ggml-symbolize-shapes | FileCheck %s --check-prefix=ONE
// RUN: hip-mlir-opt %t/ends.mlir --ggml-symbolize-shapes | FileCheck %s --check-prefix=ENDS
// RUN: hip-mlir-opt %t/infer.mlir --ggml-symbolize-shapes | FileCheck %s --check-prefix=INFER
// RUN: hip-mlir-opt %t/kept.mlir --ggml-symbolize-shapes | FileCheck %s --check-prefix=KEPT
// RUN: hip-mlir-opt %t/kept-all.mlir --ggml-symbolize-shapes | FileCheck %s --check-prefix=FULL
// RUN: hip-mlir-opt %t/window.mlir --ggml-symbolize-shapes | FileCheck %s --check-prefix=WINDOW
// RUN: hip-mlir-opt %t/repeat-one.mlir --ggml-symbolize-shapes | FileCheck %s --check-prefix=REPEAT-ONE
// RUN: hip-mlir-opt %t/repeat-tiled.mlir --ggml-symbolize-shapes | FileCheck %s --check-prefix=REPEAT-TILED
// RUN: hip-mlir-opt %t/cont-kept.mlir --ggml-symbolize-shapes | FileCheck %s --check-prefix=CONT-KEPT
// RUN: hip-mlir-opt %t/cont-read.mlir --ggml-symbolize-shapes | FileCheck %s --check-prefix=CONT-READ
// RUN: hip-mlir-opt %t/permuted-free.mlir --ggml-symbolize-shapes | FileCheck %s --check-prefix=PERMUTED-FREE
// RUN: hip-mlir-opt %t/reshape-two.mlir --ggml-symbolize-shapes | FileCheck %s --check-prefix=RESHAPE-TWO
// RUN: hip-mlir-opt %t/unit-axis.mlir --ggml-symbolize-shapes | FileCheck %s --check-prefix=UNIT-AXIS
// RUN: hip-mlir-opt %t/rows-in-blocks.mlir --ggml-symbolize-shapes | FileCheck %s --check-prefix=ROWS-IN-BLOCKS
// RUN: hip-mlir-opt %t/copy.mlir --ggml-symbolize-shapes | FileCheck %s --check-prefix=COPY
// RUN: hip-mlir-opt %t/image-infer.mlir --ggml-symbolize-shapes | FileCheck %s --check-prefix=IMAGE-INFER
// RUN: hip-mlir-opt %t/image.mlir --ggml-symbolize-shapes | FileCheck %s --check-prefix=IMAGE
// RUN: hip-mlir-opt %t/grid-infer.mlir --ggml-symbolize-shapes | FileCheck %s --check-prefix=GRID-INFER
// RUN: hip-mlir-opt %t/grid.mlir --ggml-symbolize-shapes | FileCheck %s --check-prefix=GRID
// RUN: hip-mlir-opt %t/pooled-infer.mlir --ggml-symbolize-shapes | FileCheck %s --check-prefix=POOLED-INFER
// RUN: hip-mlir-opt %t/pooled.mlir --ggml-symbolize-shapes | FileCheck %s --check-prefix=POOLED
// RUN: hip-mlir-opt %t/scan-tail.mlir --ggml-symbolize-shapes | FileCheck %s --check-prefix=SCAN-TAIL

//--- derive.mlir
// The capture ran four tokens through a two-wide embedding of eight rows and
// one three-column projection, so every extent below is either four -- the
// request size -- or a property of the model. The module says where the
// request size enters: the first extent of the input named "tokens".

// What was derived is the layout, and a value's layout is its type. Four
// distinct ones survive; every other value shares them.

// DERIVE-DAG: #[[SEED:layout[0-9]*]] = #ggml.layout<ne = [1*token_count, 1, 1, 1], nb = [4, 4*token_count, 4*token_count, 4*token_count], offset = 0>
// DERIVE-DAG: #[[TABLE:layout[0-9]*]] = #ggml.layout<ne = [2, 8, 1, 1], nb = [4, 8, 64, 64], offset = 0>
// DERIVE-DAG: #[[GATHERED:layout[0-9]*]] = #ggml.layout<ne = [2, 1*token_count, 1, 1], nb = [4, 8, 8*token_count, 8*token_count], offset = 0>
// DERIVE-DAG: #[[PROJECTED:layout[0-9]*]] = #ggml.layout<ne = [3, 1*token_count, 1, 1], nb = [4, 12, 12*token_count, 12*token_count], offset = 0>

// The seed: the request size enters here and nowhere else. A weight's extents
// are the model's, which no request changes.
// DERIVE-LABEL: func.func @main_graph(
// DERIVE-SAME: %arg0: tensor<1x1x1x?xi32, #[[SEED]]>
// DERIVE-SAME: %arg1: tensor<1x1x8x2xf32, #[[TABLE]]>

// The result is the value returned there, which the type now says outright.
// DERIVE-SAME: -> (tensor<1x1x?x3xf32, #[[PROJECTED]]>

// The gather takes its width from the table and its height from the indices.
// DERIVE: ggml.get_rows
// DERIVE-SAME: -> tensor<1x1x?x2xf32, #[[GATHERED]]>

// The projection replaces the reduction axis with the weight's output width
// and carries the activation's height through.
// DERIVE: ggml.mul_mat
// DERIVE-SAME: -> tensor<1x1x?x3xf32, #[[PROJECTED]]>

#tokens = #ggml.layout<ne = [4, 1, 1, 1], nb = [4, 16, 16, 16], offset = 0>
#table = #ggml.layout<ne = [2, 8, 1, 1], nb = [4, 8, 64, 64], offset = 0>
#rows = #ggml.layout<ne = [2, 4, 1, 1], nb = [4, 8, 32, 32], offset = 0>
#weight = #ggml.layout<ne = [2, 3, 1, 1], nb = [4, 8, 24, 24], offset = 0>
#projected = #ggml.layout<ne = [3, 4, 1, 1], nb = [4, 12, 48, 48], offset = 0>

module attributes {ggml.symbols = [{name = "token_count", type = "index",
    minimum = 1 : i64, maximum = 512 : i64,
    inputs = [{input = "tokens", dimension = 0 : i64, scale = 1 : i64}]}]} {
func.func @main_graph(%tokens: tensor<1x1x1x4xi32, #tokens> {
      ggml.io_kind = "runtime", ggml.io_name = "runtime.0",
      ggml.source_name = "tokens", ggml.value_id = 1 : i64},
    %table: tensor<1x1x8x2xf32, #table> {
      ggml.io_kind = "runtime", ggml.io_name = "runtime.1",
      ggml.source_name = "token_embd.weight", ggml.value_id = 0 : i64},
    %weight: tensor<1x1x3x2xf32, #weight> {
      ggml.io_kind = "runtime", ggml.io_name = "runtime.2",
      ggml.source_name = "blk.0.attn_q.weight", ggml.value_id = 3 : i64})
    -> (tensor<1x1x4x3xf32, #projected> {
      ggml.io_kind = "output", ggml.io_name = "output.0", ggml.value_id = 4 : i64}) {
  %rows = "ggml.get_rows"(%table, %tokens) {
    ggml.value_id = 2 : i64
  } : (tensor<1x1x8x2xf32, #table>, tensor<1x1x1x4xi32, #tokens>) -> tensor<1x1x4x2xf32, #rows>

  %projected = "ggml.mul_mat"(%weight, %rows)
    <{precision = #ggml.compute_precision<default>, hint = 0 : i64}> {
    ggml.value_id = 4 : i64
  } : (tensor<1x1x3x2xf32, #weight>, tensor<1x1x4x2xf32, #rows>) -> tensor<1x1x4x3xf32, #projected>

  return %projected : tensor<1x1x4x3xf32, #projected>
}
}

//--- contradiction.mlir
// The gather's recorded strides are not the ones its extents imply, so the
// derivation fails on the graph that produced it rather than emitting a layout
// nothing observed.
//
// The contradiction is in the strides and not the extents, because an extent
// no longer has anywhere to hide: `#ggml.layout` requires `ne` to be the shape
// reversed, and `ggml.get_rows`' own verifier requires the result's rows to be
// the indices'. A wrong height is refused before this pass runs. Nothing checks
// a stride but this.

// CONTRADICTION: 'ggml.get_rows' op derived stride 32 at dimension 2 but the capture observed 40

#tokens = #ggml.layout<ne = [4, 1, 1, 1], nb = [4, 16, 16, 16], offset = 0>
#table = #ggml.layout<ne = [2, 8, 1, 1], nb = [4, 8, 64, 64], offset = 0>
#rows = #ggml.layout<ne = [2, 4, 1, 1], nb = [4, 8, 40, 40], offset = 0>

module attributes {ggml.symbols = [{name = "token_count", type = "index",
    minimum = 1 : i64, maximum = 512 : i64,
    inputs = [{input = "tokens", dimension = 0 : i64, scale = 1 : i64}]}]} {
func.func @main_graph(%tokens: tensor<1x1x1x4xi32, #tokens> {
      ggml.source_name = "tokens", ggml.value_id = 1 : i64},
    %table: tensor<1x1x8x2xf32, #table> {
      ggml.source_name = "token_embd.weight", ggml.value_id = 0 : i64})
    -> tensor<1x1x4x2xf32, #rows> {
  %rows = "ggml.get_rows"(%table, %tokens) {
    ggml.value_id = 2 : i64
  } : (tensor<1x1x8x2xf32, #table>, tensor<1x1x1x4xi32, #tokens>) -> tensor<1x1x4x2xf32, #rows>
  return %rows : tensor<1x1x4x2xf32, #rows>
}
}

//--- no-seed.mlir
// A symbol the module declares and no input carries is nowhere for a request
// size to enter, so there is nothing to recover and every extent would
// silently stay constant.

// NO-SEED: no runtime input declares a request-dependent extent

#table = #ggml.layout<ne = [2, 8, 1, 1], nb = [4, 8, 64, 64], offset = 0>

module attributes {ggml.symbols = [{name = "token_count", type = "index",
    minimum = 1 : i64, maximum = 512 : i64,
    inputs = [{input = "tokens", dimension = 0 : i64, scale = 1 : i64}]}]} {
func.func @main_graph(%table: tensor<1x1x8x2xf32, #table> {
      ggml.source_name = "token_embd.weight", ggml.value_id = 0 : i64})
    -> tensor<1x1x8x2xf32, #table> {
  return %table : tensor<1x1x8x2xf32, #table>
}
}

//--- sliced.mlir
// A view of part of its source. GGML records the offset, the four extents and
// the four strides its caller asked for, and none of them follow from
// anything, so the recovery is by stride: a dimension stepping by one of the
// source's strides is walking that dimension of the source, and either spans
// the whole of it -- symbol and all -- or a constant part of it.
//
// Both views below step the same way and differ only in where they start:
// one takes the first column of every row, the other the second.

// SLICED-DAG: #[[GATHERED:layout[0-9]*]] = #ggml.layout<ne = [2, 1*token_count, 1, 1], nb = [4, 8, 8*token_count, 8*token_count], offset = 0>
// SLICED-DAG: #[[FIRST:layout[0-9]*]] = #ggml.layout<ne = [1, 1*token_count, 1, 1], nb = [4, 8, 8*token_count, 8*token_count], offset = 0>
// SLICED-DAG: #[[SECOND:layout[0-9]*]] = #ggml.layout<ne = [1, 1*token_count, 1, 1], nb = [4, 8, 8*token_count, 8*token_count], offset = 4>

// SLICED-LABEL: func.func @main_graph(

// The height is the whole of the source's, so it is the source's expression.
// The width is one of two, so it is the number the caller chose.
// SLICED: ggml.get_rows
// SLICED-SAME: -> tensor<1x1x?x2xf32, #[[GATHERED]]>
// SLICED: ggml.view
// SLICED-SAME: -> tensor<1x1x?x1xf32, #[[FIRST]]>
// SLICED: ggml.view
// SLICED-SAME: -> tensor<1x1x?x1xf32, #[[SECOND]]>

#tokens = #ggml.layout<ne = [4, 1, 1, 1], nb = [4, 16, 16, 16], offset = 0>
#table = #ggml.layout<ne = [2, 8, 1, 1], nb = [4, 8, 64, 64], offset = 0>
#gathered = #ggml.layout<ne = [2, 4, 1, 1], nb = [4, 8, 32, 32], offset = 0>
#first = #ggml.layout<ne = [1, 4, 1, 1], nb = [4, 8, 32, 32], offset = 0>
#second = #ggml.layout<ne = [1, 4, 1, 1], nb = [4, 8, 32, 32], offset = 4>

module attributes {ggml.symbols = [{name = "token_count", type = "index",
    minimum = 1 : i64, maximum = 512 : i64,
    inputs = [{input = "tokens", dimension = 0 : i64, scale = 1 : i64}]}]} {
func.func @main_graph(%tokens: tensor<1x1x1x4xi32, #tokens> {
      ggml.source_name = "tokens", ggml.value_id = 1 : i64},
    %table: tensor<1x1x8x2xf32, #table> {
      ggml.source_name = "token_embd.weight", ggml.value_id = 0 : i64})
    -> (tensor<1x1x4x1xf32, #first>, tensor<1x1x4x1xf32, #second>) {
  %gathered = "ggml.get_rows"(%table, %tokens) {
    ggml.value_id = 2 : i64
  } : (tensor<1x1x8x2xf32, #table>, tensor<1x1x1x4xi32, #tokens>) -> tensor<1x1x4x2xf32, #gathered>
  %first = "ggml.view"(%gathered) {
    ggml.value_id = 3 : i64
  } : (tensor<1x1x4x2xf32, #gathered>) -> tensor<1x1x4x1xf32, #first>
  %second = "ggml.view"(%gathered) {
    ggml.value_id = 4 : i64
  } : (tensor<1x1x4x2xf32, #gathered>) -> tensor<1x1x4x1xf32, #second>
  return %first, %second : tensor<1x1x4x1xf32, #first>, tensor<1x1x4x1xf32, #second>
}
}

//--- nested.mlir
// A view of a view. GGML measures both offsets from the storage they share,
// but the second view's operand is the first: it begins four bytes into the
// first, which begins eight bytes into the rows, so it is at twelve -- not at
// the twenty its own offset added to its operand's would make.

// NESTED-DAG: #[[TAIL:layout[0-9]*]] = #ggml.layout<ne = [2, 1*token_count, 1, 1], nb = [4, 16, 16*token_count, 16*token_count], offset = 8>
// NESTED-DAG: #[[LAST:layout[0-9]*]] = #ggml.layout<ne = [1, 1*token_count, 1, 1], nb = [4, 16, 16*token_count, 16*token_count], offset = 12>

// NESTED-LABEL: func.func @main_graph(
// NESTED: ggml.view
// NESTED-SAME: -> tensor<1x1x?x2xf32, #[[TAIL]]>
// NESTED: ggml.view
// NESTED-SAME: -> tensor<1x1x?x1xf32, #[[LAST]]>

#tokens = #ggml.layout<ne = [4, 1, 1, 1], nb = [4, 16, 16, 16], offset = 0>
#table = #ggml.layout<ne = [4, 8, 1, 1], nb = [4, 16, 128, 128], offset = 0>
#gathered = #ggml.layout<ne = [4, 4, 1, 1], nb = [4, 16, 64, 64], offset = 0>
#tail = #ggml.layout<ne = [2, 4, 1, 1], nb = [4, 16, 64, 64], offset = 8>
#last = #ggml.layout<ne = [1, 4, 1, 1], nb = [4, 16, 64, 64], offset = 12>

module attributes {ggml.symbols = [{name = "token_count", type = "index",
    minimum = 1 : i64, maximum = 512 : i64,
    inputs = [{input = "tokens", dimension = 0 : i64, scale = 1 : i64}]}]} {
func.func @main_graph(%tokens: tensor<1x1x1x4xi32, #tokens> {
      ggml.source_name = "tokens", ggml.value_id = 1 : i64},
    %table: tensor<1x1x8x4xf32, #table> {
      ggml.source_name = "token_embd.weight", ggml.value_id = 0 : i64})
    -> tensor<1x1x4x1xf32, #last> {
  %gathered = "ggml.get_rows"(%table, %tokens) {
    ggml.value_id = 2 : i64
  } : (tensor<1x1x8x4xf32, #table>, tensor<1x1x1x4xi32, #tokens>) -> tensor<1x1x4x4xf32, #gathered>
  %tail = "ggml.view"(%gathered) {
    ggml.value_id = 3 : i64
  } : (tensor<1x1x4x4xf32, #gathered>) -> tensor<1x1x4x2xf32, #tail>
  %last = "ggml.view"(%tail) {
    ggml.value_id = 4 : i64
  } : (tensor<1x1x4x2xf32, #tail>) -> tensor<1x1x4x1xf32, #last>
  return %last : tensor<1x1x4x1xf32, #last>
}
}

//--- top-k-whole.mlir
// A top-k captured as long as its row (llama.cpp's min(blocks, budget), the
// blocks fewer than the budget) keeps the whole row at any length the graph is
// reused for: its k is the row's, not the eight the capture saw.

// TOP-K-WHOLE: #[[PICKS:layout[0-9]*]] = #ggml.layout<ne = [1*blocks, 2, 1, 1], nb = [4, 4*blocks, 8*blocks, 8*blocks], offset = 0>
// TOP-K-WHOLE-LABEL: func.func @main_graph(
// TOP-K-WHOLE: ggml.top_k
// TOP-K-WHOLE-SAME: -> tensor<1x1x2x?xi32, #[[PICKS]]>

#scores = #ggml.layout<ne = [8, 2, 1, 1], nb = [4, 32, 64, 64], offset = 0>
#picks = #ggml.layout<ne = [8, 2, 1, 1], nb = [4, 32, 64, 64], offset = 0>

module attributes {ggml.symbols = [{name = "blocks", type = "index",
    minimum = 1 : i64, maximum = 8 : i64,
    inputs = [{input = "scores", dimension = 0 : i64, scale = 1 : i64}]}]} {
func.func @main_graph(
    %scores: tensor<1x1x2x8xf32, #scores> {ggml.source_name = "scores", ggml.value_id = 0 : i64})
    -> tensor<1x1x2x8xi32, #picks> {
  %picks = "ggml.top_k"(%scores) {
    ggml.value_id = 1 : i64
  } : (tensor<1x1x2x8xf32, #scores>) -> tensor<1x1x2x8xi32, #picks>
  return %picks : tensor<1x1x2x8xi32, #picks>
}
}

//--- one-element.mlir
// An input of one element whose strides are a view's (a scheduler's copy of a
// one-token view keeps the view's): a dimension always of one element steps
// nowhere, so its stride is no contradiction.

// ONE-LABEL: func.func @main_graph(
// ONE: ggml.cont

#tokens = #ggml.layout<ne = [4, 1, 1, 1], nb = [4, 16, 16, 16], offset = 0>
#anchor = #ggml.layout<ne = [1, 1, 1, 1], nb = [4, 8, 8, 8], offset = 0>
#dense = #ggml.layout<ne = [1, 1, 1, 1], nb = [4, 4, 4, 4], offset = 0>

module attributes {ggml.symbols = [{name = "token_count", type = "index",
    minimum = 1 : i64, maximum = 512 : i64,
    inputs = [{input = "tokens", dimension = 0 : i64, scale = 1 : i64}]}]} {
func.func @main_graph(%tokens: tensor<1x1x1x4xi32, #tokens> {
      ggml.source_name = "tokens", ggml.value_id = 1 : i64},
    %anchor: tensor<1x1x1x1xi32, #anchor> {
      ggml.source_name = "anchor", ggml.value_id = 2 : i64})
    -> (tensor<1x1x1x4xi32, #tokens>, tensor<1x1x1x1xi32, #dense>) {
  %copy = "ggml.cont"(%anchor) {
    ggml.value_id = 3 : i64
  } : (tensor<1x1x1x1xi32, #anchor>) -> tensor<1x1x1x1xi32, #dense>
  return %tokens, %copy : tensor<1x1x1x4xi32, #tokens>, tensor<1x1x1x1xi32, #dense>
}
}

//--- ends.mlir
// Views whose starts and lengths nothing records: each is an unknown, and a
// view that reached its source's end in the capture reaches it at every
// size. The last token's row begins a row before the end, however many rows
// there are; the last two columns of each row are two columns, from the
// third-last, of every row; the first two rows of four are two rows at any
// size, the view having ended short of the source.

// ENDS-DAG: #[[LAST:layout[0-9]*]] = #ggml.layout<ne = [3, 1, 1, 1], nb = [4, 12, 12, 12], offset = 12*token_count + -12>
// ENDS-DAG: #[[COLUMNS:layout[0-9]*]] = #ggml.layout<ne = [2, 1*token_count, 1, 1], nb = [4, 12, 12*token_count, 12*token_count], offset = 4>
// ENDS-DAG: #[[FIRST:layout[0-9]*]] = #ggml.layout<ne = [3, 2, 1, 1], nb = [4, 12, 24, 24], offset = 0>

// ENDS-LABEL: func.func @main_graph(
// ENDS: ggml.view
// ENDS-SAME: -> tensor<1x1x1x3xf32, #[[LAST]]>
// ENDS: ggml.view
// ENDS-SAME: -> tensor<1x1x?x2xf32, #[[COLUMNS]]>
// ENDS: ggml.view
// ENDS-SAME: -> tensor<1x1x2x3xf32, #[[FIRST]]>

#tokens = #ggml.layout<ne = [4, 1, 1, 1], nb = [4, 16, 16, 16], offset = 0>
#table = #ggml.layout<ne = [3, 8, 1, 1], nb = [4, 12, 96, 96], offset = 0>
#gathered = #ggml.layout<ne = [3, 4, 1, 1], nb = [4, 12, 48, 48], offset = 0>
#last = #ggml.layout<ne = [3, 1, 1, 1], nb = [4, 12, 12, 12], offset = 36>
#columns = #ggml.layout<ne = [2, 4, 1, 1], nb = [4, 12, 48, 48], offset = 4>
#first = #ggml.layout<ne = [3, 2, 1, 1], nb = [4, 12, 24, 24], offset = 0>

module attributes {ggml.symbols = [{name = "token_count", type = "index",
    minimum = 1 : i64, maximum = 512 : i64,
    inputs = [{input = "tokens", dimension = 0 : i64, scale = 1 : i64}]}]} {
func.func @main_graph(%tokens: tensor<1x1x1x4xi32, #tokens> {
      ggml.source_name = "tokens", ggml.value_id = 1 : i64},
    %table: tensor<1x1x8x3xf32, #table> {
      ggml.source_name = "token_embd.weight", ggml.value_id = 0 : i64})
    -> (tensor<1x1x1x3xf32, #last>, tensor<1x1x4x2xf32, #columns>,
        tensor<1x1x2x3xf32, #first>) {
  %gathered = "ggml.get_rows"(%table, %tokens) {
    ggml.value_id = 2 : i64
  } : (tensor<1x1x8x3xf32, #table>, tensor<1x1x1x4xi32, #tokens>) -> tensor<1x1x4x3xf32, #gathered>
  %last = "ggml.view"(%gathered) {
    ggml.value_id = 3 : i64
  } : (tensor<1x1x4x3xf32, #gathered>) -> tensor<1x1x1x3xf32, #last>
  %columns = "ggml.view"(%gathered) {
    ggml.value_id = 4 : i64
  } : (tensor<1x1x4x3xf32, #gathered>) -> tensor<1x1x4x2xf32, #columns>
  %first = "ggml.view"(%gathered) {
    ggml.value_id = 5 : i64
  } : (tensor<1x1x4x3xf32, #gathered>) -> tensor<1x1x2x3xf32, #first>
  return %last, %columns, %first : tensor<1x1x1x3xf32, #last>, tensor<1x1x4x2xf32, #columns>, tensor<1x1x2x3xf32, #first>
}
}

//--- infer.mlir
// Inferring, every extent of an input is a guess. Keys another backend
// rotated ([width, heads, tokens]) written to a cache as rows ([width *
// heads, tokens]): the row the cache holds is the width times the heads, a
// number, so both are numbers; the tokens are the indices', one class. The
// hidden rows are another, which nothing here relates to the keys: the
// padded logits' fourth row, read at a fixed offset, is there only from three
// of them on.

// INFER: ggml.inferred = {g0 = 16 : i64, g1 = 4 : i64, g2 = "g2", g3 = "g2", g4 = 16 : i64, g5 = "g5"}
// INFER-SAME: g5 = array<i64: 3,

#keys = #ggml.layout<ne = [16, 4, 7, 1], nb = [4, 64, 256, 1792], offset = 0>
#rows = #ggml.layout<ne = [7, 1, 1, 1], nb = [8, 56, 56, 56], offset = 0>
#cache = #ggml.layout<ne = [64, 256, 1, 1], nb = [4, 256, 65536, 65536], offset = 0>
#flat = #ggml.layout<ne = [64, 7, 1, 1], nb = [4, 256, 1792, 1792], offset = 0>
#hidden = #ggml.layout<ne = [16, 7, 1, 1], nb = [4, 64, 448, 448], offset = 0>
#head = #ggml.layout<ne = [16, 8, 1, 1], nb = [4, 64, 512, 512], offset = 0>
#logits = #ggml.layout<ne = [8, 7, 1, 1], nb = [4, 32, 224, 224], offset = 0>
#padded = #ggml.layout<ne = [8, 8, 1, 1], nb = [4, 32, 256, 256], offset = 0>
#row = #ggml.layout<ne = [8, 1, 1, 1], nb = [4, 32, 32, 32], offset = 96>

module attributes {ggml.infer_symbols, ggml.symbols = [
    {name = "g0", inputs = [{input = "keys", dimension = 0 : i64}]},
    {name = "g1", inputs = [{input = "keys", dimension = 1 : i64}]},
    {name = "g2", inputs = [{input = "keys", dimension = 2 : i64}]},
    {name = "g3", inputs = [{input = "rows", dimension = 0 : i64}]},
    {name = "g4", inputs = [{input = "hidden", dimension = 0 : i64}]},
    {name = "g5", inputs = [{input = "hidden", dimension = 1 : i64}]}]} {
func.func @main_graph(%keys: tensor<1x7x4x16xf32, #keys> {
      ggml.source_name = "keys", ggml.value_id = 0 : i64},
    %rows: tensor<1x1x1x7xi64, #rows> {
      ggml.source_name = "rows", ggml.value_id = 1 : i64},
    %cache: tensor<1x1x256x64xf32, #cache> {
      ggml.source_name = "cache", ggml.value_id = 2 : i64},
    %hidden: tensor<1x1x7x16xf32, #hidden> {
      ggml.source_name = "hidden", ggml.value_id = 3 : i64},
    %head: tensor<1x1x8x16xf32, #head> {
      ggml.source_name = "head", ggml.value_id = 4 : i64})
    -> (tensor<1x1x256x64xf32, #cache>, tensor<1x1x1x8xf32, #row>) {
  %flat = "ggml.view"(%keys) {
    ggml.value_id = 5 : i64
  } : (tensor<1x7x4x16xf32, #keys>) -> tensor<1x1x7x64xf32, #flat>
  %written = "ggml.set_rows"(%flat, %rows, %cache) {
    ggml.value_id = 6 : i64
  } : (tensor<1x1x7x64xf32, #flat>, tensor<1x1x1x7xi64, #rows>, tensor<1x1x256x64xf32, #cache>) -> tensor<1x1x256x64xf32, #cache>
  %logits = "ggml.mul_mat"(%head, %hidden)
    <{precision = #ggml.compute_precision<default>, hint = 0 : i64}> {
    ggml.value_id = 7 : i64
  } : (tensor<1x1x8x16xf32, #head>, tensor<1x1x7x16xf32, #hidden>) -> tensor<1x1x7x8xf32, #logits>
  %padded = "ggml.pad"(%logits) <{padding = [0, 0, 0, 1, 0, 0, 0, 0]}> {
    ggml.value_id = 8 : i64
  } : (tensor<1x1x7x8xf32, #logits>) -> tensor<1x1x8x8xf32, #padded>
  %row = "ggml.view"(%padded) {
    ggml.value_id = 9 : i64
  } : (tensor<1x1x8x8xf32, #padded>) -> tensor<1x1x1x8xf32, #row>
  return %written, %row : tensor<1x1x256x64xf32, #cache>, tensor<1x1x1x8xf32, #row>
}
}

//--- kept.mlir
// A step of two tokens keeping the states after each of them, of four
// slots: the rule's result is two attention rows, then four states, and the
// view reads the two it wrote, from the third row. Nothing records that two
// is min(tokens, slots); fewer than the slots, it is the tokens, and the
// states begin after the tokens' rows at any size.

// KEPT: #[[STATES:layout[0-9]*]] = #ggml.layout<ne = [16, 1, 1*token_count, 1], nb = [4, 64, 64, 64*token_count], offset = 16*token_count>
// KEPT-LABEL: func.func @main_graph(
// KEPT: ggml.view
// KEPT-SAME: -> tensor<1x?x1x16xf32, #[[STATES]]>

#qk = #ggml.layout<ne = [4, 1, 2, 1], nb = [4, 16, 16, 32], offset = 0>
#gate = #ggml.layout<ne = [1, 1, 2, 1], nb = [4, 4, 4, 8], offset = 0>
#state = #ggml.layout<ne = [4, 4, 1, 1], nb = [4, 16, 64, 64], offset = 0>
#rule = #ggml.layout<ne = [4, 18, 1, 1], nb = [4, 16, 288, 288], offset = 0>
#kept = #ggml.layout<ne = [16, 1, 2, 1], nb = [4, 64, 64, 128], offset = 32>

module attributes {ggml.symbols = [{name = "token_count", type = "index",
    minimum = 1 : i64, maximum = 512 : i64,
    inputs = [{input = "q", dimension = 2 : i64, scale = 1 : i64},
              {input = "k", dimension = 2 : i64, scale = 1 : i64},
              {input = "v", dimension = 2 : i64, scale = 1 : i64},
              {input = "g", dimension = 2 : i64, scale = 1 : i64},
              {input = "b", dimension = 2 : i64, scale = 1 : i64}]}]} {
func.func @main_graph(
    %q: tensor<1x2x1x4xf32, #qk> {ggml.source_name = "q", ggml.value_id = 0 : i64},
    %k: tensor<1x2x1x4xf32, #qk> {ggml.source_name = "k", ggml.value_id = 1 : i64},
    %v: tensor<1x2x1x4xf32, #qk> {ggml.source_name = "v", ggml.value_id = 2 : i64},
    %g: tensor<1x2x1x1xf32, #gate> {ggml.source_name = "g", ggml.value_id = 3 : i64},
    %b: tensor<1x2x1x1xf32, #gate> {ggml.source_name = "b", ggml.value_id = 4 : i64},
    %s: tensor<1x1x4x4xf32, #state> {ggml.source_name = "s", ggml.value_id = 5 : i64})
    -> tensor<1x2x1x16xf32, #kept> {
  %rule = ggml.gated_delta_net %q, %k, %v, %g, %b, %s
    {state_snapshot_count = 4 : i64, ggml.value_id = 6 : i64}
    : (tensor<1x2x1x4xf32, #qk>, tensor<1x2x1x4xf32, #qk>,
       tensor<1x2x1x4xf32, #qk>, tensor<1x2x1x1xf32, #gate>,
       tensor<1x2x1x1xf32, #gate>, tensor<1x1x4x4xf32, #state>)
      -> tensor<1x1x18x4xf32, #rule>
  %kept = "ggml.view"(%rule) {
    ggml.value_id = 7 : i64
  } : (tensor<1x1x18x4xf32, #rule>) -> tensor<1x2x1x16xf32, #kept>
  return %kept : tensor<1x2x1x16xf32, #kept>
}
}

//--- kept-all.mlir
// The same step of four tokens: as many states as slots, all of them, which
// the view reaching the result's end says - four whatever the tokens.

// FULL: #[[STATES:layout[0-9]*]] = #ggml.layout<ne = [16, 1, 4, 1], nb = [4, 64, 64, 256], offset = 16*token_count>
// FULL-LABEL: func.func @main_graph(
// FULL: ggml.view
// FULL-SAME: -> tensor<1x4x1x16xf32, #[[STATES]]>

#qk = #ggml.layout<ne = [4, 1, 4, 1], nb = [4, 16, 16, 64], offset = 0>
#gate = #ggml.layout<ne = [1, 1, 4, 1], nb = [4, 4, 4, 16], offset = 0>
#state = #ggml.layout<ne = [4, 4, 1, 1], nb = [4, 16, 64, 64], offset = 0>
#rule = #ggml.layout<ne = [4, 20, 1, 1], nb = [4, 16, 320, 320], offset = 0>
#kept = #ggml.layout<ne = [16, 1, 4, 1], nb = [4, 64, 64, 256], offset = 64>

module attributes {ggml.symbols = [{name = "token_count", type = "index",
    minimum = 1 : i64, maximum = 512 : i64,
    inputs = [{input = "q", dimension = 2 : i64, scale = 1 : i64},
              {input = "k", dimension = 2 : i64, scale = 1 : i64},
              {input = "v", dimension = 2 : i64, scale = 1 : i64},
              {input = "g", dimension = 2 : i64, scale = 1 : i64},
              {input = "b", dimension = 2 : i64, scale = 1 : i64}]}]} {
func.func @main_graph(
    %q: tensor<1x4x1x4xf32, #qk> {ggml.source_name = "q", ggml.value_id = 0 : i64},
    %k: tensor<1x4x1x4xf32, #qk> {ggml.source_name = "k", ggml.value_id = 1 : i64},
    %v: tensor<1x4x1x4xf32, #qk> {ggml.source_name = "v", ggml.value_id = 2 : i64},
    %g: tensor<1x4x1x1xf32, #gate> {ggml.source_name = "g", ggml.value_id = 3 : i64},
    %b: tensor<1x4x1x1xf32, #gate> {ggml.source_name = "b", ggml.value_id = 4 : i64},
    %s: tensor<1x1x4x4xf32, #state> {ggml.source_name = "s", ggml.value_id = 5 : i64})
    -> tensor<1x4x1x16xf32, #kept> {
  %rule = ggml.gated_delta_net %q, %k, %v, %g, %b, %s
    {state_snapshot_count = 4 : i64, ggml.value_id = 6 : i64}
    : (tensor<1x4x1x4xf32, #qk>, tensor<1x4x1x4xf32, #qk>,
       tensor<1x4x1x4xf32, #qk>, tensor<1x4x1x1xf32, #gate>,
       tensor<1x4x1x1xf32, #gate>, tensor<1x1x4x4xf32, #state>)
      -> tensor<1x1x20x4xf32, #rule>
  %kept = "ggml.view"(%rule) {
    ggml.value_id = 7 : i64
  } : (tensor<1x1x20x4xf32, #rule>) -> tensor<1x4x1x16xf32, #kept>
  return %kept : tensor<1x4x1x16xf32, #kept>
}
}

//--- window.mlir
// A window over a cache of eight cells, as wide as the step's mask, captured
// over all eight (a reserved graph's): reading a cache to its end says
// nothing of the request, so the window is as wide as the mask at any size,
// not the eight the cache holds.

// WINDOW: #[[WINDOW:layout[0-9]*]] = #ggml.layout<ne = [4, 1*cells, 1, 1], nb = [4, 16, 16*cells, 16*cells], offset = 0>
// WINDOW-LABEL: func.func @main_graph(
// WINDOW: ggml.view
// WINDOW-SAME: -> tensor<1x1x?x4xf32, #[[WINDOW]]>

#cache = #ggml.layout<ne = [4, 8, 1, 1], nb = [4, 16, 128, 128], offset = 0>
#mask = #ggml.layout<ne = [4, 8, 1, 1], nb = [4, 16, 128, 128], offset = 0>

module attributes {ggml.symbols = [{name = "cells", type = "index",
    minimum = 1 : i64, maximum = 8 : i64,
    inputs = [{input = "mask", dimension = 1 : i64, scale = 1 : i64}]}]} {
func.func @main_graph(
    %cache: tensor<1x1x8x4xf32, #cache> {ggml.io_kind = "state", ggml.source_name = "cache", ggml.value_id = 0 : i64},
    %mask: tensor<1x1x8x4xf32, #mask> {ggml.source_name = "mask", ggml.value_id = 1 : i64})
    -> tensor<1x1x8x4xf32, #mask> {
  %window = "ggml.view"(%cache) {
    ggml.value_id = 2 : i64
  } : (tensor<1x1x8x4xf32, #cache>) -> tensor<1x1x8x4xf32, #mask>
  %sum = "ggml.add"(%window, %mask) {
    ggml.value_id = 3 : i64
  } : (tensor<1x1x8x4xf32, #mask>, tensor<1x1x8x4xf32, #mask>) -> tensor<1x1x8x4xf32, #mask>
  return %sum : tensor<1x1x8x4xf32, #mask>
}
}

//--- repeat-one.mlir
// GGML repeats an elementwise operation's second operand into its first a
// whole number of times: the first one row (a step's single token), the
// second is one row too, though it is the rows an index list - a guess even
// at one - picked.

// REPEAT-ONE: ggml.inferred = {g0 = 1 : i64, g1 = "g1"}

#table = #ggml.layout<ne = [4, 5, 1, 1], nb = [4, 16, 80, 80], offset = 0>
#ids = #ggml.layout<ne = [1, 1, 1, 1], nb = [4, 4, 4, 4], offset = 0>
#row = #ggml.layout<ne = [4, 1, 1, 1], nb = [4, 16, 16, 16], offset = 0>

module attributes {ggml.infer_symbols, ggml.symbols = [
    {name = "g0", inputs = [{input = "ids", dimension = 0 : i64}]},
    {name = "g1", inputs = [{input = "table", dimension = 1 : i64}]}]} {
func.func @main_graph(%table: tensor<1x1x5x4xf32, #table> {
      ggml.source_name = "table", ggml.value_id = 0 : i64},
    %ids: tensor<1x1x1x1xi32, #ids> {
      ggml.source_name = "ids", ggml.value_id = 1 : i64},
    %x: tensor<1x1x1x4xf32, #row> {
      ggml.source_name = "x", ggml.value_id = 2 : i64})
    -> tensor<1x1x1x4xf32, #row> {
  %rows = "ggml.get_rows"(%table, %ids) {
    ggml.value_id = 3 : i64
  } : (tensor<1x1x5x4xf32, #table>, tensor<1x1x1x1xi32, #ids>) -> tensor<1x1x1x4xf32, #row>
  %product = "ggml.mul"(%x, %rows) {
    ggml.value_id = 4 : i64
  } : (tensor<1x1x1x4xf32, #row>, tensor<1x1x1x4xf32, #row>) -> tensor<1x1x1x4xf32, #row>
  return %product : tensor<1x1x1x4xf32, #row>
}
}

//--- repeat-tiled.mlir
// A row of a guessed extent the capture saw tiled into a block (a step's one
// row repeated as the block's rows): the block's rows are a size of their
// own, not the guess, and the block read as one row of all its elements
// holds.

// REPEAT-TILED: ggml.inferred = {g0 = "g0"}
// REPEAT-TILED: ggml.repeat
// REPEAT-TILED-SAME: -> tensor<1x1x16x4xf32

#row = #ggml.layout<ne = [4, 1, 1, 1], nb = [4, 16, 16, 16], offset = 0>
#block = #ggml.layout<ne = [4, 16, 1, 1], nb = [4, 16, 256, 256], offset = 0>
#flat = #ggml.layout<ne = [64, 1, 1, 1], nb = [4, 256, 256, 256], offset = 0>

module attributes {ggml.infer_symbols, ggml.symbols = [
    {name = "g0", inputs = [{input = "x", dimension = 1 : i64}]}]} {
func.func @main_graph(%x: tensor<1x1x1x4xf32, #row> {
      ggml.source_name = "x", ggml.value_id = 0 : i64})
    -> tensor<1x1x1x64xf32, #flat> {
  %t = "ggml.repeat"(%x) {ggml.value_id = 1 : i64}
    : (tensor<1x1x1x4xf32, #row>) -> tensor<1x1x16x4xf32, #block>
  %r = "ggml.reshape"(%t) {ggml.value_id = 2 : i64}
    : (tensor<1x1x16x4xf32, #block>) -> tensor<1x1x1x64xf32, #flat>
  return %r : tensor<1x1x1x64xf32, #flat>
}
}

//--- cont-kept.mlir
// A contiguous copy of a transposed window (llama.cpp's convolution input:
// the carried columns and the step's, channels first) that nothing reading it
// decides: redrawn from its source, whose boundaries it keeps.

// CONT-KEPT-DAG: #[[COLUMNS:layout[0-9]*]] = #ggml.layout<ne = [1*tokens + 1, 8, 1, 1], nb = [4, 4*tokens + 4,
// CONT-KEPT: ggml.cont
// CONT-KEPT-SAME: -> tensor<1x1x8x?xf32, #[[COLUMNS]]>

#rows = #ggml.layout<ne = [8, 3, 1, 1], nb = [4, 32, 96, 96], offset = 0>
#one = #ggml.layout<ne = [8, 1, 1, 1], nb = [4, 32, 32, 32], offset = 0>
#all = #ggml.layout<ne = [8, 4, 1, 1], nb = [4, 32, 128, 128], offset = 0>
#cols = #ggml.layout<ne = [4, 8, 1, 1], nb = [32, 4, 128, 128], offset = 0>
#dense = #ggml.layout<ne = [4, 8, 1, 1], nb = [4, 16, 128, 128], offset = 0>

module attributes {ggml.symbols = [
    {name = "tokens", inputs = [{input = "rows", dimension = 1 : i64}]}]} {
func.func @main_graph(%rows: tensor<1x1x3x8xf32, #rows> {
      ggml.source_name = "rows", ggml.value_id = 0 : i64},
    %x: tensor<1x1x1x8xf32, #one> {
      ggml.source_name = "x", ggml.value_id = 1 : i64})
    -> tensor<1x1x8x4xf32, #dense> {
  %a = "ggml.concat"(%rows, %x) {dimension = 1 : i64, ggml.value_id = 2 : i64}
    : (tensor<1x1x3x8xf32, #rows>, tensor<1x1x1x8xf32, #one>) -> tensor<1x1x4x8xf32, #all>
  %p = "ggml.permute"(%a) {axes = [1, 0, 2, 3], ggml.value_id = 3 : i64}
    : (tensor<1x1x4x8xf32, #all>) -> tensor<1x1x8x4xf32, #cols>
  %c = "ggml.cont"(%p) {ggml.value_id = 4 : i64}
    : (tensor<1x1x8x4xf32, #cols>) -> tensor<1x1x8x4xf32, #dense>
  return %c : tensor<1x1x8x4xf32, #dense>
}
}

//--- cont-read.mlir
// A contiguous copy the capture saw as its source's numbers, [4, 4], but
// whose extents its reader decides: a convolution's input has the kernel's
// channels, so the copy is [tokens, 4] (ggml_cont_2d's, not ggml_cont's),
// and the tokens stay the request's.

// CONT-READ-DAG: #[[SOURCE:layout[0-9]*]] = #ggml.layout<ne = [4, 1*tokens, 1, 1]
// CONT-READ-DAG: #[[CONTIG:layout[0-9]*]] = #ggml.layout<ne = [1*tokens, 4, 1, 1]
// CONT-READ: ggml.cont {{.*}} -> tensor<1x1x4x?xf32, #[[CONTIG]]>

#x = #ggml.layout<ne = [4, 4, 1, 1], nb = [4, 16, 64, 64], offset = 0>
#c = #ggml.layout<ne = [4, 4, 1, 1], nb = [4, 16, 64, 64], offset = 0>
#k = #ggml.layout<ne = [3, 4, 1, 1], nb = [4, 12, 48, 48], offset = 0>
#y = #ggml.layout<ne = [4, 2, 1, 1], nb = [4, 16, 32, 32], offset = 0>

module attributes {ggml.symbols = [
    {name = "tokens", inputs = [{input = "x", dimension = 1 : i64}]}]} {
func.func @main_graph(%x: tensor<1x1x4x4xf32, #x> {
      ggml.source_name = "x", ggml.value_id = 0 : i64},
    %k: tensor<1x1x4x3xf32, #k> {
      ggml.source_name = "k", ggml.value_id = 1 : i64})
    -> tensor<1x1x2x4xf32, #y> {
  %c = "ggml.cont"(%x) {ggml.value_id = 2 : i64}
    : (tensor<1x1x4x4xf32, #x>) -> tensor<1x1x4x4xf32, #c>
  %y = "ggml.ssm_conv"(%c, %k) {ggml.value_id = 3 : i64}
    : (tensor<1x1x4x4xf32, #c>, tensor<1x1x4x3xf32, #k>) -> tensor<1x1x2x4xf32, #y>
  return %y : tensor<1x1x2x4xf32, #y>
}
}

//--- permuted-free.mlir
// Past two guessed extents a dimension of one has no dense stride to derive
// (denseStrides keeps its neighbour's); permuted, it is still that
// dimension's, and no stride to compare with what the capture saw.

// PERMUTED-FREE: ggml.inferred = {g0 = "g0", g1 = "g1"}

#rows = #ggml.layout<ne = [4, 3, 2, 1], nb = [4, 16, 48, 96], offset = 0>
#swapped = #ggml.layout<ne = [4, 2, 3, 1], nb = [4, 48, 16, 96], offset = 0>

module attributes {ggml.infer_symbols, ggml.symbols = [
    {name = "g0", inputs = [{input = "rows", dimension = 1 : i64}]},
    {name = "g1", inputs = [{input = "rows", dimension = 2 : i64}]}]} {
func.func @main_graph(%rows: tensor<1x2x3x4xf32, #rows> {
      ggml.source_name = "rows", ggml.value_id = 0 : i64})
    -> tensor<1x3x2x4xf32, #swapped> {
  %swapped = "ggml.permute"(%rows) <{axes = [0, 2, 1, 3]}> {
    ggml.value_id = 1 : i64
  } : (tensor<1x2x3x4xf32, #rows>) -> tensor<1x3x2x4xf32, #swapped>
  return %swapped : tensor<1x3x2x4xf32, #swapped>
}
}

//--- reshape-two.mlir
// A reshape that keeps two guessed extents as they were (a mask of the
// cells by the step's rows) has as many elements either way at any sizes:
// it says nothing of either.

// RESHAPE-TWO: ggml.inferred = {g0 = "g0", g1 = "g1"}

#m = #ggml.layout<ne = [8, 3, 1, 1], nb = [2, 16, 48, 48], offset = 0>

module attributes {ggml.infer_symbols, ggml.symbols = [
    {name = "g0", inputs = [{input = "m", dimension = 0 : i64}]},
    {name = "g1", inputs = [{input = "m", dimension = 1 : i64}]}]} {
func.func @main_graph(%m: tensor<1x1x3x8xf16, #m> {
      ggml.source_name = "m", ggml.value_id = 0 : i64})
    -> tensor<1x1x3x8xf16, #m> {
  %r = "ggml.reshape"(%m) {
    ggml.value_id = 1 : i64
  } : (tensor<1x1x3x8xf16, #m>) -> tensor<1x1x3x8xf16, #m>
  return %r : tensor<1x1x3x8xf16, #m>
}
}

//--- unit-axis.mlir
// A reshape that puts an axis of one between kept extents (the rows of
// embeddings as one stream, then repeated into four) adds the number one,
// not a size of its own: the repeat makes four of it, as its weight has.

// UNIT-AXIS: ggml.inferred = {g0 = "g0"}

#x = #ggml.layout<ne = [8, 3, 1, 1], nb = [4, 32, 96, 96], offset = 0>
#unit = #ggml.layout<ne = [8, 1, 3, 1], nb = [4, 32, 32, 96], offset = 0>
#streams = #ggml.layout<ne = [8, 4, 3, 1], nb = [4, 32, 128, 384], offset = 0>
#w = #ggml.layout<ne = [8, 4, 1, 1], nb = [4, 32, 128, 128], offset = 0>

module attributes {ggml.infer_symbols, ggml.symbols = [
    {name = "g0", inputs = [{input = "x", dimension = 1 : i64}]}]} {
func.func @main_graph(%x: tensor<1x1x3x8xf32, #x> {
      ggml.source_name = "x", ggml.value_id = 0 : i64},
    %w: tensor<1x1x4x8xf32, #w> {
      ggml.source_name = "w", ggml.value_id = 1 : i64})
    -> tensor<1x3x4x8xf32, #streams> {
  %unit = "ggml.reshape"(%x) {
    ggml.value_id = 2 : i64
  } : (tensor<1x1x3x8xf32, #x>) -> tensor<1x3x1x8xf32, #unit>
  %streams = "ggml.repeat"(%unit) {
    ggml.value_id = 3 : i64
  } : (tensor<1x3x1x8xf32, #unit>) -> tensor<1x3x4x8xf32, #streams>
  %scaled = "ggml.mul"(%streams, %w) {
    ggml.value_id = 4 : i64
  } : (tensor<1x3x4x8xf32, #streams>, tensor<1x1x4x8xf32, #w>) -> tensor<1x3x4x8xf32, #streams>
  return %scaled : tensor<1x3x4x8xf32, #streams>
}
}

//--- rows-in-blocks.mlir
// A run of rows split into blocks of four (a sparse attention's keys
// pooled): no extent of the reshape is one of its source's, so the blocks
// are a size of their own - the other input's, the rows four times it - not
// the numbers the capture saw.

// ROWS-IN-BLOCKS: ggml.inferred = {g0 = "g0", g1 = "g1"}

#rows = #ggml.layout<ne = [4, 8, 1, 1], nb = [4, 16, 128, 128], offset = 0>
#blocks = #ggml.layout<ne = [4, 4, 2, 1], nb = [4, 16, 64, 128], offset = 0>
#first = #ggml.layout<ne = [4, 2, 1, 1], nb = [4, 64, 128, 128], offset = 0>
#dense = #ggml.layout<ne = [4, 2, 1, 1], nb = [4, 16, 32, 32], offset = 0>

module attributes {ggml.infer_symbols, ggml.symbols = [
    {name = "g0", inputs = [{input = "rows", dimension = 1 : i64}]},
    {name = "g1", inputs = [{input = "pooled", dimension = 1 : i64}]}]} {
func.func @main_graph(%rows: tensor<1x1x8x4xf32, #rows> {
      ggml.source_name = "rows", ggml.value_id = 0 : i64},
    %pooled: tensor<1x1x2x4xf32, #dense> {
      ggml.source_name = "pooled", ggml.value_id = 1 : i64})
    -> tensor<1x1x2x4xf32, #dense> {
  %blocks = "ggml.reshape"(%rows) {
    ggml.value_id = 2 : i64
  } : (tensor<1x1x8x4xf32, #rows>) -> tensor<1x2x4x4xf32, #blocks>
  %first = "ggml.view"(%blocks) {
    ggml.value_id = 3 : i64
  } : (tensor<1x2x4x4xf32, #blocks>) -> tensor<1x1x2x4xf32, #first>
  %sum = "ggml.add"(%pooled, %first) {
    ggml.value_id = 4 : i64
  } : (tensor<1x1x2x4xf32, #dense>, tensor<1x1x2x4xf32, #first>)
    -> tensor<1x1x2x4xf32, #dense>
  return %sum : tensor<1x1x2x4xf32, #dense>
}
}

//--- copy.mlir
// Inferring, a copy between two inputs of one shape: as many elements on
// both sides, and each extent its counterpart's - which says nothing of
// what either is. The width and the tokens stay two classes.

// COPY: ggml.inferred = {g0 = "g0", g1 = "g1", g2 = "g0", g3 = "g1"}

#rows = #ggml.layout<ne = [64, 6, 1, 1], nb = [4, 256, 1536, 1536], offset = 0>

module attributes {ggml.infer_symbols, ggml.symbols = [
    {name = "g0", inputs = [{input = "src", dimension = 0 : i64}]},
    {name = "g1", inputs = [{input = "src", dimension = 1 : i64}]},
    {name = "g2", inputs = [{input = "dst", dimension = 0 : i64}]},
    {name = "g3", inputs = [{input = "dst", dimension = 1 : i64}]}]} {
func.func @main_graph(
    %src: tensor<1x1x6x64xf32, #rows> {ggml.source_name = "src", ggml.value_id = 0 : i64},
    %dst: tensor<1x1x6x64xf32, #rows> {ggml.source_name = "dst", ggml.value_id = 1 : i64})
    -> tensor<1x1x6x64xf32, #rows> {
  %copied = "ggml.cpy"(%src, %dst) {ggml.value_id = 2 : i64}
      : (tensor<1x1x6x64xf32, #rows>, tensor<1x1x6x64xf32, #rows>) -> tensor<1x1x6x64xf32, #rows>
  return %copied : tensor<1x1x6x64xf32, #rows>
}
}

//--- image-infer.mlir
// Inferring, an image's patches [channels, columns, rows] read as its tokens
// [channels, columns * rows], to which a position each adds a row of a table,
// and read again as the image: the columns and the rows are what the request
// makes, and the positions' count is their product - not a number the
// tokens' would fix, and with it the columns and rows.

// IMAGE-INFER: ggml.inferred = {g0 = 8 : i64, g1 = "g1", g2 = "g2", g3 = "g3"}
// IMAGE-INFER: ggml.inferred_products = {g3 = ["g1", "g2"]}

#patches = #ggml.layout<ne = [8, 3, 2, 1], nb = [4, 32, 96, 192], offset = 0>
#tokens = #ggml.layout<ne = [8, 6, 1, 1], nb = [4, 32, 192, 192], offset = 0>
#table = #ggml.layout<ne = [8, 100, 1, 1], nb = [4, 32, 3200, 3200], offset = 0>
#positions = #ggml.layout<ne = [6, 1, 1, 1], nb = [4, 24, 24, 24], offset = 0>

module attributes {ggml.infer_symbols, ggml.symbols = [
    {name = "g0", inputs = [{input = "patches", dimension = 0 : i64}]},
    {name = "g1", inputs = [{input = "patches", dimension = 1 : i64}]},
    {name = "g2", inputs = [{input = "patches", dimension = 2 : i64}]},
    {name = "g3", inputs = [{input = "positions", dimension = 0 : i64}]}]} {
func.func @main_graph(%patches: tensor<1x2x3x8xf32, #patches> {
      ggml.source_name = "patches", ggml.value_id = 0 : i64},
    %table: tensor<1x1x100x8xf32, #table> {
      ggml.source_name = "table", ggml.value_id = 1 : i64},
    %positions: tensor<1x1x1x6xi32, #positions> {
      ggml.source_name = "positions", ggml.value_id = 2 : i64})
    -> tensor<1x2x3x8xf32, #patches> {
  %tokens = "ggml.reshape"(%patches) {
    ggml.value_id = 3 : i64
  } : (tensor<1x2x3x8xf32, #patches>) -> tensor<1x1x6x8xf32, #tokens>
  %placed = "ggml.get_rows"(%table, %positions) {
    ggml.value_id = 4 : i64
  } : (tensor<1x1x100x8xf32, #table>, tensor<1x1x1x6xi32, #positions>) -> tensor<1x1x6x8xf32, #tokens>
  %sum = "ggml.add"(%tokens, %placed) {
    ggml.value_id = 5 : i64
  } : (tensor<1x1x6x8xf32, #tokens>, tensor<1x1x6x8xf32, #tokens>) -> tensor<1x1x6x8xf32, #tokens>
  %image = "ggml.reshape"(%sum) {
    ggml.value_id = 6 : i64
  } : (tensor<1x1x6x8xf32, #tokens>) -> tensor<1x2x3x8xf32, #patches>
  return %image : tensor<1x2x3x8xf32, #patches>
}
}

//--- image.mlir
// The same graph compiled with the image's columns and rows as symbols and
// the positions' count their declared product: the tokens are the product,
// and read again as the image they split back as they were made - the
// columns first, also where a square image captured both alike.

// IMAGE-DAG: #[[IMAGE:layout[0-9]*]] = #ggml.layout<ne = [8, 1*s0, 1*s1, 1]
// IMAGE-DAG: #[[TOKENS:layout[0-9]*]] = #ggml.layout<ne = [8, 1*s0_s1, 1, 1]
// IMAGE: ggml.reshape %arg0 {{.*}} -> tensor<1x1x?x8xf32, #[[TOKENS]]>
// IMAGE: ggml.reshape %{{.*}} -> tensor<1x?x?x8xf32, #[[IMAGE]]>

#patches = #ggml.layout<ne = [8, 3, 3, 1], nb = [4, 32, 96, 288], offset = 0>
#tokens = #ggml.layout<ne = [8, 9, 1, 1], nb = [4, 32, 288, 288], offset = 0>
#table = #ggml.layout<ne = [8, 100, 1, 1], nb = [4, 32, 3200, 3200], offset = 0>
#positions = #ggml.layout<ne = [9, 1, 1, 1], nb = [4, 36, 36, 36], offset = 0>

module attributes {ggml.symbols = [
    {name = "s0", inputs = [{input = "patches", dimension = 1 : i64}]},
    {name = "s1", inputs = [{input = "patches", dimension = 2 : i64}]},
    {name = "s0_s1", product = ["s0", "s1"],
     inputs = [{input = "positions", dimension = 0 : i64}]}]} {
func.func @main_graph(%patches: tensor<1x3x3x8xf32, #patches> {
      ggml.source_name = "patches", ggml.value_id = 0 : i64},
    %table: tensor<1x1x100x8xf32, #table> {
      ggml.source_name = "table", ggml.value_id = 1 : i64},
    %positions: tensor<1x1x1x9xi32, #positions> {
      ggml.source_name = "positions", ggml.value_id = 2 : i64})
    -> tensor<1x3x3x8xf32, #patches> {
  %tokens = "ggml.reshape"(%patches) {
    ggml.value_id = 3 : i64
  } : (tensor<1x3x3x8xf32, #patches>) -> tensor<1x1x9x8xf32, #tokens>
  %placed = "ggml.get_rows"(%table, %positions) {
    ggml.value_id = 4 : i64
  } : (tensor<1x1x100x8xf32, #table>, tensor<1x1x1x9xi32, #positions>) -> tensor<1x1x9x8xf32, #tokens>
  %sum = "ggml.add"(%tokens, %placed) {
    ggml.value_id = 5 : i64
  } : (tensor<1x1x9x8xf32, #tokens>, tensor<1x1x9x8xf32, #tokens>) -> tensor<1x1x9x8xf32, #tokens>
  %image = "ggml.reshape"(%sum) {
    ggml.value_id = 6 : i64
  } : (tensor<1x1x9x8xf32, #tokens>) -> tensor<1x3x3x8xf32, #patches>
  return %image : tensor<1x3x3x8xf32, #patches>
}
}

//--- grid-infer.mlir
// Inferring, an image's patches (its width and height in whole patches,
// quotients of the input's) merged two by two into rows of patch pairs, to
// which a table of positions fitted to the patches adds a row each - the
// table's grid upscaled to the patches' and merged alike. The upscaled
// grid's extents are chosen ones the graph only says to be as many as the
// patches; that the image is in pairs of patches makes its width and height
// multiples of four, not the numbers the capture saw.

// GRID-INFER: ggml.inferred = {g0 = "%(0+1*%(0+1*g0)/2)/2", g1 = "%(0+1*%(0+1*g1)/2)/2", g2 = 3 : i64}
// GRID-INFER: ggml.inferred_scales = {g0 = 4 : i64, g1 = 4 : i64}

#image = #ggml.layout<ne = [16, 12, 3, 1], nb = [4, 64, 768, 2304], offset = 0>
#kernel = #ggml.layout<ne = [2, 2, 3, 5], nb = [2, 4, 8, 24], offset = 0>
#patches = #ggml.layout<ne = [12, 8, 6, 1], nb = [4, 48, 384, 2304], offset = 0>
#pairs = #ggml.layout<ne = [24, 4, 6, 1], nb = [4, 96, 384, 2304], offset = 0>
#blocks = #ggml.layout<ne = [24, 4, 2, 3], nb = [4, 96, 384, 768], offset = 0>
#merged = #ggml.layout<ne = [24, 2, 4, 3], nb = [4, 384, 96, 768], offset = 0>
#tokens = #ggml.layout<ne = [12, 48, 1, 1], nb = [4, 48, 2304, 2304], offset = 0>
#table = #ggml.layout<ne = [12, 9, 1, 1], nb = [4, 48, 432, 432], offset = 0>
#grid = #ggml.layout<ne = [12, 3, 3, 1], nb = [4, 48, 144, 432], offset = 0>
#planes = #ggml.layout<ne = [3, 3, 12, 1], nb = [48, 144, 4, 432], offset = 0>
#fitted = #ggml.layout<ne = [8, 6, 12, 1], nb = [4, 32, 192, 2304], offset = 0>
#rows = #ggml.layout<ne = [12, 8, 6, 1], nb = [192, 4, 32, 2304], offset = 0>

module attributes {ggml.infer_symbols, ggml.symbols = [
    {name = "g0", inputs = [{input = "image", dimension = 0 : i64}]},
    {name = "g1", inputs = [{input = "image", dimension = 1 : i64}]},
    {name = "g2", inputs = [{input = "image", dimension = 2 : i64}]}]} {
func.func @main_graph(%kernel: tensor<5x3x2x2xf16, #kernel> {
      ggml.source_name = "kernel", ggml.value_id = 0 : i64},
    %image: tensor<1x3x12x16xf32, #image> {
      ggml.source_name = "image", ggml.value_id = 1 : i64},
    %table: tensor<1x1x9x12xf32, #table> {
      ggml.source_name = "table", ggml.value_id = 2 : i64})
    -> tensor<1x1x48x12xf32, #tokens> {
  %patches = "ggml.im2col"(%kernel, %image) {
    stride0 = 2 : i64, stride1 = 2 : i64, padding0 = 0 : i64,
    padding1 = 0 : i64, dilation0 = 1 : i64, dilation1 = 1 : i64,
    two_d = true, ggml.value_id = 3 : i64
  } : (tensor<5x3x2x2xf16, #kernel>, tensor<1x3x12x16xf32, #image>) -> tensor<1x6x8x12xf32, #patches>
  %pairs = "ggml.reshape"(%patches) {ggml.value_id = 4 : i64}
    : (tensor<1x6x8x12xf32, #patches>) -> tensor<1x6x4x24xf32, #pairs>
  %blocks = "ggml.reshape"(%pairs) {ggml.value_id = 5 : i64}
    : (tensor<1x6x4x24xf32, #pairs>) -> tensor<3x2x4x24xf32, #blocks>
  %merged = "ggml.permute"(%blocks) {axes = [0, 2, 1, 3], ggml.value_id = 6 : i64}
    : (tensor<3x2x4x24xf32, #blocks>) -> tensor<3x4x2x24xf32, #merged>
  %tokens = "ggml.cont"(%merged) {ggml.value_id = 7 : i64}
    : (tensor<3x4x2x24xf32, #merged>) -> tensor<1x1x48x12xf32, #tokens>
  %grid = "ggml.reshape"(%table) {ggml.value_id = 8 : i64}
    : (tensor<1x1x9x12xf32, #table>) -> tensor<1x3x3x12xf32, #grid>
  %planes = "ggml.permute"(%grid) {axes = [2, 0, 1, 3], ggml.value_id = 9 : i64}
    : (tensor<1x3x3x12xf32, #grid>) -> tensor<1x12x3x3xf32, #planes>
  %fitted = "ggml.upscale"(%planes) {mode = 257 : i64, ggml.value_id = 10 : i64}
    : (tensor<1x12x3x3xf32, #planes>) -> tensor<1x12x6x8xf32, #fitted>
  %rows = "ggml.permute"(%fitted) {axes = [1, 2, 0, 3], ggml.value_id = 11 : i64}
    : (tensor<1x12x6x8xf32, #fitted>) -> tensor<1x6x8x12xf32, #rows>
  %flat = "ggml.cont"(%rows) {ggml.value_id = 12 : i64}
    : (tensor<1x6x8x12xf32, #rows>) -> tensor<1x1x48x12xf32, #tokens>
  %fpairs = "ggml.cont"(%flat) {ggml.value_id = 13 : i64}
    : (tensor<1x1x48x12xf32, #tokens>) -> tensor<1x6x4x24xf32, #pairs>
  %fblocks = "ggml.reshape"(%fpairs) {ggml.value_id = 14 : i64}
    : (tensor<1x6x4x24xf32, #pairs>) -> tensor<3x2x4x24xf32, #blocks>
  %fmerged = "ggml.permute"(%fblocks) {axes = [0, 2, 1, 3], ggml.value_id = 15 : i64}
    : (tensor<3x2x4x24xf32, #blocks>) -> tensor<3x4x2x24xf32, #merged>
  %placed = "ggml.cont"(%fmerged) {ggml.value_id = 16 : i64}
    : (tensor<3x4x2x24xf32, #merged>) -> tensor<1x1x48x12xf32, #tokens>
  %sum = "ggml.add"(%tokens, %placed) {ggml.value_id = 17 : i64}
    : (tensor<1x1x48x12xf32, #tokens>, tensor<1x1x48x12xf32, #tokens>) -> tensor<1x1x48x12xf32, #tokens>
  return %sum : tensor<1x1x48x12xf32, #tokens>
}
}

//--- grid.mlir
// The same graph compiled with the image's width and height in fours as
// symbols: the fitted grid is the patches' columns and rows, and the tokens
// four times their product.

// GRID-DAG: #[[TOKENS:layout[0-9]*]] = #ggml.layout<ne = [12, 4*s0_s1, 1, 1]
// GRID-DAG: #[[FITTED:layout[0-9]*]] = #ggml.layout<ne = [2*s0, 2*s1, 12, 1]
// GRID: ggml.upscale {{.*}} -> tensor<1x12x?x?xf32, #[[FITTED]]>
// GRID: ggml.add {{.*}} -> tensor<1x1x?x12xf32, #[[TOKENS]]>

#image = #ggml.layout<ne = [16, 12, 3, 1], nb = [4, 64, 768, 2304], offset = 0>
#kernel = #ggml.layout<ne = [2, 2, 3, 5], nb = [2, 4, 8, 24], offset = 0>
#patches = #ggml.layout<ne = [12, 8, 6, 1], nb = [4, 48, 384, 2304], offset = 0>
#pairs = #ggml.layout<ne = [24, 4, 6, 1], nb = [4, 96, 384, 2304], offset = 0>
#blocks = #ggml.layout<ne = [24, 4, 2, 3], nb = [4, 96, 384, 768], offset = 0>
#merged = #ggml.layout<ne = [24, 2, 4, 3], nb = [4, 384, 96, 768], offset = 0>
#tokens = #ggml.layout<ne = [12, 48, 1, 1], nb = [4, 48, 2304, 2304], offset = 0>
#table = #ggml.layout<ne = [12, 9, 1, 1], nb = [4, 48, 432, 432], offset = 0>
#grid = #ggml.layout<ne = [12, 3, 3, 1], nb = [4, 48, 144, 432], offset = 0>
#planes = #ggml.layout<ne = [3, 3, 12, 1], nb = [48, 144, 4, 432], offset = 0>
#fitted = #ggml.layout<ne = [8, 6, 12, 1], nb = [4, 32, 192, 2304], offset = 0>
#rows = #ggml.layout<ne = [12, 8, 6, 1], nb = [192, 4, 32, 2304], offset = 0>

module attributes {ggml.symbols = [
    {name = "s0", inputs = [{input = "image", dimension = 0 : i64, scale = 4 : i64}]},
    {name = "s1", inputs = [{input = "image", dimension = 1 : i64, scale = 4 : i64}]},
    {name = "s0_s1", product = ["s0", "s1"]}]} {
func.func @main_graph(%kernel: tensor<5x3x2x2xf16, #kernel> {
      ggml.source_name = "kernel", ggml.value_id = 0 : i64},
    %image: tensor<1x3x12x16xf32, #image> {
      ggml.source_name = "image", ggml.value_id = 1 : i64},
    %table: tensor<1x1x9x12xf32, #table> {
      ggml.source_name = "table", ggml.value_id = 2 : i64})
    -> tensor<1x1x48x12xf32, #tokens> {
  %patches = "ggml.im2col"(%kernel, %image) {
    stride0 = 2 : i64, stride1 = 2 : i64, padding0 = 0 : i64,
    padding1 = 0 : i64, dilation0 = 1 : i64, dilation1 = 1 : i64,
    two_d = true, ggml.value_id = 3 : i64
  } : (tensor<5x3x2x2xf16, #kernel>, tensor<1x3x12x16xf32, #image>) -> tensor<1x6x8x12xf32, #patches>
  %pairs = "ggml.reshape"(%patches) {ggml.value_id = 4 : i64}
    : (tensor<1x6x8x12xf32, #patches>) -> tensor<1x6x4x24xf32, #pairs>
  %blocks = "ggml.reshape"(%pairs) {ggml.value_id = 5 : i64}
    : (tensor<1x6x4x24xf32, #pairs>) -> tensor<3x2x4x24xf32, #blocks>
  %merged = "ggml.permute"(%blocks) {axes = [0, 2, 1, 3], ggml.value_id = 6 : i64}
    : (tensor<3x2x4x24xf32, #blocks>) -> tensor<3x4x2x24xf32, #merged>
  %tokens = "ggml.cont"(%merged) {ggml.value_id = 7 : i64}
    : (tensor<3x4x2x24xf32, #merged>) -> tensor<1x1x48x12xf32, #tokens>
  %grid = "ggml.reshape"(%table) {ggml.value_id = 8 : i64}
    : (tensor<1x1x9x12xf32, #table>) -> tensor<1x3x3x12xf32, #grid>
  %planes = "ggml.permute"(%grid) {axes = [2, 0, 1, 3], ggml.value_id = 9 : i64}
    : (tensor<1x3x3x12xf32, #grid>) -> tensor<1x12x3x3xf32, #planes>
  %fitted = "ggml.upscale"(%planes) {mode = 257 : i64, ggml.value_id = 10 : i64}
    : (tensor<1x12x3x3xf32, #planes>) -> tensor<1x12x6x8xf32, #fitted>
  %rows = "ggml.permute"(%fitted) {axes = [1, 2, 0, 3], ggml.value_id = 11 : i64}
    : (tensor<1x12x6x8xf32, #fitted>) -> tensor<1x6x8x12xf32, #rows>
  %flat = "ggml.cont"(%rows) {ggml.value_id = 12 : i64}
    : (tensor<1x6x8x12xf32, #rows>) -> tensor<1x1x48x12xf32, #tokens>
  %fpairs = "ggml.cont"(%flat) {ggml.value_id = 13 : i64}
    : (tensor<1x1x48x12xf32, #tokens>) -> tensor<1x6x4x24xf32, #pairs>
  %fblocks = "ggml.reshape"(%fpairs) {ggml.value_id = 14 : i64}
    : (tensor<1x6x4x24xf32, #pairs>) -> tensor<3x2x4x24xf32, #blocks>
  %fmerged = "ggml.permute"(%fblocks) {axes = [0, 2, 1, 3], ggml.value_id = 15 : i64}
    : (tensor<3x2x4x24xf32, #blocks>) -> tensor<3x4x2x24xf32, #merged>
  %placed = "ggml.cont"(%fmerged) {ggml.value_id = 16 : i64}
    : (tensor<3x4x2x24xf32, #merged>) -> tensor<1x1x48x12xf32, #tokens>
  %sum = "ggml.add"(%tokens, %placed) {ggml.value_id = 17 : i64}
    : (tensor<1x1x48x12xf32, #tokens>, tensor<1x1x48x12xf32, #tokens>) -> tensor<1x1x48x12xf32, #tokens>
  return %sum : tensor<1x1x48x12xf32, #tokens>
}
}

//--- pooled-infer.mlir
// Inferring, an image's patches as its tokens, to which a position each adds
// a row of a table, read back as the image's columns and rows and pooled in
// threes: the image is a multiple of six wide and high, and the positions'
// count - which the graph only reads as the tokens, split back as they were
// made - nine times the product of the image's sizes in sixes.

// POOLED-INFER: ggml.inferred = {g0 = "%(0+1*%(0+1*g0)/2)/3", g1 = "%(0+1*%(0+1*g1)/2)/3", g2 = 2 : i64, g3 = "g3"}
// POOLED-INFER: ggml.inferred_product_scales = {g3 = 9 : i64}
// POOLED-INFER: ggml.inferred_products = {g3 = ["%(0+1*%(0+1*g0)/2)/3", "%(0+1*%(0+1*g1)/2)/3"]}
// POOLED-INFER: ggml.inferred_scales = {g0 = 6 : i64, g1 = 6 : i64}

#image = #ggml.layout<ne = [30, 24, 2, 1], nb = [4, 120, 2880, 5760], offset = 0>
#kernel = #ggml.layout<ne = [2, 2, 2, 4], nb = [2, 4, 8, 16], offset = 0>
#patches = #ggml.layout<ne = [8, 15, 12, 1], nb = [4, 32, 480, 5760], offset = 0>
#tokens = #ggml.layout<ne = [8, 180, 1, 1], nb = [4, 32, 5760, 5760], offset = 0>
#table = #ggml.layout<ne = [8, 400, 1, 1], nb = [4, 32, 12800, 12800], offset = 0>
#positions = #ggml.layout<ne = [180, 1, 1, 1], nb = [4, 720, 720, 720], offset = 0>
#columns = #ggml.layout<ne = [180, 8, 1, 1], nb = [32, 4, 5760, 5760], offset = 0>
#grid = #ggml.layout<ne = [15, 12, 8, 1], nb = [4, 60, 720, 5760], offset = 0>
#pooled = #ggml.layout<ne = [5, 4, 8, 1], nb = [4, 20, 80, 640], offset = 0>
#merged = #ggml.layout<ne = [20, 8, 1, 1], nb = [4, 80, 640, 640], offset = 0>

module attributes {ggml.infer_symbols, ggml.symbols = [
    {name = "g0", inputs = [{input = "image", dimension = 0 : i64}]},
    {name = "g1", inputs = [{input = "image", dimension = 1 : i64}]},
    {name = "g2", inputs = [{input = "image", dimension = 2 : i64}]},
    {name = "g3", inputs = [{input = "positions", dimension = 0 : i64}]}]} {
func.func @main_graph(%kernel: tensor<4x2x2x2xf16, #kernel> {
      ggml.source_name = "kernel", ggml.value_id = 0 : i64},
    %image: tensor<1x2x24x30xf32, #image> {
      ggml.source_name = "image", ggml.value_id = 1 : i64},
    %table: tensor<1x1x400x8xf32, #table> {
      ggml.source_name = "table", ggml.value_id = 2 : i64},
    %positions: tensor<1x1x1x180xi32, #positions> {
      ggml.source_name = "positions", ggml.value_id = 3 : i64})
    -> tensor<1x1x8x20xf32, #merged> {
  %patches = "ggml.im2col"(%kernel, %image) {
    stride0 = 2 : i64, stride1 = 2 : i64, padding0 = 0 : i64,
    padding1 = 0 : i64, dilation0 = 1 : i64, dilation1 = 1 : i64,
    two_d = true, ggml.value_id = 4 : i64
  } : (tensor<4x2x2x2xf16, #kernel>, tensor<1x2x24x30xf32, #image>) -> tensor<1x12x15x8xf32, #patches>
  %tokens = "ggml.reshape"(%patches) {ggml.value_id = 5 : i64}
    : (tensor<1x12x15x8xf32, #patches>) -> tensor<1x1x180x8xf32, #tokens>
  %placed = "ggml.get_rows"(%table, %positions) {ggml.value_id = 6 : i64}
    : (tensor<1x1x400x8xf32, #table>, tensor<1x1x1x180xi32, #positions>) -> tensor<1x1x180x8xf32, #tokens>
  %sum = "ggml.add"(%tokens, %placed) {ggml.value_id = 7 : i64}
    : (tensor<1x1x180x8xf32, #tokens>, tensor<1x1x180x8xf32, #tokens>) -> tensor<1x1x180x8xf32, #tokens>
  %columns = "ggml.permute"(%sum) {axes = [1, 0, 2, 3], ggml.value_id = 8 : i64}
    : (tensor<1x1x180x8xf32, #tokens>) -> tensor<1x1x8x180xf32, #columns>
  %grid = "ggml.cont"(%columns) {ggml.value_id = 9 : i64}
    : (tensor<1x1x8x180xf32, #columns>) -> tensor<1x8x12x15xf32, #grid>
  %pooled = "ggml.pool_2d"(%grid) {pool_kind = #ggml.pool_kind<average>,
    kernel0 = 3 : i64, kernel1 = 3 : i64, stride0 = 3 : i64, stride1 = 3 : i64,
    padding0 = 0 : i64, padding1 = 0 : i64, ggml.value_id = 10 : i64}
    : (tensor<1x8x12x15xf32, #grid>) -> tensor<1x8x4x5xf32, #pooled>
  %merged = "ggml.reshape"(%pooled) {ggml.value_id = 11 : i64}
    : (tensor<1x8x4x5xf32, #pooled>) -> tensor<1x1x8x20xf32, #merged>
  return %merged : tensor<1x1x8x20xf32, #merged>
}
}

//--- pooled.mlir
// The same graph compiled with the image's sizes in sixes as symbols and the
// positions nine times their product.

// POOLED-DAG: #[[WINDOWS:layout[0-9]*]] = #ggml.layout<ne = [3*s0, 3*s1, 8, 1]
// POOLED-DAG: #[[AVERAGES:layout[0-9]*]] = #ggml.layout<ne = [1*s0, 1*s1, 8, 1]
// POOLED: ggml.pool_2d {{.*}} : (tensor<1x8x?x?xf32, #[[WINDOWS]]>) -> tensor<1x8x?x?xf32, #[[AVERAGES]]>

#image = #ggml.layout<ne = [30, 24, 2, 1], nb = [4, 120, 2880, 5760], offset = 0>
#kernel = #ggml.layout<ne = [2, 2, 2, 4], nb = [2, 4, 8, 16], offset = 0>
#patches = #ggml.layout<ne = [8, 15, 12, 1], nb = [4, 32, 480, 5760], offset = 0>
#tokens = #ggml.layout<ne = [8, 180, 1, 1], nb = [4, 32, 5760, 5760], offset = 0>
#table = #ggml.layout<ne = [8, 400, 1, 1], nb = [4, 32, 12800, 12800], offset = 0>
#positions = #ggml.layout<ne = [180, 1, 1, 1], nb = [4, 720, 720, 720], offset = 0>
#columns = #ggml.layout<ne = [180, 8, 1, 1], nb = [32, 4, 5760, 5760], offset = 0>
#grid = #ggml.layout<ne = [15, 12, 8, 1], nb = [4, 60, 720, 5760], offset = 0>
#pooled = #ggml.layout<ne = [5, 4, 8, 1], nb = [4, 20, 80, 640], offset = 0>
#merged = #ggml.layout<ne = [20, 8, 1, 1], nb = [4, 80, 640, 640], offset = 0>

module attributes {ggml.symbols = [
    {name = "s0", inputs = [{input = "image", dimension = 0 : i64, scale = 6 : i64}]},
    {name = "s1", inputs = [{input = "image", dimension = 1 : i64, scale = 6 : i64}]},
    {name = "s0_s1", product = ["s0", "s1"],
     inputs = [{input = "positions", dimension = 0 : i64, scale = 9 : i64}]}]} {
func.func @main_graph(%kernel: tensor<4x2x2x2xf16, #kernel> {
      ggml.source_name = "kernel", ggml.value_id = 0 : i64},
    %image: tensor<1x2x24x30xf32, #image> {
      ggml.source_name = "image", ggml.value_id = 1 : i64},
    %table: tensor<1x1x400x8xf32, #table> {
      ggml.source_name = "table", ggml.value_id = 2 : i64},
    %positions: tensor<1x1x1x180xi32, #positions> {
      ggml.source_name = "positions", ggml.value_id = 3 : i64})
    -> tensor<1x1x8x20xf32, #merged> {
  %patches = "ggml.im2col"(%kernel, %image) {
    stride0 = 2 : i64, stride1 = 2 : i64, padding0 = 0 : i64,
    padding1 = 0 : i64, dilation0 = 1 : i64, dilation1 = 1 : i64,
    two_d = true, ggml.value_id = 4 : i64
  } : (tensor<4x2x2x2xf16, #kernel>, tensor<1x2x24x30xf32, #image>) -> tensor<1x12x15x8xf32, #patches>
  %tokens = "ggml.reshape"(%patches) {ggml.value_id = 5 : i64}
    : (tensor<1x12x15x8xf32, #patches>) -> tensor<1x1x180x8xf32, #tokens>
  %placed = "ggml.get_rows"(%table, %positions) {ggml.value_id = 6 : i64}
    : (tensor<1x1x400x8xf32, #table>, tensor<1x1x1x180xi32, #positions>) -> tensor<1x1x180x8xf32, #tokens>
  %sum = "ggml.add"(%tokens, %placed) {ggml.value_id = 7 : i64}
    : (tensor<1x1x180x8xf32, #tokens>, tensor<1x1x180x8xf32, #tokens>) -> tensor<1x1x180x8xf32, #tokens>
  %columns = "ggml.permute"(%sum) {axes = [1, 0, 2, 3], ggml.value_id = 8 : i64}
    : (tensor<1x1x180x8xf32, #tokens>) -> tensor<1x1x8x180xf32, #columns>
  %grid = "ggml.cont"(%columns) {ggml.value_id = 9 : i64}
    : (tensor<1x1x8x180xf32, #columns>) -> tensor<1x8x12x15xf32, #grid>
  %pooled = "ggml.pool_2d"(%grid) {pool_kind = #ggml.pool_kind<average>,
    kernel0 = 3 : i64, kernel1 = 3 : i64, stride0 = 3 : i64, stride1 = 3 : i64,
    padding0 = 0 : i64, padding1 = 0 : i64, ggml.value_id = 10 : i64}
    : (tensor<1x8x12x15xf32, #grid>) -> tensor<1x8x4x5xf32, #pooled>
  %merged = "ggml.reshape"(%pooled) {ggml.value_id = 11 : i64}
    : (tensor<1x8x4x5xf32, #pooled>) -> tensor<1x1x8x20xf32, #merged>
  return %merged : tensor<1x1x8x20xf32, #merged>
}
}

//--- scan-tail.mlir
// A scan's packed result: its tokens' outputs, then each sequence's state.
// The outputs' count is a product of a view's extents, named before the
// view's extents are known; the states' view reaches the end of the result,
// so its start is that product plus the states, less the view. Once the
// extents are known the product is what they make, and the start is decided
// by the request: it is not pinned at the capture's number, which would make
// the tokens a function of the sequences.

// SCAN-TAIL-DAG: #[[SCAN:layout[0-9]*]] = #ggml.layout<ne = [8*seqs + 4*token_count, 1, 1, 1], nb = [4, 32*seqs + 16*token_count, 32*seqs + 16*token_count, 32*seqs + 16*token_count], offset = 0>
// SCAN-TAIL-DAG: #[[STATES:layout[0-9]*]] = #ggml.layout<ne = [8, 1, 1, 1], nb = [4, 32, 32, 32], offset = 32*seqs + 16*token_count + -32>

// SCAN-TAIL-LABEL: func.func @main_graph(
// SCAN-TAIL: ggml.ssm_scan
// SCAN-TAIL-SAME: -> tensor<1x1x1x?xf32, #[[SCAN]]>
// SCAN-TAIL: ggml.view
// SCAN-TAIL-SAME: -> tensor<1x1x1x8xf32, #[[STATES]]>

#state = #ggml.layout<ne = [2, 2, 2, 1], nb = [4, 8, 16, 32], offset = 0>
#xflat = #ggml.layout<ne = [6, 4, 1, 1], nb = [4, 24, 96, 96], offset = 0>
#x = #ggml.layout<ne = [2, 2, 4, 1], nb = [4, 8, 24, 96], offset = 0>
#dt = #ggml.layout<ne = [2, 4, 1, 1], nb = [4, 8, 32, 32], offset = 0>
#a = #ggml.layout<ne = [1, 2, 1, 1], nb = [4, 4, 8, 8], offset = 0>
#bc = #ggml.layout<ne = [2, 1, 4, 1], nb = [4, 8, 8, 32], offset = 0>
#ids = #ggml.layout<ne = [1, 1, 1, 1], nb = [4, 4, 4, 4], offset = 0>
#scan = #ggml.layout<ne = [24, 1, 1, 1], nb = [4, 96, 96, 96], offset = 0>
#states = #ggml.layout<ne = [8, 1, 1, 1], nb = [4, 32, 32, 32], offset = 64>

module attributes {ggml.symbols = [{name = "token_count", type = "index",
    minimum = 1 : i64, maximum = 512 : i64,
    inputs = [{input = "xflat", dimension = 1 : i64, scale = 1 : i64},
              {input = "dt", dimension = 1 : i64, scale = 1 : i64},
              {input = "b", dimension = 2 : i64, scale = 1 : i64},
              {input = "c", dimension = 2 : i64, scale = 1 : i64}]},
    {name = "seqs", type = "index", minimum = 1 : i64, maximum = 4 : i64,
    inputs = [{input = "ids", dimension = 0 : i64, scale = 1 : i64}]}]} {
func.func @main_graph(%state: tensor<1x2x2x2xf32, #state> {
      ggml.source_name = "state", ggml.value_id = 0 : i64},
    %xflat: tensor<1x1x4x6xf32, #xflat> {
      ggml.source_name = "xflat", ggml.value_id = 1 : i64},
    %dt: tensor<1x1x4x2xf32, #dt> {
      ggml.source_name = "dt", ggml.value_id = 2 : i64},
    %a: tensor<1x1x2x1xf32, #a> {
      ggml.source_name = "a", ggml.value_id = 3 : i64},
    %b: tensor<1x4x1x2xf32, #bc> {
      ggml.source_name = "b", ggml.value_id = 4 : i64},
    %c: tensor<1x4x1x2xf32, #bc> {
      ggml.source_name = "c", ggml.value_id = 5 : i64},
    %ids: tensor<1x1x1x1xi32, #ids> {
      ggml.source_name = "ids", ggml.value_id = 6 : i64})
    -> (tensor<1x1x1x8xf32, #states>) {
  %x = "ggml.view"(%xflat) {
    ggml.value_id = 7 : i64
  } : (tensor<1x1x4x6xf32, #xflat>) -> tensor<1x4x2x2xf32, #x>
  %scan = ggml.ssm_scan %state, %x, %dt, %a, %b, %c, %ids {ggml.value_id = 8 : i64, state_snapshot_count = 1 : i64} : (tensor<1x2x2x2xf32, #state>, tensor<1x4x2x2xf32, #x>, tensor<1x1x4x2xf32, #dt>, tensor<1x1x2x1xf32, #a>, tensor<1x4x1x2xf32, #bc>, tensor<1x4x1x2xf32, #bc>, tensor<1x1x1x1xi32, #ids>) -> tensor<1x1x1x24xf32, #scan>
  %states = "ggml.view"(%scan) {
    ggml.value_id = 9 : i64
  } : (tensor<1x1x1x24xf32, #scan>) -> tensor<1x1x1x8xf32, #states>
  return %states : tensor<1x1x1x8xf32, #states>
}
}

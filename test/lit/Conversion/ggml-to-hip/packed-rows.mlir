// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: split-file %s %t
// RUN: hip-mlir-opt %t/rows.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=ROWS
// RUN: hip-mlir-opt %t/batched.mlir --hip-add-context-arg --convert-ggml-to-hip --verify-diagnostics
// RUN: hip-mlir-opt %t/per-head.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=PER-HEAD
// RUN: hip-mlir-opt %t/per-head-permuted.mlir --hip-add-context-arg --convert-ggml-to-hip --canonicalize | FileCheck %s --check-prefix=PERMUTED
// RUN: hip-mlir-opt %t/per-head-symbolic.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=SYMBOLIC
// RUN: hip-mlir-opt %t/per-head-sequences.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=SEQUENCES
// RUN: hip-mlir-opt %t/per-head-broadcast.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=BROADCAST
// RUN: hip-mlir-opt %t/per-head-shared.mlir --hip-add-context-arg --convert-ggml-to-hip --cse | FileCheck %s --check-prefix=SHARED

// Rows of a packed table the caller hands over (a draft's selector
// embeddings): its bytes, decoded by hip.kquant_get_rows.
// ROWS-LABEL: func.func @main_graph(
// ROWS-SAME: %[[TABLE:[^:]*]]: tensor<1x1x10x272xui8>
// ROWS: %[[BYTES:.*]] = tensor.collapse_shape %[[TABLE]]
// ROWS-SAME: into tensor<2720xui8>
// ROWS: hip.kquant_get_rows(%{{.*}}) ins(%[[BYTES]], %{{.*}} : tensor<2720xui8>, tensor<1x1x1x3xi32>)
// ROWS-SAME: outs(%{{.*}} : tensor<1x1x3x256xf32>)
// ROWS-SAME: K = 256 : i64, N = 10 : i64, format = "q8_0"
// ROWS-NOT: ggml.

//--- rows.mlir
#table = #ggml.layout<ne = [256, 10, 1, 1], nb = [34, 272, 2720, 2720], offset = 0, storage = "q8_0">
#ids = #ggml.layout<ne = [3, 1, 1, 1], nb = [4, 12, 12, 12], offset = 0>
#rows = #ggml.layout<ne = [256, 3, 1, 1], nb = [4, 1024, 3072, 3072], offset = 0>

func.func @main_graph(
    %table: tensor<1x1x10x256xf32, #table> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
    %ids: tensor<1x1x1x3xi32, #ids>) -> tensor<1x1x3x256xf32, #rows> {
  %r = ggml.get_rows %table, %ids : (tensor<1x1x10x256xf32, #table>, tensor<1x1x1x3xi32, #ids>) -> tensor<1x1x3x256xf32, #rows>
  return %r : tensor<1x1x3x256xf32, #rows>
}

//--- batched.mlir
// A table per batch row is not one table.
#table = #ggml.layout<ne = [256, 10, 2, 1], nb = [34, 272, 2720, 5440], offset = 0, storage = "q8_0">
#ids = #ggml.layout<ne = [3, 2, 1, 1], nb = [4, 12, 24, 24], offset = 0>
#rows = #ggml.layout<ne = [256, 3, 2, 1], nb = [4, 1024, 3072, 6144], offset = 0>

func.func @main_graph(
    %table: tensor<1x2x10x256xf32, #table> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
    %ids: tensor<1x1x2x3xi32, #ids>) -> tensor<1x2x3x256xf32, #rows> {
  // expected-error@+2 {{HIP lowering takes the rows of one packed table of whole blocks, one per index of a vector}}
  // expected-error@+1 {{failed to legalize operation 'ggml.get_rows'}}
  %r = ggml.get_rows %table, %ids : (tensor<1x2x10x256xf32, #table>, tensor<1x1x2x3xi32, #ids>) -> tensor<1x2x3x256xf32, #rows>
  return %r : tensor<1x2x3x256xf32, #rows>
}

//--- per-head.mlir
// A packed weight of a matrix per head (a latent attention's projections),
// by the heads of the input: the expert-indexed product whose experts are
// the heads' matrices, each token routed to every one in turn, the input's
// heads its routes.
// PER-HEAD-LABEL: func.func @main_graph(
// PER-HEAD-SAME: %[[WEIGHT:[^:]*]]: tensor<1x2x4x68xui8>
// PER-HEAD-SAME: %[[INPUT:[^:]*]]: tensor<1x2x3x64xf32>
// PER-HEAD: %[[ROW:.*]] = hip.constant {value = dense<{{\[\[\[\[}}0, 1]]]]> : tensor<1x1x1x2xi32>}
// PER-HEAD: %[[ROUTES:.*]] = hip.transpose(%{{.*}}) ins(%[[INPUT]] : tensor<1x2x3x64xf32>) outs(%{{.*}} : tensor<1x3x2x64xf32>) {{.*}}perm = [0, 2, 1, 3]
// PER-HEAD: %[[Q8:.*]] = hip.quantize_q8_1(%{{.*}}) ins(%[[ROUTES]] : tensor<1x3x2x64xf32>)
// PER-HEAD: %[[BYTES:.*]] = tensor.collapse_shape %[[WEIGHT]]
// PER-HEAD: %[[IDS:.*]] = hip.expand(%{{.*}}) ins(%[[ROW]], %{{.*}} : tensor<1x1x1x2xi32>, tensor<4xi64>) outs(%{{.*}} : tensor<1x1x3x2xi32>)
// PER-HEAD: %[[ROUTED:.*]] = hip.kquant_mul_mat_id_q8_1(%{{.*}}) ins(%[[Q8]], %[[BYTES]], %[[IDS]] :
// PER-HEAD-SAME: outs(%{{.*}} : tensor<1x3x2x4xf32>)
// PER-HEAD-SAME: K = 64 : i64, N = 4 : i64, expert_count = 2 : i64, format = "q8_0"
// PER-HEAD: hip.transpose(%{{.*}}) ins(%[[ROUTED]] : tensor<1x3x2x4xf32>) outs(%{{.*}} : tensor<1x2x3x4xf32>)
// PER-HEAD-NOT: ggml.
#weight = #ggml.layout<ne = [64, 4, 2, 1], nb = [34, 68, 272, 544], offset = 0, storage = "q8_0">
#input = #ggml.layout<ne = [64, 3, 2, 1], nb = [4, 256, 768, 1536], offset = 0>
#product = #ggml.layout<ne = [4, 3, 2, 1], nb = [4, 16, 48, 96], offset = 0>

func.func @main_graph(
    %weight: tensor<1x2x4x64xf32, #weight> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
    %input: tensor<1x2x3x64xf32, #input>) -> tensor<1x2x3x4xf32, #product> {
  %r = ggml.mul_mat %weight, %input {hint = 0 : i64, precision = #ggml.compute_precision<default>} : (tensor<1x2x4x64xf32, #weight>, tensor<1x2x3x64xf32, #input>) -> tensor<1x2x3x4xf32, #product>
  return %r : tensor<1x2x3x4xf32, #product>
}

//--- per-head-permuted.mlir
// As a latent attention builds it: the heads of a token-major input
// permuted to the batches, the product permuted back. The permutes and the
// routed product's transposes cancel.
// PERMUTED-LABEL: func.func @main_graph(
// PERMUTED-SAME: %[[INPUT:[^:]*]]: tensor<1x3x2x64xf32>
// PERMUTED: %[[Q8:.*]] = hip.quantize_q8_1(%{{.*}}) ins(%[[INPUT]] : tensor<1x3x2x64xf32>)
// PERMUTED: %[[ROUTED:.*]] = hip.kquant_mul_mat_id_q8_1(%{{.*}}) ins(%[[Q8]],
// PERMUTED: return %[[ROUTED]] : tensor<1x3x2x4xf32>
// PERMUTED-NOT: hip.transpose
#weight = #ggml.layout<ne = [64, 4, 2, 1], nb = [34, 68, 272, 544], offset = 0, storage = "q8_0">
#tokens = #ggml.layout<ne = [64, 2, 3, 1], nb = [4, 256, 512, 1536], offset = 0>
#heads = #ggml.layout<ne = [64, 3, 2, 1], nb = [4, 512, 256, 1536], offset = 0>
#product = #ggml.layout<ne = [4, 3, 2, 1], nb = [4, 16, 48, 96], offset = 0>
#out = #ggml.layout<ne = [4, 2, 3, 1], nb = [4, 48, 16, 96], offset = 0>

func.func @main_graph(
    %weight: tensor<1x2x4x64xf32, #weight> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
    %input: tensor<1x3x2x64xf32, #tokens>) -> tensor<1x3x2x4xf32, #out> {
  %heads = "ggml.permute"(%input) <{axes = [0, 2, 1, 3]}> : (tensor<1x3x2x64xf32, #tokens>) -> tensor<1x2x3x64xf32, #heads>
  %r = ggml.mul_mat %weight, %heads {hint = 0 : i64, precision = #ggml.compute_precision<default>} : (tensor<1x2x4x64xf32, #weight>, tensor<1x2x3x64xf32, #heads>) -> tensor<1x2x3x4xf32, #product>
  %o = "ggml.permute"(%r) <{axes = [0, 2, 1, 3]}> : (tensor<1x2x3x4xf32, #product>) -> tensor<1x3x2x4xf32, #out>
  return %o : tensor<1x3x2x4xf32, #out>
}

//--- per-head-symbolic.mlir
// Tokens known only at run time: the expert ids' row expanded to them.
// SYMBOLIC-LABEL: func.func @main_graph(
// SYMBOLIC: %[[IDS:.*]] = hip.expand(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x1x1x2xi32>, tensor<4xi64>) outs(%{{.*}} : tensor<1x1x?x2xi32>)
// SYMBOLIC: hip.kquant_mul_mat_id_q8_1(%{{.*}}) ins(%{{.*}}, %{{.*}}, %[[IDS]] :
// SYMBOLIC-SAME: outs(%{{.*}} : tensor<1x?x2x4xf32>)
// SYMBOLIC-NOT: ggml.
#weight = #ggml.layout<ne = [64, 4, 2, 1], nb = [34, 68, 272, 544], offset = 0, storage = "q8_0">
#input = #ggml.layout<ne = [64, 1*s0, 2, 1], nb = [4, 256, 256*s0, 512*s0], offset = 0>
#product = #ggml.layout<ne = [4, 1*s0, 2, 1], nb = [4, 16, 16*s0, 32*s0], offset = 0>

module attributes {ggml.symbols = [{inputs = [{dimension = 2 : i64, input = "input", scale = 1 : i64}], maximum = 64 : i64, minimum = 1 : i64, name = "s0", type = "index"}]} {
func.func @main_graph(
    %weight: tensor<1x2x4x64xf32, #weight> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
    %input: tensor<1x2x?x64xf32, #input> {ggml.source_name = "input"}) -> tensor<1x2x?x4xf32, #product> {
  %r = ggml.mul_mat %weight, %input {hint = 0 : i64, precision = #ggml.compute_precision<default>} : (tensor<1x2x4x64xf32, #weight>, tensor<1x2x?x64xf32, #input>) -> tensor<1x2x?x4xf32, #product>
  return %r : tensor<1x2x?x4xf32, #product>
}
}

//--- per-head-sequences.mlir
// Two sequences' tokens, one run of tokens for the routed product.
// SEQUENCES-LABEL: func.func @main_graph(
// SEQUENCES: hip.transpose(%{{.*}}) ins(%{{.*}} : tensor<2x2x3x64xf32>) outs(%{{.*}} : tensor<2x3x2x64xf32>)
// SEQUENCES: %[[ROUTED:.*]] = hip.kquant_mul_mat_id_q8_1(%{{.*}}) ins(%{{.*}} : tensor<1x6x2x72xui8>,
// SEQUENCES-SAME: outs(%{{.*}} : tensor<1x6x2x4xf32>)
// SEQUENCES: tensor.expand_shape {{.*}} : tensor<6x2x4xf32> into tensor<2x3x2x4xf32>
// SEQUENCES: hip.transpose(%{{.*}}) ins(%{{.*}} : tensor<2x3x2x4xf32>) outs(%{{.*}} : tensor<2x2x3x4xf32>)
#weight = #ggml.layout<ne = [64, 4, 2, 1], nb = [34, 68, 272, 544], offset = 0, storage = "q8_0">
#input = #ggml.layout<ne = [64, 3, 2, 2], nb = [4, 256, 768, 1536], offset = 0>
#product = #ggml.layout<ne = [4, 3, 2, 2], nb = [4, 16, 48, 96], offset = 0>

func.func @main_graph(
    %weight: tensor<1x2x4x64xf32, #weight> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
    %input: tensor<2x2x3x64xf32, #input>) -> tensor<2x2x3x4xf32, #product> {
  %r = ggml.mul_mat %weight, %input {hint = 0 : i64, precision = #ggml.compute_precision<default>} : (tensor<1x2x4x64xf32, #weight>, tensor<2x2x3x64xf32, #input>) -> tensor<2x2x3x4xf32, #product>
  return %r : tensor<2x2x3x4xf32, #product>
}

//--- per-head-broadcast.mlir
// Twice as many input batches as matrices: each matrix read for two in a
// row, as GGML broadcasts it.
// BROADCAST-LABEL: func.func @main_graph(
// BROADCAST: hip.constant {value = dense<{{\[\[\[\[}}0, 0, 1, 1]]]]> : tensor<1x1x1x4xi32>}
// BROADCAST: hip.kquant_mul_mat_id_q8_1
// BROADCAST-SAME: outs(%{{.*}} : tensor<1x3x4x4xf32>)
// BROADCAST-SAME: expert_count = 2 : i64
#weight = #ggml.layout<ne = [64, 4, 2, 1], nb = [34, 68, 272, 544], offset = 0, storage = "q8_0">
#input = #ggml.layout<ne = [64, 3, 4, 1], nb = [4, 256, 768, 3072], offset = 0>
#product = #ggml.layout<ne = [4, 3, 4, 1], nb = [4, 16, 48, 192], offset = 0>

func.func @main_graph(
    %weight: tensor<1x2x4x64xf32, #weight> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
    %input: tensor<1x4x3x64xf32, #input>) -> tensor<1x4x3x4xf32, #product> {
  %r = ggml.mul_mat %weight, %input {hint = 0 : i64, precision = #ggml.compute_precision<default>} : (tensor<1x2x4x64xf32, #weight>, tensor<1x4x3x64xf32, #input>) -> tensor<1x4x3x4xf32, #product>
  return %r : tensor<1x4x3x4xf32, #product>
}

//--- per-head-shared.mlir
// Two products of a graph routed the same way: one expert ids' row, one
// expansion of it to the tokens.
// SHARED-LABEL: func.func @main_graph(
// SHARED-COUNT-1: hip.constant
// SHARED-NOT: hip.constant
// SHARED-COUNT-1: hip.expand
// SHARED-NOT: hip.expand
#weight = #ggml.layout<ne = [64, 4, 2, 1], nb = [34, 68, 272, 544], offset = 0, storage = "q8_0">
#input = #ggml.layout<ne = [64, 1*s0, 2, 1], nb = [4, 256, 256*s0, 512*s0], offset = 0>
#product = #ggml.layout<ne = [4, 1*s0, 2, 1], nb = [4, 16, 16*s0, 32*s0], offset = 0>

module attributes {ggml.symbols = [{inputs = [{dimension = 2 : i64, input = "input", scale = 1 : i64}], maximum = 64 : i64, minimum = 1 : i64, name = "s0", type = "index"}]} {
func.func @main_graph(
    %first: tensor<1x2x4x64xf32, #weight> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
    %second: tensor<1x2x4x64xf32, #weight> {ggml.io_kind = "runtime", ggml.source_kind = "constant"},
    %input: tensor<1x2x?x64xf32, #input> {ggml.source_name = "input"}) -> (tensor<1x2x?x4xf32, #product>, tensor<1x2x?x4xf32, #product>) {
  %a = ggml.mul_mat %first, %input {hint = 0 : i64, precision = #ggml.compute_precision<default>} : (tensor<1x2x4x64xf32, #weight>, tensor<1x2x?x64xf32, #input>) -> tensor<1x2x?x4xf32, #product>
  %b = ggml.mul_mat %second, %input {hint = 0 : i64, precision = #ggml.compute_precision<default>} : (tensor<1x2x4x64xf32, #weight>, tensor<1x2x?x64xf32, #input>) -> tensor<1x2x?x4xf32, #product>
  return %a, %b : tensor<1x2x?x4xf32, #product>, tensor<1x2x?x4xf32, #product>
}
}

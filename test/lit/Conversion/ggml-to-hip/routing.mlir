// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: split-file %s %t
// RUN: hip-mlir-opt %t/route.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=ROUTE
// RUN: hip-mlir-opt %t/fused.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=FUSED
// RUN: hip-mlir-opt %t/sigmoid.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=SIGMOID
// RUN: hip-mlir-opt %t/delayed.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=DELAYED
// RUN: hip-mlir-opt %t/scale-clamp.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=SCALE-CLAMP
// RUN: hip-mlir-opt %t/top-k.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=TOP-K
// RUN: hip-mlir-opt %t/top-k-whole.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=TOP-K-WHOLE
// RUN: hip-mlir-opt %t/top-k-sort.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=TOP-K-SORT
// RUN: hip-mlir-opt %t/top-k-whole-varying.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=TOP-K-WHOLE-VARYING
// RUN: hip-mlir-opt %t/top-k-sort-varying.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=TOP-K-SORT-VARYING
// RUN: hip-mlir-opt %t/top-k-short.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=TOP-K-SHORT
// RUN: not hip-mlir-opt %t/top-k-varying-k.mlir --hip-add-context-arg --convert-ggml-to-hip 2>&1 | FileCheck %s --check-prefix=TOP-K-VARYING-K
// RUN: hip-mlir-opt %t/sub.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=SUB
// RUN: hip-mlir-opt %t/gate.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=GATE
// RUN: hip-mlir-opt %t/gate-constant.mlir --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s --check-prefix=GATE-CONSTANT
// RUN: not hip-mlir-opt %t/partial-repeat.mlir --hip-add-context-arg --convert-ggml-to-hip 2>&1 | FileCheck %s --check-prefix=PARTIAL-REPEAT
// RUN: not hip-mlir-opt %t/masked.mlir --hip-add-context-arg --convert-ggml-to-hip 2>&1 | FileCheck %s --check-prefix=MASKED

// A mixture of experts' routing, as llama.cpp builds it: the router's
// probabilities, the indices of the two largest (a descending sort's prefix),
// their probabilities (each token's from its own row), and those divided by
// their sum. The sort is only read for its prefix: hip.top_k selects the two
// directly (largest first by default) instead of sorting all eight.

// ROUTE-LABEL: func.func @route(
// ROUTE: hip.miopen.softmax
// ROUTE: %[[TOP:.*]]:2 = hip.top_k
// ROUTE-SAME: {axis = 3 : i64, k_value = 2 : i64} : tensor<1x1x4x2xf32>, tensor<1x1x4x2xi64>
// ROUTE: hip.cast
// ROUTE-SAME: ins(%[[TOP]]#1
// ROUTE-NOT: tensor.extract_slice
// ROUTE: hip.gather_elements
// ROUTE: hip.reduce_sum
// ROUTE: hip.div
// ROUTE-NOT: ggml.

//--- route.mlir
func.func @route(%logits: tensor<1x1x4x8xf32>) -> tensor<1x1x4x2xf32> {
  %probs = "ggml.soft_max"(%logits) <{
    operandSegmentSizes = array<i32: 1, 0, 0>,
    scale = 1.0 : f32, max_bias = 0.0 : f32
  }> {
    ggml.contiguous = true, ggml.nb = [4, 32, 128, 128], ggml.ne = [8, 4, 1, 1]
  } : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x8xf32>
  %sorted = "ggml.argsort"(%probs) <{order = #ggml.sort_order<descending>}> {
    ggml.contiguous = true, ggml.nb = [4, 32, 128, 128], ggml.ne = [8, 4, 1, 1]
  } : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x8xi32>
  %selected = "ggml.view"(%sorted) <{
    byte_offset = 0 : i64, byte_strides = [4, 32, 128, 128]
  }> {
    ggml.contiguous = false, ggml.nb = [4, 32, 128, 128], ggml.ne = [2, 4, 1, 1]
  } : (tensor<1x1x4x8xi32>) -> tensor<1x1x4x2xi32>
  %planes = "ggml.reshape"(%probs) {
    ggml.contiguous = true, ggml.nb = [4, 4, 32, 128], ggml.ne = [1, 8, 4, 1]
  } : (tensor<1x1x4x8xf32>) -> tensor<1x4x8x1xf32>
  %weights = "ggml.get_rows"(%planes, %selected) {
    ggml.contiguous = true, ggml.nb = [4, 4, 8, 32], ggml.ne = [1, 2, 4, 1]
  } : (tensor<1x4x8x1xf32>, tensor<1x1x4x2xi32>) -> tensor<1x4x2x1xf32>
  %rows = "ggml.reshape"(%weights) {
    ggml.contiguous = true, ggml.nb = [4, 8, 32, 32], ggml.ne = [2, 4, 1, 1]
  } : (tensor<1x4x2x1xf32>) -> tensor<1x1x4x2xf32>
  %sum = "ggml.sum_rows"(%rows) {
    ggml.contiguous = true, ggml.nb = [4, 4, 16, 16], ggml.ne = [1, 4, 1, 1]
  } : (tensor<1x1x4x2xf32>) -> tensor<1x1x4x1xf32>
  %normalized = "ggml.div"(%rows, %sum) {
    ggml.contiguous = true, ggml.nb = [4, 8, 32, 32], ggml.ne = [2, 4, 1, 1]
  } : (tensor<1x1x4x2xf32>, tensor<1x1x4x1xf32>) -> tensor<1x1x4x2xf32>
  return %normalized : tensor<1x1x4x2xf32>
}

// The same routing with its sum floored (llama.cpp's clamp of the sum) and
// the weights scaled: one hip.moe_route, the scale folded into it and its ids
// the selection the graph reads.

// FUSED-LABEL: func.func @fused(
// FUSED: %[[FUSION:.*]]:2 = hip.moe_route
// FUSED-SAME: ins(%{{.*}} : tensor<1x1x4x8xf32>)
// FUSED-SAME: denominator_floor = 6.10351563E-5 : f32
// FUSED-SAME: gate = "softmax"
// FUSED-SAME: k = 2 : i64
// FUSED-SAME: scale = 2.500000e+00 : f32
// FUSED-NOT: hip.miopen.softmax
// FUSED-NOT: hip.top_k
// FUSED-NOT: hip.mul
// FUSED: return %{{.*}}, %[[FUSION]]#1
// FUSED-NOT: ggml.

//--- fused.mlir
func.func @fused(%logits: tensor<1x1x4x8xf32>)
    -> (tensor<1x4x2x1xf32>, tensor<1x1x4x2xi32>) {
  %probs = "ggml.soft_max"(%logits) <{
    operandSegmentSizes = array<i32: 1, 0, 0>,
    scale = 1.0 : f32, max_bias = 0.0 : f32
  }> {
    ggml.contiguous = true, ggml.nb = [4, 32, 128, 128], ggml.ne = [8, 4, 1, 1]
  } : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x8xf32>
  %sorted = "ggml.argsort"(%probs) <{order = #ggml.sort_order<descending>}> {
    ggml.contiguous = true, ggml.nb = [4, 32, 128, 128], ggml.ne = [8, 4, 1, 1]
  } : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x8xi32>
  %selected = "ggml.view"(%sorted) <{
    byte_offset = 0 : i64, byte_strides = [4, 32, 128, 128]
  }> {
    ggml.contiguous = false, ggml.nb = [4, 32, 128, 128], ggml.ne = [2, 4, 1, 1]
  } : (tensor<1x1x4x8xi32>) -> tensor<1x1x4x2xi32>
  %planes = "ggml.reshape"(%probs) {
    ggml.contiguous = true, ggml.nb = [4, 4, 32, 128], ggml.ne = [1, 8, 4, 1]
  } : (tensor<1x1x4x8xf32>) -> tensor<1x4x8x1xf32>
  %weights = "ggml.get_rows"(%planes, %selected) {
    ggml.contiguous = true, ggml.nb = [4, 4, 8, 32], ggml.ne = [1, 2, 4, 1]
  } : (tensor<1x4x8x1xf32>, tensor<1x1x4x2xi32>) -> tensor<1x4x2x1xf32>
  %rows = "ggml.reshape"(%weights) {
    ggml.contiguous = true, ggml.nb = [4, 8, 32, 32], ggml.ne = [2, 4, 1, 1]
  } : (tensor<1x4x2x1xf32>) -> tensor<1x1x4x2xf32>
  %sum = "ggml.sum_rows"(%rows) {
    ggml.contiguous = true, ggml.nb = [4, 4, 16, 16], ggml.ne = [1, 4, 1, 1]
  } : (tensor<1x1x4x2xf32>) -> tensor<1x1x4x1xf32>
  %floored = "ggml.clamp"(%sum) <{
    minimum = 6.103515625e-05 : f32, maximum = 0x7F800000 : f32
  }> {
    ggml.contiguous = true, ggml.nb = [4, 4, 16, 16], ggml.ne = [1, 4, 1, 1]
  } : (tensor<1x1x4x1xf32>) -> tensor<1x1x4x1xf32>
  %normalized = "ggml.div"(%rows, %floored) {
    ggml.contiguous = true, ggml.nb = [4, 8, 32, 32], ggml.ne = [2, 4, 1, 1]
  } : (tensor<1x1x4x2xf32>, tensor<1x1x4x1xf32>) -> tensor<1x1x4x2xf32>
  %routes = "ggml.reshape"(%normalized) {
    ggml.contiguous = true, ggml.nb = [4, 4, 8, 32], ggml.ne = [1, 2, 4, 1]
  } : (tensor<1x1x4x2xf32>) -> tensor<1x4x2x1xf32>
  %scaled = "ggml.scale"(%routes) <{scale = 2.5 : f32, bias = 0.0 : f32}> {
    ggml.contiguous = true, ggml.nb = [4, 4, 8, 32], ggml.ne = [1, 2, 4, 1]
  } : (tensor<1x4x2x1xf32>) -> tensor<1x4x2x1xf32>
  return %scaled, %selected : tensor<1x4x2x1xf32>, tensor<1x1x4x2xi32>
}

// A sigmoid gate whose experts are selected by the sigmoid plus a bias, an
// expert's weight its sigmoid alone, then normalized and scaled (llama.cpp's
// LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID with exp_probs_b): one hip.moe_route
// with the bias.

// SIGMOID-LABEL: func.func @sigmoid(
// SIGMOID-SAME: %[[LOGITS:[^:]*]]: tensor<1x1x4x8xf32>, %[[BIAS:[^:]*]]: tensor<1x1x1x8xf32>
// SIGMOID: %[[FUSION:.*]]:2 = hip.moe_route
// SIGMOID-SAME: ins(%[[LOGITS]] : tensor<1x1x4x8xf32>) bias(%[[BIAS]] : tensor<1x1x1x8xf32>)
// SIGMOID-SAME: denominator_floor = 6.10351563E-5 : f32
// SIGMOID-SAME: gate = "sigmoid"
// SIGMOID-SAME: k = 2 : i64
// SIGMOID-SAME: scale = 2.500000e+00 : f32
// SIGMOID-NOT: hip.sigmoid
// SIGMOID-NOT: hip.top_k
// SIGMOID-NOT: hip.add
// SIGMOID: return %{{.*}}, %[[FUSION]]#1
// SIGMOID-NOT: ggml.

//--- sigmoid.mlir
func.func @sigmoid(%logits: tensor<1x1x4x8xf32>, %bias: tensor<1x1x1x8xf32>)
    -> (tensor<1x4x2x1xf32>, tensor<1x1x4x2xi32>) {
  %probs = "ggml.unary"(%logits) <{unary_kind = #ggml.unary_kind<sigmoid>}> {
    ggml.contiguous = true, ggml.nb = [4, 32, 128, 128], ggml.ne = [8, 4, 1, 1]
  } : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x8xf32>
  %planes = "ggml.reshape"(%probs) {
    ggml.contiguous = true, ggml.nb = [4, 4, 32, 128], ggml.ne = [1, 8, 4, 1]
  } : (tensor<1x1x4x8xf32>) -> tensor<1x4x8x1xf32>
  %biased = "ggml.add"(%probs, %bias) {
    ggml.contiguous = true, ggml.nb = [4, 32, 128, 128], ggml.ne = [8, 4, 1, 1]
  } : (tensor<1x1x4x8xf32>, tensor<1x1x1x8xf32>) -> tensor<1x1x4x8xf32>
  %sorted = "ggml.argsort"(%biased) <{order = #ggml.sort_order<descending>}> {
    ggml.contiguous = true, ggml.nb = [4, 32, 128, 128], ggml.ne = [8, 4, 1, 1]
  } : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x8xi32>
  %selected = "ggml.view"(%sorted) <{
    byte_offset = 0 : i64, byte_strides = [4, 32, 128, 128]
  }> {
    ggml.contiguous = false, ggml.nb = [4, 32, 128, 128], ggml.ne = [2, 4, 1, 1]
  } : (tensor<1x1x4x8xi32>) -> tensor<1x1x4x2xi32>
  %weights = "ggml.get_rows"(%planes, %selected) {
    ggml.contiguous = true, ggml.nb = [4, 4, 8, 32], ggml.ne = [1, 2, 4, 1]
  } : (tensor<1x4x8x1xf32>, tensor<1x1x4x2xi32>) -> tensor<1x4x2x1xf32>
  %rows = "ggml.reshape"(%weights) {
    ggml.contiguous = true, ggml.nb = [4, 8, 32, 32], ggml.ne = [2, 4, 1, 1]
  } : (tensor<1x4x2x1xf32>) -> tensor<1x1x4x2xf32>
  %sum = "ggml.sum_rows"(%rows) {
    ggml.contiguous = true, ggml.nb = [4, 4, 16, 16], ggml.ne = [1, 4, 1, 1]
  } : (tensor<1x1x4x2xf32>) -> tensor<1x1x4x1xf32>
  %floored = "ggml.clamp"(%sum) <{
    minimum = 6.103515625e-05 : f32, maximum = 0x7F800000 : f32
  }> {
    ggml.contiguous = true, ggml.nb = [4, 4, 16, 16], ggml.ne = [1, 4, 1, 1]
  } : (tensor<1x1x4x1xf32>) -> tensor<1x1x4x1xf32>
  %normalized = "ggml.div"(%rows, %floored) {
    ggml.contiguous = true, ggml.nb = [4, 8, 32, 32], ggml.ne = [2, 4, 1, 1]
  } : (tensor<1x1x4x2xf32>, tensor<1x1x4x1xf32>) -> tensor<1x1x4x2xf32>
  %routes = "ggml.reshape"(%normalized) {
    ggml.contiguous = true, ggml.nb = [4, 4, 8, 32], ggml.ne = [1, 2, 4, 1]
  } : (tensor<1x1x4x2xf32>) -> tensor<1x4x2x1xf32>
  %scaled = "ggml.scale"(%routes) <{scale = 2.5 : f32, bias = 0.0 : f32}> {
    ggml.contiguous = true, ggml.nb = [4, 4, 8, 32], ggml.ne = [1, 2, 4, 1]
  } : (tensor<1x4x2x1xf32>) -> tensor<1x4x2x1xf32>
  return %scaled, %selected : tensor<1x4x2x1xf32>, tensor<1x1x4x2xi32>
}

// Raw logits selected, then a softmax over the selection: the route's
// delayed softmax.

// DELAYED-LABEL: func.func @delayed(
// DELAYED: hip.moe_route
// DELAYED-SAME: delayed_softmax = true
// DELAYED-SAME: gate = "none"
// DELAYED-NOT: hip.miopen.softmax
// DELAYED-NOT: ggml.

//--- delayed.mlir
func.func @delayed(%logits: tensor<1x1x4x8xf32>) -> tensor<1x1x4x2xf32> {
  %sorted = "ggml.argsort"(%logits) <{order = #ggml.sort_order<descending>}> {
    ggml.contiguous = true, ggml.nb = [4, 32, 128, 128], ggml.ne = [8, 4, 1, 1]
  } : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x8xi32>
  %selected = "ggml.view"(%sorted) <{
    byte_offset = 0 : i64, byte_strides = [4, 32, 128, 128]
  }> {
    ggml.contiguous = false, ggml.nb = [4, 32, 128, 128], ggml.ne = [2, 4, 1, 1]
  } : (tensor<1x1x4x8xi32>) -> tensor<1x1x4x2xi32>
  %planes = "ggml.reshape"(%logits) {
    ggml.contiguous = true, ggml.nb = [4, 4, 32, 128], ggml.ne = [1, 8, 4, 1]
  } : (tensor<1x1x4x8xf32>) -> tensor<1x4x8x1xf32>
  %weights = "ggml.get_rows"(%planes, %selected) {
    ggml.contiguous = true, ggml.nb = [4, 4, 8, 32], ggml.ne = [1, 2, 4, 1]
  } : (tensor<1x4x8x1xf32>, tensor<1x1x4x2xi32>) -> tensor<1x4x2x1xf32>
  %rows = "ggml.reshape"(%weights) {
    ggml.contiguous = true, ggml.nb = [4, 8, 32, 32], ggml.ne = [2, 4, 1, 1]
  } : (tensor<1x4x2x1xf32>) -> tensor<1x1x4x2xf32>
  %probs = "ggml.soft_max"(%rows) <{
    operandSegmentSizes = array<i32: 1, 0, 0>,
    scale = 1.0 : f32, max_bias = 0.0 : f32
  }> {
    ggml.contiguous = true, ggml.nb = [4, 8, 32, 32], ggml.ne = [2, 4, 1, 1]
  } : (tensor<1x1x4x2xf32>) -> tensor<1x1x4x2xf32>
  return %probs : tensor<1x1x4x2xf32>
}

// A bound of infinity is no bound: only the finite one is applied. A scale
// of one adds no product.

// SCALE-CLAMP-LABEL: func.func @scale_clamp(
// SCALE-CLAMP: hip.max
// SCALE-CLAMP-NOT: hip.min
// SCALE-CLAMP: hip.mul
// SCALE-CLAMP: hip.add
// SCALE-CLAMP-NOT: ggml.

//--- scale-clamp.mlir
func.func @scale_clamp(%input: tensor<1x1x4x2xf32>) -> tensor<1x1x4x2xf32> {
  %floor = "ggml.clamp"(%input) <{
    minimum = 6.103515625e-05 : f32, maximum = 0x7F800000 : f32
  }> {
    ggml.contiguous = true, ggml.nb = [4, 8, 32, 32], ggml.ne = [2, 4, 1, 1]
  } : (tensor<1x1x4x2xf32>) -> tensor<1x1x4x2xf32>
  %scaled = "ggml.scale"(%floor) <{scale = 2.5 : f32, bias = 1.0 : f32}> {
    ggml.contiguous = true, ggml.nb = [4, 8, 32, 32], ggml.ne = [2, 4, 1, 1]
  } : (tensor<1x1x4x2xf32>) -> tensor<1x1x4x2xf32>
  return %scaled : tensor<1x1x4x2xf32>
}

// GGML's top-k returns its indices in no order; hip.top_k orders them, which
// is one of the orders GGML allows.

// TOP-K-LABEL: func.func @top_k(
// TOP-K: %[[TOP:.*]]:2 = hip.top_k
// TOP-K-SAME: {axis = 3 : i64, k_value = 3 : i64}
// TOP-K: hip.cast
// TOP-K-SAME: ins(%[[TOP]]#1
// TOP-K-NOT: ggml.

//--- top-k.mlir
func.func @top_k(%input: tensor<1x1x4x8xf32>) -> tensor<1x1x4x3xi32> {
  %top = "ggml.top_k"(%input) {
    ggml.contiguous = true, ggml.nb = [4, 12, 48, 48], ggml.ne = [3, 4, 1, 1]
  } : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x3xi32>
  return %top : tensor<1x1x4x3xi32>
}

// A row's top k when k is the row's length is the whole row, in any order:
// each row's indices, with nothing to compare.

// TOP-K-WHOLE-LABEL: func.func @top_k_whole(
// TOP-K-WHOLE-NOT: hip.top_k
// TOP-K-WHOLE: hip.range
// TOP-K-WHOLE: hip.cast
// TOP-K-WHOLE-SAME: tensor<8xi64>
// TOP-K-WHOLE: hip.expand
// TOP-K-WHOLE-SAME: outs(%{{.*}} : tensor<1x1x4x8xi32>)
// TOP-K-WHOLE-NOT: ggml.

//--- top-k-whole.mlir
func.func @top_k_whole(%input: tensor<1x1x4x8xf32>) -> tensor<1x1x4x8xi32> {
  %top = "ggml.top_k"(%input) {
    ggml.contiguous = true, ggml.nb = [4, 32, 128, 128], ggml.ne = [8, 4, 1, 1]
  } : (tensor<1x1x4x8xf32>) -> tensor<1x1x4x8xi32>
  return %top : tensor<1x1x4x8xi32>
}

// TOP-K-SORT-LABEL: func.func @top_k_sort(
// TOP-K-SORT: hip.select_top_k
// TOP-K-SORT-SAME: tensor<1x1x4x300xf32>
// TOP-K-SORT-SAME: tensor<1x1x4x40xi32>
// TOP-K-SORT-NOT: tensor.extract_slice
// TOP-K-SORT-NOT: ggml.

//--- top-k-sort.mlir
func.func @top_k_sort(%input: tensor<1x1x4x300xf32>) -> tensor<1x1x4x40xi32> {
  %top = "ggml.top_k"(%input) {
    ggml.contiguous = true, ggml.nb = [4, 160, 640, 640], ggml.ne = [40, 4, 1, 1]
  } : (tensor<1x1x4x300xf32>) -> tensor<1x1x4x40xi32>
  return %top : tensor<1x1x4x40xi32>
}

// A top-k as long as its varying row (llama.cpp's min(blocks, budget) while
// the blocks are fewer): the row's indices, as many as the row holds.

// TOP-K-WHOLE-VARYING-LABEL: func.func @top_k_whole_varying(
// TOP-K-WHOLE-VARYING-NOT: hip.top_k
// TOP-K-WHOLE-VARYING: %[[LENGTH:.*]] = tensor.dim
// TOP-K-WHOLE-VARYING: %[[INIT:.*]] = tensor.empty(%[[LENGTH]]) : tensor<?xi64>
// TOP-K-WHOLE-VARYING: hip.range
// TOP-K-WHOLE-VARYING-SAME: outs(%[[INIT]] : tensor<?xi64>)
// TOP-K-WHOLE-VARYING: hip.expand
// TOP-K-WHOLE-VARYING-SAME: tensor<1x1x2x?xi32>
// TOP-K-WHOLE-VARYING-NOT: ggml.

//--- top-k-whole-varying.mlir
#blocks = #ggml.layout<ne = [1*blocks, 2, 1, 1], nb = [4, 4*blocks, 8*blocks, 8*blocks], offset = 0>

module attributes {ggml.symbols = [{inputs = [{dimension = 0 : i64, input = "scores", scale = 1 : i64}], maximum = 4096 : i64, minimum = 1 : i64, name = "blocks", type = "index"}]} {
func.func @top_k_whole_varying(%scores: tensor<1x1x2x?xf32, #blocks> {ggml.source_name = "scores"})
    -> tensor<1x1x2x?xi32, #blocks> {
  %picks = "ggml.top_k"(%scores)
      : (tensor<1x1x2x?xf32, #blocks>) -> tensor<1x1x2x?xi32, #blocks>
  return %picks : tensor<1x1x2x?xi32, #blocks>
}
}

// TOP-K-SORT-VARYING-LABEL: func.func @top_k_sort_varying(
// TOP-K-SORT-VARYING: hip.select_top_k
// TOP-K-SORT-VARYING-SAME: tensor<1x1x2x?xf32>
// TOP-K-SORT-VARYING-SAME: tensor<1x1x2x512xi32>
// TOP-K-SORT-VARYING-NOT: ggml.

//--- top-k-sort-varying.mlir
#blocks = #ggml.layout<ne = [1*blocks, 2, 1, 1], nb = [4, 4*blocks, 8*blocks, 8*blocks], offset = 0>
#budget = #ggml.layout<ne = [512, 2, 1, 1], nb = [4, 2048, 4096, 4096], offset = 0>

module attributes {ggml.symbols = [{inputs = [{dimension = 0 : i64, input = "scores", scale = 1 : i64}], maximum = 4096 : i64, minimum = 513 : i64, name = "blocks", type = "index"}]} {
func.func @top_k_sort_varying(%scores: tensor<1x1x2x?xf32, #blocks> {ggml.source_name = "scores"})
    -> tensor<1x1x2x512xi32, #budget> {
  %picks = "ggml.top_k"(%scores)
      : (tensor<1x1x2x?xf32, #blocks>) -> tensor<1x1x2x512xi32, #budget>
  return %picks : tensor<1x1x2x512xi32, #budget>
}
}

// From a row of at most 256, more than 32 would take hip.top_k's one thread
// per row: left to ggml-hip.

// TOP-K-SHORT: hip.select_top_k
// TOP-K-SHORT-SAME: tensor<1x1x4x48xf32>
// TOP-K-SHORT-SAME: tensor<1x1x4x40xi32>

//--- top-k-short.mlir
func.func @top_k_short(%input: tensor<1x1x4x48xf32>) -> tensor<1x1x4x40xi32> {
  %top = "ggml.top_k"(%input) {
    ggml.contiguous = true, ggml.nb = [4, 160, 640, 640], ggml.ne = [40, 4, 1, 1]
  } : (tensor<1x1x4x48xf32>) -> tensor<1x1x4x40xi32>
  return %top : tensor<1x1x4x40xi32>
}

// A varying k is the row's length; one whose extent is not the row's is left
// to ggml-hip rather than selected as a constant.

// TOP-K-VARYING-K: HIP top-k takes a varying k only as the row's length

//--- top-k-varying-k.mlir
#rows = #ggml.layout<ne = [2*blocks, 2, 1, 1], nb = [4, 8*blocks, 16*blocks, 16*blocks], offset = 0>
#half = #ggml.layout<ne = [1*blocks, 2, 1, 1], nb = [4, 4*blocks, 8*blocks, 8*blocks], offset = 0>

module attributes {ggml.symbols = [{inputs = [{dimension = 0 : i64, input = "scores", scale = 2 : i64}], maximum = 4096 : i64, minimum = 1 : i64, name = "blocks", type = "index"}]} {
func.func @top_k_varying_k(%scores: tensor<1x1x2x?xf32, #rows> {ggml.source_name = "scores"})
    -> tensor<1x1x2x?xi32, #half> {
  %picks = "ggml.top_k"(%scores)
      : (tensor<1x1x2x?xf32, #rows>) -> tensor<1x1x2x?xi32, #half>
  return %picks : tensor<1x1x2x?xi32, #half>
}
}

// SUB-LABEL: func.func @sub(
// SUB: hip.sub
// SUB-NOT: ggml.

//--- sub.mlir
func.func @sub(%lhs: tensor<1x1x4x8xf32>, %rhs: tensor<1x1x1x8xf32>)
    -> tensor<1x1x4x8xf32> {
  %difference = "ggml.sub"(%lhs, %rhs) {
    ggml.contiguous = true, ggml.nb = [4, 32, 128, 128], ggml.ne = [8, 4, 1, 1]
  } : (tensor<1x1x4x8xf32>, tensor<1x1x1x8xf32>) -> tensor<1x1x4x8xf32>
  return %difference : tensor<1x1x4x8xf32>
}

// An attention softmax with a mask is not lowered; such a split is left to
// ggml-hip.

// MASKED: failed to legalize operation 'ggml.soft_max'

//--- masked.mlir
func.func @masked(%scores: tensor<1x1x4x8xf32>, %mask: tensor<1x1x4x8xf16>)
    -> tensor<1x1x4x8xf32> {
  %probs = "ggml.soft_max"(%scores, %mask) <{
    operandSegmentSizes = array<i32: 1, 1, 0>,
    scale = 0.125 : f32, max_bias = 0.0 : f32
  }> {
    ggml.contiguous = true, ggml.nb = [4, 32, 128, 128], ggml.ne = [8, 4, 1, 1]
  } : (tensor<1x1x4x8xf32>, tensor<1x1x4x8xf16>) -> tensor<1x1x4x8xf32>
  return %probs : tensor<1x1x4x8xf32>
}

// A router's gate is a dense f32 weight, and some models keep theirs in f16
// or bf16, one matrix or one a batch: hip.matmul by the weight as stored
// (a half-precision one widened by the product), with no cast before it.

// GATE-LABEL: func.func @gate(
// GATE: hip.matmul
// GATE-SAME: ins(%{{.*}}, %{{.*}} : tensor<1x1x4x16xf32>, tensor<1x1x8x16xf32>)
// GATE-SAME: outs(%{{.*}} : tensor<1x1x4x8xf32>)
// GATE-SAME: transB = 1
// GATE: hip.matmul
// GATE-SAME: ins(%{{.*}}, %{{.*}} : tensor<1x1x4x16xf32>, tensor<1x1x8x16xf16>)
// GATE-SAME: outs(%{{.*}} : tensor<1x1x4x8xf32>)
// GATE: hip.matmul
// GATE-SAME: ins(%{{.*}}, %{{.*}} : tensor<1x2x4x16xf32>, tensor<1x2x8x16xbf16>)
// GATE-SAME: outs(%{{.*}} : tensor<1x2x4x8xf32>)
// GATE-NOT: hip.cast
// GATE-NOT: ggml.

//--- gate.mlir
func.func @gate(%x: tensor<1x1x4x16xf32>, %w32: tensor<1x1x8x16xf32>,
                %w16: tensor<1x1x8x16xf16>, %xs: tensor<1x2x4x16xf32>,
                %ws: tensor<1x2x8x16xbf16>)
    -> (tensor<1x1x4x8xf32>, tensor<1x1x4x8xf32>, tensor<1x2x4x8xf32>) {
  %a = "ggml.mul_mat"(%w32, %x) <{
    precision = #ggml.compute_precision<default>, hint = 0 : i64
  }> {
    ggml.contiguous = true, ggml.nb = [4, 32, 128, 128], ggml.ne = [8, 4, 1, 1]
  } : (tensor<1x1x8x16xf32>, tensor<1x1x4x16xf32>) -> tensor<1x1x4x8xf32>
  %b = "ggml.mul_mat"(%w16, %x) <{
    precision = #ggml.compute_precision<default>, hint = 0 : i64
  }> {
    ggml.contiguous = true, ggml.nb = [4, 32, 128, 128], ggml.ne = [8, 4, 1, 1]
  } : (tensor<1x1x8x16xf16>, tensor<1x1x4x16xf32>) -> tensor<1x1x4x8xf32>
  %c = "ggml.mul_mat"(%ws, %xs) <{
    precision = #ggml.compute_precision<default>, hint = 0 : i64
  }> {
    ggml.contiguous = true, ggml.nb = [4, 32, 128, 256], ggml.ne = [8, 4, 2, 1]
  } : (tensor<1x2x8x16xbf16>, tensor<1x2x4x16xf32>) -> tensor<1x2x4x8xf32>
  return %a, %b, %c : tensor<1x1x4x8xf32>, tensor<1x1x4x8xf32>,
                      tensor<1x2x4x8xf32>
}

// A gate the split marks a weight of the model is the product's constant_b,
// which lets the runtime keep what it derives from it; another "constant"
// is not.

// GATE-CONSTANT-LABEL: func.func @gate_constant(
// GATE-CONSTANT: hip.matmul
// GATE-CONSTANT-SAME: tensor<1x1x8x16xf32>
// GATE-CONSTANT-SAME: constant_b
// GATE-CONSTANT: hip.matmul
// GATE-CONSTANT-NOT: constant_b
// GATE-CONSTANT: return

//--- gate-constant.mlir
func.func @gate_constant(%x: tensor<1x1x4x16xf32>,
                         %w: tensor<1x1x8x16xf32> {ggml.source_kind = "constant", ggml.model_weight},
                         %v: tensor<1x1x8x16xf32> {ggml.source_kind = "constant"})
    -> (tensor<1x1x4x8xf32>, tensor<1x1x4x8xf32>) {
  %a = "ggml.mul_mat"(%w, %x) <{
    precision = #ggml.compute_precision<default>, hint = 0 : i64
  }> {
    ggml.contiguous = true, ggml.nb = [4, 32, 128, 128], ggml.ne = [8, 4, 1, 1]
  } : (tensor<1x1x8x16xf32>, tensor<1x1x4x16xf32>) -> tensor<1x1x4x8xf32>
  %b = "ggml.mul_mat"(%v, %x) <{
    precision = #ggml.compute_precision<default>, hint = 0 : i64
  }> {
    ggml.contiguous = true, ggml.nb = [4, 32, 128, 128], ggml.ne = [8, 4, 1, 1]
  } : (tensor<1x1x8x16xf32>, tensor<1x1x4x16xf32>) -> tensor<1x1x4x8xf32>
  return %a, %b : tensor<1x1x4x8xf32>, tensor<1x1x4x8xf32>
}

// GGML repeats a weight's matrices along one batch dimension and pairs them
// along the other; hip.matmul pairs them one to one or repeats one matrix,
// so such a product is left to ggml-hip.

// PARTIAL-REPEAT: cannot lower GGML repeated matrix batch dimension 1

//--- partial-repeat.mlir
func.func @partial_repeat(%x: tensor<3x4x1x16xf32>, %w: tensor<3x1x8x16xf32>)
    -> tensor<3x4x1x8xf32> {
  %y = "ggml.mul_mat"(%w, %x) <{
    precision = #ggml.compute_precision<default>, hint = 0 : i64
  }> {
    ggml.contiguous = true, ggml.nb = [4, 32, 32, 128], ggml.ne = [8, 1, 4, 3]
  } : (tensor<3x1x8x16xf32>, tensor<3x4x1x16xf32>) -> tensor<3x4x1x8xf32>
  return %y : tensor<3x4x1x8xf32>
}

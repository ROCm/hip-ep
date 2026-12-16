// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// f16 activations widened for an f32 recurrence: the widening casts and the
// narrowing output cast fold into the op, which keeps the f32 state and decay.
// CHECK-LABEL: func.func @fold_f16_casts
// CHECK-SAME:    %[[Q:[a-z0-9]+]]: tensor<?x?x2048xf16>, %[[K:[a-z0-9]+]]: tensor<?x?x2048xf16>, %[[V:[a-z0-9]+]]: tensor<?x?x2048xf16>, %[[B:[a-z0-9]+]]: tensor<?x?x16xf16>
// CHECK-NOT:     hip.cast
// CHECK:         %[[Y:.*]]:2 = hip.linear_attention(%{{.*}}) ins(%[[Q]], %[[K]], %[[V]] : tensor<?x?x2048xf16>, tensor<?x?x2048xf16>, tensor<?x?x2048xf16>)
// CHECK-SAME:    decay(%{{.*}} : tensor<?x?x16xf32>) beta(%[[B]] : tensor<?x?x16xf16>)
// CHECK-SAME:    outs(%{{.*}}, %{{.*}} : tensor<?x?x2048xf16>, tensor<?x16x128x128xf32>)
// CHECK-NOT:     hip.cast
// CHECK:         return %[[Y]]#0, %[[Y]]#1
func.func @fold_f16_casts(%ctx: !hip.context,
    %q: tensor<?x?x2048xf16>, %k: tensor<?x?x2048xf16>,
    %v: tensor<?x?x2048xf16>, %b: tensor<?x?x16xf16>,
    %s: tensor<?x16x128x128xf32>, %d: tensor<?x?x16xf32>)
    -> (tensor<?x?x2048xf16>, tensor<?x16x128x128xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %n = tensor.dim %q, %c0 : tensor<?x?x2048xf16>
  %t = tensor.dim %q, %c1 : tensor<?x?x2048xf16>
  %e = tensor.empty(%n, %t) : tensor<?x?x2048xf32>
  %q32 = hip.cast(%ctx) ins(%q : tensor<?x?x2048xf16>) outs(%e : tensor<?x?x2048xf32>) {to = 1 : i64} : tensor<?x?x2048xf32>
  %ek = tensor.empty(%n, %t) : tensor<?x?x2048xf32>
  %k32 = hip.cast(%ctx) ins(%k : tensor<?x?x2048xf16>) outs(%ek : tensor<?x?x2048xf32>) {to = 1 : i64} : tensor<?x?x2048xf32>
  %ev = tensor.empty(%n, %t) : tensor<?x?x2048xf32>
  %v32 = hip.cast(%ctx) ins(%v : tensor<?x?x2048xf16>) outs(%ev : tensor<?x?x2048xf32>) {to = 1 : i64} : tensor<?x?x2048xf32>
  %eb = tensor.empty(%n, %t) : tensor<?x?x16xf32>
  %b32 = hip.cast(%ctx) ins(%b : tensor<?x?x16xf16>) outs(%eb : tensor<?x?x16xf32>) {to = 1 : i64} : tensor<?x?x16xf32>
  %es = tensor.empty(%n) : tensor<?x16x128x128xf32>
  %y:2 = hip.linear_attention(%ctx) ins(%q32, %k32, %v32 : tensor<?x?x2048xf32>, tensor<?x?x2048xf32>, tensor<?x?x2048xf32>) past_state(%s : tensor<?x16x128x128xf32>) decay(%d : tensor<?x?x16xf32>) beta(%b32 : tensor<?x?x16xf32>) outs(%e, %es : tensor<?x?x2048xf32>, tensor<?x16x128x128xf32>) {kv_num_heads = 16 : i64, q_num_heads = 16 : i64, scale = 0.0883883461 : f32} : tensor<?x?x2048xf32>, tensor<?x16x128x128xf32>
  %o16 = tensor.empty(%n, %t) : tensor<?x?x2048xf16>
  %o = hip.cast(%ctx) ins(%y#0 : tensor<?x?x2048xf32>) outs(%o16 : tensor<?x?x2048xf16>) {to = 10 : i64} : tensor<?x?x2048xf16>
  return %o, %y#1 : tensor<?x?x2048xf16>, tensor<?x16x128x128xf32>
}

// -----

// The f32 output has a second reader, so nothing folds: one io type covers
// every per-token tensor.
// CHECK-LABEL: func.func @keep_f32_output_reader
// CHECK-COUNT-3: hip.cast
// CHECK:         hip.linear_attention
// CHECK-SAME:    tensor<1x1x256xf32>, tensor<1x1x256xf32>, tensor<1x1x256xf32>
// CHECK:         hip.cast
func.func @keep_f32_output_reader(%ctx: !hip.context,
    %q: tensor<1x1x256xf16>, %k: tensor<1x1x256xf16>, %v: tensor<1x1x256xf16>,
    %s: tensor<1x2x128x128xf32>)
    -> (tensor<1x1x256xf16>, tensor<1x1x256xf32>, tensor<1x2x128x128xf32>) {
  %e = tensor.empty() : tensor<1x1x256xf32>
  %q32 = hip.cast(%ctx) ins(%q : tensor<1x1x256xf16>) outs(%e : tensor<1x1x256xf32>) {to = 1 : i64} : tensor<1x1x256xf32>
  %k32 = hip.cast(%ctx) ins(%k : tensor<1x1x256xf16>) outs(%e : tensor<1x1x256xf32>) {to = 1 : i64} : tensor<1x1x256xf32>
  %v32 = hip.cast(%ctx) ins(%v : tensor<1x1x256xf16>) outs(%e : tensor<1x1x256xf32>) {to = 1 : i64} : tensor<1x1x256xf32>
  %es = tensor.empty() : tensor<1x2x128x128xf32>
  %y:2 = hip.linear_attention(%ctx) ins(%q32, %k32, %v32 : tensor<1x1x256xf32>, tensor<1x1x256xf32>, tensor<1x1x256xf32>) past_state(%s : tensor<1x2x128x128xf32>) outs(%e, %es : tensor<1x1x256xf32>, tensor<1x2x128x128xf32>) {kv_num_heads = 2 : i64, q_num_heads = 2 : i64, update_rule = "linear"} : tensor<1x1x256xf32>, tensor<1x2x128x128xf32>
  %o16 = tensor.empty() : tensor<1x1x256xf16>
  %o = hip.cast(%ctx) ins(%y#0 : tensor<1x1x256xf32>) outs(%o16 : tensor<1x1x256xf16>) {to = 10 : i64} : tensor<1x1x256xf16>
  return %o, %y#0, %y#1 : tensor<1x1x256xf16>, tensor<1x1x256xf32>, tensor<1x2x128x128xf32>
}

// -----

// The query and key share one widening cast: it folds once, and the cleanup
// must not visit the cast a second time.
// CHECK-LABEL: func.func @shared_qk_cast
// CHECK-SAME:    %[[Q:[a-z0-9]+]]: tensor<1x1x256xf16>, %[[V:[a-z0-9]+]]: tensor<1x1x256xf16>
// CHECK-NOT:     hip.cast
// CHECK:         hip.linear_attention(%{{.*}}) ins(%[[Q]], %[[Q]], %[[V]] : tensor<1x1x256xf16>, tensor<1x1x256xf16>, tensor<1x1x256xf16>)
// CHECK-NOT:     hip.cast
func.func @shared_qk_cast(%ctx: !hip.context,
    %q: tensor<1x1x256xf16>, %v: tensor<1x1x256xf16>,
    %s: tensor<1x2x128x128xf32>)
    -> (tensor<1x1x256xf16>, tensor<1x2x128x128xf32>) {
  %e = tensor.empty() : tensor<1x1x256xf32>
  %q32 = hip.cast(%ctx) ins(%q : tensor<1x1x256xf16>) outs(%e : tensor<1x1x256xf32>) {to = 1 : i64} : tensor<1x1x256xf32>
  %ev = tensor.empty() : tensor<1x1x256xf32>
  %v32 = hip.cast(%ctx) ins(%v : tensor<1x1x256xf16>) outs(%ev : tensor<1x1x256xf32>) {to = 1 : i64} : tensor<1x1x256xf32>
  %eo = tensor.empty() : tensor<1x1x256xf32>
  %es = tensor.empty() : tensor<1x2x128x128xf32>
  %y:2 = hip.linear_attention(%ctx) ins(%q32, %q32, %v32 : tensor<1x1x256xf32>, tensor<1x1x256xf32>, tensor<1x1x256xf32>) past_state(%s : tensor<1x2x128x128xf32>) outs(%eo, %es : tensor<1x1x256xf32>, tensor<1x2x128x128xf32>) {kv_num_heads = 2 : i64, q_num_heads = 2 : i64, update_rule = "linear"} : tensor<1x1x256xf32>, tensor<1x2x128x128xf32>
  %o16 = tensor.empty() : tensor<1x1x256xf16>
  %o = hip.cast(%ctx) ins(%y#0 : tensor<1x1x256xf32>) outs(%o16 : tensor<1x1x256xf16>) {to = 10 : i64} : tensor<1x1x256xf16>
  return %o, %y#1 : tensor<1x1x256xf16>, tensor<1x2x128x128xf32>
}

// -----

// The gate fold turns the f32 sigmoid of beta into beta_sigmoid, which rounds
// to the per-token element type. Folding the casts would narrow that type to
// f16 and round the sigmoid there instead of in f32, so the casts stay.
// CHECK-LABEL: func.func @keep_casts_with_beta_sigmoid
// CHECK-NOT:     hip.sigmoid
// CHECK-COUNT-4: hip.cast
// CHECK:         hip.linear_attention
// CHECK-SAME:    tensor<1x1x256xf32>, tensor<1x1x256xf32>, tensor<1x1x256xf32>
// CHECK-SAME:    beta(%{{.*}} : tensor<1x1x2xf32>)
// CHECK-SAME:    beta_sigmoid
// CHECK:         hip.cast
func.func @keep_casts_with_beta_sigmoid(%ctx: !hip.context,
    %q: tensor<1x1x256xf16>, %k: tensor<1x1x256xf16>, %v: tensor<1x1x256xf16>,
    %braw: tensor<1x1x2xf16>, %s: tensor<1x2x128x128xf32>)
    -> (tensor<1x1x256xf16>, tensor<1x2x128x128xf32>) {
  %e = tensor.empty() : tensor<1x1x256xf32>
  %q32 = hip.cast(%ctx) ins(%q : tensor<1x1x256xf16>) outs(%e : tensor<1x1x256xf32>) {to = 1 : i64} : tensor<1x1x256xf32>
  %ek = tensor.empty() : tensor<1x1x256xf32>
  %k32 = hip.cast(%ctx) ins(%k : tensor<1x1x256xf16>) outs(%ek : tensor<1x1x256xf32>) {to = 1 : i64} : tensor<1x1x256xf32>
  %ev = tensor.empty() : tensor<1x1x256xf32>
  %v32 = hip.cast(%ctx) ins(%v : tensor<1x1x256xf16>) outs(%ev : tensor<1x1x256xf32>) {to = 1 : i64} : tensor<1x1x256xf32>
  %eb = tensor.empty() : tensor<1x1x2xf32>
  %b32 = hip.cast(%ctx) ins(%braw : tensor<1x1x2xf16>) outs(%eb : tensor<1x1x2xf32>) {to = 1 : i64} : tensor<1x1x2xf32>
  %esg = tensor.empty() : tensor<1x1x2xf32>
  %b = hip.sigmoid(%ctx) ins(%b32 : tensor<1x1x2xf32>) outs(%esg : tensor<1x1x2xf32>) : tensor<1x1x2xf32>
  %eo = tensor.empty() : tensor<1x1x256xf32>
  %es = tensor.empty() : tensor<1x2x128x128xf32>
  %y:2 = hip.linear_attention(%ctx) ins(%q32, %k32, %v32 : tensor<1x1x256xf32>, tensor<1x1x256xf32>, tensor<1x1x256xf32>) past_state(%s : tensor<1x2x128x128xf32>) beta(%b : tensor<1x1x2xf32>) outs(%eo, %es : tensor<1x1x256xf32>, tensor<1x2x128x128xf32>) {kv_num_heads = 2 : i64, q_num_heads = 2 : i64, update_rule = "delta"} : tensor<1x1x256xf32>, tensor<1x2x128x128xf32>
  %o16 = tensor.empty() : tensor<1x1x256xf16>
  %o = hip.cast(%ctx) ins(%y#0 : tensor<1x1x256xf32>) outs(%o16 : tensor<1x1x256xf16>) {to = 10 : i64} : tensor<1x1x256xf16>
  return %o, %y#1 : tensor<1x1x256xf16>, tensor<1x2x128x128xf32>
}

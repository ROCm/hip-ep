// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// A gated delta rule computes its per-head log-decay and beta with
// elementwise ops before hip.linear_attention:
//   g = A * softplus(f32(a) + dt_bias),  b = sigmoid(braw)
// hip-fusion-transform folds that prologue into the op (decay_bias,
// decay_scale, beta_sigmoid), which evaluates the same f32 expressions.

// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// CHECK-LABEL: func.func @gate_prologue
// CHECK-SAME:    %[[A:[a-z0-9]+]]: tensor<1x1x16xf16>, %[[BRAW:[a-z0-9]+]]: tensor<1x1x16xf16>, %[[BIAS:[a-z0-9]+]]: tensor<16xf32>, %[[SCALE:[a-z0-9]+]]: tensor<16xf32>
// CHECK-NOT:     hip.softplus
// CHECK-NOT:     hip.sigmoid
// CHECK:         hip.linear_attention
// CHECK-SAME:    decay(%[[A]] : tensor<1x1x16xf16>) beta(%[[BRAW]] : tensor<1x1x16xf16>)
// CHECK-SAME:    decay_bias(%[[BIAS]] : tensor<16xf32>) decay_scale(%[[SCALE]] : tensor<16xf32>)
// CHECK-SAME:    beta_sigmoid
func.func @gate_prologue(%ctx: !hip.context,
    %q: tensor<1x1x2048xf16>, %k: tensor<1x1x2048xf16>, %v: tensor<1x1x2048xf16>,
    %a: tensor<1x1x16xf16>, %braw: tensor<1x1x16xf16>,
    %bias: tensor<16xf32>, %scale: tensor<16xf32>,
    %s: tensor<1x16x128x128xf32>)
    -> (tensor<1x1x2048xf16>, tensor<1x16x128x128xf32>) {
  %e32 = tensor.empty() : tensor<1x1x16xf32>
  %a32 = hip.cast(%ctx) ins(%a : tensor<1x1x16xf16>) outs(%e32 : tensor<1x1x16xf32>) {to = 1 : i64} : tensor<1x1x16xf32>
  %ex = tensor.empty() : tensor<1x1x16xf32>
  %x = hip.add(%ctx) ins(%a32, %bias : tensor<1x1x16xf32>, tensor<16xf32>) outs(%ex : tensor<1x1x16xf32>) -> tensor<1x1x16xf32>
  %esp = tensor.empty() : tensor<1x1x16xf32>
  %sp = hip.softplus(%ctx) ins(%x : tensor<1x1x16xf32>) outs(%esp : tensor<1x1x16xf32>) : tensor<1x1x16xf32>
  %eg = tensor.empty() : tensor<1x1x16xf32>
  %g = hip.mul(%ctx) ins(%scale, %sp : tensor<16xf32>, tensor<1x1x16xf32>) outs(%eg : tensor<1x1x16xf32>) -> tensor<1x1x16xf32>
  %eb = tensor.empty() : tensor<1x1x16xf16>
  %b = hip.sigmoid(%ctx) ins(%braw : tensor<1x1x16xf16>) outs(%eb : tensor<1x1x16xf16>) : tensor<1x1x16xf16>
  %eo = tensor.empty() : tensor<1x1x2048xf16>
  %es = tensor.empty() : tensor<1x16x128x128xf32>
  %y:2 = hip.linear_attention(%ctx) ins(%q, %k, %v : tensor<1x1x2048xf16>, tensor<1x1x2048xf16>, tensor<1x1x2048xf16>) past_state(%s : tensor<1x16x128x128xf32>) decay(%g : tensor<1x1x16xf32>) beta(%b : tensor<1x1x16xf16>) outs(%eo, %es : tensor<1x1x2048xf16>, tensor<1x16x128x128xf32>) {kv_num_heads = 16 : i64, q_num_heads = 16 : i64, scale = 0.0883883461 : f32, update_rule = "gated_delta"} : tensor<1x1x2048xf16>, tensor<1x16x128x128xf32>
  return %y#0, %y#1 : tensor<1x1x2048xf16>, tensor<1x16x128x128xf32>
}

// -----

// The softplus has a second reader, so the decay prologue stays; the
// sigmoid still folds.
// CHECK-LABEL: func.func @softplus_reused
// CHECK:         hip.softplus
// CHECK-NOT:     hip.sigmoid
// CHECK:         hip.linear_attention
// CHECK-NOT:     decay_bias
// CHECK-SAME:    beta_sigmoid
func.func @softplus_reused(%ctx: !hip.context,
    %q: tensor<1x1x2048xf32>, %k: tensor<1x1x2048xf32>, %v: tensor<1x1x2048xf32>,
    %a: tensor<1x1x16xf32>, %braw: tensor<1x1x16xf32>,
    %bias: tensor<16xf32>, %scale: tensor<16xf32>,
    %s: tensor<1x16x128x128xf32>)
    -> (tensor<1x1x2048xf32>, tensor<1x16x128x128xf32>, tensor<1x1x16xf32>) {
  %ex = tensor.empty() : tensor<1x1x16xf32>
  %x = hip.add(%ctx) ins(%a, %bias : tensor<1x1x16xf32>, tensor<16xf32>) outs(%ex : tensor<1x1x16xf32>) -> tensor<1x1x16xf32>
  %esp = tensor.empty() : tensor<1x1x16xf32>
  %sp = hip.softplus(%ctx) ins(%x : tensor<1x1x16xf32>) outs(%esp : tensor<1x1x16xf32>) : tensor<1x1x16xf32>
  %eg = tensor.empty() : tensor<1x1x16xf32>
  %g = hip.mul(%ctx) ins(%sp, %scale : tensor<1x1x16xf32>, tensor<16xf32>) outs(%eg : tensor<1x1x16xf32>) -> tensor<1x1x16xf32>
  %eb = tensor.empty() : tensor<1x1x16xf32>
  %b = hip.sigmoid(%ctx) ins(%braw : tensor<1x1x16xf32>) outs(%eb : tensor<1x1x16xf32>) : tensor<1x1x16xf32>
  %eo = tensor.empty() : tensor<1x1x2048xf32>
  %es = tensor.empty() : tensor<1x16x128x128xf32>
  %y:2 = hip.linear_attention(%ctx) ins(%q, %k, %v : tensor<1x1x2048xf32>, tensor<1x1x2048xf32>, tensor<1x1x2048xf32>) past_state(%s : tensor<1x16x128x128xf32>) decay(%g : tensor<1x1x16xf32>) beta(%b : tensor<1x1x16xf32>) outs(%eo, %es : tensor<1x1x2048xf32>, tensor<1x16x128x128xf32>) {kv_num_heads = 16 : i64, q_num_heads = 16 : i64, scale = 0.0883883461 : f32, update_rule = "gated_delta"} : tensor<1x1x2048xf32>, tensor<1x16x128x128xf32>
  return %y#0, %y#1, %sp : tensor<1x1x2048xf32>, tensor<1x16x128x128xf32>, tensor<1x1x16xf32>
}

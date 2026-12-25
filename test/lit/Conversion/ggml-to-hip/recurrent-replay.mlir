// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// Speculative decoding's gated delta rule replaying its pending tokens
// (ggml_gated_delta_net_ext).

// The replay's state kept, from a one-slot cache: one rule replays the
// pending tokens and writes the state they leave over the cache's buffer,
// the step's tokens giving their attention alone. Nothing is copied out of
// the result.

#qk = #ggml.layout<ne = [32, 1, 3, 1], nb = [4, 128, 128, 384], offset = 0>
#gate = #ggml.layout<ne = [1, 1, 3, 1], nb = [4, 4, 4, 12], offset = 0>
#gates = #ggml.layout<ne = [1, 1, 6, 1], nb = [4, 4, 4, 24], offset = 0>
#count = #ggml.layout<ne = [1, 1, 1, 1], nb = [4, 4, 4, 4], offset = 0>
#state = #ggml.layout<ne = [32, 32, 1, 1], nb = [4, 128, 4096, 4096], offset = 0>
#packed = #ggml.layout<ne = [32, 35, 1, 1], nb = [4, 128, 4480, 4480], offset = 0>
#cache = #ggml.layout<ne = [1024, 1, 1, 1], nb = [4, 4096, 4096, 4096], offset = 0>
#kept = #ggml.layout<ne = [1024, 1, 1, 1], nb = [4, 4096, 4096, 4096], offset = 384>

// CHECK-LABEL: func.func @replay_kept(
// CHECK-SAME: %[[CACHE:[^:]+]]: tensor<1x1x1x1024xf32>)
// CHECK: %[[READ:.*]] = tensor.reshape %[[CACHE]]
// CHECK: %[[OUT:.*]] = bufferization.alloc_tensor() : tensor<1x1x1x1024xf32>
// CHECK: %[[RULE:.*]]:2 = hip.gated_delta_net_ggml_cache(%{{.*}}) ins({{.*}}, %[[READ]] :
// CHECK-SAME: replay(
// CHECK-SAME: outs(%{{.*}}, %[[OUT]] :
// CHECK-SAME: keep_replayed
// CHECK-NOT: hip.gated_delta_net_ggml(
// CHECK-NOT: copy(%[[RULE]]#1)
// CHECK: return %{{.*}}, %[[RULE]]#1
func.func @replay_kept(%q: tensor<1x3x1x32xf32, #qk>, %k: tensor<1x3x1x32xf32, #qk>,
                       %v: tensor<1x3x1x32xf32, #qk>, %g: tensor<1x3x1x1xf32, #gate>,
                       %b: tensor<1x3x1x1xf32, #gate>,
                       %pk: tensor<1x3x1x32xf32, #qk>, %pv: tensor<1x3x1x32xf32, #qk>,
                       %pgb: tensor<1x6x1x1xf32, #gates>,
                       %n: tensor<1x1x1x1xi32, #count>,
                       %cache: tensor<1x1x1x1024xf32, #cache>)
    -> (tensor<1x3x1x32xf32, #qk>, tensor<1x1x1x1024xf32, #cache>) {
  %s = ggml.reshape %cache
    : (tensor<1x1x1x1024xf32, #cache>) -> tensor<1x1x32x32xf32, #state>
  %rule = ggml.gated_delta_net %q, %k, %v, %g, %b, %s, %pk, %pv, %pgb, %n
    {replay_tokens = 3 : i64, keep_replayed = 1 : i64, state_snapshot_count = 1 : i64}
    : (tensor<1x3x1x32xf32, #qk>, tensor<1x3x1x32xf32, #qk>,
       tensor<1x3x1x32xf32, #qk>, tensor<1x3x1x1xf32, #gate>,
       tensor<1x3x1x1xf32, #gate>, tensor<1x1x32x32xf32, #state>,
       tensor<1x3x1x32xf32, #qk>, tensor<1x3x1x32xf32, #qk>,
       tensor<1x6x1x1xf32, #gates>, tensor<1x1x1x1xi32, #count>)
      -> tensor<1x1x35x32xf32, #packed>
  %kept = ggml.view %rule
    : (tensor<1x1x35x32xf32, #packed>) -> tensor<1x1x1x1024xf32, #kept>
  %slot = ggml.view %cache
    : (tensor<1x1x1x1024xf32, #cache>) -> tensor<1x1x1x1024xf32, #cache>
  %written = ggml.cpy %kept, %slot
    : (tensor<1x1x1x1024xf32, #kept>, tensor<1x1x1x1024xf32, #cache>)
      -> tensor<1x1x1x1024xf32, #cache>
  %attention = ggml.view %rule
    : (tensor<1x1x35x32xf32, #packed>) -> tensor<1x3x1x32xf32, #qk>
  return %attention, %written
    : tensor<1x3x1x32xf32, #qk>, tensor<1x1x1x1024xf32, #cache>
}

// -----

// The state after the step's tokens published: the same rule, which writes
// that state over the cache.

#qk = #ggml.layout<ne = [32, 1, 3, 1], nb = [4, 128, 128, 384], offset = 0>
#gate = #ggml.layout<ne = [1, 1, 3, 1], nb = [4, 4, 4, 12], offset = 0>
#gates = #ggml.layout<ne = [1, 1, 6, 1], nb = [4, 4, 4, 24], offset = 0>
#count = #ggml.layout<ne = [1, 1, 1, 1], nb = [4, 4, 4, 4], offset = 0>
#state = #ggml.layout<ne = [32, 32, 1, 1], nb = [4, 128, 4096, 4096], offset = 0>
#packed = #ggml.layout<ne = [32, 35, 1, 1], nb = [4, 128, 4480, 4480], offset = 0>
#cache = #ggml.layout<ne = [1024, 1, 1, 1], nb = [4, 4096, 4096, 4096], offset = 0>
#kept = #ggml.layout<ne = [1024, 1, 1, 1], nb = [4, 4096, 4096, 4096], offset = 384>

// CHECK-LABEL: func.func @replay_committed(
// CHECK: %[[OUT:.*]] = bufferization.alloc_tensor() : tensor<1x1x1x1024xf32>
// CHECK: %[[RULE:.*]]:2 = hip.gated_delta_net_ggml_cache(%{{.*}}) ins(
// CHECK-SAME: replay(
// CHECK-SAME: outs(%{{.*}}, %[[OUT]] :
// CHECK-SAME: {first_element = 0 : i64, slot_stride = 0 : i64, snapshots = 1 : i64}
// CHECK: return %{{.*}}, %[[RULE]]#1
func.func @replay_committed(%q: tensor<1x3x1x32xf32, #qk>, %k: tensor<1x3x1x32xf32, #qk>,
                            %v: tensor<1x3x1x32xf32, #qk>, %g: tensor<1x3x1x1xf32, #gate>,
                            %b: tensor<1x3x1x1xf32, #gate>,
                            %pk: tensor<1x3x1x32xf32, #qk>, %pv: tensor<1x3x1x32xf32, #qk>,
                            %pgb: tensor<1x6x1x1xf32, #gates>,
                            %n: tensor<1x1x1x1xi32, #count>,
                            %cache: tensor<1x1x1x1024xf32, #cache>)
    -> (tensor<1x3x1x32xf32, #qk>, tensor<1x1x1x1024xf32, #cache>) {
  %s = ggml.reshape %cache
    : (tensor<1x1x1x1024xf32, #cache>) -> tensor<1x1x32x32xf32, #state>
  %rule = ggml.gated_delta_net %q, %k, %v, %g, %b, %s, %pk, %pv, %pgb, %n
    {replay_tokens = 3 : i64, state_snapshot_count = 1 : i64}
    : (tensor<1x3x1x32xf32, #qk>, tensor<1x3x1x32xf32, #qk>,
       tensor<1x3x1x32xf32, #qk>, tensor<1x3x1x1xf32, #gate>,
       tensor<1x3x1x1xf32, #gate>, tensor<1x1x32x32xf32, #state>,
       tensor<1x3x1x32xf32, #qk>, tensor<1x3x1x32xf32, #qk>,
       tensor<1x6x1x1xf32, #gates>, tensor<1x1x1x1xi32, #count>)
      -> tensor<1x1x35x32xf32, #packed>
  %kept = ggml.view %rule
    : (tensor<1x1x35x32xf32, #packed>) -> tensor<1x1x1x1024xf32, #kept>
  %slot = ggml.view %cache
    : (tensor<1x1x1x1024xf32, #cache>) -> tensor<1x1x1x1024xf32, #cache>
  %written = ggml.cpy %kept, %slot
    : (tensor<1x1x1x1024xf32, #kept>, tensor<1x1x1x1024xf32, #cache>)
      -> tensor<1x1x1x1024xf32, #cache>
  %attention = ggml.view %rule
    : (tensor<1x1x35x32xf32, #packed>) -> tensor<1x3x1x32xf32, #qk>
  return %attention, %written
    : tensor<1x3x1x32xf32, #qk>, tensor<1x1x1x1024xf32, #cache>
}

// -----

// A state not read from a cache: the rule replays and runs the step, its
// state after the attention; kept, the state the replay leaves.

#qk = #ggml.layout<ne = [32, 1, 3, 1], nb = [4, 128, 128, 384], offset = 0>
#gate = #ggml.layout<ne = [1, 1, 3, 1], nb = [4, 4, 4, 12], offset = 0>
#gates = #ggml.layout<ne = [1, 1, 6, 1], nb = [4, 4, 4, 24], offset = 0>
#count = #ggml.layout<ne = [1, 1, 1, 1], nb = [4, 4, 4, 4], offset = 0>
#state = #ggml.layout<ne = [32, 32, 1, 1], nb = [4, 128, 4096, 4096], offset = 0>
#packed = #ggml.layout<ne = [32, 35, 1, 1], nb = [4, 128, 4480, 4480], offset = 0>

// CHECK-LABEL: func.func @replay_from_input(
// CHECK: %[[RULE:.*]] = hip.gated_delta_net_ggml(%{{.*}}) ins(
// CHECK-SAME: replay(
// CHECK-SAME: {keep_replayed, snapshots = 1 : i64}
// CHECK-NOT: tensor.insert_slice
// CHECK: return %[[RULE]]
func.func @replay_from_input(%q: tensor<1x3x1x32xf32, #qk>, %k: tensor<1x3x1x32xf32, #qk>,
                             %v: tensor<1x3x1x32xf32, #qk>, %g: tensor<1x3x1x1xf32, #gate>,
                             %b: tensor<1x3x1x1xf32, #gate>, %s: tensor<1x1x32x32xf32, #state>,
                             %pk: tensor<1x3x1x32xf32, #qk>, %pv: tensor<1x3x1x32xf32, #qk>,
                             %pgb: tensor<1x6x1x1xf32, #gates>,
                             %n: tensor<1x1x1x1xi32, #count>)
    -> tensor<1x1x35x32xf32, #packed> {
  %rule = ggml.gated_delta_net %q, %k, %v, %g, %b, %s, %pk, %pv, %pgb, %n
    {replay_tokens = 3 : i64, keep_replayed = 1 : i64, state_snapshot_count = 1 : i64}
    : (tensor<1x3x1x32xf32, #qk>, tensor<1x3x1x32xf32, #qk>,
       tensor<1x3x1x32xf32, #qk>, tensor<1x3x1x1xf32, #gate>,
       tensor<1x3x1x1xf32, #gate>, tensor<1x1x32x32xf32, #state>,
       tensor<1x3x1x32xf32, #qk>, tensor<1x3x1x32xf32, #qk>,
       tensor<1x6x1x1xf32, #gates>, tensor<1x1x1x1xi32, #count>)
      -> tensor<1x1x35x32xf32, #packed>
  return %rule : tensor<1x1x35x32xf32, #packed>
}

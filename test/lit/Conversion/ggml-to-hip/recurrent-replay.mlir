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

// -----

// A verifying step over a convolution's packed rows (llama.cpp's gated
// delta net layer): the replay and the kept state in the packed rule, which
// also writes the normalized keys and the values the step keeps pending -
// read from it, no norms or gates left apart.

#x = #ggml.layout<ne = [256, 1*s0, 1, 1], nb = [4, 1024, 1024*s0, 1024*s0], offset = 0>
#qv = #ggml.layout<ne = [64, 1, 1*s0, 1], nb = [4, 256, 1024, 1024*s0], offset = 0>
#kv = #ggml.layout<ne = [64, 1, 1*s0, 1], nb = [4, 256, 1024, 1024*s0], offset = 256>
#vv = #ggml.layout<ne = [64, 2, 1*s0, 1], nb = [4, 256, 1024, 1024*s0], offset = 512>
#qk = #ggml.layout<ne = [64, 1, 1*s0, 1], nb = [4, 256, 256, 256*s0], offset = 0>
#heads = #ggml.layout<ne = [2, 1*s0, 1, 1], nb = [4, 8, 8*s0, 8*s0], offset = 0>
#head = #ggml.layout<ne = [2, 1, 1, 1], nb = [4, 8, 8, 8], offset = 0>
#gate = #ggml.layout<ne = [1, 2, 1*s0, 1], nb = [4, 4, 8, 8*s0], offset = 0>
#cache = #ggml.layout<ne = [8192, 1, 1, 1], nb = [4, 32768, 32768, 32768], offset = 0>
#state = #ggml.layout<ne = [64, 64, 2, 1], nb = [4, 256, 16384, 32768], offset = 0>
#pk = #ggml.layout<ne = [64, 1, 3, 1], nb = [4, 256, 256, 768], offset = 0>
#pv = #ggml.layout<ne = [64, 2, 3, 1], nb = [4, 256, 512, 1536], offset = 0>
#pg = #ggml.layout<ne = [1, 2, 6, 1], nb = [4, 4, 8, 48], offset = 0>
#count = #ggml.layout<ne = [1, 1, 1, 1], nb = [4, 4, 4, 4], offset = 0>
#packed = #ggml.layout<ne = [128, 1*s0 + 64, 1, 1], nb = [4, 512, 512*s0 + 32768, 512*s0 + 32768], offset = 0>
#att = #ggml.layout<ne = [64, 2, 1*s0, 1], nb = [4, 256, 512, 512*s0], offset = 0>
#kept = #ggml.layout<ne = [8192, 1, 1, 1], nb = [4, 32768, 32768, 32768], offset = 512*s0>
#kcache = #ggml.layout<ne = [192, 1, 1, 1], nb = [4, 768, 768, 768], offset = 0>
#krows = #ggml.layout<ne = [64, 1, 3, 1], nb = [4, 256, 256, 768], offset = 0>
#kslots = #ggml.layout<ne = [64, 1, 1*s0, 1], nb = [4, 256, 256, 768], offset = 0>
#vcache = #ggml.layout<ne = [384, 1, 1, 1], nb = [4, 1536, 1536, 1536], offset = 0>
#vrows = #ggml.layout<ne = [64, 2, 3, 1], nb = [4, 256, 512, 1536], offset = 0>
#vslots = #ggml.layout<ne = [64, 2, 1*s0, 1], nb = [4, 256, 512, 1536], offset = 0>

module attributes {ggml.symbols = [{inputs = [{dimension = 1 : i64, input = "x", scale = 1 : i64}], maximum = 3 : i64, minimum = 1 : i64, name = "s0", type = "index"}]} {
// CHECK-LABEL: func.func @packed_replay_kept(
// CHECK-NOT: hip.row_program
// CHECK-NOT: hip.softplus
// CHECK: %[[RULE:.*]]:6 = hip.gated_delta_net_ggml_packed(%{{.*}}) ins(%{{.*}}) replay(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : tensor<1x3x1x64xf32>, tensor<1x3x2x64xf32>, tensor<1x6x2x1xf32>, tensor<1x1x1x1xi32>) outs({{.*}} : tensor<1x1x?x128xf32>, tensor<1x1x1x8192xf32>, tensor<1x?x1x64xf32>, tensor<1x?x2x64xf32>, tensor<1x?x2x1xf32>, tensor<1x?x2x1xf32>)
// CHECK-SAME: keep_replayed
// CHECK-NOT: hip.sigmoid
// CHECK: hip.cast(%{{.*}}) ins(%[[RULE]]#2 :
// CHECK: %[[KEYS:.*]] = hip.tensor_scatter
// CHECK: hip.cast(%{{.*}}) ins(%[[RULE]]#3 :
// CHECK: %[[VALUES:.*]] = hip.tensor_scatter
// CHECK: return %{{.*}}, %[[RULE]]#1, %{{.*}}, %{{.*}} :
func.func @packed_replay_kept(%x: tensor<1x1x?x256xf32, #x> {ggml.source_name = "x"},
                              %alpha: tensor<1x1x?x2xf32, #heads>,
                              %beta: tensor<1x?x2x1xf32, #gate>,
                              %dt: tensor<1x1x1x2xf32, #head>,
                              %a: tensor<1x1x1x2xf32, #head>,
                              %cache: tensor<1x1x1x8192xf32, #cache>,
                              %pk: tensor<1x3x1x64xf32, #pk>,
                              %pv: tensor<1x3x2x64xf32, #pv>,
                              %pg: tensor<1x6x2x1xf32, #pg>,
                              %n: tensor<1x1x1x1xi32, #count>,
                              %kc: tensor<1x1x1x192xf32, #kcache>,
                              %vc: tensor<1x1x1x384xf32, #vcache>)
    -> (tensor<1x?x2x64xf32, #att>, tensor<1x1x1x8192xf32, #cache>,
        tensor<1x1x1x192xf32, #kcache>, tensor<1x1x1x384xf32, #vcache>) {
  %q0 = ggml.view %x : (tensor<1x1x?x256xf32, #x>) -> tensor<1x?x1x64xf32, #qv>
  %k0 = ggml.view %x : (tensor<1x1x?x256xf32, #x>) -> tensor<1x?x1x64xf32, #kv>
  %v = ggml.view %x : (tensor<1x1x?x256xf32, #x>) -> tensor<1x?x2x64xf32, #vv>
  %qn = ggml.rms_norm %q0 {epsilon = 1.0e-06 : f32} : (tensor<1x?x1x64xf32, #qv>) -> tensor<1x?x1x64xf32, #qk>
  %q = ggml.scale %qn {bias = 0.0 : f32, scale = 0.125 : f32} : (tensor<1x?x1x64xf32, #qk>) -> tensor<1x?x1x64xf32, #qk>
  %kn = ggml.rms_norm %k0 {epsilon = 1.0e-06 : f32} : (tensor<1x?x1x64xf32, #kv>) -> tensor<1x?x1x64xf32, #qk>
  %k = ggml.scale %kn {bias = 0.0 : f32, scale = 0.125 : f32} : (tensor<1x?x1x64xf32, #qk>) -> tensor<1x?x1x64xf32, #qk>
  %biased = ggml.add %alpha, %dt : (tensor<1x1x?x2xf32, #heads>, tensor<1x1x1x2xf32, #head>) -> tensor<1x1x?x2xf32, #heads>
  %soft = ggml.unary %biased {unary_kind = #ggml.unary_kind<softplus>} : (tensor<1x1x?x2xf32, #heads>) -> tensor<1x1x?x2xf32, #heads>
  %decay = ggml.mul %soft, %a : (tensor<1x1x?x2xf32, #heads>, tensor<1x1x1x2xf32, #head>) -> tensor<1x1x?x2xf32, #heads>
  %g = ggml.reshape %decay : (tensor<1x1x?x2xf32, #heads>) -> tensor<1x?x2x1xf32, #gate>
  %b = ggml.unary %beta {unary_kind = #ggml.unary_kind<sigmoid>} : (tensor<1x?x2x1xf32, #gate>) -> tensor<1x?x2x1xf32, #gate>
  %s = ggml.reshape %cache : (tensor<1x1x1x8192xf32, #cache>) -> tensor<1x2x64x64xf32, #state>
  %r = ggml.gated_delta_net %q, %k, %v, %g, %b, %s, %pk, %pv, %pg, %n
    {keep_replayed = 1 : i64, replay_tokens = 3 : i64, state_snapshot_count = 1 : i64}
    : (tensor<1x?x1x64xf32, #qk>, tensor<1x?x1x64xf32, #qk>, tensor<1x?x2x64xf32, #vv>,
       tensor<1x?x2x1xf32, #gate>, tensor<1x?x2x1xf32, #gate>, tensor<1x2x64x64xf32, #state>,
       tensor<1x3x1x64xf32, #pk>, tensor<1x3x2x64xf32, #pv>, tensor<1x6x2x1xf32, #pg>,
       tensor<1x1x1x1xi32, #count>) -> tensor<1x1x?x128xf32, #packed>
  %states = ggml.view %r : (tensor<1x1x?x128xf32, #packed>) -> tensor<1x1x1x8192xf32, #kept>
  %whole = ggml.view %cache : (tensor<1x1x1x8192xf32, #cache>) -> tensor<1x1x1x8192xf32, #cache>
  %written = ggml.cpy %states, %whole : (tensor<1x1x1x8192xf32, #kept>, tensor<1x1x1x8192xf32, #cache>) -> tensor<1x1x1x8192xf32, #cache>
  %attention = ggml.view %r : (tensor<1x1x?x128xf32, #packed>) -> tensor<1x?x2x64xf32, #att>
  %kall = ggml.view %k : (tensor<1x?x1x64xf32, #qk>) -> tensor<1x?x1x64xf32, #qk>
  %krows = ggml.reshape %kc : (tensor<1x1x1x192xf32, #kcache>) -> tensor<1x3x1x64xf32, #krows>
  %kslots = ggml.view %krows : (tensor<1x3x1x64xf32, #krows>) -> tensor<1x?x1x64xf32, #kslots>
  %kcpy = ggml.cpy %kall, %kslots : (tensor<1x?x1x64xf32, #qk>, tensor<1x?x1x64xf32, #kslots>) -> tensor<1x?x1x64xf32, #kslots>
  %kstored = ggml.store %kc, %kcpy : (tensor<1x1x1x192xf32, #kcache>, tensor<1x?x1x64xf32, #kslots>) -> tensor<1x1x1x192xf32, #kcache>
  %vall = ggml.view %v : (tensor<1x?x2x64xf32, #vv>) -> tensor<1x?x2x64xf32, #vv>
  %vrows = ggml.reshape %vc : (tensor<1x1x1x384xf32, #vcache>) -> tensor<1x3x2x64xf32, #vrows>
  %vslots = ggml.view %vrows : (tensor<1x3x2x64xf32, #vrows>) -> tensor<1x?x2x64xf32, #vslots>
  %vcpy = ggml.cpy %vall, %vslots : (tensor<1x?x2x64xf32, #vv>, tensor<1x?x2x64xf32, #vslots>) -> tensor<1x?x2x64xf32, #vslots>
  %vstored = ggml.store %vc, %vcpy : (tensor<1x1x1x384xf32, #vcache>, tensor<1x?x2x64xf32, #vslots>) -> tensor<1x1x1x384xf32, #vcache>
  return %attention, %written, %kstored, %vstored
    : tensor<1x?x2x64xf32, #att>, tensor<1x1x1x8192xf32, #cache>,
      tensor<1x1x1x192xf32, #kcache>, tensor<1x1x1x384xf32, #vcache>
}
}

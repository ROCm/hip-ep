// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// The recurrent layers' operations: the gated delta rule (into a cache's
// slots, or its states packed after its attention) and SSM_CONV.

// A gated delta rule whose kept states are copied, all of them, into a
// recurrent cache's slots (one sequence, three tokens, two states kept, a
// head of 32): the rule writes them there itself. The cache is all slots, so
// the update is a new cache the rule fills, nothing copied into it.

#qk = #ggml.layout<ne = [32, 1, 3, 1], nb = [4, 128, 128, 384], offset = 0>
#gate = #ggml.layout<ne = [1, 1, 3, 1], nb = [4, 4, 4, 12], offset = 0>
#state = #ggml.layout<ne = [32, 32, 1, 1], nb = [4, 128, 4096, 4096], offset = 0>
#packed = #ggml.layout<ne = [32, 67, 1, 1], nb = [4, 128, 8576, 8576], offset = 0>
#kept = #ggml.layout<ne = [1024, 1, 2, 1], nb = [4, 4096, 4096, 8192], offset = 384>
#cache = #ggml.layout<ne = [1024, 2, 1, 1], nb = [4, 4096, 8192, 8192], offset = 0>
#slots = #ggml.layout<ne = [1024, 1, 2, 1], nb = [4, 4096, 4096, 8192], offset = 0>

// CHECK-LABEL: func.func @states_into_all_slots(
// CHECK: %[[INIT:.*]] = bufferization.alloc_tensor() : tensor<1x1x2x1024xf32>
// CHECK: %[[RULE:.*]]:2 = hip.gated_delta_net_ggml_cache
// CHECK-NOT: cache(
// CHECK-SAME: outs({{.*}}, %[[INIT]] :
// CHECK-SAME: first_element = 0 : i64, slot_stride = 1024 : i64, snapshots = 2 : i64
// CHECK-NOT: ggml.
// CHECK-NOT: hip.gated_delta_net_ggml(
// CHECK: return %{{.*}}, %[[RULE]]#1
func.func @states_into_all_slots(%q: tensor<1x3x1x32xf32, #qk>,
                                 %k: tensor<1x3x1x32xf32, #qk>,
                                 %v: tensor<1x3x1x32xf32, #qk>,
                                 %g: tensor<1x3x1x1xf32, #gate>,
                                 %b: tensor<1x3x1x1xf32, #gate>,
                                 %s: tensor<1x1x32x32xf32, #state>,
                                 %cache: tensor<1x1x2x1024xf32, #cache>)
    -> (tensor<1x3x1x32xf32, #qk>, tensor<1x1x2x1024xf32, #cache>) {
  %rule = ggml.gated_delta_net %q, %k, %v, %g, %b, %s
    {state_snapshot_count = 2 : i64}
    : (tensor<1x3x1x32xf32, #qk>, tensor<1x3x1x32xf32, #qk>,
       tensor<1x3x1x32xf32, #qk>, tensor<1x3x1x1xf32, #gate>,
       tensor<1x3x1x1xf32, #gate>, tensor<1x1x32x32xf32, #state>)
      -> tensor<1x1x67x32xf32, #packed>
  %kept = ggml.view %rule
    : (tensor<1x1x67x32xf32, #packed>) -> tensor<1x2x1x1024xf32, #kept>
  %slots = ggml.view %cache
    : (tensor<1x1x2x1024xf32, #cache>) -> tensor<1x2x1x1024xf32, #slots>
  %written = ggml.cpy %kept, %slots
    : (tensor<1x2x1x1024xf32, #kept>, tensor<1x2x1x1024xf32, #slots>)
      -> tensor<1x2x1x1024xf32, #slots>
  %updated = ggml.reshape %written
    : (tensor<1x2x1x1024xf32, #slots>) -> tensor<1x1x2x1024xf32, #cache>
  %attention = ggml.view %rule
    : (tensor<1x1x67x32xf32, #packed>) -> tensor<1x3x1x32xf32, #qk>
  return %attention, %updated
    : tensor<1x3x1x32xf32, #qk>, tensor<1x1x2x1024xf32, #cache>
}

// -----

// Some of the cache's rows (two slots from its second row of three): the
// rows the rule does not write are the cache's, copied into the update
// unless it is the cache's own buffer.

#qk = #ggml.layout<ne = [32, 1, 3, 1], nb = [4, 128, 128, 384], offset = 0>
#gate = #ggml.layout<ne = [1, 1, 3, 1], nb = [4, 4, 4, 12], offset = 0>
#state = #ggml.layout<ne = [32, 32, 1, 1], nb = [4, 128, 4096, 4096], offset = 0>
#packed = #ggml.layout<ne = [32, 67, 1, 1], nb = [4, 128, 8576, 8576], offset = 0>
#kept = #ggml.layout<ne = [1024, 1, 2, 1], nb = [4, 4096, 4096, 8192], offset = 384>
#cache = #ggml.layout<ne = [1024, 3, 1, 1], nb = [4, 4096, 12288, 12288], offset = 0>
#slots = #ggml.layout<ne = [1024, 1, 2, 1], nb = [4, 4096, 4096, 8192], offset = 4096>

// CHECK-LABEL: func.func @states_into_some_rows(
// CHECK-SAME: %[[CACHE:[^:]*]]: tensor<1x1x3x1024xf32>
// CHECK: %[[INIT:.*]] = bufferization.alloc_tensor() : tensor<1x1x3x1024xf32>
// CHECK: %[[RULE:.*]]:2 = hip.gated_delta_net_ggml_cache
// CHECK-SAME: cache(%[[CACHE]] : tensor<1x1x3x1024xf32>)
// CHECK-SAME: outs({{.*}}, %[[INIT]] :
// CHECK-SAME: first_element = 1024 : i64, slot_stride = 1024 : i64, snapshots = 2 : i64
// CHECK-NOT: ggml.
// CHECK: return %{{.*}}, %[[RULE]]#1
func.func @states_into_some_rows(%q: tensor<1x3x1x32xf32, #qk>,
                                 %k: tensor<1x3x1x32xf32, #qk>,
                                 %v: tensor<1x3x1x32xf32, #qk>,
                                 %g: tensor<1x3x1x1xf32, #gate>,
                                 %b: tensor<1x3x1x1xf32, #gate>,
                                 %s: tensor<1x1x32x32xf32, #state>,
                                 %cache: tensor<1x1x3x1024xf32, #cache>)
    -> (tensor<1x3x1x32xf32, #qk>, tensor<1x1x3x1024xf32, #cache>) {
  %rule = ggml.gated_delta_net %q, %k, %v, %g, %b, %s
    {state_snapshot_count = 2 : i64}
    : (tensor<1x3x1x32xf32, #qk>, tensor<1x3x1x32xf32, #qk>,
       tensor<1x3x1x32xf32, #qk>, tensor<1x3x1x1xf32, #gate>,
       tensor<1x3x1x1xf32, #gate>, tensor<1x1x32x32xf32, #state>)
      -> tensor<1x1x67x32xf32, #packed>
  %kept = ggml.view %rule
    : (tensor<1x1x67x32xf32, #packed>) -> tensor<1x2x1x1024xf32, #kept>
  %slots = ggml.view %cache
    : (tensor<1x1x3x1024xf32, #cache>) -> tensor<1x2x1x1024xf32, #slots>
  %written = ggml.cpy %kept, %slots
    : (tensor<1x2x1x1024xf32, #kept>, tensor<1x2x1x1024xf32, #slots>)
      -> tensor<1x2x1x1024xf32, #slots>
  %updated = ggml.store %cache, %written
    : (tensor<1x1x3x1024xf32, #cache>, tensor<1x2x1x1024xf32, #slots>)
      -> tensor<1x1x3x1024xf32, #cache>
  %attention = ggml.view %rule
    : (tensor<1x1x67x32xf32, #packed>) -> tensor<1x3x1x32xf32, #qk>
  return %attention, %updated
    : tensor<1x3x1x32xf32, #qk>, tensor<1x1x3x1024xf32, #cache>
}

// -----

// The kept states read by something else as well: they stay where the rule
// packs them, and the copy stays a copy.

#qk = #ggml.layout<ne = [32, 1, 3, 1], nb = [4, 128, 128, 384], offset = 0>
#gate = #ggml.layout<ne = [1, 1, 3, 1], nb = [4, 4, 4, 12], offset = 0>
#state = #ggml.layout<ne = [32, 32, 1, 1], nb = [4, 128, 4096, 4096], offset = 0>
#packed = #ggml.layout<ne = [32, 67, 1, 1], nb = [4, 128, 8576, 8576], offset = 0>
#kept = #ggml.layout<ne = [1024, 1, 2, 1], nb = [4, 4096, 4096, 8192], offset = 384>
#cache = #ggml.layout<ne = [1024, 2, 1, 1], nb = [4, 4096, 8192, 8192], offset = 0>
#slots = #ggml.layout<ne = [1024, 1, 2, 1], nb = [4, 4096, 4096, 8192], offset = 0>

// CHECK-LABEL: func.func @states_read_elsewhere(
// CHECK: hip.gated_delta_net_ggml(
// CHECK-NOT: hip.gated_delta_net_ggml_cache
func.func @states_read_elsewhere(%q: tensor<1x3x1x32xf32, #qk>,
                                 %k: tensor<1x3x1x32xf32, #qk>,
                                 %v: tensor<1x3x1x32xf32, #qk>,
                                 %g: tensor<1x3x1x1xf32, #gate>,
                                 %b: tensor<1x3x1x1xf32, #gate>,
                                 %s: tensor<1x1x32x32xf32, #state>,
                                 %cache: tensor<1x1x2x1024xf32, #cache>)
    -> (tensor<1x2x1x1024xf32, #kept>, tensor<1x1x2x1024xf32, #cache>) {
  %rule = ggml.gated_delta_net %q, %k, %v, %g, %b, %s
    {state_snapshot_count = 2 : i64}
    : (tensor<1x3x1x32xf32, #qk>, tensor<1x3x1x32xf32, #qk>,
       tensor<1x3x1x32xf32, #qk>, tensor<1x3x1x1xf32, #gate>,
       tensor<1x3x1x1xf32, #gate>, tensor<1x1x32x32xf32, #state>)
      -> tensor<1x1x67x32xf32, #packed>
  %kept = ggml.view %rule
    : (tensor<1x1x67x32xf32, #packed>) -> tensor<1x2x1x1024xf32, #kept>
  %again = ggml.view %rule
    : (tensor<1x1x67x32xf32, #packed>) -> tensor<1x2x1x1024xf32, #kept>
  %slots = ggml.view %cache
    : (tensor<1x1x2x1024xf32, #cache>) -> tensor<1x2x1x1024xf32, #slots>
  %written = ggml.cpy %kept, %slots
    : (tensor<1x2x1x1024xf32, #kept>, tensor<1x2x1x1024xf32, #slots>)
      -> tensor<1x2x1x1024xf32, #slots>
  %updated = ggml.reshape %written
    : (tensor<1x2x1x1024xf32, #slots>) -> tensor<1x1x2x1024xf32, #cache>
  return %again, %updated
    : tensor<1x2x1x1024xf32, #kept>, tensor<1x1x2x1024xf32, #cache>
}

// -----

// A cache the step has already written (its first row cleared): the rule
// updates that one where it is.

#qk = #ggml.layout<ne = [32, 1, 3, 1], nb = [4, 128, 128, 384], offset = 0>
#gate = #ggml.layout<ne = [1, 1, 3, 1], nb = [4, 4, 4, 12], offset = 0>
#state = #ggml.layout<ne = [32, 32, 1, 1], nb = [4, 128, 4096, 4096], offset = 0>
#packed = #ggml.layout<ne = [32, 67, 1, 1], nb = [4, 128, 8576, 8576], offset = 0>
#kept = #ggml.layout<ne = [1024, 1, 2, 1], nb = [4, 4096, 4096, 8192], offset = 384>
#cache = #ggml.layout<ne = [1024, 2, 1, 1], nb = [4, 4096, 8192, 8192], offset = 0>
#row = #ggml.layout<ne = [1024, 1, 1, 1], nb = [4, 4096, 4096, 4096], offset = 0>
#slots = #ggml.layout<ne = [1024, 1, 2, 1], nb = [4, 4096, 4096, 8192], offset = 0>

// CHECK-LABEL: func.func @states_into_written_cache(
// CHECK: %[[CLEARED:.*]] = hip.tensor_scatter
// CHECK: %[[CACHE:.*]] = tensor.expand_shape %[[CLEARED]]
// CHECK: %[[RULE:.*]]:2 = hip.gated_delta_net_ggml_cache
// CHECK-NOT: cache(
// CHECK-SAME: outs({{.*}}, %[[CACHE]] :
// CHECK: return %{{.*}}, %[[RULE]]#1
func.func @states_into_written_cache(%q: tensor<1x3x1x32xf32, #qk>,
                                     %k: tensor<1x3x1x32xf32, #qk>,
                                     %v: tensor<1x3x1x32xf32, #qk>,
                                     %g: tensor<1x3x1x1xf32, #gate>,
                                     %b: tensor<1x3x1x1xf32, #gate>,
                                     %s: tensor<1x1x32x32xf32, #state>,
                                     %cache: tensor<1x1x2x1024xf32, #cache>)
    -> (tensor<1x3x1x32xf32, #qk>, tensor<1x1x2x1024xf32, #cache>) {
  %first = ggml.view %cache
    : (tensor<1x1x2x1024xf32, #cache>) -> tensor<1x1x1x1024xf32, #row>
  %zeros = ggml.fill %first {in_place = true, value = 0.0 : f32}
    : (tensor<1x1x1x1024xf32, #row>) -> tensor<1x1x1x1024xf32, #row>
  %cleared = ggml.store %cache, %zeros
    : (tensor<1x1x2x1024xf32, #cache>, tensor<1x1x1x1024xf32, #row>)
      -> tensor<1x1x2x1024xf32, #cache>
  %rule = ggml.gated_delta_net %q, %k, %v, %g, %b, %s
    {state_snapshot_count = 2 : i64}
    : (tensor<1x3x1x32xf32, #qk>, tensor<1x3x1x32xf32, #qk>,
       tensor<1x3x1x32xf32, #qk>, tensor<1x3x1x1xf32, #gate>,
       tensor<1x3x1x1xf32, #gate>, tensor<1x1x32x32xf32, #state>)
      -> tensor<1x1x67x32xf32, #packed>
  %kept = ggml.view %rule
    : (tensor<1x1x67x32xf32, #packed>) -> tensor<1x2x1x1024xf32, #kept>
  %slots = ggml.view %cleared
    : (tensor<1x1x2x1024xf32, #cache>) -> tensor<1x2x1x1024xf32, #slots>
  %written = ggml.cpy %kept, %slots
    : (tensor<1x2x1x1024xf32, #kept>, tensor<1x2x1x1024xf32, #slots>)
      -> tensor<1x2x1x1024xf32, #slots>
  %updated = ggml.reshape %written
    : (tensor<1x2x1x1024xf32, #slots>) -> tensor<1x1x2x1024xf32, #cache>
  %attention = ggml.view %rule
    : (tensor<1x1x67x32xf32, #packed>) -> tensor<1x3x1x32xf32, #qk>
  return %attention, %updated
    : tensor<1x3x1x32xf32, #qk>, tensor<1x1x2x1024xf32, #cache>
}

// -----

// The states the rule keeps read by nothing but the result's readers of its
// own: hip.gated_delta_net_ggml, the states after the attention.

#qk = #ggml.layout<ne = [32, 1, 3, 1], nb = [4, 128, 128, 384], offset = 0>
#gate = #ggml.layout<ne = [1, 1, 3, 1], nb = [4, 4, 4, 12], offset = 0>
#state = #ggml.layout<ne = [32, 32, 1, 1], nb = [4, 128, 4096, 4096], offset = 0>
#packed = #ggml.layout<ne = [32, 67, 1, 1], nb = [4, 128, 8576, 8576], offset = 0>

// CHECK-LABEL: func.func @packed(
// CHECK: hip.gated_delta_net_ggml(
// CHECK-SAME: outs(%{{.*}} : tensor<1x1x67x32xf32>) {snapshots = 2 : i64}
func.func @packed(%q: tensor<1x3x1x32xf32, #qk>, %k: tensor<1x3x1x32xf32, #qk>,
                  %v: tensor<1x3x1x32xf32, #qk>, %g: tensor<1x3x1x1xf32, #gate>,
                  %b: tensor<1x3x1x1xf32, #gate>,
                  %s: tensor<1x1x32x32xf32, #state>)
    -> tensor<1x1x67x32xf32, #packed> {
  %rule = ggml.gated_delta_net %q, %k, %v, %g, %b, %s
    {state_snapshot_count = 2 : i64}
    : (tensor<1x3x1x32xf32, #qk>, tensor<1x3x1x32xf32, #qk>,
       tensor<1x3x1x32xf32, #qk>, tensor<1x3x1x1xf32, #gate>,
       tensor<1x3x1x1xf32, #gate>, tensor<1x1x32x32xf32, #state>)
      -> tensor<1x1x67x32xf32, #packed>
  return %rule : tensor<1x1x67x32xf32, #packed>
}

// -----

// GGML's SSM_CONV over [K - 1 + T, C, 1, 1]: the first K - 1 columns the
// convolution's past, the rest its input, channels first; its [C, T] output
// transposed to GGML's [T, C].

#conv = #ggml.layout<ne = [6, 2, 1, 1], nb = [4, 24, 48, 48], offset = 0>
#kernel = #ggml.layout<ne = [4, 2, 1, 1], nb = [4, 16, 32, 32], offset = 0>
#out = #ggml.layout<ne = [2, 3, 1, 1], nb = [4, 8, 24, 24], offset = 0>

// CHECK-LABEL: func.func @ssm_conv(
// CHECK: %[[PAST:.*]] = tensor.extract_slice %{{.*}}[0, 0, 0] [1, 2, 3] [1, 1, 1]
// CHECK: %[[NOW:.*]] = tensor.extract_slice %{{.*}}[0, 0, 3] [1, 2, 3] [1, 1, 1]
// CHECK: hip.causal_conv_with_state(%{{.*}}) ins(%[[NOW]], %{{.*}}) past_state(%[[PAST]] :
// CHECK: hip.transpose
// CHECK-SAME: perm = [0, 2, 1]
func.func @ssm_conv(%x: tensor<1x1x2x6xf32, #conv>, %w: tensor<1x1x2x4xf32, #kernel>)
    -> tensor<1x1x3x2xf32, #out> {
  %y = ggml.ssm_conv %x, %w
    : (tensor<1x1x2x6xf32, #conv>, tensor<1x1x2x4xf32, #kernel>) -> tensor<1x1x3x2xf32, #out>
  return %y : tensor<1x1x3x2xf32, #out>
}

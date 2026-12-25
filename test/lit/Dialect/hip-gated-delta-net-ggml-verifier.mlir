// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --verify-diagnostics --split-input-file %s

func.func @width(%ctx: !hip.context, %q: memref<1x2x1x48xf32>,
                 %v: memref<1x2x1x48xf32>, %g: memref<1x2x1x1xf32>,
                 %s: memref<1x1x48x48xf32>, %out: memref<1x1x98x48xf32>) {
  // expected-error @+1 {{requires a static head width of 32, 64, 128 or 256}}
  hip.gated_delta_net_ggml(%ctx)
    ins(%q, %q, %v, %g, %g, %s : memref<1x2x1x48xf32>, memref<1x2x1x48xf32>,
        memref<1x2x1x48xf32>, memref<1x2x1x1xf32>, memref<1x2x1x1xf32>,
        memref<1x1x48x48xf32>)
    outs(%out : memref<1x1x98x48xf32>) {snapshots = 2 : i64}
  return
}

// -----

func.func @heads(%ctx: !hip.context, %q: memref<1x2x2x32xf32>,
                 %v: memref<1x2x3x32xf32>, %g: memref<1x2x3x1xf32>,
                 %s: memref<1x3x32x32xf32>, %out: memref<1x1x34x96xf32>) {
  // expected-error @+1 {{requires static value heads, a multiple of the query's}}
  hip.gated_delta_net_ggml(%ctx)
    ins(%q, %q, %v, %g, %g, %s : memref<1x2x2x32xf32>, memref<1x2x2x32xf32>,
        memref<1x2x3x32xf32>, memref<1x2x3x1xf32>, memref<1x2x3x1xf32>,
        memref<1x3x32x32xf32>)
    outs(%out : memref<1x1x34x96xf32>) {snapshots = 1 : i64}
  return
}

// -----

func.func @slots_past_the_cache(%ctx: !hip.context, %q: memref<1x2x1x32xf32>,
                                %v: memref<1x2x1x32xf32>,
                                %g: memref<1x2x1x1xf32>,
                                %s: memref<1x1x32x32xf32>,
                                %out: memref<1x1x66x32xf32>,
                                %cache: memref<1x1x2x1024xf32>) {
  // expected-error @+1 {{requires every slot in the cache}}
  hip.gated_delta_net_ggml_cache(%ctx)
    ins(%q, %q, %v, %g, %g, %s : memref<1x2x1x32xf32>, memref<1x2x1x32xf32>,
        memref<1x2x1x32xf32>, memref<1x2x1x1xf32>, memref<1x2x1x1xf32>,
        memref<1x1x32x32xf32>)
    outs(%out, %cache : memref<1x1x66x32xf32>, memref<1x1x2x1024xf32>)
    {snapshots = 2 : i64, first_element = 1024 : i64, slot_stride = 1024 : i64}
  return
}

// -----

func.func @cache_type(%ctx: !hip.context, %q: memref<1x2x1x32xf32>,
                      %v: memref<1x2x1x32xf32>, %g: memref<1x2x1x1xf32>,
                      %s: memref<1x1x32x32xf32>, %out: memref<1x1x66x32xf32>,
                      %old: memref<1x1x3x1024xf32>,
                      %cache: memref<1x1x2x1024xf32>) {
  // expected-error @+1 {{requires the cache it copies of the cache's type}}
  hip.gated_delta_net_ggml_cache(%ctx)
    ins(%q, %q, %v, %g, %g, %s : memref<1x2x1x32xf32>, memref<1x2x1x32xf32>,
        memref<1x2x1x32xf32>, memref<1x2x1x1xf32>, memref<1x2x1x1xf32>,
        memref<1x1x32x32xf32>)
    cache(%old : memref<1x1x3x1024xf32>)
    outs(%out, %cache : memref<1x1x66x32xf32>, memref<1x1x2x1024xf32>)
    {snapshots = 2 : i64, first_element = 0 : i64, slot_stride = 1024 : i64}
  return
}

// -----

func.func @packed_width(%ctx: !hip.context, %qkv: memref<1x1x4x128xf32>,
                        %alpha: memref<1x1x4x2xf32>, %bias: memref<2xf32>,
                        %state: memref<1x1x1x2048xf32>,
                        %out: memref<1x1x4x64xf32>) {
  // expected-error @+1 {{requires Hv a multiple of Hk and D 64 or 128}}
  hip.gated_delta_net_ggml_packed(%ctx)
    ins(%qkv, %alpha, %alpha, %bias, %bias, %state : memref<1x1x4x128xf32>,
        memref<1x1x4x2xf32>, memref<1x1x4x2xf32>, memref<2xf32>,
        memref<2xf32>, memref<1x1x1x2048xf32>)
    outs(%out, %state : memref<1x1x4x64xf32>, memref<1x1x1x2048xf32>)
    {heads_qk = 1 : i64, heads_v = 2 : i64, head_size = 32 : i64,
     norm_epsilon = 1.0e-06 : f32}
  return
}

// -----

func.func @packed_rows(%ctx: !hip.context, %qkv: memref<1x1x4x192xf32>,
                       %alpha: memref<1x1x4x2xf32>, %bias: memref<2xf32>,
                       %state: memref<1x1x1x8192xf32>,
                       %out: memref<1x1x4x128xf32>) {
  // expected-error @+1 {{requires packed [1, 1, T, (2 Hk + Hv) D] rows}}
  hip.gated_delta_net_ggml_packed(%ctx)
    ins(%qkv, %alpha, %alpha, %bias, %bias, %state : memref<1x1x4x192xf32>,
        memref<1x1x4x2xf32>, memref<1x1x4x2xf32>, memref<2xf32>,
        memref<2xf32>, memref<1x1x1x8192xf32>)
    outs(%out, %state : memref<1x1x4x128xf32>, memref<1x1x1x8192xf32>)
    {heads_qk = 1 : i64, heads_v = 2 : i64, head_size = 64 : i64,
     norm_epsilon = 1.0e-06 : f32}
  return
}

// -----

func.func @packed_state(%ctx: !hip.context, %qkv: memref<1x1x4x256xf32>,
                        %alpha: memref<1x1x4x2xf32>, %bias: memref<2xf32>,
                        %state: memref<1x1x1x4096xf32>,
                        %out: memref<1x1x4x128xf32>) {
  // expected-error @+1 {{requires a state of Hv * D * D values}}
  hip.gated_delta_net_ggml_packed(%ctx)
    ins(%qkv, %alpha, %alpha, %bias, %bias, %state : memref<1x1x4x256xf32>,
        memref<1x1x4x2xf32>, memref<1x1x4x2xf32>, memref<2xf32>,
        memref<2xf32>, memref<1x1x1x4096xf32>)
    outs(%out, %state : memref<1x1x4x128xf32>, memref<1x1x1x4096xf32>)
    {heads_qk = 1 : i64, heads_v = 2 : i64, head_size = 64 : i64,
     norm_epsilon = 1.0e-06 : f32}
  return
}

// -----

func.func @output_rows(%ctx: !hip.context, %q: memref<1x2x1x32xf32>,
                       %v: memref<1x2x1x32xf32>, %g: memref<1x2x1x1xf32>,
                       %s: memref<1x1x32x32xf32>,
                       %out: memref<1x1x65x32xf32>) {
  // expected-error @+1 {{requires B * T + snapshots * B * D = 66 output rows, got 65}}
  hip.gated_delta_net_ggml(%ctx)
    ins(%q, %q, %v, %g, %g, %s : memref<1x2x1x32xf32>, memref<1x2x1x32xf32>,
        memref<1x2x1x32xf32>, memref<1x2x1x1xf32>, memref<1x2x1x1xf32>,
        memref<1x1x32x32xf32>)
    outs(%out : memref<1x1x65x32xf32>) {snapshots = 2 : i64}
  return
}

// -----

func.func @replay_snapshots(%ctx: !hip.context, %q: memref<1x2x1x32xf32>,
                            %v: memref<1x2x1x32xf32>, %g: memref<1x2x1x1xf32>,
                            %s: memref<1x1x32x32xf32>,
                            %pk: memref<1x3x1x32xf32>,
                            %pgb: memref<1x6x1x1xf32>,
                            %n: memref<1x1x1x1xi32>,
                            %out: memref<1x1x66x32xf32>) {
  // expected-error @+1 {{requires one snapshot with a replay}}
  hip.gated_delta_net_ggml(%ctx)
    ins(%q, %q, %v, %g, %g, %s : memref<1x2x1x32xf32>, memref<1x2x1x32xf32>,
        memref<1x2x1x32xf32>, memref<1x2x1x1xf32>, memref<1x2x1x1xf32>,
        memref<1x1x32x32xf32>)
    replay(%pk, %pk, %pgb, %n : memref<1x3x1x32xf32>, memref<1x3x1x32xf32>,
           memref<1x6x1x1xf32>, memref<1x1x1x1xi32>)
    outs(%out : memref<1x1x66x32xf32>) {snapshots = 2 : i64}
  return
}

// -----

func.func @replay_gates(%ctx: !hip.context, %q: memref<1x2x1x32xf32>,
                        %v: memref<1x2x1x32xf32>, %g: memref<1x2x1x1xf32>,
                        %s: memref<1x1x32x32xf32>,
                        %pk: memref<1x3x1x32xf32>,
                        %pgb: memref<1x3x1x1xf32>,
                        %n: memref<1x1x1x1xi32>,
                        %out: memref<1x1x34x32xf32>) {
  // expected-error @+1 {{requires pending keys [B, P, Hk, D], values [B, P, Hv, D] and gates [B, 2 P, Hv, 1]}}
  hip.gated_delta_net_ggml(%ctx)
    ins(%q, %q, %v, %g, %g, %s : memref<1x2x1x32xf32>, memref<1x2x1x32xf32>,
        memref<1x2x1x32xf32>, memref<1x2x1x1xf32>, memref<1x2x1x1xf32>,
        memref<1x1x32x32xf32>)
    replay(%pk, %pk, %pgb, %n : memref<1x3x1x32xf32>, memref<1x3x1x32xf32>,
           memref<1x3x1x1xf32>, memref<1x1x1x1xi32>)
    outs(%out : memref<1x1x34x32xf32>) {snapshots = 1 : i64}
  return
}

// -----

func.func @keep_without_replay(%ctx: !hip.context, %q: memref<1x2x1x32xf32>,
                               %v: memref<1x2x1x32xf32>,
                               %g: memref<1x2x1x1xf32>,
                               %s: memref<1x1x32x32xf32>,
                               %out: memref<1x1x34x32xf32>) {
  // expected-error @+1 {{keeps a replay it was not given}}
  hip.gated_delta_net_ggml(%ctx)
    ins(%q, %q, %v, %g, %g, %s : memref<1x2x1x32xf32>, memref<1x2x1x32xf32>,
        memref<1x2x1x32xf32>, memref<1x2x1x1xf32>, memref<1x2x1x1xf32>,
        memref<1x1x32x32xf32>)
    outs(%out : memref<1x1x34x32xf32>) {snapshots = 1 : i64, keep_replayed}
  return
}

// -----

func.func @attention_rows(%ctx: !hip.context, %q: memref<1x2x1x32xf32>,
                          %v: memref<1x2x1x32xf32>, %g: memref<1x2x1x1xf32>,
                          %s: memref<1x1x32x32xf32>,
                          %out: memref<1x1x1x32xf32>,
                          %cache: memref<1x1x2x1024xf32>) {
  // expected-error @+1 {{requires at least B * T = 2 rows in outputs[0], got 1}}
  hip.gated_delta_net_ggml_cache(%ctx)
    ins(%q, %q, %v, %g, %g, %s : memref<1x2x1x32xf32>, memref<1x2x1x32xf32>,
        memref<1x2x1x32xf32>, memref<1x2x1x1xf32>, memref<1x2x1x1xf32>,
        memref<1x1x32x32xf32>)
    outs(%out, %cache : memref<1x1x1x32xf32>, memref<1x1x2x1024xf32>)
    {snapshots = 2 : i64, first_element = 0 : i64, slot_stride = 1024 : i64}
  return
}

// -----

func.func @overlapping_slots(%ctx: !hip.context, %q: memref<1x2x1x32xf32>,
                             %v: memref<1x2x1x32xf32>,
                             %g: memref<1x2x1x1xf32>,
                             %s: memref<1x1x32x32xf32>,
                             %out: memref<1x1x66x32xf32>,
                             %cache: memref<1x1x2x1024xf32>) {
  // expected-error @+1 {{requires slot_stride >= B * Hv * D * D = 1024 with several snapshots, got 512}}
  hip.gated_delta_net_ggml_cache(%ctx)
    ins(%q, %q, %v, %g, %g, %s : memref<1x2x1x32xf32>, memref<1x2x1x32xf32>,
        memref<1x2x1x32xf32>, memref<1x2x1x1xf32>, memref<1x2x1x1xf32>,
        memref<1x1x32x32xf32>)
    outs(%out, %cache : memref<1x1x66x32xf32>, memref<1x1x2x1024xf32>)
    {snapshots = 2 : i64, first_element = 0 : i64, slot_stride = 512 : i64}
  return
}

// -----

func.func @packed_step_inputs(%ctx: !hip.context, %qkv: memref<1x1x4x256xf32>,
                              %alpha: memref<1x1x4x2xf32>,
                              %bias: memref<2xf32>,
                              %state: memref<1x1x1x8192xf32>,
                              %out: memref<1x1x4x128xf32>,
                              %keys: memref<1x4x2x64xf32>,
                              %values: memref<1x4x2x64xf32>,
                              %gates: memref<1x4x2x1xf32>) {
  // expected-error @+1 {{requires the step's keys [1, T, Hk, D], values [1, T, Hv, D], gates and betas [1, T, Hv, 1]}}
  hip.gated_delta_net_ggml_packed(%ctx)
    ins(%qkv, %alpha, %alpha, %bias, %bias, %state : memref<1x1x4x256xf32>,
        memref<1x1x4x2xf32>, memref<1x1x4x2xf32>, memref<2xf32>,
        memref<2xf32>, memref<1x1x1x8192xf32>)
    outs(%out, %state, %keys, %values, %gates, %gates :
         memref<1x1x4x128xf32>, memref<1x1x1x8192xf32>, memref<1x4x2x64xf32>,
         memref<1x4x2x64xf32>, memref<1x4x2x1xf32>, memref<1x4x2x1xf32>)
    {heads_qk = 1 : i64, heads_v = 2 : i64, head_size = 64 : i64,
     norm_epsilon = 1.0e-06 : f32}
  return
}

// -----

func.func @packed_keep(%ctx: !hip.context, %qkv: memref<1x1x4x256xf32>,
                       %alpha: memref<1x1x4x2xf32>, %bias: memref<2xf32>,
                       %state: memref<1x1x1x8192xf32>,
                       %out: memref<1x1x4x128xf32>) {
  // expected-error @+1 {{keeps a replay it was not given}}
  hip.gated_delta_net_ggml_packed(%ctx)
    ins(%qkv, %alpha, %alpha, %bias, %bias, %state : memref<1x1x4x256xf32>,
        memref<1x1x4x2xf32>, memref<1x1x4x2xf32>, memref<2xf32>,
        memref<2xf32>, memref<1x1x1x8192xf32>)
    outs(%out, %state : memref<1x1x4x128xf32>, memref<1x1x1x8192xf32>)
    {heads_qk = 1 : i64, heads_v = 2 : i64, head_size = 64 : i64,
     norm_epsilon = 1.0e-06 : f32, keep_replayed}
  return
}

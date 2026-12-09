// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: mkdir -p %t
// RUN: hip-mlir-opt --hip-externalize-constants='externalize-min-num-elements=1 externalize-output-dir=%t' %s | FileCheck %s
// RUN: hip-mlir-opt --hip-externalize-constants='externalize-min-num-elements=1 externalize-output-dir=%t skip-constant-data=true' %s | FileCheck %s

// Access patterns: 1 Dense, 2 RowGather, 3 ExpertIndexed, 4 ControlFlow.
// Tiers: 1 device only, 7 device + pinned host + source file.
// `tied` is read by an axis-0 and an axis-1 gather, so it combines to Dense.
// The loop body's constants are read on every iteration and take the stage of
// the hip.loop, like the captured `loop_w`.

// CHECK: module attributes
// CHECK-SAME: hipdnn.constant_access_patterns = array<i32: 1, 1, 2, 1, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4>
// CHECK-SAME: hipdnn.constant_allowed_tiers = array<i32: 7, 7, 7, 7, 7, 7, 7, 7, 1, 7, 7, 7, 7, 1, 1, 1>
// CHECK-SAME: hipdnn.constant_expert_groups = array<i32: -1, -1, -1, -1, 0, 0, 0, 0, 0, 1, 1, 1, 1, -1, -1, -1>
// CHECK-SAME: hipdnn.constant_stages = array<i64: 14, 14, 15, 16, 18, 18, 18, 18, 18, 19, 19, 19, 19, 20, 20, 20>

module {
  func.func @main_graph(%ctx: !hip.context, %a: tensor<1x4x32xf16>,
                        %mm_out: tensor<1x4x8xf16>, %idx: tensor<2xi64>,
                        %rows: tensor<2x8xf16>, %cols: tensor<16x2xf16>,
                        %x: tensor<1x8x32xf16>, %logits: tensor<1x8x4xf32>,
                        %moe_out: tensor<1x8x32xf16>, %M: index, %cond: i1,
                        %v: tensor<2x8xf16>)
      -> (tensor<1x4x8xf16>, tensor<2x8xf16>, tensor<2x8xf16>,
          tensor<16x2xf16>, tensor<1x8x32xf16>, tensor<1x8x32xf16>,
          tensor<2x8xf16>) {
    %dense_w = hip.constant {value = dense<1> : tensor<8x1x16xui8>}
        : tensor<8x1x16xui8>
    %dense_s = hip.constant {value = dense<1.0> : tensor<8x1xf16>}
        : tensor<8x1xf16>
    %table = hip.constant {value = dense<1.0> : tensor<16x8xf16>}
        : tensor<16x8xf16>
    %tied = hip.constant {value = dense<2.0> : tensor<16x8xf16>}
        : tensor<16x8xf16>
    %e0_fc1w = hip.constant {value = dense<1> : tensor<4x32x16xui8>}
        : tensor<4x32x16xui8>
    %e0_fc1s = hip.constant {value = dense<1.0> : tensor<4x32x2xf16>}
        : tensor<4x32x2xf16>
    %e0_fc2w = hip.constant {value = dense<1> : tensor<4x32x8xui8>}
        : tensor<4x32x8xui8>
    %e0_fc2s = hip.constant {value = dense<1.0> : tensor<4x32x1xf16>}
        : tensor<4x32x1xf16>
    %e0_fc1b = hip.constant {value = dense<0.0> : tensor<4x32xf16>}
        : tensor<4x32xf16>
    %e1_fc1w = hip.constant {value = dense<2> : tensor<4x32x16xui8>}
        : tensor<4x32x16xui8>
    %e1_fc1s = hip.constant {value = dense<2.0> : tensor<4x32x2xf16>}
        : tensor<4x32x2xf16>
    %e1_fc2w = hip.constant {value = dense<2> : tensor<4x32x8xui8>}
        : tensor<4x32x8xui8>
    %e1_fc2s = hip.constant {value = dense<2.0> : tensor<4x32x1xf16>}
        : tensor<4x32x1xf16>
    %loop_w = hip.constant {value = dense<3.0> : tensor<2x8xf16>}
        : tensor<2x8xf16>

    %mm = hip.matmul_nbits(%ctx)
        ins(%a, %dense_w, %dense_s :
            tensor<1x4x32xf16>, tensor<8x1x16xui8>, tensor<8x1xf16>)
        outs(%mm_out : tensor<1x4x8xf16>)
        {K = 32 : i64, N = 8 : i64, bits = 4 : i64, block_size = 32 : i64,
         accuracy_level = 4 : i64, zp_elem_size = 1 : i64}
        : tensor<1x4x8xf16>
    %g0 = hip.gather(%ctx) ins(%table, %idx : tensor<16x8xf16>, tensor<2xi64>)
        outs(%rows : tensor<2x8xf16>) {axis = 0 : i64} : tensor<2x8xf16>
    %g1 = hip.gather(%ctx) ins(%tied, %idx : tensor<16x8xf16>, tensor<2xi64>)
        outs(%rows : tensor<2x8xf16>) {axis = 0 : i64} : tensor<2x8xf16>
    %g2 = hip.gather(%ctx) ins(%tied, %idx : tensor<16x8xf16>, tensor<2xi64>)
        outs(%cols : tensor<16x2xf16>) {axis = 1 : i64} : tensor<16x2xf16>
    %moe0 = hip.qmoe(%ctx) ins(%x, %logits, %e0_fc1w, %e0_fc1s, %e0_fc2w,
                               %e0_fc2s :
        tensor<1x8x32xf16>, tensor<1x8x4xf32>, tensor<4x32x16xui8>,
        tensor<4x32x2xf16>, tensor<4x32x8xui8>, tensor<4x32x1xf16>)
        fc1_bias(%e0_fc1b : tensor<4x32xf16>)
        outs(%moe_out : tensor<1x8x32xf16>)
        {expert_weight_bits = 4 : i64, k = 2 : i64, block_size = 16 : i64,
         normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64,
         use_sparse_mixer = 0 : i64, activation_alpha = 1.0 : f32,
         activation_beta = 0.0 : f32, swiglu_limit = 7.0 : f32,
         activation_type = "swiglu"} : tensor<1x8x32xf16>
    %moe1 = hip.qmoe(%ctx) ins(%moe0, %logits, %e1_fc1w, %e1_fc1s, %e1_fc2w,
                               %e1_fc2s :
        tensor<1x8x32xf16>, tensor<1x8x4xf32>, tensor<4x32x16xui8>,
        tensor<4x32x2xf16>, tensor<4x32x8xui8>, tensor<4x32x1xf16>)
        outs(%moe_out : tensor<1x8x32xf16>)
        {expert_weight_bits = 4 : i64, k = 2 : i64, block_size = 16 : i64,
         normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64,
         use_sparse_mixer = 0 : i64, activation_alpha = 1.0 : f32,
         activation_beta = 0.0 : f32, swiglu_limit = 7.0 : f32,
         activation_type = "swiglu"} : tensor<1x8x32xf16>
    %loop = hip.loop(%ctx, %M, %cond)
        iter_args(%v : tensor<2x8xf16>)
        captures(%loop_w : tensor<2x8xf16>)
        -> (tensor<2x8xf16>)
        body @loop_body
        {num_loop_carried = 1 : i32, cond_is_passthrough}
    return %mm, %g0, %g1, %g2, %moe0, %moe1, %loop
        : tensor<1x4x8xf16>, tensor<2x8xf16>, tensor<2x8xf16>,
          tensor<16x2xf16>, tensor<1x8x32xf16>, tensor<1x8x32xf16>,
          tensor<2x8xf16>
  }

  func.func private @loop_body(%ctx: !hip.context, %iter: index,
                               %cond_in: i1, %v_in: tensor<2x8xf16>,
                               %w: tensor<2x8xf16>) -> tensor<2x8xf16> {
    %body_table = hip.constant {value = dense<4.0> : tensor<16x8xf16>}
        : tensor<16x8xf16>
    %body_idx = hip.constant {value = dense<[0, 1]> : tensor<2xi64>}
        : tensor<2xi64>
    %r = hip.gather(%ctx)
        ins(%body_table, %body_idx : tensor<16x8xf16>, tensor<2xi64>)
        outs(%v_in : tensor<2x8xf16>) {axis = 0 : i64} : tensor<2x8xf16>
    return %r : tensor<2x8xf16>
  }
}

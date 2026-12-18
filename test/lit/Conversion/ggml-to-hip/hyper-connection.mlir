// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// Hyper-connections' streams of each token, [features, streams, tokens] in
// GGML's order, are the rows of [streams, features] the HIP mixes read.

#streams = #ggml.layout<ne = [8, 4, 2, 1], nb = [4, 32, 128, 256], offset = 0>
#weights = #ggml.layout<ne = [4, 2, 1, 1], nb = [4, 16, 32, 32], offset = 0>
#rows = #ggml.layout<ne = [8, 2, 1, 1], nb = [4, 32, 64, 64], offset = 0>

// A weight a stream and token, the streams' weighted sum scaled.

// CHECK-LABEL: func.func @pre(
// CHECK-SAME: %[[X:[^:]+]]: tensor<1x2x4x8xf32>
// CHECK-SAME: %[[W:[^:]+]]: tensor<1x1x2x4xf32>
// CHECK: %[[WEIGHTS:.*]] = tensor.reshape %[[W]]
// CHECK-SAME: -> tensor<1x2x4xf32>
// CHECK: %[[MIX:.*]] = hip.hyper_connection_pre_mix
// CHECK-SAME: ins(%[[X]], %[[WEIGHTS]]
// CHECK-SAME: {branches = 4 : i64, flattened = 0 : i64, gate_layout = "branch", hidden = 8 : i64, reduction_scale = 2.500000e-01 : f32}
// CHECK-SAME: : tensor<1x2x8xf32>
// CHECK: tensor.reshape %[[MIX]]
// CHECK-SAME: -> tensor<1x1x2x8xf32>
// CHECK-NOT: ggml.
func.func @pre(%x: tensor<1x2x4x8xf32, #streams>,
               %w: tensor<1x1x2x4xf32, #weights>)
    -> tensor<1x1x2x8xf32, #rows> {
  %r = ggml.dsv4_hc_pre %x, %w {gated = false, scale = 0.25 : f32}
    : (tensor<1x2x4x8xf32, #streams>, tensor<1x1x2x4xf32, #weights>)
      -> tensor<1x1x2x8xf32, #rows>
  return %r : tensor<1x1x2x8xf32, #rows>
}

// -----

#streams = #ggml.layout<ne = [8, 4, 2, 1], nb = [4, 32, 128, 256], offset = 0>
#rows = #ggml.layout<ne = [8, 2, 1, 1], nb = [4, 32, 64, 64], offset = 0>

// Gated: a weight a feature too, through a sigmoid.

// CHECK-LABEL: func.func @pre_gated(
// CHECK-SAME: %[[X:[^:]+]]: tensor<1x2x4x8xf32>
// CHECK-SAME: %[[W:[^:]+]]: tensor<1x2x4x8xf32>
// CHECK: hip.hyper_connection_pre_mix
// CHECK-SAME: ins(%[[X]], %[[W]]
// CHECK-SAME: gate_layout = "feature", gate_sigmoid = 1 : i64
// CHECK-NOT: ggml.
func.func @pre_gated(%x: tensor<1x2x4x8xf32, #streams>,
                     %w: tensor<1x2x4x8xf32, #streams>)
    -> tensor<1x1x2x8xf32, #rows> {
  %r = ggml.dsv4_hc_pre %x, %w {gated = true, scale = 0.25 : f32}
    : (tensor<1x2x4x8xf32, #streams>, tensor<1x2x4x8xf32, #streams>)
      -> tensor<1x1x2x8xf32, #rows>
  return %r : tensor<1x1x2x8xf32, #rows>
}

// -----

#streams = #ggml.layout<ne = [8, 4, 2, 1], nb = [4, 32, 128, 256], offset = 0>
#weights = #ggml.layout<ne = [4, 2, 1, 1], nb = [4, 16, 32, 32], offset = 0>
#rows = #ggml.layout<ne = [8, 2, 1, 1], nb = [4, 32, 64, 64], offset = 0>
#comb = #ggml.layout<ne = [4, 4, 2, 1], nb = [4, 16, 64, 128], offset = 0>

// A block's output added to each stream by its weight, and the streams mixed.

// CHECK-LABEL: func.func @post(
// CHECK-SAME: %[[X:[^:]+]]: tensor<1x1x2x8xf32>
// CHECK-SAME: %[[RES:[^:]+]]: tensor<1x2x4x8xf32>
// CHECK-SAME: %[[POST:[^:]+]]: tensor<1x1x2x4xf32>
// CHECK-SAME: %[[COMB:[^:]+]]: tensor<1x2x4x4xf32>
// CHECK-DAG: %[[BLOCK:.*]] = tensor.reshape %[[X]]{{.*}} -> tensor<1x2x8xf32>
// CHECK-DAG: %[[WEIGHTS:.*]] = tensor.reshape %[[POST]]{{.*}} -> tensor<1x2x4xf32>
// CHECK: hip.hyper_connection_post_mix
// CHECK-SAME: ins(%[[RES]], %[[BLOCK]], %[[WEIGHTS]], %[[COMB]]
// CHECK-SAME: gate_layout = "branch"
// CHECK-SAME: : tensor<1x2x4x8xf32>
// CHECK-NOT: ggml.
func.func @post(%x: tensor<1x1x2x8xf32, #rows>,
                %res: tensor<1x2x4x8xf32, #streams>,
                %post: tensor<1x1x2x4xf32, #weights>,
                %comb: tensor<1x2x4x4xf32, #comb>)
    -> tensor<1x2x4x8xf32, #streams> {
  %r = ggml.dsv4_hc_post %x, %res, %post comb %comb
    : (tensor<1x1x2x8xf32, #rows>, tensor<1x2x4x8xf32, #streams>,
       tensor<1x1x2x4xf32, #weights>, tensor<1x2x4x4xf32, #comb>)
      -> tensor<1x2x4x8xf32, #streams>
  return %r : tensor<1x2x4x8xf32, #streams>
}

// -----

#streams = #ggml.layout<ne = [8, 4, 2, 1], nb = [4, 32, 128, 256], offset = 0>
#weights = #ggml.layout<ne = [4, 2, 1, 1], nb = [4, 16, 32, 32], offset = 0>
#rows = #ggml.layout<ne = [8, 2, 1, 1], nb = [4, 32, 64, 64], offset = 0>

// Without the mix, each stream keeps its own residual.

// CHECK-LABEL: func.func @post_unmixed(
// CHECK-SAME: %[[RES:[^:]+]]: tensor<1x2x4x8xf32>
// CHECK: hip.hyper_connection_post_mix
// CHECK-SAME: ins(%[[RES]], %{{[^,]+}}, %{{[^:]+}} :
// CHECK-NOT: ggml.
func.func @post_unmixed(%x: tensor<1x1x2x8xf32, #rows>,
                        %res: tensor<1x2x4x8xf32, #streams>,
                        %post: tensor<1x1x2x4xf32, #weights>)
    -> tensor<1x2x4x8xf32, #streams> {
  %r = ggml.dsv4_hc_post %x, %res, %post
    : (tensor<1x1x2x8xf32, #rows>, tensor<1x2x4x8xf32, #streams>,
       tensor<1x1x2x4xf32, #weights>)
      -> tensor<1x2x4x8xf32, #streams>
  return %r : tensor<1x2x4x8xf32, #streams>
}

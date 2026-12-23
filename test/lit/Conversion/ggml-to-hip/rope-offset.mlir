// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --hip-add-context-arg --convert-ggml-to-hip | FileCheck %s

// A rotation of a head's dimensions from n_offs on (a vision encoder's 2-D
// rotation: the first half of each head by the patch's column, the second by
// its row): the rotated dimensions gathered to the front of the head, the
// head's first dimensions rotated as hip.rope rotates them, the dimensions
// put back.

#rows = #ggml.layout<ne = [8, 2, 4, 1], nb = [4, 32, 64, 256], offset = 0>
#positions = #ggml.layout<ne = [4, 1, 1, 1], nb = [4, 16, 16, 16], offset = 0>

// CHECK-LABEL: func.func @second_axis(
// CHECK: %[[ORDER:.*]] = hip.constant {value = dense<[4, 5, 6, 7, 0, 1, 2, 3]> : tensor<8xi32>}
// CHECK: hip.gather(%{{.*}}) ins(%{{.*}}, %[[ORDER]] : tensor<1x4x2x8xf32>, tensor<8xi32>) {{.*}} {axis = 3 : i64}
// CHECK: hip.{{(rope|head_norm_rope)}}
// CHECK-SAME: rotary_dim = 4
// CHECK: %[[BACK:.*]] = hip.constant {value = dense<[4, 5, 6, 7, 0, 1, 2, 3]> : tensor<8xi32>}
// CHECK: hip.gather(%{{.*}}) ins(%{{.*}}, %[[BACK]] : tensor<1x4x2x8xf32>, tensor<8xi32>) {{.*}} {axis = 3 : i64}
// CHECK-NOT: ggml.
func.func @second_axis(%x: tensor<1x4x2x8xf32, #rows>,
                       %pos: tensor<1x1x1x4xi32, #positions>)
    -> tensor<1x4x2x8xf32, #rows> {
  %r = ggml.rope %x, %pos {
    attention_factor = 1.0 : f32, beta_fast = 0.0 : f32, beta_slow = 0.0 : f32,
    dimensions = 4 : i64, extension_factor = 0.0 : f32,
    frequency_base = 100.0 : f32, frequency_scale = 1.0 : f32,
    mode = #ggml.rope_mode<neox>, n_offs = 4 : i64, original_context = 0 : i64,
    sections = [0, 0, 0, 0]
  } : (tensor<1x4x2x8xf32, #rows>, tensor<1x1x1x4xi32, #positions>)
      -> tensor<1x4x2x8xf32, #rows>
  return %r : tensor<1x4x2x8xf32, #rows>
}

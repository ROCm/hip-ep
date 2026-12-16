// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --pass-pipeline="builtin.module(hip-fusion-transform,func.func(hip-decompose-pow))" --split-input-file %s | FileCheck %s

// The fusions that read hip.pow exponents (GELU, batch norm) run before
// hip-decompose-pow, so they consume hip.pow before it is decomposed.

// CHECK-LABEL: func.func @tanh_pow_cube
// CHECK-NOT: hip.tanh
// CHECK-NOT: hip.mul
// CHECK-NOT: hip.pow
// CHECK: hip.gelu(%{{.*}}) ins(%{{.*}} : tensor<8x16xf32>) outs(%{{.*}} : tensor<8x16xf32>) {approximate = "tanh"}
func.func @tanh_pow_cube(%ctx: !hip.context, %x: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %half = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %one = hip.constant {value = dense<1.0> : tensor<f32>} : tensor<f32>
  %k3 = hip.constant {value = dense<0.044715> : tensor<f32>} : tensor<f32>
  %ks = hip.constant {value = dense<0.7978845608> : tensor<f32>} : tensor<f32>
  %e_h = tensor.empty() : tensor<8x16xf32>
  %h = hip.mul(%ctx) ins(%x, %half : tensor<8x16xf32>, tensor<f32>) outs(%e_h : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_x3 = tensor.empty() : tensor<8x16xf32>
  %x3 = hip.pow(%ctx) ins(%x : tensor<8x16xf32>) outs(%e_x3 : tensor<8x16xf32>) {exponent = 3.0 : f64} : tensor<8x16xf32>
  %e_c = tensor.empty() : tensor<8x16xf32>
  %c = hip.mul(%ctx) ins(%x3, %k3 : tensor<8x16xf32>, tensor<f32>) outs(%e_c : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_s = tensor.empty() : tensor<8x16xf32>
  %s = hip.add(%ctx) ins(%x, %c : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_s : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_t = tensor.empty() : tensor<8x16xf32>
  %t = hip.mul(%ctx) ins(%s, %ks : tensor<8x16xf32>, tensor<f32>) outs(%e_t : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_th = tensor.empty() : tensor<8x16xf32>
  %th = hip.tanh(%ctx) ins(%t : tensor<8x16xf32>) outs(%e_th : tensor<8x16xf32>) : tensor<8x16xf32>
  %e_p = tensor.empty() : tensor<8x16xf32>
  %p = hip.add(%ctx) ins(%th, %one : tensor<8x16xf32>, tensor<f32>) outs(%e_p : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_y = tensor.empty() : tensor<8x16xf32>
  %y = hip.mul(%ctx) ins(%h, %p : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_y : tensor<8x16xf32>) -> tensor<8x16xf32>
  return %y : tensor<8x16xf32>
}

// -----

!vec = tensor<4xf32>
!view = tensor<4x1x1xf32>
!full = tensor<1x4x2x2xf32>

// CHECK-LABEL: func.func @batch_norm_pow_half
// CHECK:         hip.batch_norm
// CHECK-NOT:     hip.{{sub|mul|pow|sqrt|reciprocal}}
// CHECK:         return
func.func @batch_norm_pow_half(%ctx: !hip.context, %x: !full, %mean: !vec,
                               %var: !vec) -> !full {
  %eps = hip.constant {value = dense<1.0e-5> : tensor<f32>} : tensor<f32>
  %e0 = tensor.empty() : !vec
  %vpe = hip.add(%ctx) ins(%var, %eps : !vec, tensor<f32>) outs(%e0 : !vec) -> !vec
  %e1 = tensor.empty() : !vec
  %inv = hip.pow(%ctx) ins(%vpe : !vec) outs(%e1 : !vec) {exponent = -5.000000e-01 : f64} : !vec

  %mean_v = tensor.expand_shape %mean [[0, 1, 2]] output_shape [4, 1, 1] : !vec into !view
  %inv_v = tensor.expand_shape %inv [[0, 1, 2]] output_shape [4, 1, 1] : !vec into !view

  %e2 = tensor.empty() : !full
  %c = hip.sub(%ctx) ins(%x, %mean_v : !full, !view) outs(%e2 : !full) : !full
  %e3 = tensor.empty() : !full
  %y = hip.mul(%ctx) ins(%c, %inv_v : !full, !view) outs(%e3 : !full) -> !full
  return %y : !full
}

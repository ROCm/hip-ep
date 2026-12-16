// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// A GELU written out as primitive HIP ops becomes one hip.gelu, whichever
// frontend produced the chain: the scalar constants may be hip.constant,
// arith.constant or tensor.splat, or hip.reciprocal or hip.sqrt of one, x^3
// may be hip.pow or x*x*x, the 0.5 factor may multiply x, x * (1 + erf), or
// (1 + erf), and every multiply and add commutes. Chains that are not exactly
// GELU, or whose temporaries have another user, stay as they are.

// CHECK-LABEL: func.func @erf_cast_through_integer
// CHECK-NOT: hip.gelu
// CHECK: hip.erf
// CHECK: return
func.func @erf_cast_through_integer(%ctx: !hip.context, %x: tensor<4xf32>) -> tensor<4xf32> {
  %half = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %one = hip.constant {value = dense<1.0> : tensor<f32>} : tensor<f32>
  %kd = hip.constant {value = dense<1.4142135624> : tensor<f32>} : tensor<f32>
  %ei = tensor.empty() : tensor<i32>
  %i = hip.cast(%ctx) ins(%half : tensor<f32>) outs(%ei : tensor<i32>) {to = 6 : i64} : tensor<i32>
  %ef = tensor.empty() : tensor<f32>
  %half_cast = hip.cast(%ctx) ins(%i : tensor<i32>) outs(%ef : tensor<f32>) {to = 1 : i64} : tensor<f32>
  %e_h = tensor.empty() : tensor<4xf32>
  %h = hip.mul(%ctx) ins(%x, %half_cast : tensor<4xf32>, tensor<f32>) outs(%e_h : tensor<4xf32>) -> tensor<4xf32>
  %e_d = tensor.empty() : tensor<4xf32>
  %d = hip.div(%ctx) ins(%x, %kd : tensor<4xf32>, tensor<f32>) outs(%e_d : tensor<4xf32>) : tensor<4xf32>
  %e_er = tensor.empty() : tensor<4xf32>
  %er = hip.erf(%ctx) ins(%d : tensor<4xf32>) outs(%e_er : tensor<4xf32>) : tensor<4xf32>
  %e_p = tensor.empty() : tensor<4xf32>
  %p = hip.add(%ctx) ins(%er, %one : tensor<4xf32>, tensor<f32>) outs(%e_p : tensor<4xf32>) -> tensor<4xf32>
  %e_y = tensor.empty() : tensor<4xf32>
  %y = hip.mul(%ctx) ins(%h, %p : tensor<4xf32>, tensor<4xf32>) outs(%e_y : tensor<4xf32>) -> tensor<4xf32>
  return %y : tensor<4xf32>
}

// -----

// CHECK-LABEL: func.func @erf_cast_rounds_to_half
// CHECK: hip.gelu
func.func @erf_cast_rounds_to_half(%ctx: !hip.context, %x: tensor<4xf32>) -> tensor<4xf32> {
  %half = hip.constant {value = dense<0.501> : tensor<f32>} : tensor<f32>
  %one = hip.constant {value = dense<1.0> : tensor<f32>} : tensor<f32>
  %kd = hip.constant {value = dense<1.4142135624> : tensor<f32>} : tensor<f32>
  %eb = tensor.empty() : tensor<bf16>
  %b = hip.cast(%ctx) ins(%half : tensor<f32>) outs(%eb : tensor<bf16>) {to = 16 : i64} : tensor<bf16>
  %ef = tensor.empty() : tensor<f32>
  %half_cast = hip.cast(%ctx) ins(%b : tensor<bf16>) outs(%ef : tensor<f32>) {to = 1 : i64} : tensor<f32>
  %e_h = tensor.empty() : tensor<4xf32>
  %h = hip.mul(%ctx) ins(%x, %half_cast : tensor<4xf32>, tensor<f32>) outs(%e_h : tensor<4xf32>) -> tensor<4xf32>
  %e_d = tensor.empty() : tensor<4xf32>
  %d = hip.div(%ctx) ins(%x, %kd : tensor<4xf32>, tensor<f32>) outs(%e_d : tensor<4xf32>) : tensor<4xf32>
  %e_er = tensor.empty() : tensor<4xf32>
  %er = hip.erf(%ctx) ins(%d : tensor<4xf32>) outs(%e_er : tensor<4xf32>) : tensor<4xf32>
  %e_p = tensor.empty() : tensor<4xf32>
  %p = hip.add(%ctx) ins(%er, %one : tensor<4xf32>, tensor<f32>) outs(%e_p : tensor<4xf32>) -> tensor<4xf32>
  %e_y = tensor.empty() : tensor<4xf32>
  %y = hip.mul(%ctx) ins(%h, %p : tensor<4xf32>, tensor<4xf32>) outs(%e_y : tensor<4xf32>) -> tensor<4xf32>
  return %y : tensor<4xf32>
}

// -----

// Explicit upward rounding changes a near-half coefficient to 0.50390625.
// CHECK-LABEL: func.func @erf_truncf_upward
// CHECK-NOT: hip.gelu
// CHECK: hip.erf
// CHECK: return
func.func @erf_truncf_upward(%ctx: !hip.context, %x: tensor<4xf32>) -> tensor<4xf32> {
  %half = hip.constant {value = dense<0.5001> : tensor<f32>} : tensor<f32>
  %b = arith.truncf %half upward : tensor<f32> to tensor<bf16>
  %half_cast = arith.extf %b : tensor<bf16> to tensor<f32>
  %one = hip.constant {value = dense<1.0> : tensor<f32>} : tensor<f32>
  %kd = hip.constant {value = dense<1.4142135624> : tensor<f32>} : tensor<f32>
  %e_h = tensor.empty() : tensor<4xf32>
  %h = hip.mul(%ctx) ins(%x, %half_cast : tensor<4xf32>, tensor<f32>) outs(%e_h : tensor<4xf32>) -> tensor<4xf32>
  %e_d = tensor.empty() : tensor<4xf32>
  %d = hip.div(%ctx) ins(%x, %kd : tensor<4xf32>, tensor<f32>) outs(%e_d : tensor<4xf32>) : tensor<4xf32>
  %e_er = tensor.empty() : tensor<4xf32>
  %er = hip.erf(%ctx) ins(%d : tensor<4xf32>) outs(%e_er : tensor<4xf32>) : tensor<4xf32>
  %e_p = tensor.empty() : tensor<4xf32>
  %p = hip.add(%ctx) ins(%er, %one : tensor<4xf32>, tensor<f32>) outs(%e_p : tensor<4xf32>) -> tensor<4xf32>
  %e_y = tensor.empty() : tensor<4xf32>
  %y = hip.mul(%ctx) ins(%h, %p : tensor<4xf32>, tensor<4xf32>) outs(%e_y : tensor<4xf32>) -> tensor<4xf32>
  return %y : tensor<4xf32>
}

// -----

// The splat is uniform but may broadcast x from length 1 to length 2.
// CHECK-LABEL: func.func @erf_dynamic_splat
// CHECK-NOT: hip.gelu
// CHECK: hip.erf
// CHECK: return
func.func @erf_dynamic_splat(%ctx: !hip.context, %x: tensor<?xf32>, %n: index) -> tensor<?xf32> {
  %c0 = arith.constant 0 : index
  %nx = tensor.dim %x, %c0 : tensor<?xf32>
  %half_s = arith.constant 0.5 : f32
  %half = tensor.splat %half_s [%n] : tensor<?xf32>
  %one = hip.constant {value = dense<1.0> : tensor<f32>} : tensor<f32>
  %kd = hip.constant {value = dense<1.4142135624> : tensor<f32>} : tensor<f32>
  %e_h = tensor.empty(%n) : tensor<?xf32>
  %h = hip.mul(%ctx) ins(%x, %half : tensor<?xf32>, tensor<?xf32>) outs(%e_h : tensor<?xf32>) -> tensor<?xf32>
  %e_d = tensor.empty(%nx) : tensor<?xf32>
  %d = hip.div(%ctx) ins(%x, %kd : tensor<?xf32>, tensor<f32>) outs(%e_d : tensor<?xf32>) : tensor<?xf32>
  %e_er = tensor.empty(%nx) : tensor<?xf32>
  %er = hip.erf(%ctx) ins(%d : tensor<?xf32>) outs(%e_er : tensor<?xf32>) : tensor<?xf32>
  %e_p = tensor.empty(%nx) : tensor<?xf32>
  %p = hip.add(%ctx) ins(%er, %one : tensor<?xf32>, tensor<f32>) outs(%e_p : tensor<?xf32>) -> tensor<?xf32>
  %e_y = tensor.empty(%n) : tensor<?xf32>
  %y = hip.mul(%ctx) ins(%h, %p : tensor<?xf32>, tensor<?xf32>) outs(%e_y : tensor<?xf32>) -> tensor<?xf32>
  return %y : tensor<?xf32>
}

// -----

// CHECK-LABEL: func.func @erf_multi_element_splat
// CHECK-NOT: hip.gelu
// CHECK: hip.erf
// CHECK: return
func.func @erf_multi_element_splat(%ctx: !hip.context, %x: tensor<4xf32>) -> tensor<4xf32> {
  %half_s = arith.constant 0.5 : f32
  %half = tensor.splat %half_s : tensor<4xf32>
  %one = hip.constant {value = dense<1.0> : tensor<f32>} : tensor<f32>
  %kd = hip.constant {value = dense<1.4142135624> : tensor<f32>} : tensor<f32>
  %e_h = tensor.empty() : tensor<4xf32>
  %h = hip.mul(%ctx) ins(%x, %half : tensor<4xf32>, tensor<4xf32>) outs(%e_h : tensor<4xf32>) -> tensor<4xf32>
  %e_d = tensor.empty() : tensor<4xf32>
  %d = hip.div(%ctx) ins(%x, %kd : tensor<4xf32>, tensor<f32>) outs(%e_d : tensor<4xf32>) : tensor<4xf32>
  %e_er = tensor.empty() : tensor<4xf32>
  %er = hip.erf(%ctx) ins(%d : tensor<4xf32>) outs(%e_er : tensor<4xf32>) : tensor<4xf32>
  %e_p = tensor.empty() : tensor<4xf32>
  %p = hip.add(%ctx) ins(%er, %one : tensor<4xf32>, tensor<f32>) outs(%e_p : tensor<4xf32>) -> tensor<4xf32>
  %e_y = tensor.empty() : tensor<4xf32>
  %y = hip.mul(%ctx) ins(%h, %p : tensor<4xf32>, tensor<4xf32>) outs(%e_y : tensor<4xf32>) -> tensor<4xf32>
  return %y : tensor<4xf32>
}

// -----

// CHECK-LABEL: func.func @erf_dim_of_intermediate
// CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<?xf32>
// CHECK: %[[DIM:.*]] = tensor.dim %[[X]]
// CHECK: tensor.empty(%[[DIM]])
// CHECK: hip.gelu
func.func @erf_dim_of_intermediate(%ctx: !hip.context, %x: tensor<?xf32>) -> tensor<?xf32> {
  %c0 = arith.constant 0 : index
  %nx = tensor.dim %x, %c0 : tensor<?xf32>
  %half = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %one = hip.constant {value = dense<1.0> : tensor<f32>} : tensor<f32>
  %kd = hip.constant {value = dense<1.4142135624> : tensor<f32>} : tensor<f32>
  %e_h = tensor.empty(%nx) : tensor<?xf32>
  %h = hip.mul(%ctx) ins(%x, %half : tensor<?xf32>, tensor<f32>) outs(%e_h : tensor<?xf32>) -> tensor<?xf32>
  %nh = tensor.dim %h, %c0 : tensor<?xf32>
  %e_d = tensor.empty(%nx) : tensor<?xf32>
  %d = hip.div(%ctx) ins(%x, %kd : tensor<?xf32>, tensor<f32>) outs(%e_d : tensor<?xf32>) : tensor<?xf32>
  %e_er = tensor.empty(%nx) : tensor<?xf32>
  %er = hip.erf(%ctx) ins(%d : tensor<?xf32>) outs(%e_er : tensor<?xf32>) : tensor<?xf32>
  %e_p = tensor.empty(%nx) : tensor<?xf32>
  %p = hip.add(%ctx) ins(%er, %one : tensor<?xf32>, tensor<f32>) outs(%e_p : tensor<?xf32>) -> tensor<?xf32>
  %e_y = tensor.empty(%nh) : tensor<?xf32>
  %y = hip.mul(%ctx) ins(%h, %p : tensor<?xf32>, tensor<?xf32>) outs(%e_y : tensor<?xf32>) -> tensor<?xf32>
  return %y : tensor<?xf32>
}

// -----

// CHECK-LABEL: func.func @tanh_hip_const
// CHECK-NOT: hip.tanh
// CHECK-NOT: hip.mul
// CHECK: hip.gelu(%{{.*}}) ins(%{{.*}} : tensor<8x16xf32>) outs(%{{.*}} : tensor<8x16xf32>) {approximate = "tanh"}
func.func @tanh_hip_const(%ctx: !hip.context, %x: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %half = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %one = hip.constant {value = dense<1.0> : tensor<f32>} : tensor<f32>
  %k3 = hip.constant {value = dense<0.044715> : tensor<f32>} : tensor<f32>
  %ks = hip.constant {value = dense<0.7978845608> : tensor<f32>} : tensor<f32>
  %e_h = tensor.empty() : tensor<8x16xf32>
  %h = hip.mul(%ctx) ins(%x, %half : tensor<8x16xf32>, tensor<f32>) outs(%e_h : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_x2 = tensor.empty() : tensor<8x16xf32>
  %x2 = hip.mul(%ctx) ins(%x, %x : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_x2 : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_x3 = tensor.empty() : tensor<8x16xf32>
  %x3 = hip.mul(%ctx) ins(%x2, %x : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_x3 : tensor<8x16xf32>) -> tensor<8x16xf32>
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

// CHECK-LABEL: func.func @tanh_arith_const
// CHECK-NOT: hip.tanh
// CHECK-NOT: hip.mul
// CHECK: hip.gelu(%{{.*}}) ins(%{{.*}} : tensor<8x16xf32>) outs(%{{.*}} : tensor<8x16xf32>) {approximate = "tanh"}
func.func @tanh_arith_const(%ctx: !hip.context, %x: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %half = arith.constant dense<0.5> : tensor<f32>
  %one = arith.constant dense<1.0> : tensor<f32>
  %k3 = arith.constant dense<0.044715> : tensor<f32>
  %ks = arith.constant dense<0.7978845608> : tensor<f32>
  %e_h = tensor.empty() : tensor<8x16xf32>
  %h = hip.mul(%ctx) ins(%x, %half : tensor<8x16xf32>, tensor<f32>) outs(%e_h : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_x2 = tensor.empty() : tensor<8x16xf32>
  %x2 = hip.mul(%ctx) ins(%x, %x : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_x2 : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_x3 = tensor.empty() : tensor<8x16xf32>
  %x3 = hip.mul(%ctx) ins(%x2, %x : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_x3 : tensor<8x16xf32>) -> tensor<8x16xf32>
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

// CHECK-LABEL: func.func @tanh_splat_const
// CHECK-NOT: hip.tanh
// CHECK-NOT: hip.mul
// CHECK: hip.gelu(%{{.*}}) ins(%{{.*}} : tensor<8x16xf32>) outs(%{{.*}} : tensor<8x16xf32>) {approximate = "tanh"}
func.func @tanh_splat_const(%ctx: !hip.context, %x: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %half_s = arith.constant 0.5 : f32
  %half = tensor.splat %half_s : tensor<f32>
  %one_s = arith.constant 1.0 : f32
  %one = tensor.splat %one_s : tensor<f32>
  %k3_s = arith.constant 0.044715 : f32
  %k3 = tensor.splat %k3_s : tensor<f32>
  %ks_s = arith.constant 0.7978845608 : f32
  %ks = tensor.splat %ks_s : tensor<f32>
  %e_h = tensor.empty() : tensor<8x16xf32>
  %h = hip.mul(%ctx) ins(%x, %half : tensor<8x16xf32>, tensor<f32>) outs(%e_h : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_x2 = tensor.empty() : tensor<8x16xf32>
  %x2 = hip.mul(%ctx) ins(%x, %x : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_x2 : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_x3 = tensor.empty() : tensor<8x16xf32>
  %x3 = hip.mul(%ctx) ins(%x2, %x : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_x3 : tensor<8x16xf32>) -> tensor<8x16xf32>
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

// CHECK-LABEL: func.func @tanh_truncf_splat_const
// CHECK-NOT: hip.tanh
// CHECK-NOT: hip.mul
// CHECK: hip.gelu(%{{.*}}) ins(%{{.*}} : tensor<8x16xf32>) outs(%{{.*}} : tensor<8x16xf32>) {approximate = "tanh"}
func.func @tanh_truncf_splat_const(%ctx: !hip.context, %x: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %half_d = arith.constant 0.5 : f64
  %half_s = arith.truncf %half_d : f64 to f32
  %half = tensor.splat %half_s : tensor<f32>
  %one_d = arith.constant 1.0 : f64
  %one_s = arith.truncf %one_d : f64 to f32
  %one = tensor.splat %one_s : tensor<f32>
  %k3_d = arith.constant 0.044715 : f64
  %k3_s = arith.truncf %k3_d : f64 to f32
  %k3 = tensor.splat %k3_s : tensor<f32>
  %ks_d = arith.constant 0.7978845608 : f64
  %ks_s = arith.truncf %ks_d : f64 to f32
  %ks = tensor.splat %ks_s : tensor<f32>
  %e_h = tensor.empty() : tensor<8x16xf32>
  %h = hip.mul(%ctx) ins(%x, %half : tensor<8x16xf32>, tensor<f32>) outs(%e_h : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_x2 = tensor.empty() : tensor<8x16xf32>
  %x2 = hip.mul(%ctx) ins(%x, %x : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_x2 : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_x3 = tensor.empty() : tensor<8x16xf32>
  %x3 = hip.mul(%ctx) ins(%x2, %x : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_x3 : tensor<8x16xf32>) -> tensor<8x16xf32>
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

// CHECK-LABEL: func.func @tanh_swapped_operands
// CHECK-NOT: hip.tanh
// CHECK-NOT: hip.mul
// CHECK: hip.gelu(%{{.*}}) ins(%{{.*}} : tensor<8x16xf32>) outs(%{{.*}} : tensor<8x16xf32>) {approximate = "tanh"}
func.func @tanh_swapped_operands(%ctx: !hip.context, %x: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %half = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %one = hip.constant {value = dense<1.0> : tensor<f32>} : tensor<f32>
  %k3 = hip.constant {value = dense<0.044715> : tensor<f32>} : tensor<f32>
  %ks = hip.constant {value = dense<0.7978845608> : tensor<f32>} : tensor<f32>
  %e_h = tensor.empty() : tensor<8x16xf32>
  %h = hip.mul(%ctx) ins(%half, %x : tensor<f32>, tensor<8x16xf32>) outs(%e_h : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_x2 = tensor.empty() : tensor<8x16xf32>
  %x2 = hip.mul(%ctx) ins(%x, %x : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_x2 : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_x3 = tensor.empty() : tensor<8x16xf32>
  %x3 = hip.mul(%ctx) ins(%x, %x2 : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_x3 : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_c = tensor.empty() : tensor<8x16xf32>
  %c = hip.mul(%ctx) ins(%x3, %k3 : tensor<8x16xf32>, tensor<f32>) outs(%e_c : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_s = tensor.empty() : tensor<8x16xf32>
  %s = hip.add(%ctx) ins(%c, %x : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_s : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_t = tensor.empty() : tensor<8x16xf32>
  %t = hip.mul(%ctx) ins(%s, %ks : tensor<8x16xf32>, tensor<f32>) outs(%e_t : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_th = tensor.empty() : tensor<8x16xf32>
  %th = hip.tanh(%ctx) ins(%t : tensor<8x16xf32>) outs(%e_th : tensor<8x16xf32>) : tensor<8x16xf32>
  %e_p = tensor.empty() : tensor<8x16xf32>
  %p = hip.add(%ctx) ins(%one, %th : tensor<f32>, tensor<8x16xf32>) outs(%e_p : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_y = tensor.empty() : tensor<8x16xf32>
  %y = hip.mul(%ctx) ins(%p, %h : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_y : tensor<8x16xf32>) -> tensor<8x16xf32>
  return %y : tensor<8x16xf32>
}

// -----

// CHECK-LABEL: func.func @tanh_pow_cube
// CHECK-NOT: hip.tanh
// CHECK-NOT: hip.mul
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

// CHECK-LABEL: func.func @tanh_f16_constants
// CHECK-NOT: hip.tanh
// CHECK-NOT: hip.mul
// CHECK: hip.gelu(%{{.*}}) ins(%{{.*}} : tensor<8x16xf32>) outs(%{{.*}} : tensor<8x16xf32>) {approximate = "tanh"}
func.func @tanh_f16_constants(%ctx: !hip.context, %x: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %half = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %one = hip.constant {value = dense<1.0> : tensor<f32>} : tensor<f32>
  %k3 = hip.constant {value = dense<0.04471> : tensor<f32>} : tensor<f32>
  %ks = hip.constant {value = dense<0.7979> : tensor<f32>} : tensor<f32>
  %e_h = tensor.empty() : tensor<8x16xf32>
  %h = hip.mul(%ctx) ins(%x, %half : tensor<8x16xf32>, tensor<f32>) outs(%e_h : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_x2 = tensor.empty() : tensor<8x16xf32>
  %x2 = hip.mul(%ctx) ins(%x, %x : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_x2 : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_x3 = tensor.empty() : tensor<8x16xf32>
  %x3 = hip.mul(%ctx) ins(%x2, %x : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_x3 : tensor<8x16xf32>) -> tensor<8x16xf32>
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

// CHECK-LABEL: func.func @not_gelu_tanh_coefficient
// CHECK-NOT: hip.gelu
// CHECK: hip.tanh
func.func @not_gelu_tanh_coefficient(%ctx: !hip.context, %x: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %half = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %one = hip.constant {value = dense<1.0> : tensor<f32>} : tensor<f32>
  %k3 = hip.constant {value = dense<0.05> : tensor<f32>} : tensor<f32>
  %ks = hip.constant {value = dense<0.7978845608> : tensor<f32>} : tensor<f32>
  %e_h = tensor.empty() : tensor<8x16xf32>
  %h = hip.mul(%ctx) ins(%x, %half : tensor<8x16xf32>, tensor<f32>) outs(%e_h : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_x2 = tensor.empty() : tensor<8x16xf32>
  %x2 = hip.mul(%ctx) ins(%x, %x : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_x2 : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_x3 = tensor.empty() : tensor<8x16xf32>
  %x3 = hip.mul(%ctx) ins(%x2, %x : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_x3 : tensor<8x16xf32>) -> tensor<8x16xf32>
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

// CHECK-LABEL: func.func @not_gelu_tanh_shared
// CHECK-NOT: hip.gelu
// CHECK: hip.tanh
func.func @not_gelu_tanh_shared(%ctx: !hip.context, %x: tensor<8x16xf32>) -> (tensor<8x16xf32>, tensor<8x16xf32>) {
  %half = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %one = hip.constant {value = dense<1.0> : tensor<f32>} : tensor<f32>
  %k3 = hip.constant {value = dense<0.044715> : tensor<f32>} : tensor<f32>
  %ks = hip.constant {value = dense<0.7978845608> : tensor<f32>} : tensor<f32>
  %e_h = tensor.empty() : tensor<8x16xf32>
  %h = hip.mul(%ctx) ins(%x, %half : tensor<8x16xf32>, tensor<f32>) outs(%e_h : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_x2 = tensor.empty() : tensor<8x16xf32>
  %x2 = hip.mul(%ctx) ins(%x, %x : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_x2 : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_x3 = tensor.empty() : tensor<8x16xf32>
  %x3 = hip.mul(%ctx) ins(%x2, %x : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_x3 : tensor<8x16xf32>) -> tensor<8x16xf32>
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
  return %y, %th : tensor<8x16xf32>, tensor<8x16xf32>
}

// -----

// CHECK-LABEL: func.func @erf_div
// CHECK-NOT: hip.erf
// CHECK-NOT: hip.mul
// CHECK: hip.gelu(%{{.*}}) ins(%{{.*}} : tensor<8x16xf32>) outs(%{{.*}} : tensor<8x16xf32>) : tensor<8x16xf32>
// CHECK-NOT: approximate
func.func @erf_div(%ctx: !hip.context, %x: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %half = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %one = hip.constant {value = dense<1.0> : tensor<f32>} : tensor<f32>
  %kd = hip.constant {value = dense<1.4142135624> : tensor<f32>} : tensor<f32>
  %e_h = tensor.empty() : tensor<8x16xf32>
  %h = hip.mul(%ctx) ins(%x, %half : tensor<8x16xf32>, tensor<f32>) outs(%e_h : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_d = tensor.empty() : tensor<8x16xf32>
  %d = hip.div(%ctx) ins(%x, %kd : tensor<8x16xf32>, tensor<f32>) outs(%e_d : tensor<8x16xf32>) : tensor<8x16xf32>
  %e_er = tensor.empty() : tensor<8x16xf32>
  %er = hip.erf(%ctx) ins(%d : tensor<8x16xf32>) outs(%e_er : tensor<8x16xf32>) : tensor<8x16xf32>
  %e_p = tensor.empty() : tensor<8x16xf32>
  %p = hip.add(%ctx) ins(%er, %one : tensor<8x16xf32>, tensor<f32>) outs(%e_p : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_y = tensor.empty() : tensor<8x16xf32>
  %y = hip.mul(%ctx) ins(%h, %p : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_y : tensor<8x16xf32>) -> tensor<8x16xf32>
  return %y : tensor<8x16xf32>
}

// -----

// CHECK-LABEL: func.func @erf_mul_reciprocal
// CHECK-NOT: hip.erf
// CHECK-NOT: hip.mul
// CHECK: hip.gelu(%{{.*}}) ins(%{{.*}} : tensor<8x16xf32>) outs(%{{.*}} : tensor<8x16xf32>) : tensor<8x16xf32>
// CHECK-NOT: approximate
func.func @erf_mul_reciprocal(%ctx: !hip.context, %x: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %half = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %one = hip.constant {value = dense<1.0> : tensor<f32>} : tensor<f32>
  %kd = hip.constant {value = dense<0.7071067812> : tensor<f32>} : tensor<f32>
  %e_h = tensor.empty() : tensor<8x16xf32>
  %h = hip.mul(%ctx) ins(%x, %half : tensor<8x16xf32>, tensor<f32>) outs(%e_h : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_d = tensor.empty() : tensor<8x16xf32>
  %d = hip.mul(%ctx) ins(%x, %kd : tensor<8x16xf32>, tensor<f32>) outs(%e_d : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_er = tensor.empty() : tensor<8x16xf32>
  %er = hip.erf(%ctx) ins(%d : tensor<8x16xf32>) outs(%e_er : tensor<8x16xf32>) : tensor<8x16xf32>
  %e_p = tensor.empty() : tensor<8x16xf32>
  %p = hip.add(%ctx) ins(%er, %one : tensor<8x16xf32>, tensor<f32>) outs(%e_p : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_y = tensor.empty() : tensor<8x16xf32>
  %y = hip.mul(%ctx) ins(%h, %p : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_y : tensor<8x16xf32>) -> tensor<8x16xf32>
  return %y : tensor<8x16xf32>
}

// -----

// CHECK-LABEL: func.func @erf_arith_const
// CHECK-NOT: hip.erf
// CHECK-NOT: hip.mul
// CHECK: hip.gelu(%{{.*}}) ins(%{{.*}} : tensor<8x16xf32>) outs(%{{.*}} : tensor<8x16xf32>) : tensor<8x16xf32>
// CHECK-NOT: approximate
func.func @erf_arith_const(%ctx: !hip.context, %x: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %half = arith.constant dense<0.5> : tensor<f32>
  %one = arith.constant dense<1.0> : tensor<f32>
  %kd = arith.constant dense<1.4142135624> : tensor<f32>
  %e_h = tensor.empty() : tensor<8x16xf32>
  %h = hip.mul(%ctx) ins(%x, %half : tensor<8x16xf32>, tensor<f32>) outs(%e_h : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_d = tensor.empty() : tensor<8x16xf32>
  %d = hip.div(%ctx) ins(%x, %kd : tensor<8x16xf32>, tensor<f32>) outs(%e_d : tensor<8x16xf32>) : tensor<8x16xf32>
  %e_er = tensor.empty() : tensor<8x16xf32>
  %er = hip.erf(%ctx) ins(%d : tensor<8x16xf32>) outs(%e_er : tensor<8x16xf32>) : tensor<8x16xf32>
  %e_p = tensor.empty() : tensor<8x16xf32>
  %p = hip.add(%ctx) ins(%er, %one : tensor<8x16xf32>, tensor<f32>) outs(%e_p : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_y = tensor.empty() : tensor<8x16xf32>
  %y = hip.mul(%ctx) ins(%h, %p : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_y : tensor<8x16xf32>) -> tensor<8x16xf32>
  return %y : tensor<8x16xf32>
}

// -----

// CHECK-LABEL: func.func @erf_splat_const
// CHECK-NOT: hip.erf
// CHECK-NOT: hip.mul
// CHECK: hip.gelu(%{{.*}}) ins(%{{.*}} : tensor<8x16xf32>) outs(%{{.*}} : tensor<8x16xf32>) : tensor<8x16xf32>
// CHECK-NOT: approximate
func.func @erf_splat_const(%ctx: !hip.context, %x: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %half_s = arith.constant 0.5 : f32
  %half = tensor.splat %half_s : tensor<1xf32>
  %one_s = arith.constant 1.0 : f32
  %one = tensor.splat %one_s : tensor<f32>
  %kd_s = arith.constant 1.4142135624 : f32
  %kd = tensor.splat %kd_s : tensor<f32>
  %e_h = tensor.empty() : tensor<8x16xf32>
  %h = hip.mul(%ctx) ins(%x, %half : tensor<8x16xf32>, tensor<1xf32>) outs(%e_h : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_d = tensor.empty() : tensor<8x16xf32>
  %d = hip.div(%ctx) ins(%x, %kd : tensor<8x16xf32>, tensor<f32>) outs(%e_d : tensor<8x16xf32>) : tensor<8x16xf32>
  %e_er = tensor.empty() : tensor<8x16xf32>
  %er = hip.erf(%ctx) ins(%d : tensor<8x16xf32>) outs(%e_er : tensor<8x16xf32>) : tensor<8x16xf32>
  %e_p = tensor.empty() : tensor<8x16xf32>
  %p = hip.add(%ctx) ins(%er, %one : tensor<8x16xf32>, tensor<f32>) outs(%e_p : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_y = tensor.empty() : tensor<8x16xf32>
  %y = hip.mul(%ctx) ins(%h, %p : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_y : tensor<8x16xf32>) -> tensor<8x16xf32>
  return %y : tensor<8x16xf32>
}

// -----

// CHECK-LABEL: func.func @erf_truncf_splat_const
// CHECK-NOT: hip.erf
// CHECK-NOT: hip.mul
// CHECK: hip.gelu(%{{.*}}) ins(%{{.*}} : tensor<8x16xf32>) outs(%{{.*}} : tensor<8x16xf32>) : tensor<8x16xf32>
// CHECK-NOT: approximate
func.func @erf_truncf_splat_const(%ctx: !hip.context, %x: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %half_d = arith.constant 0.5 : f64
  %half_s = arith.truncf %half_d : f64 to f32
  %half = tensor.splat %half_s : tensor<f32>
  %one_d = arith.constant 1.0 : f64
  %one_s = arith.truncf %one_d : f64 to f32
  %one = tensor.splat %one_s : tensor<f32>
  %kd_d = arith.constant 1.4142135624 : f64
  %kd_s = arith.truncf %kd_d : f64 to f32
  %kd = tensor.splat %kd_s : tensor<f32>
  %e_h = tensor.empty() : tensor<8x16xf32>
  %h = hip.mul(%ctx) ins(%x, %half : tensor<8x16xf32>, tensor<f32>) outs(%e_h : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_d = tensor.empty() : tensor<8x16xf32>
  %d = hip.div(%ctx) ins(%x, %kd : tensor<8x16xf32>, tensor<f32>) outs(%e_d : tensor<8x16xf32>) : tensor<8x16xf32>
  %e_er = tensor.empty() : tensor<8x16xf32>
  %er = hip.erf(%ctx) ins(%d : tensor<8x16xf32>) outs(%e_er : tensor<8x16xf32>) : tensor<8x16xf32>
  %e_p = tensor.empty() : tensor<8x16xf32>
  %p = hip.add(%ctx) ins(%er, %one : tensor<8x16xf32>, tensor<f32>) outs(%e_p : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_y = tensor.empty() : tensor<8x16xf32>
  %y = hip.mul(%ctx) ins(%h, %p : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_y : tensor<8x16xf32>) -> tensor<8x16xf32>
  return %y : tensor<8x16xf32>
}

// -----

// CHECK-LABEL: func.func @erf_swapped_operands
// CHECK-NOT: hip.erf
// CHECK-NOT: hip.mul
// CHECK: hip.gelu(%{{.*}}) ins(%{{.*}} : tensor<8x16xf32>) outs(%{{.*}} : tensor<8x16xf32>) : tensor<8x16xf32>
// CHECK-NOT: approximate
func.func @erf_swapped_operands(%ctx: !hip.context, %x: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %half = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %one = hip.constant {value = dense<1.0> : tensor<f32>} : tensor<f32>
  %kd = hip.constant {value = dense<1.4142135624> : tensor<f32>} : tensor<f32>
  %e_h = tensor.empty() : tensor<8x16xf32>
  %h = hip.mul(%ctx) ins(%half, %x : tensor<f32>, tensor<8x16xf32>) outs(%e_h : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_d = tensor.empty() : tensor<8x16xf32>
  %d = hip.div(%ctx) ins(%x, %kd : tensor<8x16xf32>, tensor<f32>) outs(%e_d : tensor<8x16xf32>) : tensor<8x16xf32>
  %e_er = tensor.empty() : tensor<8x16xf32>
  %er = hip.erf(%ctx) ins(%d : tensor<8x16xf32>) outs(%e_er : tensor<8x16xf32>) : tensor<8x16xf32>
  %e_p = tensor.empty() : tensor<8x16xf32>
  %p = hip.add(%ctx) ins(%one, %er : tensor<f32>, tensor<8x16xf32>) outs(%e_p : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_y = tensor.empty() : tensor<8x16xf32>
  %y = hip.mul(%ctx) ins(%p, %h : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_y : tensor<8x16xf32>) -> tensor<8x16xf32>
  return %y : tensor<8x16xf32>
}

// -----

// CHECK-LABEL: func.func @not_gelu_erf_divisor
// CHECK-NOT: hip.gelu
// CHECK: hip.erf
func.func @not_gelu_erf_divisor(%ctx: !hip.context, %x: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %half = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %one = hip.constant {value = dense<1.0> : tensor<f32>} : tensor<f32>
  %kd = hip.constant {value = dense<2.0> : tensor<f32>} : tensor<f32>
  %e_h = tensor.empty() : tensor<8x16xf32>
  %h = hip.mul(%ctx) ins(%x, %half : tensor<8x16xf32>, tensor<f32>) outs(%e_h : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_d = tensor.empty() : tensor<8x16xf32>
  %d = hip.div(%ctx) ins(%x, %kd : tensor<8x16xf32>, tensor<f32>) outs(%e_d : tensor<8x16xf32>) : tensor<8x16xf32>
  %e_er = tensor.empty() : tensor<8x16xf32>
  %er = hip.erf(%ctx) ins(%d : tensor<8x16xf32>) outs(%e_er : tensor<8x16xf32>) : tensor<8x16xf32>
  %e_p = tensor.empty() : tensor<8x16xf32>
  %p = hip.add(%ctx) ins(%er, %one : tensor<8x16xf32>, tensor<f32>) outs(%e_p : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_y = tensor.empty() : tensor<8x16xf32>
  %y = hip.mul(%ctx) ins(%h, %p : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_y : tensor<8x16xf32>) -> tensor<8x16xf32>
  return %y : tensor<8x16xf32>
}

// -----

// CHECK-LABEL: func.func @not_gelu_erf_shared
// CHECK-NOT: hip.gelu
// CHECK: hip.erf
func.func @not_gelu_erf_shared(%ctx: !hip.context, %x: tensor<8x16xf32>) -> (tensor<8x16xf32>, tensor<8x16xf32>) {
  %half = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %one = hip.constant {value = dense<1.0> : tensor<f32>} : tensor<f32>
  %kd = hip.constant {value = dense<1.4142135624> : tensor<f32>} : tensor<f32>
  %e_h = tensor.empty() : tensor<8x16xf32>
  %h = hip.mul(%ctx) ins(%x, %half : tensor<8x16xf32>, tensor<f32>) outs(%e_h : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_d = tensor.empty() : tensor<8x16xf32>
  %d = hip.div(%ctx) ins(%x, %kd : tensor<8x16xf32>, tensor<f32>) outs(%e_d : tensor<8x16xf32>) : tensor<8x16xf32>
  %e_er = tensor.empty() : tensor<8x16xf32>
  %er = hip.erf(%ctx) ins(%d : tensor<8x16xf32>) outs(%e_er : tensor<8x16xf32>) : tensor<8x16xf32>
  %e_p = tensor.empty() : tensor<8x16xf32>
  %p = hip.add(%ctx) ins(%er, %one : tensor<8x16xf32>, tensor<f32>) outs(%e_p : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_y = tensor.empty() : tensor<8x16xf32>
  %y = hip.mul(%ctx) ins(%h, %p : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_y : tensor<8x16xf32>) -> tensor<8x16xf32>
  return %y, %er : tensor<8x16xf32>, tensor<8x16xf32>
}

// -----

// CHECK-LABEL: func.func @erf_half_outermost
// CHECK-NOT: hip.erf
// CHECK-NOT: hip.mul
// CHECK: hip.gelu(%{{.*}}) ins(%{{.*}} : tensor<8x16xf32>) outs(%{{.*}} : tensor<8x16xf32>) : tensor<8x16xf32>
// CHECK-NOT: approximate
func.func @erf_half_outermost(%ctx: !hip.context, %x: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %half = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %one = hip.constant {value = dense<1.0> : tensor<f32>} : tensor<f32>
  %kd = hip.constant {value = dense<1.4142135624> : tensor<f32>} : tensor<f32>
  %e_d = tensor.empty() : tensor<8x16xf32>
  %d = hip.div(%ctx) ins(%x, %kd : tensor<8x16xf32>, tensor<f32>) outs(%e_d : tensor<8x16xf32>) : tensor<8x16xf32>
  %e_er = tensor.empty() : tensor<8x16xf32>
  %er = hip.erf(%ctx) ins(%d : tensor<8x16xf32>) outs(%e_er : tensor<8x16xf32>) : tensor<8x16xf32>
  %e_p = tensor.empty() : tensor<8x16xf32>
  %p = hip.add(%ctx) ins(%er, %one : tensor<8x16xf32>, tensor<f32>) outs(%e_p : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_xp = tensor.empty() : tensor<8x16xf32>
  %xp = hip.mul(%ctx) ins(%x, %p : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_xp : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_y = tensor.empty() : tensor<8x16xf32>
  %y = hip.mul(%ctx) ins(%xp, %half : tensor<8x16xf32>, tensor<f32>) outs(%e_y : tensor<8x16xf32>) -> tensor<8x16xf32>
  return %y : tensor<8x16xf32>
}

// -----

// CHECK-LABEL: func.func @erf_half_on_activation
// CHECK-NOT: hip.erf
// CHECK-NOT: hip.mul
// CHECK: hip.gelu(%{{.*}}) ins(%{{.*}} : tensor<8x16xf32>) outs(%{{.*}} : tensor<8x16xf32>) : tensor<8x16xf32>
// CHECK-NOT: approximate
func.func @erf_half_on_activation(%ctx: !hip.context, %x: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %half = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %one = hip.constant {value = dense<1.0> : tensor<f32>} : tensor<f32>
  %kd = hip.constant {value = dense<1.4142135624> : tensor<f32>} : tensor<f32>
  %e_d = tensor.empty() : tensor<8x16xf32>
  %d = hip.div(%ctx) ins(%x, %kd : tensor<8x16xf32>, tensor<f32>) outs(%e_d : tensor<8x16xf32>) : tensor<8x16xf32>
  %e_er = tensor.empty() : tensor<8x16xf32>
  %er = hip.erf(%ctx) ins(%d : tensor<8x16xf32>) outs(%e_er : tensor<8x16xf32>) : tensor<8x16xf32>
  %e_p = tensor.empty() : tensor<8x16xf32>
  %p = hip.add(%ctx) ins(%er, %one : tensor<8x16xf32>, tensor<f32>) outs(%e_p : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_hp = tensor.empty() : tensor<8x16xf32>
  %hp = hip.mul(%ctx) ins(%p, %half : tensor<8x16xf32>, tensor<f32>) outs(%e_hp : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_y = tensor.empty() : tensor<8x16xf32>
  %y = hip.mul(%ctx) ins(%x, %hp : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_y : tensor<8x16xf32>) -> tensor<8x16xf32>
  return %y : tensor<8x16xf32>
}

// -----

// CHECK-LABEL: func.func @erf_reciprocal_sqrt_const
// CHECK-NOT: hip.erf
// CHECK-NOT: hip.mul
// CHECK: hip.gelu(%{{.*}}) ins(%{{.*}} : tensor<8x16xf32>) outs(%{{.*}} : tensor<8x16xf32>) : tensor<8x16xf32>
// CHECK-NOT: approximate
func.func @erf_reciprocal_sqrt_const(%ctx: !hip.context, %x: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %half = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %one = hip.constant {value = dense<1.0> : tensor<f32>} : tensor<f32>
  %two = hip.constant {value = dense<2.0> : tensor<f32>} : tensor<f32>
  %e_sq = tensor.empty() : tensor<f32>
  %sq = hip.sqrt(%ctx) ins(%two : tensor<f32>) outs(%e_sq : tensor<f32>) : tensor<f32>
  %e_kd = tensor.empty() : tensor<f32>
  %kd = hip.reciprocal(%ctx) ins(%sq : tensor<f32>) outs(%e_kd : tensor<f32>) : tensor<f32>
  %e_h = tensor.empty() : tensor<8x16xf32>
  %h = hip.mul(%ctx) ins(%x, %half : tensor<8x16xf32>, tensor<f32>) outs(%e_h : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_d = tensor.empty() : tensor<8x16xf32>
  %d = hip.mul(%ctx) ins(%x, %kd : tensor<8x16xf32>, tensor<f32>) outs(%e_d : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_er = tensor.empty() : tensor<8x16xf32>
  %er = hip.erf(%ctx) ins(%d : tensor<8x16xf32>) outs(%e_er : tensor<8x16xf32>) : tensor<8x16xf32>
  %e_p = tensor.empty() : tensor<8x16xf32>
  %p = hip.add(%ctx) ins(%er, %one : tensor<8x16xf32>, tensor<f32>) outs(%e_p : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_y = tensor.empty() : tensor<8x16xf32>
  %y = hip.mul(%ctx) ins(%h, %p : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_y : tensor<8x16xf32>) -> tensor<8x16xf32>
  return %y : tensor<8x16xf32>
}

// -----

// CHECK-LABEL: func.func @not_gelu_erf_sqrt_negative
// CHECK-NOT: hip.gelu
// CHECK: hip.erf
func.func @not_gelu_erf_sqrt_negative(%ctx: !hip.context, %x: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %half = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %one = hip.constant {value = dense<1.0> : tensor<f32>} : tensor<f32>
  %minus_two = hip.constant {value = dense<-2.0> : tensor<f32>} : tensor<f32>
  %e_kd = tensor.empty() : tensor<f32>
  %kd = hip.sqrt(%ctx) ins(%minus_two : tensor<f32>) outs(%e_kd : tensor<f32>) : tensor<f32>
  %e_h = tensor.empty() : tensor<8x16xf32>
  %h = hip.mul(%ctx) ins(%x, %half : tensor<8x16xf32>, tensor<f32>) outs(%e_h : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_d = tensor.empty() : tensor<8x16xf32>
  %d = hip.div(%ctx) ins(%x, %kd : tensor<8x16xf32>, tensor<f32>) outs(%e_d : tensor<8x16xf32>) : tensor<8x16xf32>
  %e_er = tensor.empty() : tensor<8x16xf32>
  %er = hip.erf(%ctx) ins(%d : tensor<8x16xf32>) outs(%e_er : tensor<8x16xf32>) : tensor<8x16xf32>
  %e_p = tensor.empty() : tensor<8x16xf32>
  %p = hip.add(%ctx) ins(%er, %one : tensor<8x16xf32>, tensor<f32>) outs(%e_p : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_y = tensor.empty() : tensor<8x16xf32>
  %y = hip.mul(%ctx) ins(%h, %p : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_y : tensor<8x16xf32>) -> tensor<8x16xf32>
  return %y : tensor<8x16xf32>
}

// -----

// The distributed tanh form: x * (0.5 * tanh(...) + 0.5).
// CHECK-LABEL: func.func @tanh_distributed
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<8x16xf32>)
// CHECK-NOT: hip.tanh
// CHECK-NOT: hip.mul
// CHECK: hip.gelu(%[[CTX]]) ins(%[[X]] : tensor<8x16xf32>) outs(%{{.*}} : tensor<8x16xf32>) {approximate = "tanh"}
func.func @tanh_distributed(%ctx: !hip.context, %x: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %half = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %k3 = hip.constant {value = dense<0.044715> : tensor<f32>} : tensor<f32>
  %ks = hip.constant {value = dense<0.7978845608> : tensor<f32>} : tensor<f32>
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
  %e_ht = tensor.empty() : tensor<8x16xf32>
  %ht = hip.mul(%ctx) ins(%th, %half : tensor<8x16xf32>, tensor<f32>) outs(%e_ht : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_p = tensor.empty() : tensor<8x16xf32>
  %p = hip.add(%ctx) ins(%ht, %half : tensor<8x16xf32>, tensor<f32>) outs(%e_p : tensor<8x16xf32>) -> tensor<8x16xf32>
  %e_y = tensor.empty() : tensor<8x16xf32>
  %y = hip.mul(%ctx) ins(%x, %p : tensor<8x16xf32>, tensor<8x16xf32>) outs(%e_y : tensor<8x16xf32>) -> tensor<8x16xf32>
  return %y : tensor<8x16xf32>
}

// -----

// The distributed form with every operand order swapped and x^3 as x*x*x.
// CHECK-LABEL: func.func @tanh_distributed_commuted
// CHECK-NOT: hip.tanh
// CHECK: hip.gelu(%{{.*}}) ins(%{{.*}} : tensor<2x4xf16>) outs(%{{.*}} : tensor<2x4xf16>) {approximate = "tanh"}
func.func @tanh_distributed_commuted(%ctx: !hip.context, %x: tensor<2x4xf16>) -> tensor<2x4xf16> {
  %half = hip.constant {value = dense<0.5> : tensor<f16>} : tensor<f16>
  %k3 = hip.constant {value = dense<0.044715> : tensor<f16>} : tensor<f16>
  %ks = hip.constant {value = dense<0.7978845608> : tensor<f16>} : tensor<f16>
  %e_x2 = tensor.empty() : tensor<2x4xf16>
  %x2 = hip.mul(%ctx) ins(%x, %x : tensor<2x4xf16>, tensor<2x4xf16>) outs(%e_x2 : tensor<2x4xf16>) -> tensor<2x4xf16>
  %e_x3 = tensor.empty() : tensor<2x4xf16>
  %x3 = hip.mul(%ctx) ins(%x, %x2 : tensor<2x4xf16>, tensor<2x4xf16>) outs(%e_x3 : tensor<2x4xf16>) -> tensor<2x4xf16>
  %e_c = tensor.empty() : tensor<2x4xf16>
  %c = hip.mul(%ctx) ins(%k3, %x3 : tensor<f16>, tensor<2x4xf16>) outs(%e_c : tensor<2x4xf16>) -> tensor<2x4xf16>
  %e_s = tensor.empty() : tensor<2x4xf16>
  %s = hip.add(%ctx) ins(%c, %x : tensor<2x4xf16>, tensor<2x4xf16>) outs(%e_s : tensor<2x4xf16>) -> tensor<2x4xf16>
  %e_t = tensor.empty() : tensor<2x4xf16>
  %t = hip.mul(%ctx) ins(%ks, %s : tensor<f16>, tensor<2x4xf16>) outs(%e_t : tensor<2x4xf16>) -> tensor<2x4xf16>
  %e_th = tensor.empty() : tensor<2x4xf16>
  %th = hip.tanh(%ctx) ins(%t : tensor<2x4xf16>) outs(%e_th : tensor<2x4xf16>) : tensor<2x4xf16>
  %e_ht = tensor.empty() : tensor<2x4xf16>
  %ht = hip.mul(%ctx) ins(%half, %th : tensor<f16>, tensor<2x4xf16>) outs(%e_ht : tensor<2x4xf16>) -> tensor<2x4xf16>
  %e_p = tensor.empty() : tensor<2x4xf16>
  %p = hip.add(%ctx) ins(%half, %ht : tensor<f16>, tensor<2x4xf16>) outs(%e_p : tensor<2x4xf16>) -> tensor<2x4xf16>
  %e_y = tensor.empty() : tensor<2x4xf16>
  %y = hip.mul(%ctx) ins(%p, %x : tensor<2x4xf16>, tensor<2x4xf16>) outs(%e_y : tensor<2x4xf16>) -> tensor<2x4xf16>
  return %y : tensor<2x4xf16>
}

// -----

// 0.5 * tanh(...) + 0.4 is not GELU.
// CHECK-LABEL: func.func @not_gelu_tanh_distributed_offset
// CHECK-NOT: hip.gelu
// CHECK: hip.tanh
func.func @not_gelu_tanh_distributed_offset(%ctx: !hip.context, %x: tensor<8xf32>) -> tensor<8xf32> {
  %half = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %off = hip.constant {value = dense<0.4> : tensor<f32>} : tensor<f32>
  %k3 = hip.constant {value = dense<0.044715> : tensor<f32>} : tensor<f32>
  %ks = hip.constant {value = dense<0.7978845608> : tensor<f32>} : tensor<f32>
  %e_x3 = tensor.empty() : tensor<8xf32>
  %x3 = hip.pow(%ctx) ins(%x : tensor<8xf32>) outs(%e_x3 : tensor<8xf32>) {exponent = 3.0 : f64} : tensor<8xf32>
  %e_c = tensor.empty() : tensor<8xf32>
  %c = hip.mul(%ctx) ins(%x3, %k3 : tensor<8xf32>, tensor<f32>) outs(%e_c : tensor<8xf32>) -> tensor<8xf32>
  %e_s = tensor.empty() : tensor<8xf32>
  %s = hip.add(%ctx) ins(%x, %c : tensor<8xf32>, tensor<8xf32>) outs(%e_s : tensor<8xf32>) -> tensor<8xf32>
  %e_t = tensor.empty() : tensor<8xf32>
  %t = hip.mul(%ctx) ins(%s, %ks : tensor<8xf32>, tensor<f32>) outs(%e_t : tensor<8xf32>) -> tensor<8xf32>
  %e_th = tensor.empty() : tensor<8xf32>
  %th = hip.tanh(%ctx) ins(%t : tensor<8xf32>) outs(%e_th : tensor<8xf32>) : tensor<8xf32>
  %e_ht = tensor.empty() : tensor<8xf32>
  %ht = hip.mul(%ctx) ins(%th, %half : tensor<8xf32>, tensor<f32>) outs(%e_ht : tensor<8xf32>) -> tensor<8xf32>
  %e_p = tensor.empty() : tensor<8xf32>
  %p = hip.add(%ctx) ins(%ht, %off : tensor<8xf32>, tensor<f32>) outs(%e_p : tensor<8xf32>) -> tensor<8xf32>
  %e_y = tensor.empty() : tensor<8xf32>
  %y = hip.mul(%ctx) ins(%x, %p : tensor<8xf32>, tensor<8xf32>) outs(%e_y : tensor<8xf32>) -> tensor<8xf32>
  return %y : tensor<8xf32>
}

// -----

// A quantized erf GELU: every intermediate goes through a requantization round
// trip, x is dequantized once per consumer, and the constants 1 and 0.5 are
// dequantized scalars. Only the dequantize of x and the quantize of the result
// remain.
// CHECK-LABEL: func.func @erf_qdq
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[XQ:.*]]: tensor<4x8xui8>)
// CHECK: %[[X:.*]] = hip.dequantize_linear(%[[CTX]]) ins(%[[XQ]]
// CHECK-NOT: hip.erf
// CHECK-NOT: hip.quantize_linear
// CHECK: %[[Y:.*]] = hip.gelu(%[[CTX]]) ins(%[[X]] : tensor<4x8xf32>) outs(%{{.*}} : tensor<4x8xf32>) : tensor<4x8xf32>{{$}}
// CHECK-NOT: hip.dequantize_linear
// CHECK: %[[Q:.*]] = hip.quantize_linear(%[[CTX]]) ins(%[[Y]]
// CHECK-NOT: hip.quantize_linear
// CHECK: return %[[Q]]
func.func @erf_qdq(%ctx: !hip.context, %xq: tensor<4x8xui8>) -> tensor<4x8xui8> {
  %xs = hip.constant {value = dense<0.05> : tensor<f32>} : tensor<f32>
  %xz = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %s1 = hip.constant {value = dense<0.02> : tensor<f32>} : tensor<f32>
  %z1 = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %s2 = hip.constant {value = dense<0.008> : tensor<f32>} : tensor<f32>
  %z2 = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %s3 = hip.constant {value = dense<0.03> : tensor<f32>} : tensor<f32>
  %z3 = hip.constant {value = dense<0> : tensor<ui8>} : tensor<ui8>
  %s4 = hip.constant {value = dense<0.04> : tensor<f32>} : tensor<f32>
  %z4 = hip.constant {value = dense<10> : tensor<ui8>} : tensor<ui8>
  %so = hip.constant {value = dense<0.03> : tensor<f32>} : tensor<f32>
  %zo = hip.constant {value = dense<5> : tensor<ui8>} : tensor<ui8>
  %kd = hip.constant {value = dense<1.4142135624> : tensor<f32>} : tensor<f32>
  %cq_s = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %one_q = hip.constant {value = dense<2> : tensor<ui8>} : tensor<ui8>
  %half_q = hip.constant {value = dense<1> : tensor<ui8>} : tensor<ui8>
  %e_one = tensor.empty() : tensor<f32>
  %one = hip.dequantize_linear(%ctx) ins(%one_q, %cq_s : tensor<ui8>, tensor<f32>) outs(%e_one : tensor<f32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<f32>
  %e_half = tensor.empty() : tensor<f32>
  %half = hip.dequantize_linear(%ctx) ins(%half_q, %cq_s : tensor<ui8>, tensor<f32>) outs(%e_half : tensor<f32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<f32>

  %e_x0 = tensor.empty() : tensor<4x8xf32>
  %x0 = hip.dequantize_linear(%ctx) ins(%xq, %xs : tensor<4x8xui8>, tensor<f32>) zero_point(%xz : tensor<ui8>) outs(%e_x0 : tensor<4x8xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<4x8xf32>
  %e_d = tensor.empty() : tensor<4x8xf32>
  %d = hip.div(%ctx) ins(%x0, %kd : tensor<4x8xf32>, tensor<f32>) outs(%e_d : tensor<4x8xf32>) : tensor<4x8xf32>
  %e_dq = tensor.empty() : tensor<4x8xui8>
  %dq = hip.quantize_linear(%ctx) ins(%d, %s1 : tensor<4x8xf32>, tensor<f32>) zero_point(%z1 : tensor<ui8>) outs(%e_dq : tensor<4x8xui8>) {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64, saturate = 1 : i64} : tensor<4x8xui8>
  %e_dd = tensor.empty() : tensor<4x8xf32>
  %dd = hip.dequantize_linear(%ctx) ins(%dq, %s1 : tensor<4x8xui8>, tensor<f32>) zero_point(%z1 : tensor<ui8>) outs(%e_dd : tensor<4x8xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<4x8xf32>
  %e_er = tensor.empty() : tensor<4x8xf32>
  %er = hip.erf(%ctx) ins(%dd : tensor<4x8xf32>) outs(%e_er : tensor<4x8xf32>) : tensor<4x8xf32>
  %e_erq = tensor.empty() : tensor<4x8xui8>
  %erq = hip.quantize_linear(%ctx) ins(%er, %s2 : tensor<4x8xf32>, tensor<f32>) zero_point(%z2 : tensor<ui8>) outs(%e_erq : tensor<4x8xui8>) {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64, saturate = 1 : i64} : tensor<4x8xui8>
  %e_erd = tensor.empty() : tensor<4x8xf32>
  %erd = hip.dequantize_linear(%ctx) ins(%erq, %s2 : tensor<4x8xui8>, tensor<f32>) zero_point(%z2 : tensor<ui8>) outs(%e_erd : tensor<4x8xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<4x8xf32>
  %e_p = tensor.empty() : tensor<4x8xf32>
  %p = hip.add(%ctx) ins(%erd, %one : tensor<4x8xf32>, tensor<f32>) outs(%e_p : tensor<4x8xf32>) -> tensor<4x8xf32>
  %e_pq = tensor.empty() : tensor<4x8xui8>
  %pq = hip.quantize_linear(%ctx) ins(%p, %s3 : tensor<4x8xf32>, tensor<f32>) zero_point(%z3 : tensor<ui8>) outs(%e_pq : tensor<4x8xui8>) {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64, saturate = 1 : i64} : tensor<4x8xui8>
  %e_pd = tensor.empty() : tensor<4x8xf32>
  %pd = hip.dequantize_linear(%ctx) ins(%pq, %s3 : tensor<4x8xui8>, tensor<f32>) zero_point(%z3 : tensor<ui8>) outs(%e_pd : tensor<4x8xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<4x8xf32>
  %e_x1 = tensor.empty() : tensor<4x8xf32>
  %x1 = hip.dequantize_linear(%ctx) ins(%xq, %xs : tensor<4x8xui8>, tensor<f32>) zero_point(%xz : tensor<ui8>) outs(%e_x1 : tensor<4x8xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<4x8xf32>
  %e_m = tensor.empty() : tensor<4x8xf32>
  %m = hip.mul(%ctx) ins(%x1, %pd : tensor<4x8xf32>, tensor<4x8xf32>) outs(%e_m : tensor<4x8xf32>) -> tensor<4x8xf32>
  %e_mq = tensor.empty() : tensor<4x8xui8>
  %mq = hip.quantize_linear(%ctx) ins(%m, %s4 : tensor<4x8xf32>, tensor<f32>) zero_point(%z4 : tensor<ui8>) outs(%e_mq : tensor<4x8xui8>) {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64, saturate = 1 : i64} : tensor<4x8xui8>
  %e_md = tensor.empty() : tensor<4x8xf32>
  %md = hip.dequantize_linear(%ctx) ins(%mq, %s4 : tensor<4x8xui8>, tensor<f32>) zero_point(%z4 : tensor<ui8>) outs(%e_md : tensor<4x8xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<4x8xf32>
  %e_y = tensor.empty() : tensor<4x8xf32>
  %y = hip.mul(%ctx) ins(%md, %half : tensor<4x8xf32>, tensor<f32>) outs(%e_y : tensor<4x8xf32>) -> tensor<4x8xf32>
  %e_yq = tensor.empty() : tensor<4x8xui8>
  %yq = hip.quantize_linear(%ctx) ins(%y, %so : tensor<4x8xf32>, tensor<f32>) zero_point(%zo : tensor<ui8>) outs(%e_yq : tensor<4x8xui8>) {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64, saturate = 1 : i64} : tensor<4x8xui8>
  return %yq : tensor<4x8xui8>
}

// -----

// A quantized tanh GELU with round trips after the cube, the tanh and the
// 1 + tanh, and x dequantized once per consumer.
// CHECK-LABEL: func.func @tanh_qdq
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[XQ:.*]]: tensor<16xui16>)
// CHECK: %[[X:.*]] = hip.dequantize_linear(%[[CTX]]) ins(%[[XQ]]
// CHECK-NOT: hip.dequantize_linear
// CHECK-NOT: hip.tanh
// CHECK: hip.gelu(%[[CTX]]) ins(%[[X]] : tensor<16xf32>) outs(%{{.*}} : tensor<16xf32>) {approximate = "tanh"}
func.func @tanh_qdq(%ctx: !hip.context, %xq: tensor<16xui16>) -> tensor<16xf32> {
  %xs = hip.constant {value = dense<1.0e-04> : tensor<f32>} : tensor<f32>
  %xz = hip.constant {value = dense<32768> : tensor<ui16>} : tensor<ui16>
  %s1 = hip.constant {value = dense<2.0e-04> : tensor<f32>} : tensor<f32>
  %z1 = hip.constant {value = dense<32768> : tensor<ui16>} : tensor<ui16>
  %s2 = hip.constant {value = dense<3.0e-05> : tensor<f32>} : tensor<f32>
  %z2 = hip.constant {value = dense<32768> : tensor<ui16>} : tensor<ui16>
  %s3 = hip.constant {value = dense<3.1e-05> : tensor<f32>} : tensor<f32>
  %z3 = hip.constant {value = dense<0> : tensor<ui16>} : tensor<ui16>
  %half = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %one = hip.constant {value = dense<1.0> : tensor<f32>} : tensor<f32>
  %three = hip.constant {value = dense<3.0> : tensor<f32>} : tensor<f32>
  %k3 = hip.constant {value = dense<0.044715> : tensor<f32>} : tensor<f32>
  %ks = hip.constant {value = dense<0.7978845608> : tensor<f32>} : tensor<f32>

  %e_x0 = tensor.empty() : tensor<16xf32>
  %x0 = hip.dequantize_linear(%ctx) ins(%xq, %xs : tensor<16xui16>, tensor<f32>) zero_point(%xz : tensor<ui16>) outs(%e_x0 : tensor<16xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<16xf32>
  %e_x3 = tensor.empty() : tensor<16xf32>
  %x3 = hip.pow(%ctx) ins(%x0 : tensor<16xf32>) outs(%e_x3 : tensor<16xf32>) {exponent = 3.0 : f64} : tensor<16xf32>
  %e_x3q = tensor.empty() : tensor<16xui16>
  %x3q = hip.quantize_linear(%ctx) ins(%x3, %s1 : tensor<16xf32>, tensor<f32>) zero_point(%z1 : tensor<ui16>) outs(%e_x3q : tensor<16xui16>) {axis = 1 : i64, block_size = 0 : i64, precision = 16 : i64, saturate = 1 : i64} : tensor<16xui16>
  %e_x3d = tensor.empty() : tensor<16xf32>
  %x3d = hip.dequantize_linear(%ctx) ins(%x3q, %s1 : tensor<16xui16>, tensor<f32>) zero_point(%z1 : tensor<ui16>) outs(%e_x3d : tensor<16xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<16xf32>
  %e_c = tensor.empty() : tensor<16xf32>
  %c = hip.mul(%ctx) ins(%k3, %x3d : tensor<f32>, tensor<16xf32>) outs(%e_c : tensor<16xf32>) -> tensor<16xf32>
  %e_x1 = tensor.empty() : tensor<16xf32>
  %x1 = hip.dequantize_linear(%ctx) ins(%xq, %xs : tensor<16xui16>, tensor<f32>) zero_point(%xz : tensor<ui16>) outs(%e_x1 : tensor<16xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<16xf32>
  %e_s = tensor.empty() : tensor<16xf32>
  %s = hip.add(%ctx) ins(%x1, %c : tensor<16xf32>, tensor<16xf32>) outs(%e_s : tensor<16xf32>) -> tensor<16xf32>
  %e_t = tensor.empty() : tensor<16xf32>
  %t = hip.mul(%ctx) ins(%ks, %s : tensor<f32>, tensor<16xf32>) outs(%e_t : tensor<16xf32>) -> tensor<16xf32>
  %e_th = tensor.empty() : tensor<16xf32>
  %th = hip.tanh(%ctx) ins(%t : tensor<16xf32>) outs(%e_th : tensor<16xf32>) : tensor<16xf32>
  %e_thq = tensor.empty() : tensor<16xui16>
  %thq = hip.quantize_linear(%ctx) ins(%th, %s2 : tensor<16xf32>, tensor<f32>) zero_point(%z2 : tensor<ui16>) outs(%e_thq : tensor<16xui16>) {axis = 1 : i64, block_size = 0 : i64, precision = 16 : i64, saturate = 1 : i64} : tensor<16xui16>
  %e_thd = tensor.empty() : tensor<16xf32>
  %thd = hip.dequantize_linear(%ctx) ins(%thq, %s2 : tensor<16xui16>, tensor<f32>) zero_point(%z2 : tensor<ui16>) outs(%e_thd : tensor<16xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<16xf32>
  %e_p = tensor.empty() : tensor<16xf32>
  %p = hip.add(%ctx) ins(%one, %thd : tensor<f32>, tensor<16xf32>) outs(%e_p : tensor<16xf32>) -> tensor<16xf32>
  %e_pq = tensor.empty() : tensor<16xui16>
  %pq = hip.quantize_linear(%ctx) ins(%p, %s3 : tensor<16xf32>, tensor<f32>) zero_point(%z3 : tensor<ui16>) outs(%e_pq : tensor<16xui16>) {axis = 1 : i64, block_size = 0 : i64, precision = 16 : i64, saturate = 1 : i64} : tensor<16xui16>
  %e_pd = tensor.empty() : tensor<16xf32>
  %pd = hip.dequantize_linear(%ctx) ins(%pq, %s3 : tensor<16xui16>, tensor<f32>) zero_point(%z3 : tensor<ui16>) outs(%e_pd : tensor<16xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<16xf32>
  %e_x2 = tensor.empty() : tensor<16xf32>
  %x2 = hip.dequantize_linear(%ctx) ins(%xq, %xs : tensor<16xui16>, tensor<f32>) zero_point(%xz : tensor<ui16>) outs(%e_x2 : tensor<16xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<16xf32>
  %e_h = tensor.empty() : tensor<16xf32>
  %h = hip.mul(%ctx) ins(%x2, %half : tensor<16xf32>, tensor<f32>) outs(%e_h : tensor<16xf32>) -> tensor<16xf32>
  %e_y = tensor.empty() : tensor<16xf32>
  %y = hip.mul(%ctx) ins(%pd, %h : tensor<16xf32>, tensor<16xf32>) outs(%e_y : tensor<16xf32>) -> tensor<16xf32>
  return %y : tensor<16xf32>
}

// -----

// The round trip after the erf requantizes to another scale, so the chain is
// not looked through.
// CHECK-LABEL: func.func @not_gelu_erf_qdq_requantized
// CHECK-NOT: hip.gelu
// CHECK: hip.erf
func.func @not_gelu_erf_qdq_requantized(%ctx: !hip.context, %x: tensor<4xf32>) -> tensor<4xf32> {
  %half = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %one = hip.constant {value = dense<1.0> : tensor<f32>} : tensor<f32>
  %kd = hip.constant {value = dense<1.4142135624> : tensor<f32>} : tensor<f32>
  %sa = hip.constant {value = dense<0.008> : tensor<f32>} : tensor<f32>
  %sb = hip.constant {value = dense<0.016> : tensor<f32>} : tensor<f32>
  %z = hip.constant {value = dense<128> : tensor<ui8>} : tensor<ui8>
  %e_h = tensor.empty() : tensor<4xf32>
  %h = hip.mul(%ctx) ins(%x, %half : tensor<4xf32>, tensor<f32>) outs(%e_h : tensor<4xf32>) -> tensor<4xf32>
  %e_d = tensor.empty() : tensor<4xf32>
  %d = hip.div(%ctx) ins(%x, %kd : tensor<4xf32>, tensor<f32>) outs(%e_d : tensor<4xf32>) : tensor<4xf32>
  %e_er = tensor.empty() : tensor<4xf32>
  %er = hip.erf(%ctx) ins(%d : tensor<4xf32>) outs(%e_er : tensor<4xf32>) : tensor<4xf32>
  %e_erq = tensor.empty() : tensor<4xui8>
  %erq = hip.quantize_linear(%ctx) ins(%er, %sa : tensor<4xf32>, tensor<f32>) zero_point(%z : tensor<ui8>) outs(%e_erq : tensor<4xui8>) {axis = 1 : i64, block_size = 0 : i64, precision = 8 : i64, saturate = 1 : i64} : tensor<4xui8>
  %e_erd = tensor.empty() : tensor<4xf32>
  %erd = hip.dequantize_linear(%ctx) ins(%erq, %sb : tensor<4xui8>, tensor<f32>) zero_point(%z : tensor<ui8>) outs(%e_erd : tensor<4xf32>) {axis = 1 : i64, block_size = 0 : i64} : tensor<4xf32>
  %e_p = tensor.empty() : tensor<4xf32>
  %p = hip.add(%ctx) ins(%erd, %one : tensor<4xf32>, tensor<f32>) outs(%e_p : tensor<4xf32>) -> tensor<4xf32>
  %e_y = tensor.empty() : tensor<4xf32>
  %y = hip.mul(%ctx) ins(%h, %p : tensor<4xf32>, tensor<4xf32>) outs(%e_y : tensor<4xf32>) -> tensor<4xf32>
  return %y : tensor<4xf32>
}

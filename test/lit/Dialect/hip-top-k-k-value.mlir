// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s

// `k_value` is the compile-time K of a constant K input. It is optional and
// must not be negative.

// CHECK-LABEL: func.func @k_value_present
// CHECK: hip.top_k(%{{.*}}) ins({{.*}}) outs({{.*}}) {axis = 1 : i64, k_value = 2 : i64}
func.func @k_value_present(%ctx: !hip.context, %x: tensor<3x4xf32>,
                           %k: tensor<i64>, %v: tensor<3x2xf32>,
                           %i: tensor<3x2xi64>)
    -> (tensor<3x2xf32>, tensor<3x2xi64>) {
  %r:2 = hip.top_k(%ctx) ins(%x, %k : tensor<3x4xf32>, tensor<i64>)
      outs(%v, %i : tensor<3x2xf32>, tensor<3x2xi64>)
      {axis = 1 : i64, k_value = 2 : i64} : tensor<3x2xf32>, tensor<3x2xi64>
  return %r#0, %r#1 : tensor<3x2xf32>, tensor<3x2xi64>
}

// -----

// CHECK-LABEL: func.func @k_value_absent
// CHECK: hip.top_k(%{{.*}}) ins({{.*}}) outs({{.*}}) {axis = 1 : i64} :
func.func @k_value_absent(%ctx: !hip.context, %x: tensor<3x4xf32>,
                          %k: tensor<i64>, %v: tensor<3x2xf32>,
                          %i: tensor<3x2xi64>)
    -> (tensor<3x2xf32>, tensor<3x2xi64>) {
  %r:2 = hip.top_k(%ctx) ins(%x, %k : tensor<3x4xf32>, tensor<i64>)
      outs(%v, %i : tensor<3x2xf32>, tensor<3x2xi64>)
      {axis = 1 : i64} : tensor<3x2xf32>, tensor<3x2xi64>
  return %r#0, %r#1 : tensor<3x2xf32>, tensor<3x2xi64>
}

// -----

func.func @k_value_negative(%ctx: !hip.context, %x: tensor<3x4xf32>,
                            %k: tensor<i64>, %v: tensor<3x2xf32>,
                            %i: tensor<3x2xi64>)
    -> (tensor<3x2xf32>, tensor<3x2xi64>) {
  // expected-error@+3 {{'k_value' failed to satisfy constraint}}
  %r:2 = hip.top_k(%ctx) ins(%x, %k : tensor<3x4xf32>, tensor<i64>)
      outs(%v, %i : tensor<3x2xf32>, tensor<3x2xi64>)
      {axis = 1 : i64, k_value = -1 : i64} : tensor<3x2xf32>, tensor<3x2xi64>
  return %r#0, %r#1 : tensor<3x2xf32>, tensor<3x2xi64>
}

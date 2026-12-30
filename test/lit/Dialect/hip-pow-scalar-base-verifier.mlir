// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --verify-diagnostics --split-input-file %s

func.func @element_type_mismatch(%ctx: !hip.context,
    %x: memref<1xf16, 1>, %y: memref<4xf32, 1>) {
  // expected-error @+1 {{same element type}}
  hip.pow_scalar_base(%ctx) ins(%x : memref<1xf16, 1>)
      outs(%y : memref<4xf32, 1>) {base = 2.0 : f64}
  return
}

// -----

// Matching types are not enough: the kernel has no integer form.
func.func @unsupported_element_type(%ctx: !hip.context,
    %x: memref<4xi32, 1>, %y: memref<4xi32, 1>) {
  // expected-error @+1 {{must be f16, bf16, f32, or f64}}
  hip.pow_scalar_base(%ctx) ins(%x : memref<4xi32, 1>)
      outs(%y : memref<4xi32, 1>) {base = 2.0 : f64}
  return
}

// -----

func.func @extent_mismatch(%ctx: !hip.context,
    %x: memref<1xf32, 1>, %y: memref<4xf32, 1>) {
  // expected-error @+1 {{same shape}}
  hip.pow_scalar_base(%ctx) ins(%x : memref<1xf32, 1>)
      outs(%y : memref<4xf32, 1>) {base = 2.0 : f64}
  return
}

// -----

func.func @rank_mismatch(%ctx: !hip.context,
    %x: memref<4xf32, 1>, %y: memref<2x2xf32, 1>) {
  // expected-error @+1 {{same rank}}
  hip.pow_scalar_base(%ctx) ins(%x : memref<4xf32, 1>)
      outs(%y : memref<2x2xf32, 1>) {base = 2.0 : f64}
  return
}

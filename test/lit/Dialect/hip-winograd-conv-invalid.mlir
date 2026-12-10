// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --split-input-file --verify-diagnostics %s

func.func @offset_count(%ctx: !hip.context, %x: memref<1x4x8x8xf32>,
                        %w: memref<4x4x3x3xf32>, %b: memref<4xf32>,
                        %y: memref<1x4x8x8xf32>) {
  // expected-error @+1 {{requires one pointer offset per operand (4), got 3}}
  hip.winograd_conv(%ctx) ins(%x, %w, %b : memref<1x4x8x8xf32>,
                              memref<4x4x3x3xf32>, memref<4xf32>)
      outs(%y : memref<1x4x8x8xf32>)
      {code_object = "ELF", kernel_name = "main", grid_size = 1 : i64,
       block_size = 256 : i64, kernargs = array<i8: 0, 0, 0, 0, 0, 0, 0, 0,
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>,
       pointer_offsets = array<i64: 0, 8, 16>}
  return
}

// -----

func.func @offset_outside(%ctx: !hip.context, %x: memref<1x4x8x8xf32>,
                          %w: memref<4x4x3x3xf32>, %y: memref<1x4x8x8xf32>) {
  // expected-error @+1 {{pointer offset 24 is not an 8-byte slot inside the 24-byte argument buffer}}
  hip.winograd_conv(%ctx) ins(%x, %w : memref<1x4x8x8xf32>,
                              memref<4x4x3x3xf32>)
      outs(%y : memref<1x4x8x8xf32>)
      {code_object = "ELF", kernel_name = "main", grid_size = 1 : i64,
       block_size = 256 : i64, kernargs = array<i8: 0, 0, 0, 0, 0, 0, 0, 0,
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>,
       pointer_offsets = array<i64: 0, 8, 24>}
  return
}

// -----

func.func @offset_unaligned(%ctx: !hip.context, %x: memref<1x4x8x8xf32>,
                            %w: memref<4x4x3x3xf32>, %y: memref<1x4x8x8xf32>) {
  // expected-error @+1 {{pointer offset 4 is not an 8-byte slot}}
  hip.winograd_conv(%ctx) ins(%x, %w : memref<1x4x8x8xf32>,
                              memref<4x4x3x3xf32>)
      outs(%y : memref<1x4x8x8xf32>)
      {code_object = "ELF", kernel_name = "main", grid_size = 1 : i64,
       block_size = 256 : i64, kernargs = array<i8: 0, 0, 0, 0, 0, 0, 0, 0,
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>,
       pointer_offsets = array<i64: 0, 4, 16>}
  return
}

// -----

func.func @rank(%ctx: !hip.context, %x: memref<4x8x8xf32>,
                %w: memref<4x4x3xf32>, %y: memref<4x8x8xf32>) {
  // expected-error @+1 {{requires rank-4 input, weights and output}}
  hip.winograd_conv(%ctx) ins(%x, %w : memref<4x8x8xf32>, memref<4x4x3xf32>)
      outs(%y : memref<4x8x8xf32>)
      {code_object = "ELF", kernel_name = "main", grid_size = 1 : i64,
       block_size = 256 : i64, kernargs = array<i8: 0, 0, 0, 0, 0, 0, 0, 0,
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>,
       pointer_offsets = array<i64: 0, 8, 16>}
  return
}

// -----

func.func @scratch_zero_init_count(%ctx: !hip.context, %x: memref<1x4x8x8xf16>,
                                   %w: memref<4x4x3x3xf16>,
                                   %y: memref<1x4x8x8xf16>,
                                   %s: memref<16xi8>) {
  // expected-error @+1 {{requires one scratch_zero_init entry per scratch buffer}}
  hip.winograd_conv(%ctx) ins(%x, %w : memref<1x4x8x8xf16>,
                              memref<4x4x3x3xf16>)
      outs(%y, %s : memref<1x4x8x8xf16>, memref<16xi8>)
      {code_object = "ELF", kernel_name = "main", grid_size = 1 : i64,
       block_size = 256 : i64, kernargs = array<i8: 0, 0, 0, 0, 0, 0, 0, 0,
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>,
       pointer_offsets = array<i64: 0, 8, 16, 24>}
  return
}

// -----

func.func @scratch_dynamic(%ctx: !hip.context, %x: memref<1x4x8x8xf16>,
                           %w: memref<4x4x3x3xf16>, %y: memref<1x4x8x8xf16>,
                           %s: memref<?xi8>) {
  // expected-error @+1 {{requires statically shaped scratch buffers of whole-byte elements}}
  hip.winograd_conv(%ctx) ins(%x, %w : memref<1x4x8x8xf16>,
                              memref<4x4x3x3xf16>)
      outs(%y, %s : memref<1x4x8x8xf16>, memref<?xi8>)
      {code_object = "ELF", kernel_name = "main", grid_size = 1 : i64,
       block_size = 256 : i64, kernargs = array<i8: 0, 0, 0, 0, 0, 0, 0, 0,
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>,
       pointer_offsets = array<i64: 0, 8, 16, 24>,
       scratch_zero_init = array<i1: true>}
  return
}

// -----

// On tensors the op returns every outs operand, scratch included.
func.func @scratch_results(%ctx: !hip.context, %x: tensor<1x4x8x8xf16>,
                           %w: tensor<4x4x3x3xf16>, %y: tensor<1x4x8x8xf16>,
                           %s: tensor<16xi8>) -> tensor<1x4x8x8xf16> {
  // expected-error @+1 {{requires one result per outs operand, of its type}}
  %r = hip.winograd_conv(%ctx) ins(%x, %w : tensor<1x4x8x8xf16>,
                                   tensor<4x4x3x3xf16>)
      outs(%y, %s : tensor<1x4x8x8xf16>, tensor<16xi8>)
      {code_object = "ELF", kernel_name = "main", grid_size = 1 : i64,
       block_size = 256 : i64, kernargs = array<i8: 0, 0, 0, 0, 0, 0, 0, 0,
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>,
       pointer_offsets = array<i64: 0, 8, 16, 24>,
       scratch_zero_init = array<i1: true>} : tensor<1x4x8x8xf16>
  return %r : tensor<1x4x8x8xf16>
}

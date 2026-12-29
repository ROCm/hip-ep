// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// An fp16 model that normalizes in fp32 wraps each norm as
//   cast f16->f32 -> norm f32 -> cast f32->f16.
// hip-fold-layer-norm folds the exact widening cast and the sole narrowing
// cast into the norm, which keeps its fp32 scale and reads and writes the
// f16 tensors directly. Each side folds independently.

// RUN: hip-mlir-opt --hip-fold-layer-norm --split-input-file %s | FileCheck %s

// CHECK-LABEL: func.func @rms_both_casts
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<?x1024xf16>, %[[S:.*]]: tensor<1024xf32>)
// CHECK-NOT: hip.cast
// CHECK: hip.rms_norm(%[[CTX]]) ins(%[[X]], %[[S]] : tensor<?x1024xf16>, tensor<1024xf32>)
// CHECK-SAME: outs(%{{.*}} : tensor<?x1024xf16>)
// CHECK-NOT: hip.cast
func.func @rms_both_casts(%ctx: !hip.context, %x: tensor<?x1024xf16>,
                          %s: tensor<1024xf32>) -> tensor<?x1024xf16> {
  %c0 = arith.constant 0 : index
  %d0 = tensor.dim %x, %c0 : tensor<?x1024xf16>
  %e32 = tensor.empty(%d0) : tensor<?x1024xf32>
  %x32 = hip.cast(%ctx) ins(%x : tensor<?x1024xf16>)
         outs(%e32 : tensor<?x1024xf32>) {to = 1 : i64} : tensor<?x1024xf32>
  %n = hip.rms_norm(%ctx) ins(%x32, %s : tensor<?x1024xf32>, tensor<1024xf32>)
       outs(%e32 : tensor<?x1024xf32>)
       {axis = -1 : i64, epsilon = 1.0e-6 : f32, stash_type = 1 : i64}
       : tensor<?x1024xf32>
  %e16 = tensor.empty(%d0) : tensor<?x1024xf16>
  %y = hip.cast(%ctx) ins(%n : tensor<?x1024xf32>)
       outs(%e16 : tensor<?x1024xf16>) {to = 10 : i64} : tensor<?x1024xf16>
  return %y : tensor<?x1024xf16>
}

// -----

// The f32 result has a second reader, so it is still written as f32; the
// input cast folds regardless and the widened copy disappears.
// CHECK-LABEL: func.func @rms_output_reused
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<8x64xf16>
// CHECK: %[[N:.*]] = hip.rms_norm(%[[CTX]]) ins(%[[X]], %{{.*}} : tensor<8x64xf16>, tensor<64xf32>)
// CHECK-SAME: outs(%{{.*}} : tensor<8x64xf32>)
// CHECK: hip.cast(%[[CTX]]) ins(%[[N]] : tensor<8x64xf32>)
func.func @rms_output_reused(%ctx: !hip.context, %x: tensor<8x64xf16>,
                             %s: tensor<64xf32>)
    -> (tensor<8x64xf16>, tensor<8x64xf32>) {
  %e32 = tensor.empty() : tensor<8x64xf32>
  %x32 = hip.cast(%ctx) ins(%x : tensor<8x64xf16>)
         outs(%e32 : tensor<8x64xf32>) {to = 1 : i64} : tensor<8x64xf32>
  %n = hip.rms_norm(%ctx) ins(%x32, %s : tensor<8x64xf32>, tensor<64xf32>)
       outs(%e32 : tensor<8x64xf32>)
       {axis = -1 : i64, epsilon = 1.0e-6 : f32, stash_type = 1 : i64}
       : tensor<8x64xf32>
  %e16 = tensor.empty() : tensor<8x64xf16>
  %y = hip.cast(%ctx) ins(%n : tensor<8x64xf32>)
       outs(%e16 : tensor<8x64xf16>) {to = 10 : i64} : tensor<8x64xf16>
  return %y, %n : tensor<8x64xf16>, tensor<8x64xf32>
}

// -----

// A narrowing cast in front of the norm rounds the input, so it stays.
// CHECK-LABEL: func.func @rms_narrowed_input
// CHECK: hip.cast
// CHECK: hip.rms_norm
// CHECK-SAME: tensor<8x64xf16>, tensor<64xf16>
func.func @rms_narrowed_input(%ctx: !hip.context, %x: tensor<8x64xf32>,
                              %s: tensor<64xf16>) -> tensor<8x64xf16> {
  %e16 = tensor.empty() : tensor<8x64xf16>
  %x16 = hip.cast(%ctx) ins(%x : tensor<8x64xf32>)
         outs(%e16 : tensor<8x64xf16>) {to = 10 : i64} : tensor<8x64xf16>
  %e = tensor.empty() : tensor<8x64xf16>
  %n = hip.rms_norm(%ctx) ins(%x16, %s : tensor<8x64xf16>, tensor<64xf16>)
       outs(%e : tensor<8x64xf16>)
       {axis = -1 : i64, epsilon = 1.0e-6 : f32, stash_type = 1 : i64}
       : tensor<8x64xf16>
  return %n : tensor<8x64xf16>
}

// -----

// Input, gate and output casts of a gated norm all fold.
// CHECK-LABEL: func.func @gated_casts
// CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<16x128xf16>, %[[Z:.*]]: tensor<16x128xf16>, %[[S:.*]]: tensor<128xf32>)
// CHECK-NOT: hip.cast
// CHECK: hip.gated_rms_norm(%[[CTX]]) ins(%[[X]], %[[S]], %[[Z]] : tensor<16x128xf16>, tensor<128xf32>, tensor<16x128xf16>)
// CHECK-SAME: outs(%{{.*}} : tensor<16x128xf16>)
// CHECK-NOT: hip.cast
func.func @gated_casts(%ctx: !hip.context, %x: tensor<16x128xf16>,
                       %z: tensor<16x128xf16>, %s: tensor<128xf32>)
    -> tensor<16x128xf16> {
  %ex = tensor.empty() : tensor<16x128xf32>
  %x32 = hip.cast(%ctx) ins(%x : tensor<16x128xf16>)
         outs(%ex : tensor<16x128xf32>) {to = 1 : i64} : tensor<16x128xf32>
  %ez = tensor.empty() : tensor<16x128xf32>
  %z32 = hip.cast(%ctx) ins(%z : tensor<16x128xf16>)
         outs(%ez : tensor<16x128xf32>) {to = 1 : i64} : tensor<16x128xf32>
  %e = tensor.empty() : tensor<16x128xf32>
  %n = hip.gated_rms_norm(%ctx)
       ins(%x32, %s, %z32 : tensor<16x128xf32>, tensor<128xf32>, tensor<16x128xf32>)
       outs(%e : tensor<16x128xf32>)
       {activation = "silu", epsilon = 1.0e-6 : f32} : tensor<16x128xf32>
  %e16 = tensor.empty() : tensor<16x128xf16>
  %y = hip.cast(%ctx) ins(%n : tensor<16x128xf32>)
       outs(%e16 : tensor<16x128xf16>) {to = 10 : i64} : tensor<16x128xf16>
  return %y : tensor<16x128xf16>
}

// -----

// Folding the casts keeps round_steps.
// CHECK-LABEL: func.func @rms_round_steps_casts
// CHECK-NOT: hip.cast
// CHECK: hip.rms_norm
// CHECK-SAME: outs(%{{.*}} : tensor<8x256xf16>)
// CHECK-SAME: round_steps
// CHECK-NOT: hip.cast
func.func @rms_round_steps_casts(%ctx: !hip.context, %x: tensor<8x256xf16>,
                                 %s: tensor<256xf32>) -> tensor<8x256xf16> {
  %e32 = tensor.empty() : tensor<8x256xf32>
  %x32 = hip.cast(%ctx) ins(%x : tensor<8x256xf16>)
         outs(%e32 : tensor<8x256xf32>) {to = 1 : i64} : tensor<8x256xf32>
  %n = hip.rms_norm(%ctx) ins(%x32, %s : tensor<8x256xf32>, tensor<256xf32>)
       outs(%e32 : tensor<8x256xf32>)
       {axis = -1 : i64, epsilon = 1.0e-6 : f32, round_steps, stash_type = 1 : i64}
       : tensor<8x256xf32>
  %e16 = tensor.empty() : tensor<8x256xf16>
  %y = hip.cast(%ctx) ins(%n : tensor<8x256xf32>)
       outs(%e16 : tensor<8x256xf16>) {to = 10 : i64} : tensor<8x256xf16>
  return %y : tensor<8x256xf16>
}

// -----

// With an f16 scale the last cast would make the norm all-f16, whose kernel
// rounds its result once instead of twice, so that cast stays.
// CHECK-LABEL: func.func @rms_f16_scale
// CHECK: %[[N:.*]] = hip.rms_norm
// CHECK-SAME: tensor<8x64xf16>, tensor<64xf16>)
// CHECK-SAME: outs(%{{.*}} : tensor<8x64xf32>)
// CHECK: hip.cast(%{{.*}}) ins(%[[N]] : tensor<8x64xf32>)
func.func @rms_f16_scale(%ctx: !hip.context, %x: tensor<8x64xf16>,
                         %s: tensor<64xf16>) -> tensor<8x64xf16> {
  %e32 = tensor.empty() : tensor<8x64xf32>
  %x32 = hip.cast(%ctx) ins(%x : tensor<8x64xf16>)
         outs(%e32 : tensor<8x64xf32>) {to = 1 : i64} : tensor<8x64xf32>
  %n = hip.rms_norm(%ctx) ins(%x32, %s : tensor<8x64xf32>, tensor<64xf16>)
       outs(%e32 : tensor<8x64xf32>)
       {axis = -1 : i64, epsilon = 1.0e-6 : f32, stash_type = 1 : i64}
       : tensor<8x64xf32>
  %e16 = tensor.empty() : tensor<8x64xf16>
  %y = hip.cast(%ctx) ins(%n : tensor<8x64xf32>)
       outs(%e16 : tensor<8x64xf16>) {to = 10 : i64} : tensor<8x64xf16>
  return %y : tensor<8x64xf16>
}

// -----

// CHECK-LABEL: func.func @gated_f16_scale
// CHECK: %[[N:.*]] = hip.gated_rms_norm
// CHECK-SAME: tensor<16x128xf16>, tensor<128xf16>, tensor<16x128xf16>)
// CHECK-SAME: outs(%{{.*}} : tensor<16x128xf32>)
// CHECK: hip.cast(%{{.*}}) ins(%[[N]] : tensor<16x128xf32>)
func.func @gated_f16_scale(%ctx: !hip.context, %x: tensor<16x128xf16>,
                           %z: tensor<16x128xf16>, %s: tensor<128xf16>)
    -> tensor<16x128xf16> {
  %ex = tensor.empty() : tensor<16x128xf32>
  %x32 = hip.cast(%ctx) ins(%x : tensor<16x128xf16>)
         outs(%ex : tensor<16x128xf32>) {to = 1 : i64} : tensor<16x128xf32>
  %ez = tensor.empty() : tensor<16x128xf32>
  %z32 = hip.cast(%ctx) ins(%z : tensor<16x128xf16>)
         outs(%ez : tensor<16x128xf32>) {to = 1 : i64} : tensor<16x128xf32>
  %e = tensor.empty() : tensor<16x128xf32>
  %n = hip.gated_rms_norm(%ctx)
       ins(%x32, %s, %z32 : tensor<16x128xf32>, tensor<128xf16>, tensor<16x128xf32>)
       outs(%e : tensor<16x128xf32>)
       {activation = "silu", epsilon = 1.0e-6 : f32} : tensor<16x128xf32>
  %e16 = tensor.empty() : tensor<16x128xf16>
  %y = hip.cast(%ctx) ins(%n : tensor<16x128xf32>)
       outs(%e16 : tensor<16x128xf16>) {to = 10 : i64} : tensor<16x128xf16>
  return %y : tensor<16x128xf16>
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// The gate of hip-winograd-conv for the two layouts: by default the list for
// channels-first rocMLIR convs (FIRST), with channels-last-gate the list of
// the parameter set for the channels-last layout (LAST, layout-params=gfx1151,
// ConvLayoutParams.cpp). A set without that list (none) keeps FIRST.
//
// Test cases:
// 1. small      - both gates admit a small conv
// 2. mid_band   - 128..510 channels at a side >= 128: direct without the layout, Winograd with it
// 3. mid_small  - 224 channels and above at sides 33..47: the same
// 4. deep       - 511 channels and above: direct with both
// 5. few_tiles        - 25 output tiles (half a work group or less) behind a conv: direct with the layout
// 6. odd_side         - an odd side follows the tile bound (the odd shape class): 324 tiles, Winograd
// 7. odd_few_tiles    - 9x9 behind a conv, 25 tiles rounded up: direct with the layout
// 8. few_tiles_input  - 25 tiles, reads a graph input: it stays channels-first, so the channels-first fit (Winograd)
// 9. few_tiles_concat - 25 tiles, its input also goes into a concat: stays channels-first, Winograd
// 10. few_tiles_pad   - 25 tiles behind a pad of a graph input: stays channels-first, Winograd
// 11. few_tiles_reader - 25 tiles, its input is also read by a conv that runs as a Winograd conv without a
//                       channels-last load (K = 5): stays channels-first, both Winograd
// 12. odd_residual    - an odd side with a residual tail: the odd class has no residual form, direct with the layout
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv | FileCheck %s --check-prefix=FIRST
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="layout-params=gfx1151 channels-last-gate=true" | FileCheck %s --check-prefix=LAST
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="layout-params=gfx1151" | FileCheck %s --check-prefix=FIRST
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="layout-params=none channels-last-gate=true" | FileCheck %s --check-prefix=FIRST

// FIRST-LABEL: func.func @small
// FIRST-NOT: hip.conv
// FIRST: hip.winograd_conv
// LAST-LABEL: func.func @small
// LAST-NOT: hip.conv
// LAST: hip.winograd_conv
func.func @small(%ctx: !hip.context, %x: tensor<1x64x72x84xf16>)
    -> tensor<1x64x72x84xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<1x64x72x84xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x64x72x84xf16>,
      tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf16>
  return %c : tensor<1x64x72x84xf16>
}

// -----

// FIRST-LABEL: func.func @mid_band
// FIRST-NOT: hip.winograd_conv
// FIRST: hip.conv
// LAST-LABEL: func.func @mid_band
// LAST-NOT: hip.conv
// LAST: hip.winograd_conv
func.func @mid_band(%ctx: !hip.context, %x: tensor<1x192x144x168xf16>)
    -> tensor<1x192x144x168xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<192x192x3x3xf16>} : tensor<192x192x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<192xf16>} : tensor<192xf16>
  %i0 = tensor.empty() : tensor<1x192x144x168xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x192x144x168xf16>,
      tensor<192x192x3x3xf16>, tensor<192xf16>) outs(%i0 : tensor<1x192x144x168xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x192x144x168xf16>
  return %c : tensor<1x192x144x168xf16>
}

// -----

// FIRST-LABEL: func.func @mid_small
// FIRST-NOT: hip.winograd_conv
// FIRST: hip.conv
// LAST-LABEL: func.func @mid_small
// LAST-NOT: hip.conv
// LAST: hip.winograd_conv
func.func @mid_small(%ctx: !hip.context, %x: tensor<1x224x40x40xf16>)
    -> tensor<1x224x40x40xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<224x224x3x3xf16>} : tensor<224x224x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<224xf16>} : tensor<224xf16>
  %i0 = tensor.empty() : tensor<1x224x40x40xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x224x40x40xf16>,
      tensor<224x224x3x3xf16>, tensor<224xf16>) outs(%i0 : tensor<1x224x40x40xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x224x40x40xf16>
  return %c : tensor<1x224x40x40xf16>
}

// -----

// FIRST-LABEL: func.func @deep
// FIRST-NOT: hip.winograd_conv
// FIRST: hip.conv
// LAST-LABEL: func.func @deep
// LAST-NOT: hip.winograd_conv
// LAST: hip.conv
func.func @deep(%ctx: !hip.context, %x: tensor<1x512x36x42xf16>)
    -> tensor<1x512x36x42xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<512x512x3x3xf16>} : tensor<512x512x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<512xf16>} : tensor<512xf16>
  %i0 = tensor.empty() : tensor<1x512x36x42xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x512x36x42xf16>,
      tensor<512x512x3x3xf16>, tensor<512xf16>) outs(%i0 : tensor<1x512x36x42xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x512x36x42xf16>
  return %c : tensor<1x512x36x42xf16>
}

// -----

// FIRST-LABEL: func.func @few_tiles
// FIRST: hip.winograd_conv
// LAST-LABEL: func.func @few_tiles
// LAST-NOT: hip.winograd_conv
// LAST: return
func.func @few_tiles(%ctx: !hip.context, %x: tensor<1x480x10x10xf16>)
    -> tensor<1x480x10x10xf16> {
  %pw = hip.constant {value = dense<0.5> : tensor<480x480x1x1xf16>} : tensor<480x480x1x1xf16>
  %pi = tensor.empty() : tensor<1x480x10x10xf16>
  %p = hip.conv(%ctx) ins(%x, %pw : tensor<1x480x10x10xf16>,
      tensor<480x480x1x1xf16>) outs(%pi : tensor<1x480x10x10xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x480x10x10xf16>
  %w = hip.constant {value = dense<0.5> : tensor<480x480x3x3xf16>} : tensor<480x480x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<480xf16>} : tensor<480xf16>
  %i0 = tensor.empty() : tensor<1x480x10x10xf16>
  %c = hip.conv(%ctx) ins(%p, %w, %b : tensor<1x480x10x10xf16>,
      tensor<480x480x3x3xf16>, tensor<480xf16>) outs(%i0 : tensor<1x480x10x10xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x480x10x10xf16>
  return %c : tensor<1x480x10x10xf16>
}

// -----

// FIRST-LABEL: func.func @odd_side
// FIRST: hip.winograd_conv
// LAST-LABEL: func.func @odd_side
// LAST: hip.winograd_conv
func.func @odd_side(%ctx: !hip.context, %x: tensor<1x96x35x35xf16>)
    -> tensor<1x96x35x35xf16> {
  %pw = hip.constant {value = dense<0.5> : tensor<96x96x1x1xf16>} : tensor<96x96x1x1xf16>
  %pi = tensor.empty() : tensor<1x96x35x35xf16>
  %p = hip.conv(%ctx) ins(%x, %pw : tensor<1x96x35x35xf16>,
      tensor<96x96x1x1xf16>) outs(%pi : tensor<1x96x35x35xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x96x35x35xf16>
  %w = hip.constant {value = dense<0.5> : tensor<96x96x3x3xf16>} : tensor<96x96x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<96xf16>} : tensor<96xf16>
  %i0 = tensor.empty() : tensor<1x96x35x35xf16>
  %c = hip.conv(%ctx) ins(%p, %w, %b : tensor<1x96x35x35xf16>,
      tensor<96x96x3x3xf16>, tensor<96xf16>) outs(%i0 : tensor<1x96x35x35xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x96x35x35xf16>
  return %c : tensor<1x96x35x35xf16>
}

// -----

// FIRST-LABEL: func.func @odd_few_tiles
// FIRST: hip.winograd_conv
// LAST-LABEL: func.func @odd_few_tiles
// LAST-NOT: hip.winograd_conv
// LAST: return
func.func @odd_few_tiles(%ctx: !hip.context, %x: tensor<1x480x9x9xf16>)
    -> tensor<1x480x9x9xf16> {
  %pw = hip.constant {value = dense<0.5> : tensor<480x480x1x1xf16>} : tensor<480x480x1x1xf16>
  %pi = tensor.empty() : tensor<1x480x9x9xf16>
  %p = hip.conv(%ctx) ins(%x, %pw : tensor<1x480x9x9xf16>,
      tensor<480x480x1x1xf16>) outs(%pi : tensor<1x480x9x9xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x480x9x9xf16>
  %w = hip.constant {value = dense<0.5> : tensor<480x480x3x3xf16>} : tensor<480x480x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<480xf16>} : tensor<480xf16>
  %i0 = tensor.empty() : tensor<1x480x9x9xf16>
  %c = hip.conv(%ctx) ins(%p, %w, %b : tensor<1x480x9x9xf16>,
      tensor<480x480x3x3xf16>, tensor<480xf16>) outs(%i0 : tensor<1x480x9x9xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x480x9x9xf16>
  return %c : tensor<1x480x9x9xf16>
}

// -----

// FIRST-LABEL: func.func @few_tiles_input
// FIRST: hip.winograd_conv
// LAST-LABEL: func.func @few_tiles_input
// LAST: hip.winograd_conv
func.func @few_tiles_input(%ctx: !hip.context, %x: tensor<1x480x10x10xf16>)
    -> tensor<1x480x10x10xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<480x480x3x3xf16>} : tensor<480x480x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<480xf16>} : tensor<480xf16>
  %i0 = tensor.empty() : tensor<1x480x10x10xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x480x10x10xf16>,
      tensor<480x480x3x3xf16>, tensor<480xf16>) outs(%i0 : tensor<1x480x10x10xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x480x10x10xf16>
  return %c : tensor<1x480x10x10xf16>
}

// -----

// FIRST-LABEL: func.func @few_tiles_concat
// FIRST: hip.winograd_conv
// LAST-LABEL: func.func @few_tiles_concat
// LAST: hip.winograd_conv
func.func @few_tiles_concat(%ctx: !hip.context, %x: tensor<1x480x10x10xf16>)
    -> tensor<1x960x10x10xf16> {
  %pw = hip.constant {value = dense<0.5> : tensor<480x480x1x1xf16>} : tensor<480x480x1x1xf16>
  %pi = tensor.empty() : tensor<1x480x10x10xf16>
  %p = hip.conv(%ctx) ins(%x, %pw : tensor<1x480x10x10xf16>,
      tensor<480x480x1x1xf16>) outs(%pi : tensor<1x480x10x10xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x480x10x10xf16>
  %w = hip.constant {value = dense<0.5> : tensor<480x480x3x3xf16>} : tensor<480x480x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<480xf16>} : tensor<480xf16>
  %i0 = tensor.empty() : tensor<1x480x10x10xf16>
  %c = hip.conv(%ctx) ins(%p, %w, %b : tensor<1x480x10x10xf16>,
      tensor<480x480x3x3xf16>, tensor<480xf16>) outs(%i0 : tensor<1x480x10x10xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x480x10x10xf16>
  %ce = tensor.empty() : tensor<1x960x10x10xf16>
  %cat = hip.concat(%ctx) ins(%p, %c : tensor<1x480x10x10xf16>, tensor<1x480x10x10xf16>) outs(%ce : tensor<1x960x10x10xf16>) {axis = 1 : i64} : tensor<1x960x10x10xf16>
  return %cat : tensor<1x960x10x10xf16>
}

// -----

// FIRST-LABEL: func.func @few_tiles_pad
// FIRST: hip.winograd_conv
// LAST-LABEL: func.func @few_tiles_pad
// LAST: hip.winograd_conv
func.func @few_tiles_pad(%ctx: !hip.context, %x0: tensor<1x480x8x8xf16>)
    -> tensor<1x480x10x10xf16> {
  %pads = hip.constant {value = dense<[0, 0, 1, 1, 0, 0, 1, 1]> : tensor<8xi64>} : tensor<8xi64>
  %pi = tensor.empty() : tensor<1x480x10x10xf16>
  %p = hip.pad(%ctx) ins(%x0, %pads : tensor<1x480x8x8xf16>, tensor<8xi64>) outs(%pi : tensor<1x480x10x10xf16>) {mode = "reflect", static_lower_pads = array<i64: 0, 0, 1, 1>} : tensor<1x480x10x10xf16>
  %w = hip.constant {value = dense<0.5> : tensor<480x480x3x3xf16>} : tensor<480x480x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<480xf16>} : tensor<480xf16>
  %i0 = tensor.empty() : tensor<1x480x10x10xf16>
  %c = hip.conv(%ctx) ins(%p, %w, %b : tensor<1x480x10x10xf16>,
      tensor<480x480x3x3xf16>, tensor<480xf16>) outs(%i0 : tensor<1x480x10x10xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x480x10x10xf16>
  return %c : tensor<1x480x10x10xf16>
}

// -----

// FIRST-LABEL: func.func @few_tiles_reader
// FIRST: hip.winograd_conv
// FIRST: hip.winograd_conv
// LAST-LABEL: func.func @few_tiles_reader
// LAST: hip.winograd_conv
// LAST: hip.winograd_conv
func.func @few_tiles_reader(%ctx: !hip.context, %x: tensor<1x480x10x10xf16>)
    -> (tensor<1x480x10x10xf16>, tensor<1x5x10x10xf16>) {
  %pw = hip.constant {value = dense<0.5> : tensor<480x480x1x1xf16>} : tensor<480x480x1x1xf16>
  %pi = tensor.empty() : tensor<1x480x10x10xf16>
  %p = hip.conv(%ctx) ins(%x, %pw : tensor<1x480x10x10xf16>,
      tensor<480x480x1x1xf16>) outs(%pi : tensor<1x480x10x10xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x480x10x10xf16>
  %w0 = hip.constant {value = dense<0.5> : tensor<480x480x3x3xf16>} : tensor<480x480x3x3xf16>
  %b0 = hip.constant {value = dense<1.0> : tensor<480xf16>} : tensor<480xf16>
  %i0 = tensor.empty() : tensor<1x480x10x10xf16>
  %c0 = hip.conv(%ctx) ins(%p, %w0, %b0 : tensor<1x480x10x10xf16>,
      tensor<480x480x3x3xf16>, tensor<480xf16>) outs(%i0 : tensor<1x480x10x10xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x480x10x10xf16>
  %w1 = hip.constant {value = dense<0.5> : tensor<5x480x3x3xf16>} : tensor<5x480x3x3xf16>
  %b1 = hip.constant {value = dense<1.0> : tensor<5xf16>} : tensor<5xf16>
  %i1 = tensor.empty() : tensor<1x5x10x10xf16>
  %c1 = hip.conv(%ctx) ins(%p, %w1, %b1 : tensor<1x480x10x10xf16>,
      tensor<5x480x3x3xf16>, tensor<5xf16>) outs(%i1 : tensor<1x5x10x10xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x5x10x10xf16>
  return %c0, %c1 : tensor<1x480x10x10xf16>, tensor<1x5x10x10xf16>
}

// -----

// FIRST-LABEL: func.func @odd_residual
// FIRST: hip.winograd_conv
// FIRST: hip.add
// LAST-LABEL: func.func @odd_residual
// LAST-NOT: hip.winograd_conv
// LAST: hip.add
func.func @odd_residual(%ctx: !hip.context, %x: tensor<1x96x35x35xf16>)
    -> tensor<1x96x35x35xf16> {
  %pw = hip.constant {value = dense<0.5> : tensor<96x96x1x1xf16>} : tensor<96x96x1x1xf16>
  %pi = tensor.empty() : tensor<1x96x35x35xf16>
  %p = hip.conv(%ctx) ins(%x, %pw : tensor<1x96x35x35xf16>,
      tensor<96x96x1x1xf16>) outs(%pi : tensor<1x96x35x35xf16>)
      {kernel_shape = [1, 1], strides = [1, 1], pads = [0, 0, 0, 0],
       dilations = [1, 1], group = 1 : i64} : tensor<1x96x35x35xf16>
  %w0 = hip.constant {value = dense<0.5> : tensor<96x96x3x3xf16>} : tensor<96x96x3x3xf16>
  %b0 = hip.constant {value = dense<1.0> : tensor<96xf16>} : tensor<96xf16>
  %i0 = tensor.empty() : tensor<1x96x35x35xf16>
  %c0 = hip.conv(%ctx) ins(%p, %w0, %b0 : tensor<1x96x35x35xf16>,
      tensor<96x96x3x3xf16>, tensor<96xf16>) outs(%i0 : tensor<1x96x35x35xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x96x35x35xf16>
  %ai = tensor.empty() : tensor<1x96x35x35xf16>
  %a = hip.add(%ctx) ins(%c0, %p : tensor<1x96x35x35xf16>, tensor<1x96x35x35xf16>) outs(%ai : tensor<1x96x35x35xf16>) -> tensor<1x96x35x35xf16>
  return %a : tensor<1x96x35x35xf16>
}

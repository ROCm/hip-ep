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
// 5. few_tiles  - 25 output tiles (half a work group or less): direct with the layout
// 6. odd_side   - an odd side up to 36: direct with the layout (no channels-last Winograd form)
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
// FIRST-NOT: hip.conv
// FIRST: hip.winograd_conv
// LAST-LABEL: func.func @few_tiles
// LAST-NOT: hip.winograd_conv
// LAST: hip.conv
func.func @few_tiles(%ctx: !hip.context, %x: tensor<1x480x10x10xf16>)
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

// FIRST-LABEL: func.func @odd_side
// FIRST-NOT: hip.conv
// FIRST: hip.winograd_conv
// LAST-LABEL: func.func @odd_side
// LAST-NOT: hip.winograd_conv
// LAST: hip.conv
func.func @odd_side(%ctx: !hip.context, %x: tensor<1x96x35x35xf16>)
    -> tensor<1x96x35x35xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<96x96x3x3xf16>} : tensor<96x96x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<96xf16>} : tensor<96xf16>
  %i0 = tensor.empty() : tensor<1x96x35x35xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x96x35x35xf16>,
      tensor<96x96x3x3xf16>, tensor<96xf16>) outs(%i0 : tensor<1x96x35x35xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x96x35x35xf16>
  return %c : tensor<1x96x35x35xf16>
}

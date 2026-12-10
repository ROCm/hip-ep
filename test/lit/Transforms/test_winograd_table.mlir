// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify the per-arch Winograd table lookup of hip-winograd-conv with the
// fixed LIT table (lib/Dialect/Hip/Transforms/WinogradTables/test.inc):
// exact row with a specialized kernel > exact row > nearest row within
// distance 1 when they agree > the shape rule. A table row records its kernel
// configuration on the op; a rule decision leaves waves at 0.
//
// Test cases:
// 1. spec_row           - SPEC 41201: specialized, channel split 2, raw
//                         filter; with specialize=false the row's CFG 41110
// 2. exact_yes          - CFG 81101: 8 waves, raw filter
// 3. exact_no           - a no row: rocMLIR (the rule alone admits it)
// 4. nearest            - 72x80 takes the 72x84 row
// 5. row_without_kernel - a yes row with CFG 0: the compiler chooses
// 6. disagreeing_rows   - a yes and a no row in range: the shape rule
// 7. far_takes_rule     - no row in range, the rule admits it
// 8. far_rule_rejects   - no row in range, the rule rejects it
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="table=test" | FileCheck %s --check-prefix=TABLE
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="table=test specialize=false" | FileCheck %s --check-prefix=NOSPEC
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv | FileCheck %s --check-prefix=RULE

// TABLE-LABEL: func.func @spec_row
// TABLE: hip.winograd_conv
// TABLE-SAME: channel_split = 2
// TABLE-SAME: full_transform = true
// TABLE-SAME: specialized = true
// TABLE-SAME: waves = 4
// NOSPEC-LABEL: func.func @spec_row
// NOSPEC: hip.winograd_conv
// NOSPEC-NOT: specialized
// NOSPEC-SAME: fold_at_end = true
// NOSPEC-NOT: specialized
// NOSPEC-SAME: waves = 4
func.func @spec_row(%ctx: !hip.context, %x: tensor<1x64x40x44xf16>)
    -> tensor<1x96x40x44xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<96x64x3x3xf16>} : tensor<96x64x3x3xf16>
  %i0 = tensor.empty() : tensor<1x96x40x44xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x64x40x44xf16>,
      tensor<96x64x3x3xf16>) outs(%i0 : tensor<1x96x40x44xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x96x40x44xf16>
  return %c : tensor<1x96x40x44xf16>
}

// -----

// TABLE-LABEL: func.func @exact_yes
// TABLE: hip.winograd_conv
// TABLE-SAME: full_transform = true
// TABLE-NOT: specialized
// TABLE-SAME: waves = 8
func.func @exact_yes(%ctx: !hip.context, %x: tensor<1x128x72x84xf16>)
    -> tensor<1x128x72x84xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<128x128x3x3xf16>} : tensor<128x128x3x3xf16>
  %i0 = tensor.empty() : tensor<1x128x72x84xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x128x72x84xf16>,
      tensor<128x128x3x3xf16>) outs(%i0 : tensor<1x128x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x128x72x84xf16>
  return %c : tensor<1x128x72x84xf16>
}

// -----

// TABLE-LABEL: func.func @exact_no
// TABLE-NOT: hip.winograd_conv
// TABLE: hip.conv
// RULE-LABEL: func.func @exact_no
// RULE: hip.winograd_conv
func.func @exact_no(%ctx: !hip.context, %x: tensor<1x64x288x336xf16>)
    -> tensor<1x64x288x336xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %i0 = tensor.empty() : tensor<1x64x288x336xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x64x288x336xf16>,
      tensor<64x64x3x3xf16>) outs(%i0 : tensor<1x64x288x336xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x288x336xf16>
  return %c : tensor<1x64x288x336xf16>
}

// -----

// TABLE-LABEL: func.func @nearest
// TABLE: hip.winograd_conv
// TABLE-SAME: full_transform = true
// TABLE-SAME: waves = 8
func.func @nearest(%ctx: !hip.context, %x: tensor<1x128x72x80xf16>)
    -> tensor<1x128x72x80xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<128x128x3x3xf16>} : tensor<128x128x3x3xf16>
  %i0 = tensor.empty() : tensor<1x128x72x80xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x128x72x80xf16>,
      tensor<128x128x3x3xf16>) outs(%i0 : tensor<1x128x72x80xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x128x72x80xf16>
  return %c : tensor<1x128x72x80xf16>
}

// -----

// TABLE-LABEL: func.func @row_without_kernel
// TABLE: hip.winograd_conv
// TABLE-NOT: waves
// TABLE: return
func.func @row_without_kernel(%ctx: !hip.context, %x: tensor<1x256x64x64xf16>)
    -> tensor<1x256x64x64xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<256x256x3x3xf16>} : tensor<256x256x3x3xf16>
  %i0 = tensor.empty() : tensor<1x256x64x64xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x256x64x64xf16>,
      tensor<256x256x3x3xf16>) outs(%i0 : tensor<1x256x64x64xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x256x64x64xf16>
  return %c : tensor<1x256x64x64xf16>
}

// -----

// TABLE-LABEL: func.func @disagreeing_rows
// TABLE: hip.winograd_conv
// TABLE-NOT: waves
// TABLE: return
func.func @disagreeing_rows(%ctx: !hip.context, %x: tensor<1x32x100x200xf16>)
    -> tensor<1x32x100x200xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<32x32x3x3xf16>} : tensor<32x32x3x3xf16>
  %i0 = tensor.empty() : tensor<1x32x100x200xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x32x100x200xf16>,
      tensor<32x32x3x3xf16>) outs(%i0 : tensor<1x32x100x200xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x32x100x200xf16>
  return %c : tensor<1x32x100x200xf16>
}

// -----

// TABLE-LABEL: func.func @far_takes_rule
// TABLE: hip.winograd_conv
// TABLE-NOT: waves
// TABLE: return
func.func @far_takes_rule(%ctx: !hip.context, %x: tensor<1x16x8x8xf16>)
    -> tensor<1x16x8x8xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<16x16x3x3xf16>} : tensor<16x16x3x3xf16>
  %i0 = tensor.empty() : tensor<1x16x8x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x16x8x8xf16>,
      tensor<16x16x3x3xf16>) outs(%i0 : tensor<1x16x8x8xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x8x8xf16>
  return %c : tensor<1x16x8x8xf16>
}

// -----

// TABLE-LABEL: func.func @far_rule_rejects
// TABLE-NOT: hip.winograd_conv
// TABLE: hip.conv
func.func @far_rule_rejects(%ctx: !hip.context, %x: tensor<1x8x8x8xf16>)
    -> tensor<1x32x8x8xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<32x8x3x3xf16>} : tensor<32x8x3x3xf16>
  %i0 = tensor.empty() : tensor<1x32x8x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x8x8x8xf16>,
      tensor<32x8x3x3xf16>) outs(%i0 : tensor<1x32x8x8xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x32x8x8xf16>
  return %c : tensor<1x32x8x8xf16>
}

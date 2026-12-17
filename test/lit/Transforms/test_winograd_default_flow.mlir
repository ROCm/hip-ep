// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify the hip-winograd-conv options the default (non-rocMLIR) flow uses:
// resize-input (a conv that reads a hip.resize is rewritten), assign-configs
// (the pass picks each op's configuration), gate=none (every eligible conv is
// rewritten), and the error for an unknown gate. The rocMLIR flow's behavior
// (no options) is unchanged.
//
// Test cases:
// 1. resize_input - a conv reading a hip.resize stays a hip.conv unless
//    resize-input is set
// 2. configs      - assign-configs writes the 4,1,0 configuration, the shape
//    class and the input guard
// 3. eight_waves  - 1280 -> 1280 channels at 8x8 is gated out by rocmlir;
//    gate=none rewrites it, and N * C * K >= 1.5M picks 8 waves
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv | FileCheck %s --check-prefix=ROCMLIR
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="resize-input=true assign-configs=true" | FileCheck %s --check-prefix=DEFAULT
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="gate=none assign-configs=true" | FileCheck %s --check-prefix=NONE
// RUN: not hip-mlir-opt %s --split-input-file --hip-winograd-conv="gate=bogus" 2>&1 | FileCheck %s --check-prefix=BADGATE

// BADGATE: hip-winograd-conv: unknown gate 'bogus' (expected rocmlir or none)

// ROCMLIR-LABEL: func.func @resize_input
// ROCMLIR-NOT: hip.winograd_conv
// ROCMLIR: hip.conv
// DEFAULT-LABEL: func.func @resize_input
// DEFAULT-NOT: hip.conv
// DEFAULT: hip.winograd_conv(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<1x48x32x32xf16>, tensor<48x48x3x3xf16>, tensor<48xf16>) outs(%{{.*}} : tensor<1x48x32x32xf16>)
// NONE-LABEL: func.func @resize_input
// NONE-NOT: hip.winograd_conv
// NONE: hip.conv
func.func @resize_input(%ctx: !hip.context, %x: tensor<1x48x16x16xf16>)
    -> tensor<1x48x32x32xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<48x48x3x3xf16>} : tensor<48x48x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<48xf16>} : tensor<48xf16>
  %ir = tensor.empty() : tensor<1x48x32x32xf16>
  %r = hip.resize(%ctx) ins(%x : tensor<1x48x16x16xf16>)
      outs(%ir : tensor<1x48x32x32xf16>)
      {mode = 0 : i64, coord_transform = 0 : i64, nearest_mode = 0 : i64}
      : tensor<1x48x32x32xf16>
  %i0 = tensor.empty() : tensor<1x48x32x32xf16>
  %c = hip.conv(%ctx) ins(%r, %w, %b : tensor<1x48x32x32xf16>,
      tensor<48x48x3x3xf16>, tensor<48xf16>) outs(%i0 : tensor<1x48x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x48x32x32xf16>
  return %c : tensor<1x48x32x32xf16>
}

// -----

// Without assign-configs the op leaves the pass with no configuration
// (waves 0, not printed); with it, the shape rule's 4,1,0.
// ROCMLIR-LABEL: func.func @configs
// ROCMLIR: hip.winograd_conv
// ROCMLIR-NOT: waves =
// ROCMLIR: return
// DEFAULT-LABEL: func.func @configs
// DEFAULT: hip.winograd_conv
// DEFAULT-DAG: fold_at_end = true
// DEFAULT-DAG: input_guard_bytes = 16 : i64
// DEFAULT-DAG: shape_class = true
// DEFAULT-DAG: waves = 4 : i64
// DEFAULT: return
// NONE-LABEL: func.func @configs
// NONE: hip.winograd_conv
// NONE-DAG: waves = 4 : i64
// NONE: return
func.func @configs(%ctx: !hip.context, %x: tensor<1x48x32x32xf16>)
    -> tensor<1x48x32x32xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<48x48x3x3xf16>} : tensor<48x48x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<48xf16>} : tensor<48xf16>
  %i0 = tensor.empty() : tensor<1x48x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x48x32x32xf16>,
      tensor<48x48x3x3xf16>, tensor<48xf16>) outs(%i0 : tensor<1x48x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x48x32x32xf16>
  return %c : tensor<1x48x32x32xf16>
}

// -----

// Both channel counts >= 511 at a side of at most 32: rocmlir gates it out,
// gate=none takes it, and N * C * K = 2 * 1280 * 1280 >= 1.5M runs 8 waves.
// ROCMLIR-LABEL: func.func @eight_waves
// ROCMLIR-NOT: hip.winograd_conv
// ROCMLIR: hip.conv
// DEFAULT-LABEL: func.func @eight_waves
// DEFAULT-NOT: hip.winograd_conv
// DEFAULT: hip.conv
// NONE-LABEL: func.func @eight_waves
// NONE-NOT: hip.conv
// NONE: hip.winograd_conv
// NONE-DAG: waves = 8 : i64
// NONE: return
func.func @eight_waves(%ctx: !hip.context, %x: tensor<2x1280x8x8xf16>)
    -> tensor<2x1280x8x8xf16> {
  %w = hip.constant {memory_address = 4096 : i64, size = 29491200 : i64} : tensor<1280x1280x3x3xf16>
  %b = hip.constant {value = dense<0.0> : tensor<1280xf16>} : tensor<1280xf16>
  %i0 = tensor.empty() : tensor<2x1280x8x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<2x1280x8x8xf16>,
      tensor<1280x1280x3x3xf16>, tensor<1280xf16>) outs(%i0 : tensor<2x1280x8x8xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<2x1280x8x8xf16>
  return %c : tensor<2x1280x8x8xf16>
}

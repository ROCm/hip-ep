// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify the hip-winograd-conv options the default (non-rocMLIR) flow uses:
// resize-input (a conv that reads a hip.resize is rewritten), assign-configs
// (the pass picks each op's configuration), gate=default (fitted to the
// default flow's conv kernels), gate=none (every eligible conv), and the
// error for an unknown gate. The rocMLIR flow's behavior (no options) is
// unchanged.
//
// Test cases:
// 1. resize_input - a conv reading a hip.resize stays a hip.conv unless
//    resize-input is set
// 2. configs      - assign-configs writes the 4,1,0 configuration, the shape
//    class and the input guard
// 3. eight_waves  - 1280 -> 1280 channels at 8x8 is gated out by rocmlir;
//    gate=default and gate=none rewrite it, and N * C * K >= 1.5M picks 8 waves
// 4. vae_512_256  - 512 -> 512 channels at 256x256: every gate but none keeps
//    the hip.conv
// 5. vae_512_128  - 512 -> 512 channels at 128x128: gate=default rewrites it,
//    rocmlir does not
// 6. mixed8       - both batch-2 exceptions stay on hip.conv; a different
//    batch or width still runs Winograd, as under gate=default
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv | FileCheck %s --check-prefix=ROCMLIR
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="resize-input=true assign-configs=true" | FileCheck %s --check-prefix=DEFAULT
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="gate=default" | FileCheck %s --check-prefix=DEFGATE
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="gate=mixed8 resize-input=true assign-configs=true" | FileCheck %s --check-prefix=MIXED
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="gate=none assign-configs=true" | FileCheck %s --check-prefix=NONE
// RUN: not hip-mlir-opt %s --split-input-file --hip-winograd-conv="gate=bogus" 2>&1 | FileCheck %s --check-prefix=BADGATE

// BADGATE: hip-winograd-conv: unknown gate 'bogus' (expected rocmlir, default, mixed8 or none)

// ROCMLIR-LABEL: func.func @resize_input
// ROCMLIR-NOT: hip.winograd_conv
// ROCMLIR: hip.conv
// DEFAULT-LABEL: func.func @resize_input
// DEFAULT-NOT: hip.conv
// DEFAULT: hip.winograd_conv(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<1x48x32x32xf16>, tensor<48x48x3x3xf16>, tensor<48xf16>) outs(%{{.*}} : tensor<1x48x32x32xf16>)
// DEFGATE-LABEL: func.func @resize_input
// DEFGATE-NOT: hip.winograd_conv
// DEFGATE: hip.conv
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
// DEFGATE-LABEL: func.func @configs
// DEFGATE: hip.winograd_conv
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

// Both channel counts >= 511 at a side of at most 32: rocmlir gates it out;
// the default flow's gate and gate=none take it, and
// N * C * K = 2 * 1280 * 1280 >= 1.5M runs 8 waves.
// ROCMLIR-LABEL: func.func @eight_waves
// ROCMLIR-NOT: hip.winograd_conv
// ROCMLIR: hip.conv
// DEFAULT-LABEL: func.func @eight_waves
// DEFAULT-NOT: hip.winograd_conv
// DEFAULT: hip.conv
// DEFGATE-LABEL: func.func @eight_waves
// DEFGATE-NOT: hip.conv
// DEFGATE: hip.winograd_conv
// MIXED-LABEL: func.func @eight_waves
// MIXED-NOT: hip.winograd_conv
// MIXED: hip.conv(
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

// -----

// The VAE decoders' 512-channel convs at 256x256: the default flow's gate
// leaves them to its conv kernels, and isProfitable rejects them too.
// ROCMLIR-LABEL: func.func @vae_512_256
// ROCMLIR-NOT: hip.winograd_conv
// ROCMLIR: hip.conv
// DEFAULT-LABEL: func.func @vae_512_256
// DEFAULT-NOT: hip.winograd_conv
// DEFAULT: hip.conv
// DEFGATE-LABEL: func.func @vae_512_256
// DEFGATE-NOT: hip.winograd_conv
// DEFGATE: hip.conv
// MIXED-LABEL: func.func @vae_512_256
// MIXED-NOT: hip.winograd_conv
// MIXED: hip.conv(
// NONE-LABEL: func.func @vae_512_256
// NONE-NOT: hip.conv
// NONE: hip.winograd_conv
func.func @vae_512_256(%ctx: !hip.context, %x: tensor<1x512x256x256xf16>)
    -> tensor<1x512x256x256xf16> {
  %w = hip.constant {memory_address = 4096 : i64, size = 4718592 : i64} : tensor<512x512x3x3xf16>
  %b = hip.constant {value = dense<0.0> : tensor<512xf16>} : tensor<512xf16>
  %i0 = tensor.empty() : tensor<1x512x256x256xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x512x256x256xf16>,
      tensor<512x512x3x3xf16>, tensor<512xf16>) outs(%i0 : tensor<1x512x256x256xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x512x256x256xf16>
  return %c : tensor<1x512x256x256xf16>
}

// -----

// The same convs at 128x128: the default flow's gate takes them; isProfitable
// (outC outside 288-384 at a side above 32) does not.
// ROCMLIR-LABEL: func.func @vae_512_128
// ROCMLIR-NOT: hip.winograd_conv
// ROCMLIR: hip.conv
// DEFGATE-LABEL: func.func @vae_512_128
// DEFGATE-NOT: hip.conv
// DEFGATE: hip.winograd_conv
// MIXED-LABEL: func.func @vae_512_128
// MIXED: hip.winograd_conv(
// NONE-LABEL: func.func @vae_512_128
// NONE-NOT: hip.conv
// NONE: hip.winograd_conv
func.func @vae_512_128(%ctx: !hip.context, %x: tensor<1x512x128x128xf16>)
    -> tensor<1x512x128x128xf16> {
  %w = hip.constant {memory_address = 4096 : i64, size = 4718592 : i64} : tensor<512x512x3x3xf16>
  %b = hip.constant {value = dense<0.0> : tensor<512xf16>} : tensor<512xf16>
  %i0 = tensor.empty() : tensor<1x512x128x128xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x512x128x128xf16>,
      tensor<512x512x3x3xf16>, tensor<512xf16>) outs(%i0 : tensor<1x512x128x128xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x512x128x128xf16>
  return %c : tensor<1x512x128x128xf16>
}

// -----

// DEFGATE-LABEL: func.func @mixed8
// DEFGATE-COUNT-3: hip.winograd_conv(
// MIXED-LABEL: func.func @mixed8
// MIXED: hip.conv(
// MIXED-SAME: tensor<2x2560x8x8xf16>
// MIXED: hip.winograd_conv(
// MIXED-SAME: tensor<1x2560x8x8xf16>
// MIXED: hip.winograd_conv(
// MIXED-SAME: tensor<2x2560x8x16xf16>
func.func @mixed8(%ctx: !hip.context, %x: tensor<2x2560x8x8xf16>,
                  %single: tensor<1x2560x8x8xf16>, %wide: tensor<2x2560x8x16xf16>)
    -> (tensor<2x1280x8x8xf16>, tensor<1x1280x8x8xf16>, tensor<2x1280x8x16xf16>) {
  %w = hip.constant {memory_address = 4096 : i64, size = 58982400 : i64} : tensor<1280x2560x3x3xf16>
  %i0 = tensor.empty() : tensor<2x1280x8x8xf16>
  %c0 = hip.conv(%ctx) ins(%x, %w : tensor<2x2560x8x8xf16>,
      tensor<1280x2560x3x3xf16>) outs(%i0 : tensor<2x1280x8x8xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<2x1280x8x8xf16>
  %i1 = tensor.empty() : tensor<1x1280x8x8xf16>
  %c1 = hip.conv(%ctx) ins(%single, %w : tensor<1x2560x8x8xf16>,
      tensor<1280x2560x3x3xf16>) outs(%i1 : tensor<1x1280x8x8xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x1280x8x8xf16>
  %i2 = tensor.empty() : tensor<2x1280x8x16xf16>
  %c2 = hip.conv(%ctx) ins(%wide, %w : tensor<2x2560x8x16xf16>,
      tensor<1280x2560x3x3xf16>) outs(%i2 : tensor<2x1280x8x16xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<2x1280x8x16xf16>
  return %c0, %c1, %c2 : tensor<2x1280x8x8xf16>, tensor<1x1280x8x8xf16>, tensor<2x1280x8x16xf16>
}

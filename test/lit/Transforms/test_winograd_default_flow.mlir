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
// 3. few_tiles    - 1280 -> 1280 channels at 8x8 (32 output tiles) is gated
//    out by rocmlir and by gate=default; gate=none rewrites it
// 4. vae_512_256  - 512 -> 512 channels at 256x256: gate=default and
//    gate=none rewrite it, rocmlir does not
// 5. vae_512_128  - 512 -> 512 channels at 128x128: gate=default rewrites it,
//    rocmlir does not
// 6. tiles_128    - 1280 -> 1280 channels at 16x16 (128 tiles): gate=default
//    rewrites it, and N * C * K >= 1.5M picks 8 waves
// 7. tiles_127    - the same channels at 254x2 (127 tiles): gate=default
//    keeps the hip.conv
// 8. channels_1023 / channels_1024 / channels_1280_512 - the channel bound
//    at 8x8 (16 tiles): gate=default keeps the conv only when both channel
//    counts are at least 1024
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv | FileCheck %s --check-prefix=ROCMLIR
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="resize-input=true assign-configs=true" | FileCheck %s --check-prefix=DEFAULT
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="gate=default" | FileCheck %s --check-prefix=DEFGATE
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="gate=none assign-configs=true" | FileCheck %s --check-prefix=NONE
// RUN: not hip-mlir-opt %s --split-input-file --hip-winograd-conv="gate=bogus" 2>&1 | FileCheck %s --check-prefix=BADGATE

// BADGATE: hip-winograd-conv: unknown gate 'bogus' (expected rocmlir, default or none)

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

// Both channel counts >= 511 at a side of at most 32: rocmlir gates it out.
// Both channel counts >= 1024 over 2 * 4 * 4 = 32 output tiles: the default
// flow's gate keeps it too. gate=none takes it; N * C * K = 2 * 1280 * 1280
// >= 1.5M, so it runs 8 waves.
// ROCMLIR-LABEL: func.func @few_tiles
// ROCMLIR-NOT: hip.winograd_conv
// ROCMLIR: hip.conv
// DEFAULT-LABEL: func.func @few_tiles
// DEFAULT-NOT: hip.winograd_conv
// DEFAULT: hip.conv
// DEFGATE-LABEL: func.func @few_tiles
// DEFGATE-NOT: hip.winograd_conv
// DEFGATE: hip.conv
// NONE-LABEL: func.func @few_tiles
// NONE-NOT: hip.conv
// NONE: hip.winograd_conv
// NONE-DAG: waves = 8 : i64
// NONE: return
func.func @few_tiles(%ctx: !hip.context, %x: tensor<2x1280x8x8xf16>)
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
// takes them; isProfitable rejects them.
// ROCMLIR-LABEL: func.func @vae_512_256
// ROCMLIR-NOT: hip.winograd_conv
// ROCMLIR: hip.conv
// DEFAULT-LABEL: func.func @vae_512_256
// DEFAULT-NOT: hip.winograd_conv
// DEFAULT: hip.conv
// DEFGATE-LABEL: func.func @vae_512_256
// DEFGATE-NOT: hip.conv
// DEFGATE: hip.winograd_conv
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

// The same channels at 16x16: 2 * 8 * 8 = 128 output tiles, enough for the
// default flow's gate; N * C * K >= 1.5M, so it runs 8 waves.
// DEFGATE-LABEL: func.func @tiles_128
// DEFGATE-NOT: hip.conv
// DEFGATE: hip.winograd_conv
// NONE-LABEL: func.func @tiles_128
// NONE-NOT: hip.conv
// NONE: hip.winograd_conv
// NONE-DAG: waves = 8 : i64
// NONE: return
func.func @tiles_128(%ctx: !hip.context, %x: tensor<2x1280x16x16xf16>)
    -> tensor<2x1280x16x16xf16> {
  %w = hip.constant {memory_address = 4096 : i64, size = 29491200 : i64} : tensor<1280x1280x3x3xf16>
  %b = hip.constant {value = dense<0.0> : tensor<1280xf16>} : tensor<1280xf16>
  %i0 = tensor.empty() : tensor<2x1280x16x16xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<2x1280x16x16xf16>,
      tensor<1280x1280x3x3xf16>, tensor<1280xf16>) outs(%i0 : tensor<2x1280x16x16xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<2x1280x16x16xf16>
  return %c : tensor<2x1280x16x16xf16>
}

// -----

// One tile short: 127 * 1 = 127 output tiles at 254x2. The default flow's
// gate keeps it on hip.conv.
// DEFGATE-LABEL: func.func @tiles_127
// DEFGATE-NOT: hip.winograd_conv
// DEFGATE: hip.conv
func.func @tiles_127(%ctx: !hip.context, %x: tensor<1x1280x254x2xf16>)
    -> tensor<1x1280x254x2xf16> {
  %w = hip.constant {memory_address = 4096 : i64, size = 29491200 : i64} : tensor<1280x1280x3x3xf16>
  %b = hip.constant {value = dense<0.0> : tensor<1280xf16>} : tensor<1280xf16>
  %i0 = tensor.empty() : tensor<1x1280x254x2xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x1280x254x2xf16>,
      tensor<1280x1280x3x3xf16>, tensor<1280xf16>) outs(%i0 : tensor<1x1280x254x2xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x1280x254x2xf16>
  return %c : tensor<1x1280x254x2xf16>
}

// -----

// 1023 -> 1280 channels at 8x8 (16 tiles): one channel count is under 1024,
// so the default flow's gate rewrites it.
// DEFGATE-LABEL: func.func @channels_1023
// DEFGATE-NOT: hip.conv
// DEFGATE: hip.winograd_conv
func.func @channels_1023(%ctx: !hip.context, %x: tensor<1x1023x8x8xf16>)
    -> tensor<1x1280x8x8xf16> {
  %w = hip.constant {memory_address = 4096 : i64, size = 23569920 : i64} : tensor<1280x1023x3x3xf16>
  %b = hip.constant {value = dense<0.0> : tensor<1280xf16>} : tensor<1280xf16>
  %i0 = tensor.empty() : tensor<1x1280x8x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x1023x8x8xf16>,
      tensor<1280x1023x3x3xf16>, tensor<1280xf16>) outs(%i0 : tensor<1x1280x8x8xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x1280x8x8xf16>
  return %c : tensor<1x1280x8x8xf16>
}

// -----

// 1024 -> 1024 channels at 8x8 (16 tiles): both channel counts are at least
// 1024, so the default flow's gate keeps the hip.conv.
// DEFGATE-LABEL: func.func @channels_1024
// DEFGATE-NOT: hip.winograd_conv
// DEFGATE: hip.conv
func.func @channels_1024(%ctx: !hip.context, %x: tensor<1x1024x8x8xf16>)
    -> tensor<1x1024x8x8xf16> {
  %w = hip.constant {memory_address = 4096 : i64, size = 18874368 : i64} : tensor<1024x1024x3x3xf16>
  %b = hip.constant {value = dense<0.0> : tensor<1024xf16>} : tensor<1024xf16>
  %i0 = tensor.empty() : tensor<1x1024x8x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x1024x8x8xf16>,
      tensor<1024x1024x3x3xf16>, tensor<1024xf16>) outs(%i0 : tensor<1x1024x8x8xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x1024x8x8xf16>
  return %c : tensor<1x1024x8x8xf16>
}

// -----

// 1280 -> 512 channels at 8x8 (16 tiles): the output channel count is under
// 1024, so the default flow's gate rewrites it.
// DEFGATE-LABEL: func.func @channels_1280_512
// DEFGATE-NOT: hip.conv
// DEFGATE: hip.winograd_conv
func.func @channels_1280_512(%ctx: !hip.context, %x: tensor<1x1280x8x8xf16>)
    -> tensor<1x512x8x8xf16> {
  %w = hip.constant {memory_address = 4096 : i64, size = 11796480 : i64} : tensor<512x1280x3x3xf16>
  %b = hip.constant {value = dense<0.0> : tensor<512xf16>} : tensor<512xf16>
  %i0 = tensor.empty() : tensor<1x512x8x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x1280x8x8xf16>,
      tensor<512x1280x3x3xf16>, tensor<512xf16>) outs(%i0 : tensor<1x512x8x8xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x512x8x8xf16>
  return %c : tensor<1x512x8x8xf16>
}

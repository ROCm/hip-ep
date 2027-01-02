// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// Resize is materialized in the default flow. Its consumer receives a
// configuration and guard before bufferization, with either gate.
// RUN: hip-mlir-opt %s --split-input-file --hip-default-winograd-conv | FileCheck %s --check-prefix=DEFGATE
// RUN: hip-mlir-opt %s --split-input-file --hip-default-winograd-conv="gate=none" | FileCheck %s --check-prefix=NONE
// RUN: not hip-mlir-opt %s --split-input-file --hip-default-winograd-conv="gate=rocmlir" 2>&1 | FileCheck %s --check-prefix=BADGATE
// BADGATE: hip-default-winograd-conv: unknown gate 'rocmlir' (expected default or none)

// DEFGATE-LABEL: func.func @resize_input
// DEFGATE: %[[R:.*]] = hip.resize
// DEFGATE: hip.winograd_conv(%{{.*}}) ins(%[[R]],
// NONE-LABEL: func.func @resize_input
// NONE: hip.winograd_conv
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

// DEFGATE-LABEL: func.func @configs
// DEFGATE: hip.winograd_conv
// DEFGATE-DAG: fold_at_end = true
// DEFGATE-DAG: input_guard_bytes = 16 : i64
// DEFGATE-DAG: shape_class = true
// DEFGATE-DAG: waves = 4 : i64
// DEFGATE: return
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

// Both channel counts >= 1024 over 2 * 4 * 4 = 32 output tiles: the default
// flow's gate keeps it. gate=none takes it; N * C * K = 2 * 1280 * 1280
// >= 1.5M, so it runs 8 waves.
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

// At the same batch and spatial size, only the 2560 -> 1280 convolution
// stays direct. Bypassing profitability still configures the input guard.
// DEFGATE-LABEL: func.func @channels_16x16
// DEFGATE: hip.conv(
// DEFGATE-SAME: tensor<2x2560x16x16xf16>
// DEFGATE: hip.winograd_conv(
// DEFGATE-SAME: tensor<2x1920x16x16xf16>
// DEFGATE: return
// NONE-LABEL: func.func @channels_16x16
// NONE: hip.winograd_conv(
// NONE-SAME: input_guard_bytes = 16 : i64
// NONE: hip.winograd_conv(
// NONE: return
func.func @channels_16x16(%ctx: !hip.context, %x: tensor<2x2560x16x16xf16>,
                          %y: tensor<2x1920x16x16xf16>)
    -> (tensor<2x1280x16x16xf16>, tensor<2x1280x16x16xf16>) {
  %wx = hip.constant {memory_address = 4096 : i64, size = 58982400 : i64} : tensor<1280x2560x3x3xf16>
  %wy = hip.constant {memory_address = 58986496 : i64, size = 44236800 : i64} : tensor<1280x1920x3x3xf16>
  %i = tensor.empty() : tensor<2x1280x16x16xf16>
  %a = hip.conv(%ctx) ins(%x, %wx : tensor<2x2560x16x16xf16>,
      tensor<1280x2560x3x3xf16>) outs(%i : tensor<2x1280x16x16xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<2x1280x16x16xf16>
  %b = hip.conv(%ctx) ins(%y, %wy : tensor<2x1920x16x16xf16>,
      tensor<1280x1920x3x3xf16>) outs(%i : tensor<2x1280x16x16xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<2x1280x16x16xf16>
  return %a, %b : tensor<2x1280x16x16xf16>, tensor<2x1280x16x16xf16>
}

// -----

// DEFGATE-LABEL: func.func @channels_32x32
// DEFGATE: hip.conv(
// DEFGATE-SAME: tensor<2x2560x32x32xf16>
// DEFGATE: hip.winograd_conv(
// DEFGATE-SAME: tensor<2x1920x32x32xf16>
// DEFGATE: return
// NONE-LABEL: func.func @channels_32x32
// NONE: hip.winograd_conv(
// NONE-SAME: input_guard_bytes = 16 : i64
// NONE: hip.winograd_conv(
// NONE: return
func.func @channels_32x32(%ctx: !hip.context, %x: tensor<2x2560x32x32xf16>,
                          %y: tensor<2x1920x32x32xf16>)
    -> (tensor<2x1280x32x32xf16>, tensor<2x1280x32x32xf16>) {
  %wx = hip.constant {memory_address = 4096 : i64, size = 58982400 : i64} : tensor<1280x2560x3x3xf16>
  %wy = hip.constant {memory_address = 58986496 : i64, size = 44236800 : i64} : tensor<1280x1920x3x3xf16>
  %i = tensor.empty() : tensor<2x1280x32x32xf16>
  %a = hip.conv(%ctx) ins(%x, %wx : tensor<2x2560x32x32xf16>,
      tensor<1280x2560x3x3xf16>) outs(%i : tensor<2x1280x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<2x1280x32x32xf16>
  %b = hip.conv(%ctx) ins(%y, %wy : tensor<2x1920x32x32xf16>,
      tensor<1280x1920x3x3xf16>) outs(%i : tensor<2x1280x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<2x1280x32x32xf16>
  return %a, %b : tensor<2x1280x32x32xf16>, tensor<2x1280x32x32xf16>
}

// -----

// Same pixel and tile counts as 16x16, or the same 32x32 with another batch.
// DEFGATE-LABEL: func.func @other_spatial_or_batch
// DEFGATE-COUNT-2: hip.winograd_conv(
// DEFGATE: return
// NONE-LABEL: func.func @other_spatial_or_batch
// NONE-COUNT-2: hip.winograd_conv(
// NONE: return
func.func @other_spatial_or_batch(%ctx: !hip.context, %x: tensor<2x2560x8x32xf16>,
                                  %y: tensor<1x2560x32x32xf16>)
    -> (tensor<2x1280x8x32xf16>, tensor<1x1280x32x32xf16>) {
  %w = hip.constant {memory_address = 4096 : i64, size = 58982400 : i64} : tensor<1280x2560x3x3xf16>
  %i = tensor.empty() : tensor<2x1280x8x32xf16>
  %a = hip.conv(%ctx) ins(%x, %w : tensor<2x2560x8x32xf16>,
      tensor<1280x2560x3x3xf16>) outs(%i : tensor<2x1280x8x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<2x1280x8x32xf16>
  %j = tensor.empty() : tensor<1x1280x32x32xf16>
  %b = hip.conv(%ctx) ins(%y, %w : tensor<1x2560x32x32xf16>,
      tensor<1280x2560x3x3xf16>) outs(%j : tensor<1x1280x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x1280x32x32xf16>
  return %a, %b : tensor<2x1280x8x32xf16>, tensor<1x1280x32x32xf16>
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

// NONE-LABEL: func.func @slice_input
// NONE-NOT: hip.winograd_conv
// NONE: hip.conv(
func.func @slice_input(%ctx: !hip.context, %x: tensor<1x32x8x8xf16>)
    -> tensor<1x16x8x8xf16> {
  %s = tensor.extract_slice %x[0, 8, 0, 0] [1, 16, 8, 8] [1, 1, 1, 1] : tensor<1x32x8x8xf16> to tensor<1x16x8x8xf16>
  %w = hip.constant {value = dense<0.5> : tensor<16x16x3x3xf16>} : tensor<16x16x3x3xf16>
  %i = tensor.empty() : tensor<1x16x8x8xf16>
  %c = hip.conv(%ctx) ins(%s, %w : tensor<1x16x8x8xf16>,
      tensor<16x16x3x3xf16>) outs(%i : tensor<1x16x8x8xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x8x8xf16>
  return %c : tensor<1x16x8x8xf16>
}

// -----

// NONE-LABEL: func.func @grouped
// NONE-NOT: hip.winograd_conv
// NONE: hip.conv(
func.func @grouped(%ctx: !hip.context, %x: tensor<1x32x8x8xf16>)
    -> tensor<1x16x8x8xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<16x16x3x3xf16>} : tensor<16x16x3x3xf16>
  %i = tensor.empty() : tensor<1x16x8x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x32x8x8xf16>,
      tensor<16x16x3x3xf16>) outs(%i : tensor<1x16x8x8xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 2 : i64} : tensor<1x16x8x8xf16>
  return %c : tensor<1x16x8x8xf16>
}

// -----

// DEFGATE-LABEL: func.func @empty_batch
// DEFGATE-NOT: hip.winograd_conv
// DEFGATE: hip.conv(
// NONE-LABEL: func.func @empty_batch
// NONE-NOT: hip.winograd_conv
// NONE: hip.conv(
func.func @empty_batch(%ctx: !hip.context, %x: tensor<0x16x8x8xf16>)
    -> tensor<0x16x8x8xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<16x16x3x3xf16>} : tensor<16x16x3x3xf16>
  %i = tensor.empty() : tensor<0x16x8x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<0x16x8x8xf16>,
      tensor<16x16x3x3xf16>) outs(%i : tensor<0x16x8x8xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<0x16x8x8xf16>
  return %c : tensor<0x16x8x8xf16>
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

// -----

// The linear T store exceeds 2 GiB even though its element count fits.
// Disabling the profitability gate must not bypass the descriptor limit.
// DEFGATE-LABEL: func.func @oversized_filter
// DEFGATE-NOT: hip.winograd_conv
// DEFGATE: hip.conv(
// NONE-LABEL: func.func @oversized_filter
// NONE-NOT: hip.winograd_conv
// NONE: hip.conv(
func.func @oversized_filter(%ctx: !hip.context, %x: tensor<1x16x8x8xf16>)
    -> tensor<1x5592408x8x8xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<5592408x16x3x3xf16>} : tensor<5592408x16x3x3xf16>
  %b = hip.constant {value = dense<0.0> : tensor<5592408xf16>} : tensor<5592408xf16>
  %i0 = tensor.empty() : tensor<1x5592408x8x8xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x16x8x8xf16>,
      tensor<5592408x16x3x3xf16>, tensor<5592408xf16>) outs(%i0 : tensor<1x5592408x8x8xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x5592408x8x8xf16>
  return %c : tensor<1x5592408x8x8xf16>
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify hip-winograd-conv rewrites an eligible fp16 3x3 conv, with the
// activation that alone consumes it, into hip.winograd_conv, and leaves every
// conv that the kernel cannot run, or that the gate rejects, alone.
//
// Test cases:
// 1. leaky_relu     - conv + LeakyRelu become one op with the activation
// 2. relu           - conv + max(x, 0) become one op with "relu"
// 3. bias_only      - a conv with no activation user keeps "none"
// 4. memory_filter  - a memory-address filter is a constant too
// 5. two_users      - the activation is not folded when the conv has 2 users
// 6. stride2        - stride 2 is not eligible
// 7. f32            - f32 is not eligible
// 8. big_small      - 512 -> 512 channels at 16x16 is gated out
// 9. view_input     - a conv that reads a transpose is left to rocMLIR
// 10. computed_filter - a filter that is not a constant is not eligible
// 11. nested_region - a conv inside scf.if is not eligible (its input could
//     not be pooled for the kernel's guard bytes)
// 12. odd_channels  - an odd input channel count runs as Winograd too
// 13. computed_coords - a conv whose result becomes a grid_sample grid and,
//     through Floor and a cast, gather indices runs as Winograd too
// 14. channel_slice - a conv that reads a channel slice of one image reads it
//     in place and runs as Winograd
// 15. channel_slice_batch - with two images the slice has a gap: rocMLIR
// 16. channel_slice_of_view - a slice of a transpose would be stored: rocMLIR
// 17. row_slice - a slice along H is not contiguous: rocMLIR
// 18. channel_slice_unaligned - a slice that starts off a 16-byte boundary
//     would be copied: rocMLIR
// 19. channel_slice_gate - the gate decides for a slice too: 512 -> 512
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv | FileCheck %s

// CHECK-LABEL: func.func @leaky_relu
// CHECK-NOT: hip.conv
// CHECK-NOT: hip.leaky_relu
// CHECK: %[[Y:.*]] = hip.winograd_conv(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<1x64x72x84xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%{{.*}} : tensor<1x64x72x84xf16>) {activation = "leaky_relu", alpha = 1.{{0*}}e-01 : f64}
// CHECK: return %[[Y]]
func.func @leaky_relu(%ctx: !hip.context, %x: tensor<1x64x72x84xf16>)
    -> tensor<1x64x72x84xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %i0 = tensor.empty() : tensor<1x64x72x84xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x64x72x84xf16>,
      tensor<64x64x3x3xf16>, tensor<64xf16>) outs(%i0 : tensor<1x64x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf16>
  %i1 = tensor.empty() : tensor<1x64x72x84xf16>
  %y = hip.leaky_relu(%ctx) ins(%c : tensor<1x64x72x84xf16>)
      outs(%i1 : tensor<1x64x72x84xf16>) {alpha = 0.1 : f64} : tensor<1x64x72x84xf16>
  return %y : tensor<1x64x72x84xf16>
}

// -----

// CHECK-LABEL: func.func @relu
// CHECK-NOT: hip.max
// CHECK: hip.winograd_conv(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x32x64x64xf16>, tensor<32x32x3x3xf16>) outs(%{{.*}} : tensor<1x32x64x64xf16>) {activation = "relu"
func.func @relu(%ctx: !hip.context, %x: tensor<1x32x64x64xf16>)
    -> tensor<1x32x64x64xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<32x32x3x3xf16>} : tensor<32x32x3x3xf16>
  %z = hip.constant {value = dense<0.0> : tensor<1xf16>} : tensor<1xf16>
  %i0 = tensor.empty() : tensor<1x32x64x64xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x32x64x64xf16>,
      tensor<32x32x3x3xf16>) outs(%i0 : tensor<1x32x64x64xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x32x64x64xf16>
  %i1 = tensor.empty() : tensor<1x32x64x64xf16>
  %y = hip.max(%ctx) ins(%c, %z : tensor<1x32x64x64xf16>, tensor<1xf16>)
      outs(%i1 : tensor<1x32x64x64xf16>) : tensor<1x32x64x64xf16>
  return %y : tensor<1x32x64x64xf16>
}

// -----

// CHECK-LABEL: func.func @bias_only
// The default activation "none" is not printed.
// CHECK: hip.winograd_conv(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<1x48x32x32xf16>, tensor<48x48x3x3xf16>, tensor<48xf16>)
// CHECK-SAME: outs(%{{.*}} : tensor<1x48x32x32xf16>) : tensor<1x48x32x32xf16>
func.func @bias_only(%ctx: !hip.context, %x: tensor<1x48x32x32xf16>)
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

// An odd input channel count runs as Winograd (the filter store ends with
// slack bytes for the last filter loads).
// CHECK-LABEL: func.func @odd_channels
// CHECK-NOT: hip.conv
// CHECK: hip.winograd_conv(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x51x32x32xf16>, tensor<48x51x3x3xf16>) outs(%{{.*}} : tensor<1x48x32x32xf16>)
func.func @odd_channels(%ctx: !hip.context, %x: tensor<1x51x32x32xf16>)
    -> tensor<1x48x32x32xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<48x51x3x3xf16>} : tensor<48x51x3x3xf16>
  %i0 = tensor.empty() : tensor<1x48x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x51x32x32xf16>,
      tensor<48x51x3x3xf16>) outs(%i0 : tensor<1x48x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x48x32x32xf16>
  return %c : tensor<1x48x32x32xf16>
}

// -----

// CHECK-LABEL: func.func @memory_filter
// CHECK: hip.winograd_conv
func.func @memory_filter(%ctx: !hip.context, %x: tensor<1x48x32x32xf16>)
    -> tensor<1x48x32x32xf16> {
  %w = hip.constant {memory_address = 4096 : i64, size = 41472 : i64} : tensor<48x48x3x3xf16>
  %i0 = tensor.empty() : tensor<1x48x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x48x32x32xf16>,
      tensor<48x48x3x3xf16>) outs(%i0 : tensor<1x48x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x48x32x32xf16>
  return %c : tensor<1x48x32x32xf16>
}

// -----

// The conv result has a second user, so the LeakyRelu stays a separate op.
// CHECK-LABEL: func.func @two_users
// CHECK: %[[C:.*]] = hip.winograd_conv
// CHECK-SAME: outs(%{{.*}} : tensor<1x48x32x32xf16>) : tensor<1x48x32x32xf16>
// CHECK: hip.leaky_relu(%{{.*}}) ins(%[[C]]
func.func @two_users(%ctx: !hip.context, %x: tensor<1x48x32x32xf16>)
    -> (tensor<1x48x32x32xf16>, tensor<1x48x32x32xf16>) {
  %w = hip.constant {value = dense<0.5> : tensor<48x48x3x3xf16>} : tensor<48x48x3x3xf16>
  %i0 = tensor.empty() : tensor<1x48x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x48x32x32xf16>,
      tensor<48x48x3x3xf16>) outs(%i0 : tensor<1x48x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x48x32x32xf16>
  %i1 = tensor.empty() : tensor<1x48x32x32xf16>
  %y = hip.leaky_relu(%ctx) ins(%c : tensor<1x48x32x32xf16>)
      outs(%i1 : tensor<1x48x32x32xf16>) {alpha = 0.1 : f64} : tensor<1x48x32x32xf16>
  return %c, %y : tensor<1x48x32x32xf16>, tensor<1x48x32x32xf16>
}

// -----

// CHECK-LABEL: func.func @stride2
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
func.func @stride2(%ctx: !hip.context, %x: tensor<1x48x32x32xf16>)
    -> tensor<1x48x16x16xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<48x48x3x3xf16>} : tensor<48x48x3x3xf16>
  %i0 = tensor.empty() : tensor<1x48x16x16xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x48x32x32xf16>,
      tensor<48x48x3x3xf16>) outs(%i0 : tensor<1x48x16x16xf16>)
      {kernel_shape = [3, 3], strides = [2, 2], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x48x16x16xf16>
  return %c : tensor<1x48x16x16xf16>
}

// -----

// CHECK-LABEL: func.func @f32
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
func.func @f32(%ctx: !hip.context, %x: tensor<1x48x32x32xf32>)
    -> tensor<1x48x32x32xf32> {
  %w = hip.constant {value = dense<0.5> : tensor<48x48x3x3xf32>} : tensor<48x48x3x3xf32>
  %i0 = tensor.empty() : tensor<1x48x32x32xf32>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x48x32x32xf32>,
      tensor<48x48x3x3xf32>) outs(%i0 : tensor<1x48x32x32xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x48x32x32xf32>
  return %c : tensor<1x48x32x32xf32>
}

// -----

// Both channel counts >= 511 at a side of at most 32: the tuned rocMLIR conv
// is faster.
// CHECK-LABEL: func.func @big_small
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
func.func @big_small(%ctx: !hip.context, %x: tensor<1x512x16x16xf16>)
    -> tensor<1x512x16x16xf16> {
  %w = hip.constant {memory_address = 4096 : i64, size = 4718592 : i64} : tensor<512x512x3x3xf16>
  %i0 = tensor.empty() : tensor<1x512x16x16xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x512x16x16xf16>,
      tensor<512x512x3x3xf16>) outs(%i0 : tensor<1x512x16x16xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x512x16x16xf16>
  return %c : tensor<1x512x16x16xf16>
}

// -----

// CHECK-LABEL: func.func @view_input
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
func.func @view_input(%ctx: !hip.context, %x: tensor<1x32x32x48xf16>)
    -> tensor<1x48x32x32xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<48x48x3x3xf16>} : tensor<48x48x3x3xf16>
  %it = tensor.empty() : tensor<1x48x32x32xf16>
  %t = hip.transpose(%ctx) ins(%x : tensor<1x32x32x48xf16>)
      outs(%it : tensor<1x48x32x32xf16>) {perm = [0, 3, 1, 2]} : tensor<1x48x32x32xf16>
  %i0 = tensor.empty() : tensor<1x48x32x32xf16>
  %c = hip.conv(%ctx) ins(%t, %w : tensor<1x48x32x32xf16>,
      tensor<48x48x3x3xf16>) outs(%i0 : tensor<1x48x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x48x32x32xf16>
  return %c : tensor<1x48x32x32xf16>
}

// -----

// CHECK-LABEL: func.func @computed_filter
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
func.func @computed_filter(%ctx: !hip.context, %x: tensor<1x48x32x32xf16>,
                           %w: tensor<48x48x3x3xf16>) -> tensor<1x48x32x32xf16> {
  %i0 = tensor.empty() : tensor<1x48x32x32xf16>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x48x32x32xf16>,
      tensor<48x48x3x3xf16>) outs(%i0 : tensor<1x48x32x32xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x48x32x32xf16>
  return %c : tensor<1x48x32x32xf16>
}

// -----

// CHECK-LABEL: func.func @nested_region
// CHECK-NOT: hip.winograd_conv
// CHECK: scf.if
// CHECK: hip.conv
func.func @nested_region(%ctx: !hip.context, %cond: i1,
                         %x: tensor<1x48x32x32xf16>) -> tensor<1x48x32x32xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<48x48x3x3xf16>} : tensor<48x48x3x3xf16>
  %r = scf.if %cond -> (tensor<1x48x32x32xf16>) {
    %i0 = tensor.empty() : tensor<1x48x32x32xf16>
    %c = hip.conv(%ctx) ins(%x, %w : tensor<1x48x32x32xf16>,
        tensor<48x48x3x3xf16>) outs(%i0 : tensor<1x48x32x32xf16>)
        {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
         dilations = [1, 1], group = 1 : i64} : tensor<1x48x32x32xf16>
    scf.yield %c : tensor<1x48x32x32xf16>
  } else {
    scf.yield %x : tensor<1x48x32x32xf16>
  }
  return %r : tensor<1x48x32x32xf16>
}

// -----

// CHECK-LABEL: func.func @computed_coords
// CHECK-NOT: hip.conv
// CHECK: %[[OFF:.*]] = hip.winograd_conv
// CHECK: hip.transpose(%{{.*}}) ins(%[[OFF]]
// CHECK: hip.grid_sample
// CHECK: hip.floor(%{{.*}}) ins(%[[OFF]]
// CHECK: hip.cast
// CHECK: hip.gather
func.func @computed_coords(%ctx: !hip.context, %feat: tensor<1x32x64x64xf16>,
                           %img: tensor<1x32x64x64xf16>, %tab: tensor<4096xf16>)
    -> (tensor<1x32x64x64xf16>, tensor<1x2x64x64xf16>) {
  %wf = hip.constant {value = dense<0.5> : tensor<2x32x3x3xf16>} : tensor<2x32x3x3xf16>
  %i0 = tensor.empty() : tensor<1x2x64x64xf16>
  %off = hip.conv(%ctx) ins(%feat, %wf : tensor<1x32x64x64xf16>,
      tensor<2x32x3x3xf16>) outs(%i0 : tensor<1x2x64x64xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x2x64x64xf16>
  %i1 = tensor.empty() : tensor<1x64x64x2xf16>
  %grid = hip.transpose(%ctx) ins(%off : tensor<1x2x64x64xf16>)
      outs(%i1 : tensor<1x64x64x2xf16>) {perm = [0, 2, 3, 1]} : tensor<1x64x64x2xf16>
  %i2 = tensor.empty() : tensor<1x32x64x64xf16>
  %s = hip.grid_sample(%ctx) ins(%img, %grid : tensor<1x32x64x64xf16>,
      tensor<1x64x64x2xf16>) outs(%i2 : tensor<1x32x64x64xf16>)
      {mode = 1, padding_mode = 0, align_corners = 0} : tensor<1x32x64x64xf16>
  %i3 = tensor.empty() : tensor<1x2x64x64xf16>
  %fl = hip.floor(%ctx) ins(%off : tensor<1x2x64x64xf16>)
      outs(%i3 : tensor<1x2x64x64xf16>) : tensor<1x2x64x64xf16>
  %i4 = tensor.empty() : tensor<1x2x64x64xi64>
  %idx = hip.cast(%ctx) ins(%fl : tensor<1x2x64x64xf16>)
      outs(%i4 : tensor<1x2x64x64xi64>) {to = 7 : i64} : tensor<1x2x64x64xi64>
  %i5 = tensor.empty() : tensor<1x2x64x64xf16>
  %g = hip.gather(%ctx) ins(%tab, %idx : tensor<4096xf16>, tensor<1x2x64x64xi64>)
      outs(%i5 : tensor<1x2x64x64xf16>) {axis = 0 : i64} : tensor<1x2x64x64xf16>
  return %s, %g : tensor<1x32x64x64xf16>, tensor<1x2x64x64xf16>
}

// -----

// Channels 48 to 95 of one image are one contiguous run.
// CHECK-LABEL: func.func @channel_slice(
// CHECK-NOT: hip.conv(
// CHECK: %[[S:.*]] = tensor.extract_slice
// CHECK: hip.winograd_conv(%{{.*}}) ins(%[[S]],
func.func @channel_slice(%ctx: !hip.context, %x: tensor<1x120x64x64xf16>)
    -> tensor<1x48x64x64xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<48x48x3x3xf16>} : tensor<48x48x3x3xf16>
  %s = tensor.extract_slice %x[0, 48, 0, 0] [1, 48, 64, 64] [1, 1, 1, 1]
      : tensor<1x120x64x64xf16> to tensor<1x48x64x64xf16>
  %i0 = tensor.empty() : tensor<1x48x64x64xf16>
  %c = hip.conv(%ctx) ins(%s, %w : tensor<1x48x64x64xf16>,
      tensor<48x48x3x3xf16>) outs(%i0 : tensor<1x48x64x64xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x48x64x64xf16>
  return %c : tensor<1x48x64x64xf16>
}

// -----

// Two images: the slice is two runs.
// CHECK-LABEL: func.func @channel_slice_batch(
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv(
func.func @channel_slice_batch(%ctx: !hip.context, %x: tensor<2x120x64x64xf16>)
    -> tensor<2x48x64x64xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<48x48x3x3xf16>} : tensor<48x48x3x3xf16>
  %s = tensor.extract_slice %x[0, 48, 0, 0] [2, 48, 64, 64] [1, 1, 1, 1]
      : tensor<2x120x64x64xf16> to tensor<2x48x64x64xf16>
  %i0 = tensor.empty() : tensor<2x48x64x64xf16>
  %c = hip.conv(%ctx) ins(%s, %w : tensor<2x48x64x64xf16>,
      tensor<48x48x3x3xf16>) outs(%i0 : tensor<2x48x64x64xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<2x48x64x64xf16>
  return %c : tensor<2x48x64x64xf16>
}

// -----

// rocMLIR reads the transpose and the slice as one view.
// CHECK-LABEL: func.func @channel_slice_of_view(
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv(
func.func @channel_slice_of_view(%ctx: !hip.context, %x: tensor<1x64x64x120xf16>)
    -> tensor<1x48x64x64xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<48x48x3x3xf16>} : tensor<48x48x3x3xf16>
  %it = tensor.empty() : tensor<1x120x64x64xf16>
  %t = hip.transpose(%ctx) ins(%x : tensor<1x64x64x120xf16>)
      outs(%it : tensor<1x120x64x64xf16>) {perm = [0, 3, 1, 2]} : tensor<1x120x64x64xf16>
  %s = tensor.extract_slice %t[0, 48, 0, 0] [1, 48, 64, 64] [1, 1, 1, 1]
      : tensor<1x120x64x64xf16> to tensor<1x48x64x64xf16>
  %i0 = tensor.empty() : tensor<1x48x64x64xf16>
  %c = hip.conv(%ctx) ins(%s, %w : tensor<1x48x64x64xf16>,
      tensor<48x48x3x3xf16>) outs(%i0 : tensor<1x48x64x64xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x48x64x64xf16>
  return %c : tensor<1x48x64x64xf16>
}

// -----

// Rows 64 to 127 of each channel: one run per channel.
// CHECK-LABEL: func.func @row_slice(
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv(
func.func @row_slice(%ctx: !hip.context, %x: tensor<1x48x128x64xf16>)
    -> tensor<1x48x64x64xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<48x48x3x3xf16>} : tensor<48x48x3x3xf16>
  %s = tensor.extract_slice %x[0, 0, 64, 0] [1, 48, 64, 64] [1, 1, 1, 1]
      : tensor<1x48x128x64xf16> to tensor<1x48x64x64xf16>
  %i0 = tensor.empty() : tensor<1x48x64x64xf16>
  %c = hip.conv(%ctx) ins(%s, %w : tensor<1x48x64x64xf16>,
      tensor<48x48x3x3xf16>) outs(%i0 : tensor<1x48x64x64xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x48x64x64xf16>
  return %c : tensor<1x48x64x64xf16>
}

// -----

// Channel 1 of 35x35 f16 images starts at byte 2450.
// CHECK-LABEL: func.func @channel_slice_unaligned(
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv(
func.func @channel_slice_unaligned(%ctx: !hip.context, %x: tensor<1x97x35x35xf16>)
    -> tensor<1x96x35x35xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<96x96x3x3xf16>} : tensor<96x96x3x3xf16>
  %s = tensor.extract_slice %x[0, 1, 0, 0] [1, 96, 35, 35] [1, 1, 1, 1]
      : tensor<1x97x35x35xf16> to tensor<1x96x35x35xf16>
  %i0 = tensor.empty() : tensor<1x96x35x35xf16>
  %c = hip.conv(%ctx) ins(%s, %w : tensor<1x96x35x35xf16>,
      tensor<96x96x3x3xf16>) outs(%i0 : tensor<1x96x35x35xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x96x35x35xf16>
  return %c : tensor<1x96x35x35xf16>
}

// -----

// As big_small, behind a slice.
// CHECK-LABEL: func.func @channel_slice_gate(
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv(
func.func @channel_slice_gate(%ctx: !hip.context, %x: tensor<1x1024x16x16xf16>)
    -> tensor<1x512x16x16xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<512x512x3x3xf16>} : tensor<512x512x3x3xf16>
  %s = tensor.extract_slice %x[0, 512, 0, 0] [1, 512, 16, 16] [1, 1, 1, 1]
      : tensor<1x1024x16x16xf16> to tensor<1x512x16x16xf16>
  %i0 = tensor.empty() : tensor<1x512x16x16xf16>
  %c = hip.conv(%ctx) ins(%s, %w : tensor<1x512x16x16xf16>,
      tensor<512x512x3x3xf16>) outs(%i0 : tensor<1x512x16x16xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x512x16x16xf16>
  return %c : tensor<1x512x16x16xf16>
}

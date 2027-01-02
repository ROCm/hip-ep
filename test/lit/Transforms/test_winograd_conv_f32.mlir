// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// hip-winograd-conv with f32: which fp32 convs become hip.winograd_conv, by the
// fp32 gate of the parameter set, the shapes the kernel takes and the tail of
// the conv. Without the option, and with a set that has no fp32 gate, every fp32
// conv stays.
//
// Test cases:
// 1. leaky      - the activation is fused; the op has no configuration
// 2. residual   - relu, scale and add are fused; no bias needed, any K
// 3. sigmoid    - rocMLIR would fuse the tail, the kernel cannot: direct
// 4. steep      - the same for a LeakyRelu slope above 1
// 5. shared     - a result with two readers: no tail to lose
// 6. few_channels, batch, odd, channels - outside the gate or the kernel
// 7. padding    - 40 filters pad to 64 K rows: more than the set allows
// 8. linear     - a linear resize stores its result: no view when the pass's
//                 view-read says so, a view (direct) without it
// 9. half       - an fp16 conv: Winograd by default, direct with f16=false (an
//                 arch with the fp32 kernel alone)
// The LOG run counts the outcomes per function.
// ============================================================================

// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="layout-params=gfx1151 f32=true" | FileCheck %s
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="layout-params=gfx1151 channels-last-gate=true f32=true" | FileCheck %s
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="layout-params=gfx1200 f32=true" | FileCheck %s
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="layout-params=gfx120x f32=true" | FileCheck %s
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="layout-params=gfx1151" | FileCheck %s --check-prefix=OFF
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="layout-params=none f32=true" | FileCheck %s --check-prefix=OFF

// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="layout-params=gfx1151 f32=true view-read=linear" | FileCheck %s --check-prefix=LINEAR
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="layout-params=gfx1151 f32=true verbose=true" 2>&1 >/dev/null | FileCheck %s --check-prefix=LOG
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="layout-params=gfx1151 verbose=true" 2>&1 >/dev/null | FileCheck %s --check-prefix=QUIET --allow-empty
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="layout-params=layout-only f16=false f32=true" | FileCheck %s --check-prefix=ONLY32
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="layout-params=gfx1152 f16=false f32=true" | FileCheck %s --check-prefix=ONLY32
// RUN: hip-mlir-opt %s --split-input-file --hip-winograd-conv="layout-params=gfx1170 f32=true" | FileCheck %s

// QUIET-NOT: [winograd]

// LOG: [winograd] f32 leaky: 1 candidates, 1 admitted; direct: 0 shape, 0 view input, 0 sliced group, 0 gate, 0 K padding, 0 tail, 0 producer{{$}}
// LOG: [winograd] f32 sigmoid: 1 candidates, 0 admitted; {{.*}} 1 tail,
// LOG: [winograd] f32 few_channels: {{.*}} 1 gate,
// LOG: [winograd] f32 odd: {{.*}} direct: 1 shape,
// LOG: [winograd] f32 padding: {{.*}} 1 K padding,
// LOG: [winograd] f32 linear: {{.*}} 1 view input,

// ONLY32-LABEL: func.func @leaky(
// ONLY32: hip.winograd_conv
// CHECK-LABEL: func.func @leaky(
// CHECK-NOT: hip.conv
// CHECK: hip.winograd_conv(%{{.*}}) ins(%{{.*}} : tensor<1x64x72x84xf32>, tensor<64x64x3x3xf32>, tensor<64xf32>) outs(%{{.*}} : tensor<1x64x72x84xf32>) {activation = "leaky_relu", alpha = 1.000000e-01 : f64} :
// OFF-LABEL: func.func @leaky(
// OFF-NOT: hip.winograd_conv
func.func @leaky(%ctx: !hip.context, %x: tensor<1x64x72x84xf32>, %r: tensor<1x64x72x84xf32>)
    -> tensor<1x64x72x84xf32> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %b = hip.constant {value = dense<1.0> : tensor<64xf32>} : tensor<64xf32>
  %e = tensor.empty() : tensor<1x64x72x84xf32>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x64x72x84xf32>, tensor<64x64x3x3xf32>, tensor<64xf32>)
      outs(%e : tensor<1x64x72x84xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf32>
  %a = hip.leaky_relu(%ctx) ins(%c : tensor<1x64x72x84xf32>) outs(%e : tensor<1x64x72x84xf32>) {alpha = 0.1 : f64} : tensor<1x64x72x84xf32>
  return %a : tensor<1x64x72x84xf32>
}

// -----

// CHECK-LABEL: func.func @residual(
// CHECK-NOT: hip.conv
// CHECK: hip.winograd_conv(%{{.*}}) ins(%{{.*}} : tensor<1x64x72x84xf32>, tensor<60x64x3x3xf32>) residual(%{{.*}} : tensor<1x60x72x84xf32>) {{.*}}activation = "relu"{{.*}}post_scale = 5.000000e-01 : f64
// OFF-LABEL: func.func @residual(
// OFF-NOT: hip.winograd_conv
func.func @residual(%ctx: !hip.context, %x: tensor<1x64x72x84xf32>, %r: tensor<1x60x72x84xf32>)
    -> tensor<1x60x72x84xf32> {
  %w = hip.constant {value = dense<0.5> : tensor<60x64x3x3xf32>} : tensor<60x64x3x3xf32>
  %e = tensor.empty() : tensor<1x60x72x84xf32>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x64x72x84xf32>, tensor<60x64x3x3xf32>)
      outs(%e : tensor<1x60x72x84xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x60x72x84xf32>
  %z = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %s = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
  %a = hip.max(%ctx) ins(%c, %z : tensor<1x60x72x84xf32>, tensor<f32>) outs(%e : tensor<1x60x72x84xf32>) : tensor<1x60x72x84xf32>
  %m = hip.mul(%ctx) ins(%a, %s : tensor<1x60x72x84xf32>, tensor<f32>) outs(%e : tensor<1x60x72x84xf32>) -> tensor<1x60x72x84xf32>
  %y = hip.add(%ctx) ins(%m, %r : tensor<1x60x72x84xf32>, tensor<1x60x72x84xf32>) outs(%e : tensor<1x60x72x84xf32>) -> tensor<1x60x72x84xf32>
  return %y : tensor<1x60x72x84xf32>
}

// -----

// CHECK-LABEL: func.func @sigmoid(
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
func.func @sigmoid(%ctx: !hip.context, %x: tensor<1x64x72x84xf32>, %r: tensor<1x64x72x84xf32>)
    -> tensor<1x64x72x84xf32> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %b = hip.constant {value = dense<1.0> : tensor<64xf32>} : tensor<64xf32>
  %e = tensor.empty() : tensor<1x64x72x84xf32>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x64x72x84xf32>, tensor<64x64x3x3xf32>, tensor<64xf32>)
      outs(%e : tensor<1x64x72x84xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf32>
  %a = hip.sigmoid(%ctx) ins(%c : tensor<1x64x72x84xf32>) outs(%e : tensor<1x64x72x84xf32>) : tensor<1x64x72x84xf32>
  return %a : tensor<1x64x72x84xf32>
}

// -----

// CHECK-LABEL: func.func @steep(
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
func.func @steep(%ctx: !hip.context, %x: tensor<1x64x72x84xf32>, %r: tensor<1x64x72x84xf32>)
    -> tensor<1x64x72x84xf32> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %b = hip.constant {value = dense<1.0> : tensor<64xf32>} : tensor<64xf32>
  %e = tensor.empty() : tensor<1x64x72x84xf32>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x64x72x84xf32>, tensor<64x64x3x3xf32>, tensor<64xf32>)
      outs(%e : tensor<1x64x72x84xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf32>
  %a = hip.leaky_relu(%ctx) ins(%c : tensor<1x64x72x84xf32>) outs(%e : tensor<1x64x72x84xf32>) {alpha = 2.0 : f64} : tensor<1x64x72x84xf32>
  return %a : tensor<1x64x72x84xf32>
}

// -----

// CHECK-LABEL: func.func @shared(
// CHECK-NOT: hip.conv
// CHECK: hip.winograd_conv
// OFF-LABEL: func.func @shared(
// OFF-NOT: hip.winograd_conv
// CHECK: hip.sigmoid
func.func @shared(%ctx: !hip.context, %x: tensor<1x64x72x84xf32>, %r: tensor<1x64x72x84xf32>)
    -> tensor<1x64x72x84xf32> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %b = hip.constant {value = dense<1.0> : tensor<64xf32>} : tensor<64xf32>
  %e = tensor.empty() : tensor<1x64x72x84xf32>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x64x72x84xf32>, tensor<64x64x3x3xf32>, tensor<64xf32>)
      outs(%e : tensor<1x64x72x84xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf32>
  %a = hip.sigmoid(%ctx) ins(%c : tensor<1x64x72x84xf32>) outs(%e : tensor<1x64x72x84xf32>) : tensor<1x64x72x84xf32>
  %y = hip.add(%ctx) ins(%a, %c : tensor<1x64x72x84xf32>, tensor<1x64x72x84xf32>) outs(%e : tensor<1x64x72x84xf32>) -> tensor<1x64x72x84xf32>
  return %y : tensor<1x64x72x84xf32>
}

// -----

// CHECK-LABEL: func.func @few_channels(
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
func.func @few_channels(%ctx: !hip.context, %x: tensor<1x16x256x256xf32>, %r: tensor<1x16x256x256xf32>)
    -> tensor<1x16x256x256xf32> {
  %w = hip.constant {value = dense<0.5> : tensor<16x16x3x3xf32>} : tensor<16x16x3x3xf32>
  %b = hip.constant {value = dense<1.0> : tensor<16xf32>} : tensor<16xf32>
  %e = tensor.empty() : tensor<1x16x256x256xf32>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x16x256x256xf32>, tensor<16x16x3x3xf32>, tensor<16xf32>)
      outs(%e : tensor<1x16x256x256xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x16x256x256xf32>
  return %c : tensor<1x16x256x256xf32>
}

// -----

// CHECK-LABEL: func.func @batch(
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
func.func @batch(%ctx: !hip.context, %x: tensor<2x64x72x84xf32>, %r: tensor<2x64x72x84xf32>)
    -> tensor<2x64x72x84xf32> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %b = hip.constant {value = dense<1.0> : tensor<64xf32>} : tensor<64xf32>
  %e = tensor.empty() : tensor<2x64x72x84xf32>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<2x64x72x84xf32>, tensor<64x64x3x3xf32>, tensor<64xf32>)
      outs(%e : tensor<2x64x72x84xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<2x64x72x84xf32>
  return %c : tensor<2x64x72x84xf32>
}

// -----

// CHECK-LABEL: func.func @odd(
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
func.func @odd(%ctx: !hip.context, %x: tensor<1x64x73x84xf32>, %r: tensor<1x64x73x84xf32>)
    -> tensor<1x64x73x84xf32> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %b = hip.constant {value = dense<1.0> : tensor<64xf32>} : tensor<64xf32>
  %e = tensor.empty() : tensor<1x64x73x84xf32>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x64x73x84xf32>, tensor<64x64x3x3xf32>, tensor<64xf32>)
      outs(%e : tensor<1x64x73x84xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x73x84xf32>
  return %c : tensor<1x64x73x84xf32>
}

// -----

// CHECK-LABEL: func.func @channels(
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
func.func @channels(%ctx: !hip.context, %x: tensor<1x60x72x84xf32>, %r: tensor<1x64x72x84xf32>)
    -> tensor<1x64x72x84xf32> {
  %w = hip.constant {value = dense<0.5> : tensor<64x60x3x3xf32>} : tensor<64x60x3x3xf32>
  %b = hip.constant {value = dense<1.0> : tensor<64xf32>} : tensor<64xf32>
  %e = tensor.empty() : tensor<1x64x72x84xf32>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x60x72x84xf32>, tensor<64x60x3x3xf32>, tensor<64xf32>)
      outs(%e : tensor<1x64x72x84xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf32>
  return %c : tensor<1x64x72x84xf32>
}

// -----

// CHECK-LABEL: func.func @padding(
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
func.func @padding(%ctx: !hip.context, %x: tensor<1x64x72x84xf32>) -> tensor<1x40x72x84xf32> {
  %w = hip.constant {value = dense<0.5> : tensor<40x64x3x3xf32>} : tensor<40x64x3x3xf32>
  %e = tensor.empty() : tensor<1x40x72x84xf32>
  %c = hip.conv(%ctx) ins(%x, %w : tensor<1x64x72x84xf32>, tensor<40x64x3x3xf32>)
      outs(%e : tensor<1x40x72x84xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x40x72x84xf32>
  return %c : tensor<1x40x72x84xf32>
}

// -----

// CHECK-LABEL: func.func @linear(
// CHECK-NOT: hip.winograd_conv
// CHECK: hip.conv
// LINEAR-LABEL: func.func @linear(
// LINEAR: hip.resize
// LINEAR-NOT: hip.conv
// LINEAR: hip.winograd_conv
func.func @linear(%ctx: !hip.context, %x: tensor<1x64x36x42xf32>) -> tensor<1x64x72x84xf32> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf32>} : tensor<64x64x3x3xf32>
  %e = tensor.empty() : tensor<1x64x72x84xf32>
  %r = hip.resize(%ctx) ins(%x : tensor<1x64x36x42xf32>) outs(%e : tensor<1x64x72x84xf32>)
      {coord_transform = 0 : i64, mode = 1 : i64, nearest_mode = 0 : i64} : tensor<1x64x72x84xf32>
  %c = hip.conv(%ctx) ins(%r, %w : tensor<1x64x72x84xf32>, tensor<64x64x3x3xf32>)
      outs(%e : tensor<1x64x72x84xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf32>
  return %c : tensor<1x64x72x84xf32>
}

// -----

// OFF-LABEL: func.func @half(
// CHECK-LABEL: func.func @half(
// CHECK: hip.winograd_conv
// ONLY32-LABEL: func.func @half(
// ONLY32-NOT: hip.winograd_conv
// ONLY32: hip.conv
func.func @half(%ctx: !hip.context, %x: tensor<1x64x72x84xf16>) -> tensor<1x64x72x84xf16> {
  %w = hip.constant {value = dense<0.5> : tensor<64x64x3x3xf16>} : tensor<64x64x3x3xf16>
  %b = hip.constant {value = dense<1.0> : tensor<64xf16>} : tensor<64xf16>
  %e = tensor.empty() : tensor<1x64x72x84xf16>
  %c = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x64x72x84xf16>, tensor<64x64x3x3xf16>, tensor<64xf16>)
      outs(%e : tensor<1x64x72x84xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1 : i64} : tensor<1x64x72x84xf16>
  return %c : tensor<1x64x72x84xf16>
}

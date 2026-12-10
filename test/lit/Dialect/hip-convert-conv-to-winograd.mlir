// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// REQUIRES: amdmlss
// RUN: hip-mlir-opt %s --split-input-file \
// RUN:     --pass-pipeline='builtin.module(func.func(hip-convert-conv-to-winograd{arch=gfx1151}))' \
// RUN:   | FileCheck %s

// AMDMLSS's Winograd Base kernel takes a 3x3, unit-stride, single-group f32
// NCHW convolution. Its argument buffer holds n, c, h, w, k as u32 at offsets
// 0..16, then the input, weights and output pointers at 32, 40 and 48, and the
// bias pointer at 88. The grid is one block per compute unit, so it depends on
// the GPU and is not checked.

// CHECK-LABEL: func.func @conv3x3_bias
// CHECK-NOT:     hip.conv
// CHECK:         %[[Y:.*]] = hip.winograd_conv(%{{.*}}) ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<1x64x56x56xf32>, tensor<64x64x3x3xf32>, tensor<64xf32>) outs(%{{.*}} : tensor<1x64x56x56xf32>)
// CHECK-SAME:      block_size = 256 : i64
// CHECK-SAME:      code_object = "\7FELF
// CHECK-SAME:      grid_size = {{[0-9]+}} : i64
// CHECK-SAME:      kernargs = array<i8: 1, 0, 0, 0, 64, 0, 0, 0, 56, 0, 0, 0, 56, 0, 0, 0, 64, 0, 0, 0,
// CHECK-SAME:      kernel_name = "main"
// CHECK-SAME:      pointer_offsets = array<i64: 32, 40, 88, 48>
// CHECK:         return %[[Y]]
func.func @conv3x3_bias(%ctx: !hip.context, %x: tensor<1x64x56x56xf32>,
                        %w: tensor<64x64x3x3xf32>, %b: tensor<64xf32>)
    -> tensor<1x64x56x56xf32> {
  %init = tensor.empty() : tensor<1x64x56x56xf32>
  %y = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x64x56x56xf32>,
                          tensor<64x64x3x3xf32>, tensor<64xf32>)
      outs(%init : tensor<1x64x56x56xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1} : tensor<1x64x56x56xf32>
  return %y : tensor<1x64x56x56xf32>
}

// -----

// Without a bias the kernel's bias pointer is null in the buffer, so only the
// input, weights and output pointers are patched at launch.

// CHECK-LABEL: func.func @conv3x3_no_bias
// CHECK:         hip.winograd_conv(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<1x64x56x56xf32>, tensor<64x64x3x3xf32>)
// CHECK-SAME:      pointer_offsets = array<i64: 32, 40, 48>
func.func @conv3x3_no_bias(%ctx: !hip.context, %x: tensor<1x64x56x56xf32>,
                           %w: tensor<64x64x3x3xf32>)
    -> tensor<1x64x56x56xf32> {
  %init = tensor.empty() : tensor<1x64x56x56xf32>
  %y = hip.conv(%ctx) ins(%x, %w : tensor<1x64x56x56xf32>,
                          tensor<64x64x3x3xf32>)
      outs(%init : tensor<1x64x56x56xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1} : tensor<1x64x56x56xf32>
  return %y : tensor<1x64x56x56xf32>
}

// -----

// The Base f16 kernel needs two zeroed scratch buffers: a u32 counter per
// workgroup group (80 bytes for gfx1151's 20) and an f32 accumulator per
// output element. They follow the output in `outs`, with their pointer slots
// at 208 and 216.

// CHECK-LABEL: func.func @conv3x3_f16_scratch
// CHECK-DAG:     %[[OUT:.*]] = tensor.empty() : tensor<1x64x56x56xf16>
// CHECK-DAG:     %[[SYNC:.*]] = tensor.empty() : tensor<80xi8>
// CHECK-DAG:     %[[ACC:.*]] = tensor.empty() : tensor<802816xi8>
// CHECK:         %[[Y:.*]]:3 = hip.winograd_conv(%{{.*}}) ins({{.*}}) outs(%[[OUT]], %[[SYNC]], %[[ACC]] : tensor<1x64x56x56xf16>, tensor<80xi8>, tensor<802816xi8>)
// CHECK-SAME:      pointer_offsets = array<i64: 32, 40, 88, 48, 208, 216>
// CHECK-SAME:      scratch_zero_init = array<i1: true, true>
// CHECK:         return %[[Y]]#0
func.func @conv3x3_f16_scratch(%ctx: !hip.context, %x: tensor<1x64x56x56xf16>,
                               %w: tensor<64x64x3x3xf16>, %b: tensor<64xf16>)
    -> tensor<1x64x56x56xf16> {
  %init = tensor.empty() : tensor<1x64x56x56xf16>
  %y = hip.conv(%ctx) ins(%x, %w, %b : tensor<1x64x56x56xf16>,
                          tensor<64x64x3x3xf16>, tensor<64xf16>)
      outs(%init : tensor<1x64x56x56xf16>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1} : tensor<1x64x56x56xf16>
  return %y : tensor<1x64x56x56xf16>
}

// -----

// Two convolutions of one shape select one kernel: both carry the same code
// object, which the lowering then embeds once.

// CHECK-LABEL: func.func @same_shape_twice
// CHECK:         hip.winograd_conv
// CHECK:         hip.winograd_conv
func.func @same_shape_twice(%ctx: !hip.context, %x: tensor<1x64x56x56xf32>,
                            %w: tensor<64x64x3x3xf32>)
    -> tensor<1x64x56x56xf32> {
  %init = tensor.empty() : tensor<1x64x56x56xf32>
  %y = hip.conv(%ctx) ins(%x, %w : tensor<1x64x56x56xf32>,
                          tensor<64x64x3x3xf32>)
      outs(%init : tensor<1x64x56x56xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1} : tensor<1x64x56x56xf32>
  %z = hip.conv(%ctx) ins(%y, %w : tensor<1x64x56x56xf32>,
                          tensor<64x64x3x3xf32>)
      outs(%init : tensor<1x64x56x56xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1} : tensor<1x64x56x56xf32>
  return %z : tensor<1x64x56x56xf32>
}

// -----

// Only 3x3 filters with unit strides and dilations and one group, on static
// shapes, are offered to AMDMLSS; every other convolution stays hip.conv.

// CHECK-LABEL: func.func @not_offered
// CHECK-NOT:     hip.winograd_conv
// CHECK-COUNT-4: hip.conv(
// CHECK-NOT:     hip.winograd_conv
func.func @not_offered(%ctx: !hip.context, %x: tensor<1x64x56x56xf32>,
                       %w3: tensor<64x64x3x3xf32>, %w5: tensor<64x64x5x5xf32>,
                       %wg: tensor<64x32x3x3xf32>, %xd: tensor<?x64x56x56xf32>)
    -> (tensor<1x64x56x56xf32>, tensor<1x64x28x28xf32>, tensor<1x64x56x56xf32>,
        tensor<?x64x56x56xf32>) {
  %init = tensor.empty() : tensor<1x64x56x56xf32>
  %five = hip.conv(%ctx) ins(%x, %w5 : tensor<1x64x56x56xf32>,
                             tensor<64x64x5x5xf32>)
      outs(%init : tensor<1x64x56x56xf32>)
      {kernel_shape = [5, 5], strides = [1, 1], pads = [2, 2, 2, 2],
       dilations = [1, 1], group = 1} : tensor<1x64x56x56xf32>
  %init2 = tensor.empty() : tensor<1x64x28x28xf32>
  %strided = hip.conv(%ctx) ins(%x, %w3 : tensor<1x64x56x56xf32>,
                                tensor<64x64x3x3xf32>)
      outs(%init2 : tensor<1x64x28x28xf32>)
      {kernel_shape = [3, 3], strides = [2, 2], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1} : tensor<1x64x28x28xf32>
  %grouped = hip.conv(%ctx) ins(%x, %wg : tensor<1x64x56x56xf32>,
                                tensor<64x32x3x3xf32>)
      outs(%init : tensor<1x64x56x56xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 2} : tensor<1x64x56x56xf32>
  %c0 = arith.constant 0 : index
  %n = tensor.dim %xd, %c0 : tensor<?x64x56x56xf32>
  %initd = tensor.empty(%n) : tensor<?x64x56x56xf32>
  %dynamic = hip.conv(%ctx) ins(%xd, %w3 : tensor<?x64x56x56xf32>,
                                tensor<64x64x3x3xf32>)
      outs(%initd : tensor<?x64x56x56xf32>)
      {kernel_shape = [3, 3], strides = [1, 1], pads = [1, 1, 1, 1],
       dilations = [1, 1], group = 1} : tensor<?x64x56x56xf32>
  return %five, %strided, %grouped, %dynamic
      : tensor<1x64x56x56xf32>, tensor<1x64x28x28xf32>, tensor<1x64x56x56xf32>,
        tensor<?x64x56x56xf32>
}

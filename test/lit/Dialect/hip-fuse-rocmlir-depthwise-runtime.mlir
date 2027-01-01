// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// On gfx1151 a depthwise conv that the runtime's window kernel covers stays a
// hip.conv when its rocMLIR kernel would fuse no computation. A target
// without measured limits compiles every one of them with rocMLIR.

// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant \
// RUN:   --hip-fuse-rocmlir-elementwise \
// RUN:   --hip-fuse-rocmlir-anchor="arch=gfx1151:xnack-" %s \
// RUN:   | FileCheck %s --check-prefix=HIP
// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant \
// RUN:   --hip-fuse-rocmlir-elementwise \
// RUN:   --hip-fuse-rocmlir-anchor="arch=gfx1150" %s \
// RUN:   | FileCheck %s --check-prefix=OTHER

// A lone depthwise conv has nothing to fuse and runs on the runtime kernel.

// HIP-LABEL: func.func @main_graph
// HIP-NOT: hip.rocmlir(
// HIP: hip.conv(
// HIP-SAME: group = 8
// HIP-NOT: hip.rocmlir(
// HIP: return
// OTHER-LABEL: func.func @main_graph
// OTHER-NOT: hip.conv(
// OTHER: hip.rocmlir(
// OTHER: return

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x32x32xf16>, %w: tensor<8x1x3x3xf16>)
    -> tensor<1x8x32x32xf16> {
  %ce = tensor.empty() : tensor<1x8x32x32xf16>
  %c = hip.conv(%ctx) ins(%in, %w : tensor<1x8x32x32xf16>,
                                  tensor<8x1x3x3xf16>)
      outs(%ce : tensor<1x8x32x32xf16>)
      {dilations = [1, 1], group = 8 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x32x32xf16>
  return %c : tensor<1x8x32x32xf16>
}

// -----

// A transpose of its result is no computation. Both stay outside rocMLIR when
// the conv has enough taps to earn the launch of the transpose back.

// HIP-LABEL: func.func @main_graph
// HIP-NOT: hip.rocmlir(
// HIP: hip.conv(
// HIP: hip.transpose(
// HIP-NOT: hip.rocmlir(
// HIP: return

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x64x32x32xf16>, %w: tensor<64x1x7x7xf16>)
    -> tensor<1x32x32x64xf16> {
  %ce = tensor.empty() : tensor<1x64x32x32xf16>
  %c = hip.conv(%ctx) ins(%in, %w : tensor<1x64x32x32xf16>,
                                  tensor<64x1x7x7xf16>)
      outs(%ce : tensor<1x64x32x32xf16>)
      {dilations = [1, 1], group = 64 : i64, kernel_shape = [7, 7],
       pads = [3, 3, 3, 3], strides = [1, 1]} : tensor<1x64x32x32xf16>
  %te = tensor.empty() : tensor<1x32x32x64xf16>
  %t = hip.transpose(%ctx) ins(%c : tensor<1x64x32x32xf16>)
      outs(%te : tensor<1x32x32x64xf16>) {perm = [0, 2, 3, 1]}
      : tensor<1x32x32x64xf16>
  return %t : tensor<1x32x32x64xf16>
}

// -----

// With few taps rocMLIR takes both.

// HIP-LABEL: func.func @main_graph
// HIP-NOT: hip.conv(
// HIP: hip.rocmlir(
// HIP-NOT: hip.transpose(
// HIP: return

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x32x32xf16>, %w: tensor<8x1x7x7xf16>)
    -> tensor<1x32x32x8xf16> {
  %ce = tensor.empty() : tensor<1x8x32x32xf16>
  %c = hip.conv(%ctx) ins(%in, %w : tensor<1x8x32x32xf16>,
                                  tensor<8x1x7x7xf16>)
      outs(%ce : tensor<1x8x32x32xf16>)
      {dilations = [1, 1], group = 8 : i64, kernel_shape = [7, 7],
       pads = [3, 3, 3, 3], strides = [1, 1]} : tensor<1x8x32x32xf16>
  %te = tensor.empty() : tensor<1x32x32x8xf16>
  %t = hip.transpose(%ctx) ins(%c : tensor<1x8x32x32xf16>)
      outs(%te : tensor<1x32x32x8xf16>) {perm = [0, 2, 3, 1]}
      : tensor<1x32x32x8xf16>
  return %t : tensor<1x32x32x8xf16>
}

// -----

// An elementwise op on the result fuses, so rocMLIR keeps the conv.

// HIP-LABEL: func.func @main_graph
// HIP-NOT: hip.conv(
// HIP: hip.rocmlir(
// HIP-NOT: hip.neg(
// HIP: return

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x32x32xf16>, %w: tensor<8x1x3x3xf16>)
    -> tensor<1x8x32x32xf16> {
  %ce = tensor.empty() : tensor<1x8x32x32xf16>
  %c = hip.conv(%ctx) ins(%in, %w : tensor<1x8x32x32xf16>,
                                  tensor<8x1x3x3xf16>)
      outs(%ce : tensor<1x8x32x32xf16>)
      {dilations = [1, 1], group = 8 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x32x32xf16>
  %ne = tensor.empty() : tensor<1x8x32x32xf16>
  %n = hip.neg(%ctx) ins(%c : tensor<1x8x32x32xf16>)
      outs(%ne : tensor<1x8x32x32xf16>) : tensor<1x8x32x32xf16>
  return %n : tensor<1x8x32x32xf16>
}

// -----

// An elementwise op on the input fuses too.

// HIP-LABEL: func.func @main_graph
// HIP-NOT: hip.neg(
// HIP: hip.rocmlir(
// HIP-NOT: hip.conv(
// HIP: return

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x32x32xf16>, %w: tensor<8x1x3x3xf16>)
    -> tensor<1x8x32x32xf16> {
  %ne = tensor.empty() : tensor<1x8x32x32xf16>
  %n = hip.neg(%ctx) ins(%in : tensor<1x8x32x32xf16>)
      outs(%ne : tensor<1x8x32x32xf16>) : tensor<1x8x32x32xf16>
  %ce = tensor.empty() : tensor<1x8x32x32xf16>
  %c = hip.conv(%ctx) ins(%n, %w : tensor<1x8x32x32xf16>,
                                  tensor<8x1x3x3xf16>)
      outs(%ce : tensor<1x8x32x32xf16>)
      {dilations = [1, 1], group = 8 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x32x32xf16>
  return %c : tensor<1x8x32x32xf16>
}

// -----

// The runtime kernel has no stride.

// HIP-LABEL: func.func @main_graph
// HIP-NOT: hip.conv(
// HIP: hip.rocmlir(
// HIP: return

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x32x32xf16>, %w: tensor<8x1x3x3xf16>)
    -> tensor<1x8x16x16xf16> {
  %ce = tensor.empty() : tensor<1x8x16x16xf16>
  %c = hip.conv(%ctx) ins(%in, %w : tensor<1x8x32x32xf16>,
                                  tensor<8x1x3x3xf16>)
      outs(%ce : tensor<1x8x16x16xf16>)
      {dilations = [1, 1], group = 8 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [2, 2]} : tensor<1x8x16x16xf16>
  return %c : tensor<1x8x16x16xf16>
}

// -----

// A grouped conv with more than one channel per group is not depthwise.

// HIP-LABEL: func.func @main_graph
// HIP-NOT: hip.conv(
// HIP: hip.rocmlir(
// HIP: return

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x32x32xf16>, %w: tensor<8x2x3x3xf16>)
    -> tensor<1x8x32x32xf16> {
  %ce = tensor.empty() : tensor<1x8x32x32xf16>
  %c = hip.conv(%ctx) ins(%in, %w : tensor<1x8x32x32xf16>,
                                  tensor<8x2x3x3xf16>)
      outs(%ce : tensor<1x8x32x32xf16>)
      {dilations = [1, 1], group = 4 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x32x32xf16>
  return %c : tensor<1x8x32x32xf16>
}

// -----

// A transpose of the input is no computation either.

// HIP-LABEL: func.func @main_graph
// HIP-NOT: hip.rocmlir(
// HIP: hip.transpose(
// HIP: hip.conv(
// HIP-NOT: hip.rocmlir(
// HIP: return

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x32x32x128xf16>, %w: tensor<128x1x5x5xf16>)
    -> tensor<1x128x32x32xf16> {
  %te = tensor.empty() : tensor<1x128x32x32xf16>
  %t = hip.transpose(%ctx) ins(%in : tensor<1x32x32x128xf16>)
      outs(%te : tensor<1x128x32x32xf16>) {perm = [0, 3, 1, 2]}
      : tensor<1x128x32x32xf16>
  %ce = tensor.empty() : tensor<1x128x32x32xf16>
  %c = hip.conv(%ctx) ins(%t, %w : tensor<1x128x32x32xf16>,
                                  tensor<128x1x5x5xf16>)
      outs(%ce : tensor<1x128x32x32xf16>)
      {dilations = [1, 1], group = 128 : i64, kernel_shape = [5, 5],
       pads = [2, 2, 2, 2], strides = [1, 1]} : tensor<1x128x32x32xf16>
  return %c : tensor<1x128x32x32xf16>
}

// -----

// The other anchors are planned without the conv that is left out: the matmul
// takes the transpose that the conv had claimed as its input view. The second
// conv fuses its Neg and stays an anchor.

// HIP-LABEL: func.func @mlir_matmul_transpose
// HIP-LABEL: func.func @main_graph
// HIP: hip.rocmlir({{.*}}) @mlir_matmul_transpose
// HIP-NOT: hip.transpose(
// HIP: hip.conv(
// HIP-NOT: hip.conv(
// HIP: hip.rocmlir(
// HIP-NOT: hip.neg(
// HIP: return

func.func @main_graph(%ctx: !hip.context, %a: tensor<1x32x32x16xf16>, %b: tensor<1x32x16x512xf16>,
                      %w: tensor<512x1x3x3xf16>) -> tensor<1x512x32x32xf16> {
  %me = tensor.empty() : tensor<1x32x32x512xf16>
  %m = hip.matmul(%ctx) ins(%a, %b : tensor<1x32x32x16xf16>, tensor<1x32x16x512xf16>)
      outs(%me : tensor<1x32x32x512xf16>) {transA = 0 : i64, transB = 0 : i64}
      : tensor<1x32x32x512xf16>
  %te = tensor.empty() : tensor<1x512x32x32xf16>
  %t = hip.transpose(%ctx) ins(%m : tensor<1x32x32x512xf16>)
      outs(%te : tensor<1x512x32x32xf16>) {perm = [0, 3, 1, 2]}
      : tensor<1x512x32x32xf16>
  %ce = tensor.empty() : tensor<1x512x32x32xf16>
  %c = hip.conv(%ctx) ins(%t, %w : tensor<1x512x32x32xf16>, tensor<512x1x3x3xf16>)
      outs(%ce : tensor<1x512x32x32xf16>)
      {dilations = [1, 1], group = 512 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x512x32x32xf16>
  %de = tensor.empty() : tensor<1x512x32x32xf16>
  %d = hip.conv(%ctx) ins(%c, %w : tensor<1x512x32x32xf16>, tensor<512x1x3x3xf16>)
      outs(%de : tensor<1x512x32x32xf16>)
      {dilations = [1, 1], group = 512 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x512x32x32xf16>
  %ne = tensor.empty() : tensor<1x512x32x32xf16>
  %n = hip.neg(%ctx) ins(%d : tensor<1x512x32x32xf16>)
      outs(%ne : tensor<1x512x32x32xf16>) : tensor<1x512x32x32xf16>
  return %n : tensor<1x512x32x32xf16>
}

// -----

// In f32 the runtime kernel is the faster one from 7x7 up.

// HIP-LABEL: func.func @main_graph
// HIP-NOT: hip.rocmlir(
// HIP: hip.conv(
// HIP: return

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x32x32xf32>, %w: tensor<8x1x7x7xf32>)
    -> tensor<1x8x32x32xf32> {
  %ce = tensor.empty() : tensor<1x8x32x32xf32>
  %c = hip.conv(%ctx) ins(%in, %w : tensor<1x8x32x32xf32>,
                                  tensor<8x1x7x7xf32>)
      outs(%ce : tensor<1x8x32x32xf32>)
      {dilations = [1, 1], group = 8 : i64, kernel_shape = [7, 7],
       pads = [3, 3, 3, 3], strides = [1, 1]} : tensor<1x8x32x32xf32>
  return %c : tensor<1x8x32x32xf32>
}

// -----

// Below that rocMLIR is.

// HIP-LABEL: func.func @main_graph
// HIP-NOT: hip.conv(
// HIP: hip.rocmlir(
// HIP: return

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x32x32xf32>, %w: tensor<8x1x5x5xf32>)
    -> tensor<1x8x32x32xf32> {
  %ce = tensor.empty() : tensor<1x8x32x32xf32>
  %c = hip.conv(%ctx) ins(%in, %w : tensor<1x8x32x32xf32>,
                                  tensor<8x1x5x5xf32>)
      outs(%ce : tensor<1x8x32x32xf32>)
      {dilations = [1, 1], group = 8 : i64, kernel_shape = [5, 5],
       pads = [2, 2, 2, 2], strides = [1, 1]} : tensor<1x8x32x32xf32>
  return %c : tensor<1x8x32x32xf32>
}

// -----

// In f16 a 9x9 map leaves most of its 8x8 tiles empty, and rocMLIR is faster.

// HIP-LABEL: func.func @main_graph
// HIP-NOT: hip.conv(
// HIP: hip.rocmlir(
// HIP: return

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x9x9xf16>, %w: tensor<8x1x5x5xf16>)
    -> tensor<1x8x9x9xf16> {
  %ce = tensor.empty() : tensor<1x8x9x9xf16>
  %c = hip.conv(%ctx) ins(%in, %w : tensor<1x8x9x9xf16>,
                                  tensor<8x1x5x5xf16>)
      outs(%ce : tensor<1x8x9x9xf16>)
      {dilations = [1, 1], group = 8 : i64, kernel_shape = [5, 5],
       pads = [2, 2, 2, 2], strides = [1, 1]} : tensor<1x8x9x9xf16>
  return %c : tensor<1x8x9x9xf16>
}

// -----

// A 9x9 filter runs faster on the runtime kernel even so.

// HIP-LABEL: func.func @main_graph
// HIP-NOT: hip.rocmlir(
// HIP: hip.conv(
// HIP: return

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x9x9xf16>, %w: tensor<8x1x9x9xf16>)
    -> tensor<1x8x9x9xf16> {
  %ce = tensor.empty() : tensor<1x8x9x9xf16>
  %c = hip.conv(%ctx) ins(%in, %w : tensor<1x8x9x9xf16>,
                                  tensor<8x1x9x9xf16>)
      outs(%ce : tensor<1x8x9x9xf16>)
      {dilations = [1, 1], group = 8 : i64, kernel_shape = [9, 9],
       pads = [4, 4, 4, 4], strides = [1, 1]} : tensor<1x8x9x9xf16>
  return %c : tensor<1x8x9x9xf16>
}

// -----

// The Neg behind a reshape of the input still fuses.

// HIP-LABEL: func.func @main_graph
// HIP-NOT: hip.neg(
// HIP: hip.rocmlir(
// HIP-NOT: hip.conv(
// HIP: return

func.func @main_graph(%ctx: !hip.context, %in: tensor<8x32x32xf16>, %w: tensor<8x1x3x3xf16>)
    -> tensor<1x8x32x32xf16> {
  %ne = tensor.empty() : tensor<8x32x32xf16>
  %n = hip.neg(%ctx) ins(%in : tensor<8x32x32xf16>)
      outs(%ne : tensor<8x32x32xf16>) : tensor<8x32x32xf16>
  %r = tensor.expand_shape %n [[0, 1], [2], [3]] output_shape [1, 8, 32, 32]
      : tensor<8x32x32xf16> into tensor<1x8x32x32xf16>
  %ce = tensor.empty() : tensor<1x8x32x32xf16>
  %c = hip.conv(%ctx) ins(%r, %w : tensor<1x8x32x32xf16>,
                                  tensor<8x1x3x3xf16>)
      outs(%ce : tensor<1x8x32x32xf16>)
      {dilations = [1, 1], group = 8 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x32x32xf16>
  return %c : tensor<1x8x32x32xf16>
}

// -----

// A transpose of the weights would be a launch too, which few taps do not earn.

// HIP-LABEL: func.func @main_graph
// HIP-NOT: hip.conv(
// HIP: hip.rocmlir(
// HIP-NOT: hip.transpose(
// HIP: return

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x32x32xf16>, %w: tensor<3x3x8x1xf16>)
    -> tensor<1x8x32x32xf16> {
  %te = tensor.empty() : tensor<8x1x3x3xf16>
  %t = hip.transpose(%ctx) ins(%w : tensor<3x3x8x1xf16>)
      outs(%te : tensor<8x1x3x3xf16>) {perm = [2, 3, 0, 1]} : tensor<8x1x3x3xf16>
  %ce = tensor.empty() : tensor<1x8x32x32xf16>
  %c = hip.conv(%ctx) ins(%in, %t : tensor<1x8x32x32xf16>,
                                  tensor<8x1x3x3xf16>)
      outs(%ce : tensor<1x8x32x32xf16>)
      {dilations = [1, 1], group = 8 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x32x32xf16>
  return %c : tensor<1x8x32x32xf16>
}

// -----

// A 1x1 output, such as that of a global depthwise conv, wastes most of the one
// tile that computes it.

// HIP-LABEL: func.func @main_graph
// HIP-NOT: hip.conv(
// HIP: hip.rocmlir(
// HIP: return

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x7x7xf32>, %w: tensor<8x1x7x7xf32>)
    -> tensor<1x8x1x1xf32> {
  %ce = tensor.empty() : tensor<1x8x1x1xf32>
  %c = hip.conv(%ctx) ins(%in, %w : tensor<1x8x7x7xf32>,
                                  tensor<8x1x7x7xf32>)
      outs(%ce : tensor<1x8x1x1xf32>)
      {dilations = [1, 1], group = 8 : i64, kernel_shape = [7, 7],
       pads = [0, 0, 0, 0], strides = [1, 1]} : tensor<1x8x1x1xf32>
  return %c : tensor<1x8x1x1xf32>
}

// -----

// rocMLIR reads through a nearest upsample of the input, so it keeps the conv.

// HIP-LABEL: func.func @main_graph
// HIP-NOT: hip.conv(
// HIP-NOT: hip.resize(
// HIP: hip.rocmlir(
// HIP: return

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x16x16xf16>, %w: tensor<8x1x3x3xf16>)
    -> tensor<1x8x32x32xf16> {
  %re = tensor.empty() : tensor<1x8x32x32xf16>
  %r = hip.resize(%ctx) ins(%in : tensor<1x8x16x16xf16>)
      outs(%re : tensor<1x8x32x32xf16>)
      {mode = 0 : i64, coord_transform = 1 : i64, nearest_mode = 0 : i64}
      : tensor<1x8x32x32xf16>
  %ce = tensor.empty() : tensor<1x8x32x32xf16>
  %c = hip.conv(%ctx) ins(%r, %w : tensor<1x8x32x32xf16>,
                                  tensor<8x1x3x3xf16>)
      outs(%ce : tensor<1x8x32x32xf16>)
      {dilations = [1, 1], group = 8 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x32x32xf16>
  return %c : tensor<1x8x32x32xf16>
}

// -----

// It stores only the crop of the result, so it keeps the conv here too.

// HIP-LABEL: func.func @main_graph
// HIP-NOT: hip.conv(
// HIP: hip.rocmlir(
// HIP-NOT: tensor.extract_slice
// HIP: return

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x8x32x32xf16>, %w: tensor<8x1x3x3xf16>)
    -> tensor<1x8x30x30xf16> {
  %ce = tensor.empty() : tensor<1x8x32x32xf16>
  %c = hip.conv(%ctx) ins(%in, %w : tensor<1x8x32x32xf16>,
                                  tensor<8x1x3x3xf16>)
      outs(%ce : tensor<1x8x32x32xf16>)
      {dilations = [1, 1], group = 8 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x32x32xf16>
  %s = tensor.extract_slice %c[0, 0, 1, 1] [1, 8, 30, 30] [1, 1, 1, 1]
      : tensor<1x8x32x32xf16> to tensor<1x8x30x30xf16>
  return %s : tensor<1x8x30x30xf16>
}

// -----

// With few taps rocMLIR takes a transpose of the input as well.

// HIP-LABEL: func.func @main_graph
// HIP-NOT: hip.conv(
// HIP-NOT: hip.transpose(
// HIP: hip.rocmlir(
// HIP: return

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x32x32x8xf16>, %w: tensor<8x1x3x3xf16>)
    -> tensor<1x8x32x32xf16> {
  %te = tensor.empty() : tensor<1x8x32x32xf16>
  %t = hip.transpose(%ctx) ins(%in : tensor<1x32x32x8xf16>)
      outs(%te : tensor<1x8x32x32xf16>) {perm = [0, 3, 1, 2]}
      : tensor<1x8x32x32xf16>
  %ce = tensor.empty() : tensor<1x8x32x32xf16>
  %c = hip.conv(%ctx) ins(%t, %w : tensor<1x8x32x32xf16>,
                                  tensor<8x1x3x3xf16>)
      outs(%ce : tensor<1x8x32x32xf16>)
      {dilations = [1, 1], group = 8 : i64, kernel_shape = [3, 3],
       pads = [1, 1, 1, 1], strides = [1, 1]} : tensor<1x8x32x32xf16>
  return %c : tensor<1x8x32x32xf16>
}

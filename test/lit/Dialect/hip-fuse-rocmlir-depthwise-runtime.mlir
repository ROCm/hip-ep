// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// On gfx1151 a depthwise conv that the runtime's window kernel covers stays a
// hip.conv when its rocMLIR kernel would fuse no computation. On any other
// device, or with no device given, rocMLIR compiles every one of them.

// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant \
// RUN:   --hip-fuse-rocmlir-elementwise \
// RUN:   --hip-fuse-rocmlir-anchor="arch=gfx1151:xnack-" %s \
// RUN:   | FileCheck %s --check-prefix=HIP
// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant \
// RUN:   --hip-fuse-rocmlir-elementwise \
// RUN:   --hip-fuse-rocmlir-anchor="arch=gfx1150" %s \
// RUN:   | FileCheck %s --check-prefix=OTHER
// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant \
// RUN:   --hip-fuse-rocmlir-elementwise --hip-fuse-rocmlir-anchor %s \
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

// A transpose of its result is no computation. Both stay outside rocMLIR.

// HIP-LABEL: func.func @main_graph
// HIP-NOT: hip.rocmlir(
// HIP: hip.conv(
// HIP: hip.transpose(
// HIP-NOT: hip.rocmlir(
// HIP: return
// OTHER-LABEL: func.func @main_graph
// OTHER-NOT: hip.conv(
// OTHER: hip.rocmlir(
// OTHER: return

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
// OTHER-LABEL: func.func @main_graph
// OTHER-NOT: hip.conv(
// OTHER: hip.rocmlir(
// OTHER: return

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
// OTHER-LABEL: func.func @main_graph
// OTHER-NOT: hip.conv(
// OTHER: hip.rocmlir(
// OTHER: return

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
// OTHER-LABEL: func.func @main_graph
// OTHER-NOT: hip.conv(
// OTHER: hip.rocmlir(
// OTHER: return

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

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// On gfx1151 a depthwise conv that has enough taps does not fold the channel
// transpose in front of it. Other targets, and a pass without a target, fold it.

// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant \
// RUN:   --hip-fuse-rocmlir-elementwise \
// RUN:   --hip-fuse-rocmlir-anchor="arch=gfx1151:xnack-" %s \
// RUN:   | FileCheck %s --check-prefix=SEP
// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant \
// RUN:   --hip-fuse-rocmlir-elementwise \
// RUN:   --hip-fuse-rocmlir-anchor="arch=gfx1150" %s \
// RUN:   | FileCheck %s --check-prefix=FOLD
// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-prepare-quant \
// RUN:   --hip-fuse-rocmlir-elementwise --hip-fuse-rocmlir-anchor %s \
// RUN:   | FileCheck %s --check-prefix=FOLD

// A depthwise conv with many taps leaves the transpose of its input alone.

// SEP-LABEL: func.func @main_graph
// SEP: %[[T:.*]] = hip.transpose(
// SEP: hip.rocmlir({{.*}} ins(%[[T]],
// SEP: return
// FOLD-LABEL: func.func @main_graph
// FOLD-NOT: hip.transpose(
// FOLD: hip.rocmlir(
// FOLD: return

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x64x64x128xf16>, %w: tensor<128x1x7x7xf16>)
    -> tensor<1x128x64x64xf16> {
  %te = tensor.empty() : tensor<1x128x64x64xf16>
  %t = hip.transpose(%ctx) ins(%in : tensor<1x64x64x128xf16>)
      outs(%te : tensor<1x128x64x64xf16>) {perm = [0, 3, 1, 2]}
      : tensor<1x128x64x64xf16>
  %ce = tensor.empty() : tensor<1x128x64x64xf16>
  %c = hip.conv(%ctx) ins(%t, %w : tensor<1x128x64x64xf16>, tensor<128x1x7x7xf16>)
      outs(%ce : tensor<1x128x64x64xf16>)
      {dilations = [1, 1], group = 128 : i64, kernel_shape = [7, 7],
       pads = [3, 3, 3, 3], strides = [1, 1]} : tensor<1x128x64x64xf16>
  %ne = tensor.empty() : tensor<1x128x64x64xf16>
  %n = hip.neg(%ctx) ins(%c : tensor<1x128x64x64xf16>)
      outs(%ne : tensor<1x128x64x64xf16>) : tensor<1x128x64x64xf16>
  return %n : tensor<1x128x64x64xf16>
}

// -----

// The matmul that produces the input takes the transpose instead: it stores
// through it once per element. The other targets fold it into the conv.

// SEP-LABEL: func.func @main_graph
// SEP-NOT: hip.transpose(
// SEP: %[[M:.*]] = hip.rocmlir({{.*}}) @mlir_matmul_transpose
// SEP-NOT: hip.transpose(
// SEP: hip.rocmlir({{.*}} ins(%[[M]],
// SEP: return
// FOLD-LABEL: func.func @main_graph
// FOLD-NOT: hip.transpose(
// FOLD: hip.rocmlir(
// FOLD: return

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x64x64x128xf16>, %m: tensor<1x64x128x128xf16>,
                      %w: tensor<128x1x7x7xf16>)
    -> tensor<1x128x64x64xf16> {
  %pe = tensor.empty() : tensor<1x64x64x128xf16>
  %p = hip.matmul(%ctx) ins(%in, %m : tensor<1x64x64x128xf16>, tensor<1x64x128x128xf16>)
      outs(%pe : tensor<1x64x64x128xf16>) : tensor<1x64x64x128xf16>
  %te = tensor.empty() : tensor<1x128x64x64xf16>
  %t = hip.transpose(%ctx) ins(%p : tensor<1x64x64x128xf16>)
      outs(%te : tensor<1x128x64x64xf16>) {perm = [0, 3, 1, 2]}
      : tensor<1x128x64x64xf16>
  %ce = tensor.empty() : tensor<1x128x64x64xf16>
  %c = hip.conv(%ctx) ins(%t, %w : tensor<1x128x64x64xf16>, tensor<128x1x7x7xf16>)
      outs(%ce : tensor<1x128x64x64xf16>)
      {dilations = [1, 1], group = 128 : i64, kernel_shape = [7, 7],
       pads = [3, 3, 3, 3], strides = [1, 1]} : tensor<1x128x64x64xf16>
  %ne = tensor.empty() : tensor<1x128x64x64xf16>
  %n = hip.neg(%ctx) ins(%c : tensor<1x128x64x64xf16>)
      outs(%ne : tensor<1x128x64x64xf16>) : tensor<1x128x64x64xf16>
  return %n : tensor<1x128x64x64xf16>
}

// -----

// With few taps the extra launch costs more than the strided read.

// SEP-LABEL: func.func @main_graph
// SEP-NOT: hip.transpose(
// SEP: hip.rocmlir(
// SEP: return
// FOLD-LABEL: func.func @main_graph
// FOLD-NOT: hip.transpose(
// FOLD: hip.rocmlir(
// FOLD: return

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x16x16x8xf16>, %w: tensor<8x1x7x7xf16>)
    -> tensor<1x8x16x16xf16> {
  %te = tensor.empty() : tensor<1x8x16x16xf16>
  %t = hip.transpose(%ctx) ins(%in : tensor<1x16x16x8xf16>)
      outs(%te : tensor<1x8x16x16xf16>) {perm = [0, 3, 1, 2]}
      : tensor<1x8x16x16xf16>
  %ce = tensor.empty() : tensor<1x8x16x16xf16>
  %c = hip.conv(%ctx) ins(%t, %w : tensor<1x8x16x16xf16>, tensor<8x1x7x7xf16>)
      outs(%ce : tensor<1x8x16x16xf16>)
      {dilations = [1, 1], group = 8 : i64, kernel_shape = [7, 7],
       pads = [3, 3, 3, 3], strides = [1, 1]} : tensor<1x8x16x16xf16>
  %ne = tensor.empty() : tensor<1x8x16x16xf16>
  %n = hip.neg(%ctx) ins(%c : tensor<1x8x16x16xf16>)
      outs(%ne : tensor<1x8x16x16xf16>) : tensor<1x8x16x16xf16>
  return %n : tensor<1x8x16x16xf16>
}

// -----

// A transpose that leaves the channels in place folds.

// SEP-LABEL: func.func @main_graph
// SEP-NOT: hip.transpose(
// SEP: hip.rocmlir(
// SEP: return
// FOLD-LABEL: func.func @main_graph
// FOLD-NOT: hip.transpose(
// FOLD: hip.rocmlir(
// FOLD: return

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x128x64x64xf16>, %w: tensor<128x1x7x7xf16>)
    -> tensor<1x128x64x64xf16> {
  %te = tensor.empty() : tensor<1x128x64x64xf16>
  %t = hip.transpose(%ctx) ins(%in : tensor<1x128x64x64xf16>)
      outs(%te : tensor<1x128x64x64xf16>) {perm = [0, 1, 3, 2]}
      : tensor<1x128x64x64xf16>
  %ce = tensor.empty() : tensor<1x128x64x64xf16>
  %c = hip.conv(%ctx) ins(%t, %w : tensor<1x128x64x64xf16>, tensor<128x1x7x7xf16>)
      outs(%ce : tensor<1x128x64x64xf16>)
      {dilations = [1, 1], group = 128 : i64, kernel_shape = [7, 7],
       pads = [3, 3, 3, 3], strides = [1, 1]} : tensor<1x128x64x64xf16>
  %ne = tensor.empty() : tensor<1x128x64x64xf16>
  %n = hip.neg(%ctx) ins(%c : tensor<1x128x64x64xf16>)
      outs(%ne : tensor<1x128x64x64xf16>) : tensor<1x128x64x64xf16>
  return %n : tensor<1x128x64x64xf16>
}

// -----

// A conv with one group reads its channels together, so the transpose folds.

// SEP-LABEL: func.func @main_graph
// SEP-NOT: hip.transpose(
// SEP: hip.rocmlir(
// SEP: return
// FOLD-LABEL: func.func @main_graph
// FOLD-NOT: hip.transpose(
// FOLD: hip.rocmlir(
// FOLD: return

func.func @main_graph(%ctx: !hip.context, %in: tensor<1x64x64x128xf16>, %w: tensor<128x128x7x7xf16>)
    -> tensor<1x128x64x64xf16> {
  %te = tensor.empty() : tensor<1x128x64x64xf16>
  %t = hip.transpose(%ctx) ins(%in : tensor<1x64x64x128xf16>)
      outs(%te : tensor<1x128x64x64xf16>) {perm = [0, 3, 1, 2]}
      : tensor<1x128x64x64xf16>
  %ce = tensor.empty() : tensor<1x128x64x64xf16>
  %c = hip.conv(%ctx) ins(%t, %w : tensor<1x128x64x64xf16>, tensor<128x128x7x7xf16>)
      outs(%ce : tensor<1x128x64x64xf16>)
      {dilations = [1, 1], group = 1 : i64, kernel_shape = [7, 7],
       pads = [3, 3, 3, 3], strides = [1, 1]} : tensor<1x128x64x64xf16>
  %ne = tensor.empty() : tensor<1x128x64x64xf16>
  %n = hip.neg(%ctx) ins(%c : tensor<1x128x64x64xf16>)
      outs(%ne : tensor<1x128x64x64xf16>) : tensor<1x128x64x64xf16>
  return %n : tensor<1x128x64x64xf16>
}

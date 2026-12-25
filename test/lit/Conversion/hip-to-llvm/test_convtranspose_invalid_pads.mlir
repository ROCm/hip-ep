// Licensed under the MIT License.

// RUN: not hip-mlir-opt %s --convert-hip-to-llvm 2>&1 | FileCheck %s
// CHECK: ConvTranspose expects one kernel_shape, strides, dilations and output_padding entry per spatial dimension
func.func @invalid(%ctx: !hip.context, %x: memref<1x2x5xf32, 1>, %w: memref<2x3x4xf32, 1>, %y: memref<1x3x8xf32, 1>) {
  hip.conv_transpose(%ctx) ins(%x, %w : memref<1x2x5xf32, 1>, memref<2x3x4xf32, 1>)
      outs(%y : memref<1x3x8xf32, 1>)
      {kernel_shape = [4], strides = [2], pads = [1], dilations = [1], output_padding = [0], group = 1}
  return
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s --check-prefix=DEFAULT --implicit-check-not=wrap_rocmlir_any_order
// RUN: env HIPDNN_EP_ROCMLIR_ANY_ORDER=1 hip-mlir-opt %s --convert-hip-to-llvm | FileCheck %s

// With HIPDNN_EP_ROCMLIR_ANY_ORDER=1, a hip.rocmlir is launched through
// wrap_rocmlir_any_order when it neither reads nor writes a byte that the
// dispatches since the last ordinary launch write, and writes no byte that
// they read. Byte ranges come from the views of each operand. Without the
// variable every dispatch is an ordinary launch.

module {
  // A fire module: two convolutions read the same input and write the two
  // halves of one concat buffer, so the second may overlap the first. The next
  // kernel reads the whole concat and takes an ordinary launch, which starts a
  // new group: the last kernel reads a half written before that launch and is
  // compared with the new group only.
  // CHECK-LABEL: llvm.func @expand_pair
  // DEFAULT-LABEL: llvm.func @expand_pair
  func.func @expand_pair(%ctx: !hip.context, %pool: memref<?xi8>,
                         %w0: memref<8x4x1x1xf32>, %w1: memref<8x4x3x3xf32>,
                         %w2: memref<16x16x1x1xf32>,
                         %w3: memref<8x8x1x1xf32>) {
    %c0 = arith.constant 0 : index
    %c128 = arith.constant 128 : index
    %c256 = arith.constant 256 : index
    %c1280 = arith.constant 1280 : index
    %c2304 = arith.constant 2304 : index
    %x = memref.view %pool[%c0][] : memref<?xi8> to memref<1x4x4x4xf32>
    %cat = memref.view %pool[%c256][] : memref<?xi8> to memref<1x16x4x4xf32>
    %y = memref.view %pool[%c1280][] : memref<?xi8> to memref<1x16x4x4xf32>
    %v = memref.view %pool[%c2304][] : memref<?xi8> to memref<1x8x4x4xf32>
    %lo = hip.packed_view %cat[%c0] : memref<1x16x4x4xf32> to memref<1x8x4x4xf32>
    %hi = hip.packed_view %cat[%c128] : memref<1x16x4x4xf32> to memref<1x8x4x4xf32>
    // CHECK: llvm.call @wrap_rocmlir(
    // DEFAULT: llvm.call @wrap_rocmlir(
    hip.rocmlir(%ctx) @k0 ins(%x, %w0 : memref<1x4x4x4xf32>, memref<8x4x1x1xf32>)
        outs(%lo : memref<1x8x4x4xf32>)
        {block_size = 64 : i64, grid_size = 2 : i64, kernel_binary = "ELF"}
    // CHECK: llvm.call @wrap_rocmlir_any_order(
    // DEFAULT: llvm.call @wrap_rocmlir(
    hip.rocmlir(%ctx) @k1 ins(%x, %w1 : memref<1x4x4x4xf32>, memref<8x4x3x3xf32>)
        outs(%hi : memref<1x8x4x4xf32>)
        {block_size = 64 : i64, grid_size = 2 : i64, kernel_binary = "ELF"}
    // CHECK: llvm.call @wrap_rocmlir(
    // DEFAULT: llvm.call @wrap_rocmlir(
    hip.rocmlir(%ctx) @k2 ins(%cat, %w2 : memref<1x16x4x4xf32>, memref<16x16x1x1xf32>)
        outs(%y : memref<1x16x4x4xf32>)
        {block_size = 64 : i64, grid_size = 4 : i64, kernel_binary = "ELF"}
    // CHECK: llvm.call @wrap_rocmlir_any_order(
    // DEFAULT: llvm.call @wrap_rocmlir(
    hip.rocmlir(%ctx) @k3 ins(%lo, %w3 : memref<1x8x4x4xf32>, memref<8x8x1x1xf32>)
        outs(%v : memref<1x8x4x4xf32>)
        {block_size = 64 : i64, grid_size = 2 : i64, kernel_binary = "ELF"}
    return
  }

  // The second kernel writes the buffer the first one reads. The third touches
  // nothing of the second, but its pre-fill is queued in front of it and must
  // not overlap the kernels before that.
  // CHECK-LABEL: llvm.func @conflicts
  // DEFAULT-LABEL: llvm.func @conflicts
  func.func @conflicts(%ctx: !hip.context, %a: memref<64xf32>,
                       %b: memref<64xf32>, %c: memref<64xf32>,
                       %d: memref<64xi32>) {
    // CHECK: llvm.call @wrap_rocmlir(
    hip.rocmlir(%ctx) @k0 ins(%a : memref<64xf32>) outs(%b : memref<64xf32>)
        {block_size = 64 : i64, grid_size = 1 : i64, kernel_binary = "ELF"}
    // CHECK: llvm.call @wrap_rocmlir(
    hip.rocmlir(%ctx) @k1 ins(%c : memref<64xf32>) outs(%a : memref<64xf32>)
        {block_size = 64 : i64, grid_size = 1 : i64, kernel_binary = "ELF"}
    // CHECK: llvm.call @wrap_rocmlir_prefill(
    // CHECK-NOT: llvm.call
    // CHECK: llvm.call @wrap_rocmlir(
    hip.rocmlir(%ctx) @k2 ins(%c : memref<64xf32>) outs(%d : memref<64xi32>)
        {block_size = 64 : i64, grid_size = 1 : i64, kernel_binary = "ELF",
         prefill = array<i64: 1, 4, 0>}
    return
  }
}

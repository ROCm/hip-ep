// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: not hip-mlir-opt --assign-op-state-slots --convert-hip-to-llvm --split-input-file %s 2>&1 | FileCheck %s

// CHECK: grouped MatMulNBits scales must match f16/f32 scale_elem_size
func.func @bf16_group_scales(%ctx: !hip.context,
                            %a: memref<1x1x64xf16, 1>,
                            %b: memref<32x2x16xui8, 1>,
                            %s: memref<32x2xbf16, 1>,
                            %y: memref<1x1x32xf16, 1>) {
  hip.matmul_nbits_group(%ctx) ins(%a : memref<1x1x64xf16, 1>)
      weights(%b : memref<32x2x16xui8, 1>)
      scales(%s : memref<32x2xbf16, 1>)
      outs(%y : memref<1x1x32xf16, 1>)
      {K = 64 : i64, N = [32], bits = 4 : i64, block_size = 32 : i64,
       accuracy_level = 4 : i64}
  return
}

// -----

// CHECK: grouped MatMulNBits byte-size ABI requires f16 or f32 activation
func.func @bf16_group_activation(%ctx: !hip.context,
                                %a: memref<1x1x64xbf16, 1>,
                                %b: memref<32x2x16xui8, 1>,
                                %s: memref<32x2xf16, 1>,
                                %y: memref<1x1x32xbf16, 1>) {
  hip.matmul_nbits_group(%ctx) ins(%a : memref<1x1x64xbf16, 1>)
      weights(%b : memref<32x2x16xui8, 1>)
      scales(%s : memref<32x2xf16, 1>)
      outs(%y : memref<1x1x32xbf16, 1>)
      {K = 64 : i64, N = [32], bits = 4 : i64, block_size = 32 : i64,
       accuracy_level = 4 : i64}
  return
}

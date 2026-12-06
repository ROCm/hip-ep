// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// hip.matmul_nbits_hc_pre_mix is a destination-passing op. One-Shot Bufferize
// must rewrite its tensor operands to memrefs and write through the init.

// RUN: hip-mlir-opt %s --one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" | FileCheck %s

// CHECK-LABEL: func.func @hc_pre_mix(
// CHECK-SAME: %[[CTX:.+]]: !hip.context, %[[A:.+]]: memref<1x8x320xf16>, %[[B:.+]]: memref<10240x10x16xui8>, %[[S:.+]]: memref<10240x10xf16>, %[[X:.+]]: memref<1x8x10240xf16>) -> memref<1x8x2560xf16> {
// CHECK: %[[OUT:.+]] = memref.alloc() {{.*}}: memref<1x8x2560xf16>
// CHECK: hip.matmul_nbits_hc_pre_mix(%[[CTX]]) ins(%[[A]], %[[B]], %[[S]], %[[X]] : memref<1x8x320xf16>, memref<10240x10x16xui8>, memref<10240x10xf16>, memref<1x8x10240xf16>) outs(%[[OUT]] : memref<1x8x2560xf16>)
// CHECK: return %[[OUT]] : memref<1x8x2560xf16>
func.func @hc_pre_mix(%ctx: !hip.context, %a: tensor<1x8x320xf16>,
                      %b: tensor<10240x10x16xui8>, %s: tensor<10240x10xf16>,
                      %x: tensor<1x8x10240xf16>) -> tensor<1x8x2560xf16> {
  %e = tensor.empty() : tensor<1x8x2560xf16>
  %y = hip.matmul_nbits_hc_pre_mix(%ctx) ins(%a, %b, %s, %x : tensor<1x8x320xf16>, tensor<10240x10x16xui8>, tensor<10240x10xf16>, tensor<1x8x10240xf16>) outs(%e : tensor<1x8x2560xf16>) {K = 320 : i64, N = 10240 : i64, bits = 4 : i64, block_size = 32 : i64, branches = 4 : i64, hidden = 2560 : i64, reduction_scale = 2.500000e-01 : f32} : tensor<1x8x2560xf16>
  return %y : tensor<1x8x2560xf16>
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
// RUN: env HIPDNN_EP_GDN_REUSE_PACK=1 HIPDNN_EP_GDN_QK_NORM=1 hip-mlir-opt --hip-promote-strided-operands %s | FileCheck %s
//
// A caller-owned view has the expected strides but is mutable. The second
// multiply must read the updated slice rather than reuse the first copy.
// CHECK-LABEL: func.func @mutable_slice
// CHECK: memref.copy
// CHECK: hip.mul
// CHECK: memref.store
// CHECK: memref.copy
// CHECK: hip.mul
func.func @mutable_slice(
    %ctx: !hip.context,
    %x: memref<1x2x16x128xf16, strided<[12288, 6144, 128, 1]>>,
    %y: memref<1x2x16x128xf16>,
    %a: memref<1x2x16x128xf16>,
    %b: memref<1x2x16x128xf16>) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1.0 : f16
  hip.mul(%ctx) ins(%x, %y : memref<1x2x16x128xf16, strided<[12288, 6144, 128, 1]>>, memref<1x2x16x128xf16>) outs(%a : memref<1x2x16x128xf16>)
  memref.store %one, %x[%zero, %zero, %zero, %zero] : memref<1x2x16x128xf16, strided<[12288, 6144, 128, 1]>>
  hip.mul(%ctx) ins(%x, %y : memref<1x2x16x128xf16, strided<[12288, 6144, 128, 1]>>, memref<1x2x16x128xf16>) outs(%b : memref<1x2x16x128xf16>)
  return
}

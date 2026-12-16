// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
// RUN: env HIPDNN_EP_BATCH_SWIGLU=0 hip-mlir-opt --hip-promote-strided-operands %s | FileCheck %s --check-prefix=OFF
// RUN: %if hip-batch-fusions %{ env HIPDNN_EP_BATCH_SWIGLU=1 hip-mlir-opt --hip-promote-strided-operands %s | FileCheck %s --check-prefix=ON %} %else %{ env HIPDNN_EP_BATCH_SWIGLU=1 hip-mlir-opt --hip-promote-strided-operands %s | FileCheck %s --check-prefix=OFF %}
//
// OFF-NOT: hipdnn_ep_batch_swiglu
// OFF-LABEL: func.func @eligible
// OFF: hip.swish
// OFF: hip.mul
// OFF-NOT: hipdnn_ep_batch_swiglu
//
// ON-LABEL: func.func @eligible
// ON: %[[G:.*]] = memref.alloc
// ON: %[[U:.*]] = memref.alloc
// ON: hip.matmul{{.*}}outs(%[[G]]
// ON: scf.if
// ON: hip.matmul{{.*}}outs(%[[U]]
// ON: llvm.call @hipdnn_ep_batch_swiglu
// ON: } else {
// ON: hip.swish
// ON: hip.matmul{{.*}}outs(%[[G]]
// ON: hip.mul
func.func @eligible(%ctx: !hip.context, %b: index, %s: index,
    %x: memref<?x?x32xf16>, %wg: memref<32x64xf16>,
    %wu: memref<32x64xf16>, %wd: memref<64x32xf16>) {
  %g = memref.alloc(%b, %s) : memref<?x?x64xf16>
  %u = memref.alloc(%b, %s) : memref<?x?x64xf16>
  %y = memref.alloc(%b, %s) : memref<?x?x64xf16>
  hip.matmul(%ctx) ins(%x, %wg : memref<?x?x32xf16>, memref<32x64xf16>) outs(%g : memref<?x?x64xf16>)
  hip.swish(%ctx) ins(%g : memref<?x?x64xf16>) outs(%u : memref<?x?x64xf16>)
  hip.matmul(%ctx) ins(%x, %wu : memref<?x?x32xf16>, memref<32x64xf16>) outs(%g : memref<?x?x64xf16>)
  hip.mul(%ctx) ins(%u, %g : memref<?x?x64xf16>, memref<?x?x64xf16>) outs(%y : memref<?x?x64xf16>)
  hip.matmul(%ctx) ins(%y, %wd : memref<?x?x64xf16>, memref<64x32xf16>) outs(%x : memref<?x?x32xf16>)
  memref.dealloc %y : memref<?x?x64xf16>
  memref.dealloc %u : memref<?x?x64xf16>
  memref.dealloc %g : memref<?x?x64xf16>
  return
}

// ON-LABEL: func.func @live_up
// ON-NOT: hipdnn_ep_batch_swiglu
// ON: hip.swish
// ON-NOT: hipdnn_ep_batch_swiglu
// ON: return
func.func @live_up(%ctx: !hip.context, %b: index, %s: index,
    %x: memref<?x?x32xf16>, %wg: memref<32x64xf16>,
    %wu: memref<32x64xf16>, %wd: memref<64x32xf16>) {
  %g = memref.alloc(%b, %s) : memref<?x?x64xf16>
  %u = memref.alloc(%b, %s) : memref<?x?x64xf16>
  %y = memref.alloc(%b, %s) : memref<?x?x64xf16>
  hip.matmul(%ctx) ins(%x, %wg : memref<?x?x32xf16>, memref<32x64xf16>) outs(%g : memref<?x?x64xf16>)
  hip.swish(%ctx) ins(%g : memref<?x?x64xf16>) outs(%u : memref<?x?x64xf16>)
  hip.matmul(%ctx) ins(%x, %wu : memref<?x?x32xf16>, memref<32x64xf16>) outs(%g : memref<?x?x64xf16>)
  hip.mul(%ctx) ins(%u, %g : memref<?x?x64xf16>, memref<?x?x64xf16>) outs(%y : memref<?x?x64xf16>)
  hip.matmul(%ctx) ins(%y, %wd : memref<?x?x64xf16>, memref<64x32xf16>) outs(%x : memref<?x?x32xf16>)
  hip.matmul(%ctx) ins(%g, %wd : memref<?x?x64xf16>, memref<64x32xf16>) outs(%x : memref<?x?x32xf16>)
  memref.dealloc %y : memref<?x?x64xf16>
  memref.dealloc %u : memref<?x?x64xf16>
  memref.dealloc %g : memref<?x?x64xf16>
  return
}

// ON-LABEL: func.func @scaled
// ON-NOT: hipdnn_ep_batch_swiglu
// ON: hip.swish
// ON-NOT: hipdnn_ep_batch_swiglu
// ON: return
func.func @scaled(%ctx: !hip.context, %b: index, %s: index,
    %x: memref<?x?x32xf16>, %wg: memref<32x64xf16>,
    %wu: memref<32x64xf16>, %wd: memref<64x32xf16>) {
  %g = memref.alloc(%b, %s) : memref<?x?x64xf16>
  %u = memref.alloc(%b, %s) : memref<?x?x64xf16>
  %y = memref.alloc(%b, %s) : memref<?x?x64xf16>
  hip.matmul(%ctx) ins(%x, %wg : memref<?x?x32xf16>, memref<32x64xf16>) outs(%g : memref<?x?x64xf16>)
  hip.swish(%ctx) ins(%g : memref<?x?x64xf16>) outs(%u : memref<?x?x64xf16>) {alpha = 0.5 : f64}
  hip.matmul(%ctx) ins(%x, %wu : memref<?x?x32xf16>, memref<32x64xf16>) outs(%g : memref<?x?x64xf16>)
  hip.mul(%ctx) ins(%u, %g : memref<?x?x64xf16>, memref<?x?x64xf16>) outs(%y : memref<?x?x64xf16>)
  hip.matmul(%ctx) ins(%y, %wd : memref<?x?x64xf16>, memref<64x32xf16>) outs(%x : memref<?x?x32xf16>)
  memref.dealloc %y : memref<?x?x64xf16>
  memref.dealloc %u : memref<?x?x64xf16>
  memref.dealloc %g : memref<?x?x64xf16>
  return
}

// ON-LABEL: func.func @vector_tail
// ON-NOT: hipdnn_ep_batch_swiglu
// ON: hip.swish
// ON-NOT: hipdnn_ep_batch_swiglu
// ON: return
func.func @vector_tail(%ctx: !hip.context, %b: index, %s: index,
    %x: memref<?x?x32xf16>, %wg: memref<32x63xf16>,
    %wu: memref<32x63xf16>, %wd: memref<63x32xf16>) {
  %g = memref.alloc(%b, %s) : memref<?x?x63xf16>
  %u = memref.alloc(%b, %s) : memref<?x?x63xf16>
  %y = memref.alloc(%b, %s) : memref<?x?x63xf16>
  hip.matmul(%ctx) ins(%x, %wg : memref<?x?x32xf16>, memref<32x63xf16>) outs(%g : memref<?x?x63xf16>)
  hip.swish(%ctx) ins(%g : memref<?x?x63xf16>) outs(%u : memref<?x?x63xf16>)
  hip.matmul(%ctx) ins(%x, %wu : memref<?x?x32xf16>, memref<32x63xf16>) outs(%g : memref<?x?x63xf16>)
  hip.mul(%ctx) ins(%u, %g : memref<?x?x63xf16>, memref<?x?x63xf16>) outs(%y : memref<?x?x63xf16>)
  hip.matmul(%ctx) ins(%y, %wd : memref<?x?x63xf16>, memref<63x32xf16>) outs(%x : memref<?x?x32xf16>)
  memref.dealloc %y : memref<?x?x63xf16>
  memref.dealloc %u : memref<?x?x63xf16>
  memref.dealloc %g : memref<?x?x63xf16>
  return
}

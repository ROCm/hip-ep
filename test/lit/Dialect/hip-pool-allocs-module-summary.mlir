// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
// With an outlined body, the module holds two pooled functions. The module's
// pool summary (read by hip-generate-interface to size pool 0 at session start)
// must be @main_graph's, whatever the function order and with or without
// threading. hip-pool-allocs records each function's summary on that function
// and hip-collect-pool-metadata copies @main_graph's to the module. When the
// pass wrote the module directly, the last function to run won: here the
// body, single-threaded.

// RUN: hip-mlir-opt --mlir-disable-threading --hip-pool-allocs --hip-collect-pool-metadata %s | FileCheck %s
// RUN: hip-mlir-opt --hip-pool-allocs --hip-collect-pool-metadata %s | FileCheck %s

// CHECK: module attributes {hipdnn.buffer_count = 2 : i64, hipdnn.buffer_offsets = [0, 256], hipdnn.pool_size = 512 : i64} {
// CHECK-NOT: hipdnn.
// CHECK-LABEL: func.func @main_graph
// CHECK: hip.get_pool
// CHECK-LABEL: func.func private @main_graph_if_then_n0
// CHECK-NOT: hipdnn.
// CHECK: hip.get_pool

// Two pooled buffers: 512 bytes, offsets [0, 256].
func.func @main_graph(
    %ctx: !hip.context,
    %a: memref<8x8xf32, strided<[?, ?], offset: ?>>,
    %b: memref<8x8xf32, strided<[?, ?], offset: ?>>) -> memref<8x8xf32> {
  %alloc0 = memref.alloc() : memref<8x8xf32>
  hip.matmul(%ctx) ins(%a, %b : memref<8x8xf32, strided<[?, ?], offset: ?>>, memref<8x8xf32, strided<[?, ?], offset: ?>>) outs(%alloc0 : memref<8x8xf32>)
  %alloc1 = memref.alloc() : memref<8x8xf32>
  hip.miopen.softmax(%ctx) ins(%alloc0 : memref<8x8xf32>) outs(%alloc1 : memref<8x8xf32>)
  return %alloc1 : memref<8x8xf32>
}

// One pooled buffer: 256 bytes, offsets [0]. Last in module order.
func.func private @main_graph_if_then_n0(
    %ctx: !hip.context,
    %a: memref<8x8xf32, strided<[?, ?], offset: ?>>,
    %b: memref<8x8xf32, strided<[?, ?], offset: ?>>) -> memref<8x8xf32> {
  %alloc0 = memref.alloc() : memref<8x8xf32>
  hip.matmul(%ctx) ins(%a, %b : memref<8x8xf32, strided<[?, ?], offset: ?>>, memref<8x8xf32, strided<[?, ?], offset: ?>>) outs(%alloc0 : memref<8x8xf32>)
  return %alloc0 : memref<8x8xf32>
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-plan-prefill-workspace %s | FileCheck %s
// RUN: %python -c "import sys; print(open(sys.argv[1]).read().replace('disk_resident','ordinary_weight'))" %s | hip-mlir-opt --hip-plan-prefill-workspace | FileCheck %s --check-prefix=RESIDENT

module {
  memref.global "private" @w : memref<4x64x16xui8> {hip.external_data = {disk_resident}}
  func.func private @read_mask_width() -> index
  func.func @main_graph(%ctx: !hip.context, %chunk: index, %mask: memref<1x?xi64>,
      %routing: memref<?x4xf16>, %s1: memref<4x64x2xf16>,
      %w2: memref<4x64x8xui8>, %s2: memref<4x64x1xf16>,
      %start: memref<1xi64>, %end: memref<1xi64>, %axes: memref<1xi64>,
      %output: memref<1x?x64xf16>) {
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %c128 = arith.constant 128 : index
    %bytes = arith.muli %chunk, %c128 : index
    %p0 = hip.get_pool(%ctx, %bytes) : memref<?xi8>
    %x = memref.view %p0[%c0][%chunk] : memref<?xi8> to memref<1x?x64xf16>
    %w = memref.get_global @w : memref<4x64x16xui8>
    hip.qmoe(%ctx) ins(%x, %routing, %w, %s1, %w2, %s2 : memref<1x?x64xf16>, memref<?x4xf16>, memref<4x64x16xui8>, memref<4x64x2xf16>, memref<4x64x8xui8>, memref<4x64x1xf16>) outs(%output : memref<1x?x64xf16>) {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32, activation_type = "swiglu", block_size = 32 : i64, expert_weight_bits = 2 : i64, k = 2 : i64, normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64, swiglu_limit = 7.0 : f32, use_sparse_mixer = 0 : i64}
    %width = func.call @read_mask_width() : () -> index
    %size = arith.muli %width, %c8 : index
    %p1 = hip.get_pool(%ctx, %size) {domain_id = 1 : i64} : memref<?xi8>
    %out = memref.view %p1[%c0][%width] : memref<?xi8> to memref<1x?xi64>
    hip.slice(%ctx) ins(%mask, %start, %end : memref<1x?xi64>, memref<1xi64>, memref<1xi64>) axes(%axes : memref<1xi64>) outs(%out : memref<1x?xi64>)
    return
  }
}

// CHECK-LABEL: func.func @main_graph(
// CHECK: hip.get_pool
// CHECK: %[[EST:.*]] = arith.muli %arg1,
// CHECK: call @hipdnn_ep_plan_graph_pool({{.*}}, %[[EST]])
// CHECK: hip.qmoe
// CHECK: %[[WIDTH:.*]] = call @read_mask_width()
// CHECK: %[[SIZE:.*]] = arith.muli %[[WIDTH]],
// CHECK: %[[OK:.*]] = arith.cmpi eq, %[[WIDTH]], %arg1
// CHECK: %[[REQUEST:.*]] = arith.select %[[OK]], %[[EST]], %[[SIZE]]
// CHECK: hip.get_pool(%arg0, %[[REQUEST]])
// RESIDENT-NOT: call @hipdnn_ep_plan_graph_pool

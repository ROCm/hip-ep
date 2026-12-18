// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-plan-prefill-workspace %s | FileCheck %s
// RUN: hip-mlir-opt --hip-plan-prefill-workspace --convert-arith-to-llvm %s | FileCheck %s --check-prefix=LLVM-ARITH
// RUN: %python -c "import sys; print(open(sys.argv[1]).read().replace('disk_resident','ordinary_weight'))" %s | hip-mlir-opt --hip-plan-prefill-workspace | FileCheck %s --check-prefix=RESIDENT
// RUN: %python -c "import sys; print(open(sys.argv[1]).read().replace('arith.muli %elements, %c8','arith.subi %chunk, %width'))" %s | hip-mlir-opt --hip-plan-prefill-workspace | FileCheck %s --check-prefix=UNPROVEN
// RUN: %python -c "import sys; print(open(sys.argv[1]).read().replace('arith.minsi %floor_end, %mask_width','arith.addi %floor_end, %mask_width'))" %s | hip-mlir-opt --hip-plan-prefill-workspace | FileCheck %s --check-prefix=UNBOUNDED-WIDTH
// RUN: %python -c "import sys; print(open(sys.argv[1]).read().replace('hip.get_pool(%ctx, '+chr(37)+'size)','hip.get_pool(%ctx, %bytes)',1))" %s | hip-mlir-opt --hip-plan-prefill-workspace | FileCheck %s --check-prefix=EXACT

module {
  memref.global "private" @w : memref<4x64x16xui8> {hip.external_data = {disk_resident}}
  func.func private @read_mask_width() -> index
  func.func @main_graph(%ctx: !hip.context, %chunk: index, %mask: memref<1x?xi64>,
      %routing: memref<?x4xf16>, %s1: memref<4x64x2xf16>,
      %w2: memref<4x64x8xui8>, %s2: memref<4x64x1xf16>,
      %start: memref<1xi64>, %end: memref<1xi64>, %axes: memref<1xi64>,
      %output: memref<1x?x64xf16>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c128 = arith.constant 128 : index
    %broadcast_input = arith.cmpi eq, %chunk, %c1 : index
    %bytes = arith.muli %chunk, %c128 : index
    %p0 = hip.get_pool(%ctx, %bytes) : memref<?xi8>
    %x = memref.view %p0[%c0][%chunk] : memref<?xi8> to memref<1x?x64xf16>
    %w = memref.get_global @w : memref<4x64x16xui8>
    hip.qmoe(%ctx) ins(%x, %routing, %w, %s1, %w2, %s2 : memref<1x?x64xf16>, memref<?x4xf16>, memref<4x64x16xui8>, memref<4x64x2xf16>, memref<4x64x8xui8>, memref<4x64x1xf16>) outs(%output : memref<1x?x64xf16>) {activation_alpha = 1.0 : f32, activation_beta = 0.0 : f32, activation_type = "swiglu", block_size = 32 : i64, expert_weight_bits = 2 : i64, k = 2 : i64, normalize_routing_weights = 1 : i64, swiglu_fusion = 1 : i64, swiglu_limit = 7.0 : f32, use_sparse_mixer = 0 : i64}
    %raw_width = func.call @read_mask_width() : () -> index
    %mask_width = memref.dim %mask, %c1 : memref<1x?xi64>
    %floor_end = arith.maxsi %raw_width, %c0 : index
    %end_index = arith.minsi %floor_end, %mask_width : index
    %span = arith.subi %end_index, %c1 : index
    %length = arith.maxsi %span, %c0 : index
    %is_empty = arith.cmpi eq, %length, %c0 : index
    %width = arith.select %is_empty, %mask_width, %length : index
    %broadcast_mask = arith.cmpi eq, %width, %c1 : index
    %mask_or_chunk = arith.select %broadcast_mask, %chunk, %width : index
    %query_width = arith.select %broadcast_input, %mask_or_chunk, %chunk : index
    %elements = arith.addi %width, %query_width : index
    %size = arith.muli %elements, %c8 : index
    %p1 = hip.get_pool(%ctx, %size) {domain_id = 1 : i64} : memref<?xi8>
    %out = memref.view %p1[%c0][%width] : memref<?xi8> to memref<1x?xi64>
    hip.slice(%ctx) ins(%mask, %start, %end : memref<1x?xi64>, memref<1xi64>, memref<1xi64>) axes(%axes : memref<1xi64>) outs(%out : memref<1x?xi64>)
    return
  }
}

// CHECK-LABEL: func.func @main_graph(
// CHECK: %[[BROADCAST:.*]] = arith.cmpi eq, %arg1,
// CHECK: hip.get_pool
// The mask extent bounds both a wider slice and the empty-slice allocation.
// CHECK: %[[MASK_WIDTH:.*]] = memref.dim %arg2,
// CHECK: %[[MAX_WIDTH:.*]] = arith.maxui %arg1, %[[MASK_WIDTH]]
// CHECK: %[[QUERY_WIDTH:.*]] = arith.select %[[BROADCAST]], %[[MAX_WIDTH]], %arg1
// CHECK: %[[SUM:.*]] = arith.addi %[[MASK_WIDTH]], %[[QUERY_WIDTH]]
// CHECK: arith.cmpi ult, %[[SUM]], %[[MASK_WIDTH]]
// CHECK: arith.muli
// CHECK: arith.cmpi ugt,
// CHECK: call @hipdnn_ep_plan_graph_pool({{.*}}) : (!hip.context, i64, i64) -> ()
// CHECK: hip.qmoe
// CHECK: call @read_mask_width()
// CHECK: %[[SPAN:.*]] = arith.subi {{.*}} : index
// CHECK: %[[LENGTH:.*]] = arith.maxsi %[[SPAN]],
// CHECK: %[[WIDTH:.*]] = arith.select {{.*}}, %[[LENGTH]] : index
// CHECK: %[[ELEMENTS:.*]] = arith.addi %[[WIDTH]],
// CHECK: %[[SIZE:.*]] = arith.muli %[[ELEMENTS]],
// CHECK-NEXT: {{.*}}hip.get_pool(%arg0, %[[SIZE]])
// RESIDENT-NOT: call @hipdnn_ep_plan_graph_pool
// UNPROVEN-LABEL: func.func @main_graph(
// UNPROVEN-NOT: call @hipdnn_ep_plan_graph_pool
// UNPROVEN: %[[OTHER:.*]] = arith.subi %arg1,
// UNPROVEN-NEXT: {{.*}}hip.get_pool(%arg0, %[[OTHER]])
// UNPROVEN-NOT: call @hipdnn_ep_plan_graph_pool
// UNBOUNDED-WIDTH-LABEL: func.func @main_graph(
// UNBOUNDED-WIDTH-NOT: call @hipdnn_ep_plan_graph_pool
// UNBOUNDED-WIDTH: hip.qmoe
// UNBOUNDED-WIDTH-NOT: call @hipdnn_ep_plan_graph_pool
// UNBOUNDED-WIDTH: hip.slice
// EXACT-LABEL: func.func @main_graph(
// EXACT: %[[BYTES:.*]] = arith.muli %arg1,
// EXACT: %[[BYTES_I64:.*]] = arith.index_castui %[[BYTES]] : index to i64
// EXACT: call @hipdnn_ep_plan_graph_pool(%arg0, {{.*}}, %[[BYTES_I64]])
// EXACT: hip.qmoe
// EXACT: hip.get_pool(%arg0, %[[BYTES]])
// LLVM-ARITH-LABEL: func.func @main_graph(
// LLVM-ARITH: llvm.icmp "ult"
// LLVM-ARITH: llvm.icmp "ugt"
// LLVM-ARITH: call @hipdnn_ep_plan_graph_pool

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-plan-prefill-workspace --split-input-file %s | FileCheck %s

// Size both retained domains before any inference. Dynamic inputs come
// from the model envelope even when the first call has a single token.
module {
  func.func @main_graph(%ctx: !hip.context, %data: memref<?x?xi64>) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %eight = arith.constant 8 : index
    %b = memref.dim %data, %zero : memref<?x?xi64>
    %t = memref.dim %data, %one : memref<?x?xi64>
    %n = arith.muli %b, %t : index
    %bytes = arith.muli %n, %eight : index
    %first = hip.get_pool(%ctx, %bytes) : memref<?xi8>
    %second = hip.get_pool(%ctx, %n) {domain_id = 1 : i64} : memref<?xi8>
    return
  }
}
// CHECK-LABEL: func.func @inference_model_workspace_layouts(
// CHECK-SAME: %arg0: index, %arg1: index, %arg2: index
// CHECK: arith.muli %arg0, %arg1
// CHECK: arith.cmpi ugt
// CHECK: arith.constant 512 : index
// CHECK: arith.cmpi ult
// CHECK: arith.constant 512 : index
// CHECK: arith.select
// CHECK: return

// -----

// Unknown data-dependent expressions cannot be guessed from a prompt.
module {
  func.func @main_graph(%ctx: !hip.context, %unknown: index) {
    %pool = hip.get_pool(%ctx, %unknown) : memref<?xi8>
    return
  }
}
// CHECK-LABEL: func.func @inference_model_workspace_layouts(
// CHECK: %[[BAD:.*]] = arith.constant -1 : index
// CHECK: return %[[BAD]] : index

// -----

// A data-dependent slice of the empty image tensor has zero capacity. The
// pool still reserves space for buffers sized from the text input.
module {
  func.func @main_graph(%ctx: !hip.context, %tokens: memref<?x?xi64>,
                        %features: memref<?x4096xf16> {onnx.name = "image_features"},
                        %count: memref<i32>) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %hidden = arith.constant 4096 : index
    %batch = memref.dim %tokens, %zero : memref<?x?xi64>
    %chunk = memref.dim %tokens, %one : memref<?x?xi64>
    %rows = memref.dim %features, %zero : memref<?x4096xf16>
    %extent = arith.muli %rows, %hidden overflow<nsw> : index
    %start = arith.minsi %extent, %zero : index
    %read = hip.readback_dim(%ctx, %count : memref<i32>) -> index
    %end = arith.maxsi %read, %zero : index
    %clamped = arith.minsi %end, %extent : index
    %span = arith.subi %clamped, %start : index
    %len = arith.maxsi %span, %zero : index
    %empty = arith.cmpi eq, %len, %zero : index
    %capacity = arith.select %empty, %extent, %len : index
    %text = arith.muli %batch, %chunk : index
    %bytes = arith.addi %text, %capacity : index
    %pool = hip.get_pool(%ctx, %bytes) : memref<?xi8>
    return
  }
}
// CHECK-LABEL: func.func @inference_model_workspace_layouts(
// CHECK: arith.muli %arg0, %arg1
// CHECK: %[[LIMIT:.*]] = arith.select
// CHECK: return %[[LIMIT]] : index

// -----

// The dense decoder's position IDs use [3, batch, chunk], and its attention
// mask covers the context. Shape lowering clamps the flattened extent via i64.
module {
  func.func @main_graph(%ctx: !hip.context,
                        %positions: memref<3x?x?xi64> {onnx.name = "position_ids"},
                        %mask: memref<?x?xi64> {onnx.name = "attention_mask"}) {
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %zero = arith.constant 0 : i64
    %batch = memref.dim %positions, %one : memref<3x?x?xi64>
    %chunk = memref.dim %positions, %two : memref<3x?x?xi64>
    %stride = memref.dim %mask, %one : memref<?x?xi64>
    %rows = arith.muli %batch, %chunk : index
    %widened = arith.index_cast %rows : index to i64
    %positive = arith.maxsi %widened, %zero : i64
    %positions_bytes = arith.index_cast %positive : i64 to index
    %bytes = arith.addi %positions_bytes, %stride : index
    %pool = hip.get_pool(%ctx, %bytes) : memref<?xi8>
    return
  }
}
// CHECK-LABEL: func.func @inference_model_workspace_layouts(
// CHECK: %[[ROWS:.*]] = arith.muli %arg0, %arg1
// CHECK: arith.addi %[[ROWS]], %arg2
// CHECK: %[[LIMIT:.*]] = arith.select
// CHECK: return %[[LIMIT]] : index

// -----

// Only the named present with a matching past input is caller-owned.
module {
  func.func @main_graph(%ctx: !hip.context,
                        %past: memref<64xi8> {onnx.name = "past_key_values.0.key"})
      attributes {hip.onnx_output_names = ["logits", "present.0.key", "present.1.key"]} {
    %logits = hip.alloc_output(%ctx) {out_idx = 0 : i64} : memref<4xi8>
    %present = hip.alloc_output(%ctx) {out_idx = 1 : i64} : memref<64xi8>
    %unpaired = hip.alloc_output(%ctx) {out_idx = 2 : i64} : memref<8xi8>
    return
  }
}
// CHECK-LABEL: func.func @inference_model_workspace_layouts(
// CHECK: %[[SIZE:.*]] = arith.constant 24 : index
// CHECK: return %[[SIZE]] : index

// -----

module {
  func.func @main_graph(%ctx: !hip.context, %a: memref<2x64x320xf16, 1>,
                        %b: memref<10240x10x16xui8, 1>,
                        %scales: memref<10240x10xf16, 1>,
                        %streams: memref<2x64x10240xf16, 1>,
                        %out: memref<2x64x2560xf16, 1>) {
    hip.matmul_nbits_hc_pre_mix(%ctx) ins(%a, %b, %scales, %streams :
        memref<2x64x320xf16, 1>, memref<10240x10x16xui8, 1>,
        memref<10240x10xf16, 1>, memref<2x64x10240xf16, 1>)
        outs(%out : memref<2x64x2560xf16, 1>)
        {K = 320 : i64, N = 10240 : i64, bits = 4 : i64, block_size = 32 : i64,
         branches = 4 : i64, hidden = 2560 : i64, reduction_scale = 0.25 : f32}
    return
  }
}
// CHECK: func.func private @hipdnn_ep_matmul_workspace_size(index, index, index, index, index) -> index
// CHECK-LABEL: func.func @inference_model_workspace_layouts(
// CHECK: %[[ROWS:.*]] = arith.constant 128 : index
// CHECK: call @hipdnn_ep_matmul_workspace_size({{.*}}, %[[ROWS]], {{.*}})
// CHECK: call @hipdnn_ep_matmul_workspace_size({{.*}}, %[[ROWS]], {{.*}})
// CHECK: return

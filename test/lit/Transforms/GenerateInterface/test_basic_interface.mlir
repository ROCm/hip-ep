// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
// ============================================================================
// TEST: GenerateInterface pass creates C-ABI wrapper functions.
//
// Input: HIP dialect IR with an output-allocator @main_graph using
// !hip.context and memref types. Outputs are allocated in-graph via
// hip.alloc_output (2-arg ABI); there are no output out-params.
// The hip-to-llvm-pipeline lowers this through:
//   1. convert-hip-to-llvm (func/memref → LLVM, transformMainFunction wraps
//      the expanded memref signature to the 2-pointer (ctx, inputs) C ABI)
//   2. generate-interface (creates inference_init/compute/cleanup wrappers)
//
// Verifies:
//   1. Four wrapper functions are generated.
//   2. inference_init forwards the borrowed config pointer to
//      hipdnn_ep_state_init_with_fs.
//   3. inference_compute stages inputs and calls main_graph (outputs
//      allocated in-graph).
//   4. inference_cleanup calls hipdnn_ep_state_cleanup.
//   5. Metadata blob is embedded as a global constant.
// ============================================================================

// RUN: hip-mlir-opt --hip-to-llvm-pipeline %s 2>&1 | FileCheck %s

// --- Metadata blob embedded ---
// CHECK: llvm.mlir.global internal constant @__metadata_blob

// --- inference_init calls state init, forwarding the C config pointer ---
// CHECK-LABEL: llvm.func @inference_init(
// CHECK-SAME:  %[[OUT:[^:]+]]: !llvm.ptr, %[[FS:[^:]+]]: !llvm.ptr, %[[CFG:[^:]+]]: !llvm.ptr) -> i32
// CHECK:   %[[RC:[0-9]+]] = llvm.call @hipdnn_ep_state_init_with_fs(%[[OUT]], %[[FS]], %{{.*}}, %{{.*}}, %[[CFG]])
// CHECK-NEXT:   %[[ZERO:[0-9]+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT:   %[[FAILED:[0-9]+]] = llvm.icmp "ne" %[[RC]], %[[ZERO]] : i32
// CHECK-NEXT:   llvm.cond_br %[[FAILED]], ^[[ERR:bb[0-9]+]], ^[[OK:bb[0-9]+]]
// CHECK-NEXT: ^[[OK]]:
// CHECK-NEXT:   %[[STATE:[0-9]+]] = llvm.load %[[OUT]] : !llvm.ptr -> !llvm.ptr
// CHECK-NEXT:   llvm.call @hipdnn_ep_log_device_memory(%[[STATE]]) : (!llvm.ptr) -> ()
// CHECK-NEXT:   llvm.return %[[RC]] : i32
// CHECK-NEXT: ^[[ERR]]:
// CHECK-NEXT:   llvm.return %[[RC]] : i32

// --- inference_compute stages inputs and calls main_graph (2-arg ABI) ---
// CHECK-LABEL: llvm.func @inference_compute
// CHECK-SAME:  -> i32
// CHECK:   llvm.call @hipdnn_ep_tensor_prepare_input
// CHECK:   llvm.call @main_graph
// CHECK:   llvm.call @hipdnn_ep_stream_sync
// CHECK:   llvm.call @hipdnn_ep_state_read_and_clear_error_flag

// --- inference_cleanup calls state cleanup ---
// CHECK-LABEL: llvm.func @inference_cleanup
// CHECK-SAME:  -> i32
// CHECK:   llvm.call @hipdnn_ep_state_cleanup

// --- inference_get_metadata_json returns metadata pointer ---
// CHECK-LABEL: llvm.func @inference_get_metadata_json
// CHECK:   llvm.mlir.addressof @__metadata_json

module attributes {
  hipdnn.input_count = 1 : i64,
  hipdnn.input_shapes = [array<i64: 8>],
  hipdnn.input_element_sizes = array<i64: 4>,
  hipdnn.output_count = 1 : i64,
  hipdnn.output_shapes = [array<i64: 8>],
  hipdnn.output_element_sizes = array<i64: 4>,
  hipdnn.pool_size = 0 : i64,
  hipdnn.buffer_offsets = [],
  hipdnn.buffer_count = 0 : i64
} {
  func.func @main_graph(%ctx: !hip.context,
                        %in: memref<8xf32>) -> memref<8xf32> {
    %out = hip.alloc_output(%ctx) {out_idx = 0 : i64} : memref<8xf32>
    return %out : memref<8xf32>
  }
}

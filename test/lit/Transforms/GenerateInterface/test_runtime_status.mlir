// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-to-llvm-pipeline %s | FileCheck %s

// Verify the failure edge bypasses the next wrapper, reaches the control-flow
// caller, and returns the original status even if stream synchronization fails.
module attributes {hipdnn.input_count = 0 : i64, hipdnn.input_shapes = [],
                   hipdnn.output_count = 0 : i64, hipdnn.output_shapes = []} {
  llvm.func @malloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @wrap_first(!llvm.ptr) -> i32
  llvm.func @wrap_second(!llvm.ptr) -> i32
  llvm.func @wrap_gemm_typed(!llvm.ptr) -> i32
  llvm.func @wrap_matmul_typed(!llvm.ptr) -> i32
  llvm.func @wrap_matmul_broadcast_typed(!llvm.ptr) -> i32
  llvm.func @plugin_status(!llvm.ptr) -> i32
  llvm.func @hipdnn_ep_run_if(!llvm.ptr, !llvm.ptr) -> i32
  llvm.func @hipdnn_ep_get_pool_base(!llvm.ptr, i32, i64) -> !llvm.ptr

  // CHECK-LABEL: llvm.func private @branch(
  // CHECK-SAME: -> i32
  // CHECK: %[[FIRST:.*]] = llvm.call @wrap_first
  // CHECK-NEXT: %[[ZERO:.*]] = llvm.mlir.zero : i32
  // CHECK-NEXT: %[[FAILED:.*]] = llvm.icmp "ne" %[[FIRST]], %[[ZERO]] : i32
  // CHECK-NEXT: llvm.cond_br %[[FAILED]], ^[[BRANCH_ERR:bb[0-9]+]](%[[FIRST]] : i32), ^[[NEXT:bb[0-9]+]]
  // CHECK-NEXT: ^[[NEXT]]:
  // CHECK-NEXT: %[[SECOND:.*]] = llvm.call @wrap_second
  // CHECK: llvm.cond_br {{.*}}, ^[[BRANCH_ERR]](%[[SECOND]] : i32),
  // CHECK: ^[[BRANCH_ERR]](%[[ERR:.*]]: i32):
  // CHECK-NEXT: llvm.return %[[ERR]] : i32
  llvm.func private @branch(%state: !llvm.ptr) {
    %first = llvm.call @wrap_first(%state) : (!llvm.ptr) -> i32
    %second = llvm.call @wrap_second(%state) : (!llvm.ptr) -> i32
    llvm.return
  }

  // CHECK-LABEL: llvm.func private @branch_trampoline(
  // CHECK: %[[BRANCH:.*]] = llvm.call @branch{{.*}} -> i32
  // CHECK-NEXT: llvm.return %[[BRANCH]] : i32
  llvm.func private @branch_trampoline(%state: !llvm.ptr) -> i32 {
    llvm.call @branch(%state) {hip.forward_graph_status} : (!llvm.ptr) -> ()
    %zero = llvm.mlir.constant(0 : i32) : i32
    llvm.return %zero : i32
  }

  // CHECK-LABEL: llvm.func private @main_graph(
  // CHECK: %[[BODY:.*]] = llvm.call @main_graph_internal{{.*}} -> i32
  // CHECK-NEXT: llvm.return %[[BODY]] : i32

  // CHECK-LABEL: llvm.func private @main_graph_internal(
  // CHECK-SAME: -> i32
  // CHECK: %[[HOST:.*]] = llvm.call @hipdnn_ep_graph_host_alloc(%[[HEAD:[^,]+]],
  // CHECK: %[[DRIVER:.*]] = llvm.call @hipdnn_ep_run_if
  // CHECK: llvm.cond_br {{.*}}, ^[[GRAPH_ERR:bb[0-9]+]](%[[DRIVER]] : i32), ^[[SUCCESS:bb[0-9]+]]
  // CHECK-NEXT: ^[[SUCCESS]]:
  // CHECK-NEXT: %[[POOL:.*]] = llvm.call @hipdnn_ep_get_pool_base
  // CHECK-NEXT: %[[NULL:.*]] = llvm.mlir.zero : !llvm.ptr
  // CHECK-NEXT: %[[NO_POOL:.*]] = llvm.icmp "eq" %[[POOL]], %[[NULL]] : !llvm.ptr
  // CHECK-NEXT: %[[ALLOC_FAILED:.*]] = llvm.mlir.constant(-100 : i32) : i32
  // CHECK-NEXT: llvm.cond_br %[[NO_POOL]], ^[[GRAPH_ERR]](%[[ALLOC_FAILED]] : i32), ^[[HAVE_POOL:bb[0-9]+]]
  // CHECK-NEXT: ^[[HAVE_POOL]]:
  // CHECK-NEXT: %[[PLUGIN:.*]] = llvm.call @plugin_status
  // CHECK: llvm.cond_br {{.*}}, ^[[GRAPH_ERR]](%[[PLUGIN]] : i32),
  // CHECK: %[[GEMM:.*]] = llvm.call @wrap_gemm_typed
  // CHECK-NEXT: %[[GEMM_ZERO:.*]] = llvm.mlir.zero : i32
  // CHECK-NEXT: %[[GEMM_FAILED:.*]] = llvm.icmp "ne" %[[GEMM]], %[[GEMM_ZERO]] : i32
  // CHECK-NEXT: llvm.cond_br %[[GEMM_FAILED]], ^[[GRAPH_ERR]](%[[GEMM]] : i32),
  // CHECK: %[[MATMUL:.*]] = llvm.call @wrap_matmul_typed
  // CHECK-NEXT: %[[MATMUL_ZERO:.*]] = llvm.mlir.zero : i32
  // CHECK-NEXT: %[[MATMUL_FAILED:.*]] = llvm.icmp "ne" %[[MATMUL]], %[[MATMUL_ZERO]] : i32
  // CHECK-NEXT: llvm.cond_br %[[MATMUL_FAILED]], ^[[GRAPH_ERR]](%[[MATMUL]] : i32),
  // CHECK: %[[BROADCAST:.*]] = llvm.call @wrap_matmul_broadcast_typed
  // CHECK-NEXT: %[[BROADCAST_ZERO:.*]] = llvm.mlir.zero : i32
  // CHECK-NEXT: %[[BROADCAST_FAILED:.*]] = llvm.icmp "ne" %[[BROADCAST]], %[[BROADCAST_ZERO]] : i32
  // CHECK-NEXT: llvm.cond_br %[[BROADCAST_FAILED]], ^[[GRAPH_ERR]](%[[BROADCAST]] : i32),
  // CHECK: llvm.call @hipdnn_ep_graph_host_free(%[[HOST]])
  // CHECK: ^[[GRAPH_ERR]](%[[GRAPH_RC:.*]]: i32):
  // CHECK-NEXT: llvm.call @hipdnn_ep_graph_host_cleanup({{.*}}, %[[HEAD]])
  // CHECK-NEXT: llvm.return %[[GRAPH_RC]] : i32
  llvm.func @main_graph(%state: !llvm.ptr) {
    %size = llvm.mlir.constant(8 : i64) : i64
    %buf = llvm.call @malloc(%size) : (i64) -> !llvm.ptr
    %callback = llvm.mlir.addressof @branch_trampoline : !llvm.ptr
    %rc = llvm.call @hipdnn_ep_run_if(%state, %callback) : (!llvm.ptr, !llvm.ptr) -> i32
    %domain = llvm.mlir.constant(0 : i32) : i32
    %pool = llvm.call @hipdnn_ep_get_pool_base(%state, %domain, %size) : (!llvm.ptr, i32, i64) -> !llvm.ptr
    %plugin = llvm.call @plugin_status(%state) {hip.runtime_status} : (!llvm.ptr) -> i32
    // Typed custom entries use the same checked-call rule as all wrap_* names.
    %gemm = llvm.call @wrap_gemm_typed(%state) : (!llvm.ptr) -> i32
    %matmul = llvm.call @wrap_matmul_typed(%state) : (!llvm.ptr) -> i32
    %broadcast = llvm.call @wrap_matmul_broadcast_typed(%state) : (!llvm.ptr) -> i32
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.return
  }

}

// CHECK-LABEL: llvm.func @inference_compute(
// CHECK: %[[ERROR_PTR:.*]] = llvm.alloca {{.*}} x i32
// CHECK: ^[[CLEANUP:bb[0-9]+]]:
// CHECK-NEXT: %[[COMPUTE_RC:.*]] = llvm.load %[[ERROR_PTR]]
// CHECK-NEXT: llvm.return %[[COMPUTE_RC]] : i32
// CHECK-NEXT: ^[[DRAIN:bb[0-9]+]]:
// CHECK-NEXT: llvm.call @hipdnn_ep_stream_sync
// CHECK-NEXT: llvm.br ^[[CLEANUP]]
// CHECK: %[[MAIN:.*]] = llvm.call @main_graph
// CHECK: llvm.icmp "ne" %[[MAIN]],
// CHECK-NEXT: llvm.cond_br {{.*}}, ^[[SAVE:bb[0-9]+]],
// CHECK: ^[[SAVE]]:
// CHECK-NEXT: llvm.store %[[MAIN]], %[[ERROR_PTR]]
// CHECK-NEXT: llvm.br ^[[DRAIN]]

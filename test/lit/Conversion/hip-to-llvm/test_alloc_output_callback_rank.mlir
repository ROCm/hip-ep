// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
// Verify that AllocOutputOpLowering checks the final callback rank against
// module metadata `hipdnn.output_shapes` for @main_graph even after FuncToLLVM
// has moved the function body into llvm.func during applyPartialConversion.

// RUN: hip-mlir-opt %s --split-input-file --convert-hip-to-llvm --verify-diagnostics | FileCheck %s

// Negative: 4D hip.alloc_output in @main_graph without ABI mapping against 2D
// metadata must fail compilation and report slot, actual rank, and expected rank.
module attributes {hipdnn.output_shapes = [array<i64: 12800, 4>]} {
  func.func @main_graph(%ctx: !hip.context, %h: index, %w: index, %b: index)
      -> memref<?x?x?x8xf32> {
    // expected-error @below {{hip.alloc_output callback rank 4 does not match hipdnn.output_shapes[0] rank 2}}
    // expected-error @below {{failed to legalize operation 'hip.alloc_output'}}
    %out = hip.alloc_output(%ctx, %h, %w, %b) {out_idx = 0 : i64} : memref<?x?x?x8xf32>
    return %out : memref<?x?x?x8xf32>
  }
}

// -----

// Negative: out_idx out of bounds for hipdnn.output_shapes must fail.
module attributes {hipdnn.output_shapes = [array<i64: 12800, 4>]} {
  func.func @main_graph(%ctx: !hip.context) -> memref<12800x4xf32> {
    // expected-error @below {{hip.alloc_output out_idx 2 is out of bounds for hipdnn.output_shapes (size 1)}}
    // expected-error @below {{failed to legalize operation 'hip.alloc_output'}}
    %out = hip.alloc_output(%ctx) {out_idx = 2 : i64} : memref<12800x4xf32>
    return %out : memref<12800x4xf32>
  }
}

// -----

// Negative: malformed hipdnn.output_shapes attribute type must fail.
module attributes {hipdnn.output_shapes = 42 : i64} {
  func.func @main_graph(%ctx: !hip.context) -> memref<12800x4xf32> {
    // expected-error @below {{hipdnn.output_shapes attribute must be an ArrayAttr}}
    // expected-error @below {{failed to legalize operation 'hip.alloc_output'}}
    %out = hip.alloc_output(%ctx) {out_idx = 0 : i64} : memref<12800x4xf32>
    return %out : memref<12800x4xf32>
  }
}

// -----

// Negative: non-DenseI64ArrayAttr entry inside hipdnn.output_shapes must fail.
module attributes {hipdnn.output_shapes = ["bad"]} {
  func.func @main_graph(%ctx: !hip.context) -> memref<12800x4xf32> {
    // expected-error @below {{hipdnn.output_shapes[0] must be a DenseI64ArrayAttr}}
    // expected-error @below {{failed to legalize operation 'hip.alloc_output'}}
    %out = hip.alloc_output(%ctx) {out_idx = 0 : i64} : memref<12800x4xf32>
    return %out : memref<12800x4xf32>
  }
}

// -----

// Positive: valid collapse ABI mapping (4D internal -> 2D callback) matches 2D metadata.
// CHECK-LABEL: llvm.func @main_graph
// CHECK:       llvm.alloca %{{.*}} x !llvm.array<2 x i64>
// CHECK:       llvm.call @hipdnn_ep_alloc_output
module attributes {hipdnn.output_shapes = [array<i64: -9223372036854775808, 8>]} {
  func.func @main_graph(%ctx: !hip.context, %h: index, %w: index, %b: index)
      -> memref<?x?x?x8xf32> {
    %out = hip.alloc_output(%ctx, %h, %w, %b) {
        hipdnn.abi_groups = array<i64: 3, 1>,
        hipdnn.abi_shape = array<i64: -9223372036854775808, 8>,
        out_idx = 0 : i64} : memref<?x?x?x8xf32>
    return %out : memref<?x?x?x8xf32>
  }
}

// -----

// Positive: valid static ABI mapping (3D static internal -> 2D static callback)
// with empty abi_groups matches 2D metadata.
// CHECK-LABEL: llvm.func @main_graph
// CHECK:       llvm.alloca %{{.*}} x !llvm.array<2 x i64>
// CHECK:       llvm.call @hipdnn_ep_alloc_output
module attributes {hipdnn.output_shapes = [array<i64: 8, 8>]} {
  func.func @main_graph(%ctx: !hip.context) -> memref<2x4x8xf32> {
    %out = hip.alloc_output(%ctx) {
        hipdnn.abi_groups = array<i64>,
        hipdnn.abi_shape = array<i64: 8, 8>,
        out_idx = 0 : i64} : memref<2x4x8xf32>
    return %out : memref<2x4x8xf32>
  }
}

// -----

// Positive: auxiliary (non-main_graph) function is skipped even when module metadata exists.
// CHECK-LABEL: llvm.func @helper_func
// CHECK:       llvm.alloca %{{.*}} x !llvm.array<4 x i64>
// CHECK:       llvm.call @hipdnn_ep_alloc_output
module attributes {hipdnn.output_shapes = [array<i64: 12800, 4>]} {
  func.func @helper_func(%ctx: !hip.context, %h: index, %w: index, %b: index)
      -> memref<?x?x?x8xf32> {
    %out = hip.alloc_output(%ctx, %h, %w, %b) {out_idx = 0 : i64} : memref<?x?x?x8xf32>
    return %out : memref<?x?x?x8xf32>
  }
}

// -----

// Positive: @main_graph without hipdnn.output_shapes metadata is allowed.
// CHECK-LABEL: llvm.func @main_graph
// CHECK:       llvm.alloca %{{.*}} x !llvm.array<4 x i64>
// CHECK:       llvm.call @hipdnn_ep_alloc_output
module {
  func.func @main_graph(%ctx: !hip.context, %h: index, %w: index, %b: index)
      -> memref<?x?x?x8xf32> {
    %out = hip.alloc_output(%ctx, %h, %w, %b) {out_idx = 0 : i64} : memref<?x?x?x8xf32>
    return %out : memref<?x?x?x8xf32>
  }
}

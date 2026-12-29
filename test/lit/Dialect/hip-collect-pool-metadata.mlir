// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
// Verify --hip-collect-pool-metadata. hip-pool-allocs records each function's
// pool summary on that function; this module pass copies @main_graph's onto
// the module (where hip-generate-interface reads it), drops module attributes
// main does not have, and removes the per-function copies.

// RUN: hip-mlir-opt --hip-collect-pool-metadata --split-input-file %s | FileCheck %s

// @main_graph's summary wins over a body's and over stale module attributes.
// CHECK: module attributes {hipdnn.buffer_count = 2 : i64, hipdnn.buffer_offsets = [0, 256], hipdnn.pool_size = 512 : i64} {
// CHECK-NOT: hipdnn.
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hipdnn.
// CHECK-LABEL: func.func private @main_graph_if_then_n0
// CHECK-NOT: hipdnn.
module attributes {hipdnn.domain_count = 2 : i64, hipdnn.pool_size = 7 : i64} {
  func.func @main_graph() attributes {hipdnn.buffer_count = 2 : i64, hipdnn.buffer_offsets = [0, 256], hipdnn.pool_size = 512 : i64} {
    return
  }
  func.func private @main_graph_if_then_n0() attributes {hipdnn.buffer_count = 1 : i64, hipdnn.buffer_offsets = [0], hipdnn.pool_size = 256 : i64} {
    return
  }
}

// -----

// Without @main_graph there is no entry summary: the module gets none, and the
// per-function copy is still removed.
// CHECK: module {
// CHECK-NOT: hipdnn.
// CHECK-LABEL: func.func @other
// CHECK-NOT: hipdnn.
module {
  func.func @other() attributes {hipdnn.buffer_count = 1 : i64, hipdnn.buffer_offsets = [0], hipdnn.pool_size = 256 : i64} {
    return
  }
}

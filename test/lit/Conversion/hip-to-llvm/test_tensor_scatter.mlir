// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify hip.tensor_scatter lowers to wrap_tensor_scatter(state, data,
// updates, offsets, output, elem_bytes, batch, outer, axis_size, update_len,
// inner, circular, shape_mismatch): outer is the product of the dims between
// batch and axis, inner the product of the dims after axis, offsets null when
// absent. shape_mismatch compares each dim where output, updates (outside
// axis) or offsets, or data, is dynamic; it is 0 when all are static.
// ============================================================================

// RUN: hip-mlir-opt --convert-hip-to-llvm %s | FileCheck %s

module {
  // ===== KV cache [B, heads, max_seq, head]: axis 2, dynamic update length =====
  func.func @kv_cache(%ctx: !hip.context, %data: memref<1x4x64x8xf16, 1>,
                      %updates: memref<1x4x?x8xf16, 1>,
                      %offsets: memref<1xi64, 1>,
                      %out: memref<1x4x64x8xf16, 1>) {
    hip.tensor_scatter(%ctx) ins(%data, %updates : memref<1x4x64x8xf16, 1>,
                                 memref<1x4x?x8xf16, 1>)
        offsets(%offsets : memref<1xi64, 1>)
        outs(%out : memref<1x4x64x8xf16, 1>) {axis = 2 : i64}
    return
  }

  // CHECK-LABEL: llvm.func @kv_cache
  // CHECK: %[[EB:.*]] = llvm.mlir.constant(2 : i64) : i64
  // CHECK: %[[B:.*]] = llvm.mlir.constant(1 : i64) : i64
  // CHECK: %[[O:.*]] = llvm.mul %{{.*}}, %{{.*}} : i64
  // CHECK: %[[M:.*]] = llvm.mlir.constant(64 : i64) : i64
  // CHECK: %[[S:.*]] = llvm.extractvalue %{{.*}}[3, 2]
  // CHECK: %[[I:.*]] = llvm.mul %{{.*}}, %{{.*}} : i64
  // CHECK: %[[C:.*]] = llvm.mlir.constant(0 : i64) : i64
  // CHECK-NEXT: %[[MM:.*]] = llvm.mlir.constant(0 : i64) : i64
  // CHECK-NEXT: llvm.call @wrap_tensor_scatter(%{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[EB]], %[[B]], %[[O]], %[[M]], %[[S]], %[[I]], %[[C]], %[[MM]])
  // CHECK-SAME: (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i32

  // ===== rank 3, axis 1, no offsets, circular =====
  func.func @circular(%ctx: !hip.context, %data: memref<2x16x8xf32, 1>,
                      %updates: memref<2x3x8xf32, 1>,
                      %out: memref<2x16x8xf32, 1>) {
    hip.tensor_scatter(%ctx) ins(%data, %updates : memref<2x16x8xf32, 1>,
                                 memref<2x3x8xf32, 1>)
        outs(%out : memref<2x16x8xf32, 1>) {axis = 1 : i64, circular = true}
    return
  }

  // CHECK-LABEL: llvm.func @circular
  // CHECK: %[[NULL:.*]] = llvm.mlir.zero : !llvm.ptr
  // CHECK: %[[EB4:.*]] = llvm.mlir.constant(4 : i64) : i64
  // CHECK-NEXT: %[[B2:.*]] = llvm.mlir.constant(2 : i64) : i64
  // CHECK-NEXT: %[[O1:.*]] = llvm.mlir.constant(1 : i64) : i64
  // CHECK-NEXT: %[[M16:.*]] = llvm.mlir.constant(16 : i64) : i64
  // CHECK-NEXT: %[[S3:.*]] = llvm.mlir.constant(3 : i64) : i64
  // CHECK: %[[I8:.*]] = llvm.mul %{{.*}}, %{{.*}} : i64
  // CHECK-NEXT: %[[CIRC:.*]] = llvm.mlir.constant(1 : i64) : i64
  // CHECK-NEXT: %[[MM2:.*]] = llvm.mlir.constant(0 : i64) : i64
  // CHECK-NEXT: llvm.call @wrap_tensor_scatter(%{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[NULL]], %{{[^,]*}}, %[[EB4]], %[[B2]], %[[O1]], %[[M16]], %[[S3]], %[[I8]], %[[CIRC]], %[[MM2]])

  // ===== dynamic batch: updates, offsets and output batch vs data =====
  func.func @dynamic_batch(%ctx: !hip.context, %data: memref<?x4x64x8xf16, 1>,
                           %updates: memref<?x4x?x8xf16, 1>,
                           %offsets: memref<?xi64, 1>,
                           %out: memref<?x4x64x8xf16, 1>) {
    hip.tensor_scatter(%ctx) ins(%data, %updates : memref<?x4x64x8xf16, 1>,
                                 memref<?x4x?x8xf16, 1>)
        offsets(%offsets : memref<?xi64, 1>)
        outs(%out : memref<?x4x64x8xf16, 1>) {axis = 2 : i64}
    return
  }

  // CHECK-LABEL: llvm.func @dynamic_batch
  // CHECK: %[[DB:.*]] = llvm.extractvalue %[[DATA:[0-9]+]][3, 0]
  // CHECK: %[[DS:.*]] = llvm.extractvalue %[[UPD:[0-9]+]][3, 2]
  // CHECK: %[[DC:.*]] = llvm.mlir.constant(0 : i64) : i64
  // CHECK-NEXT: %[[OB:.*]] = llvm.extractvalue %{{[0-9]+}}[3, 0]
  // CHECK-NEXT: %[[PB:.*]] = llvm.extractvalue %[[DATA]][3, 0]
  // CHECK-NEXT: %[[NE1:.*]] = llvm.icmp "ne" %[[OB]], %[[PB]] : i64
  // CHECK-NEXT: %[[UB:.*]] = llvm.extractvalue %[[UPD]][3, 0]
  // CHECK-NEXT: %[[PB2:.*]] = llvm.extractvalue %[[DATA]][3, 0]
  // CHECK-NEXT: %[[NE2:.*]] = llvm.icmp "ne" %[[UB]], %[[PB2]] : i64
  // CHECK-NEXT: %[[OR1:.*]] = llvm.or %[[NE1]], %[[NE2]] : i1
  // CHECK-NEXT: %[[WL:.*]] = llvm.extractvalue %{{[0-9]+}}[3, 0] : !llvm.struct<(ptr<1>, ptr<1>, i64, array<1 x i64>, array<1 x i64>)>
  // CHECK-NEXT: %[[PB3:.*]] = llvm.extractvalue %[[DATA]][3, 0]
  // CHECK-NEXT: %[[NE3:.*]] = llvm.icmp "ne" %[[WL]], %[[PB3]] : i64
  // CHECK-NEXT: %[[OR2:.*]] = llvm.or %[[OR1]], %[[NE3]] : i1
  // CHECK-NEXT: %[[DMM:.*]] = llvm.zext %[[OR2]] : i1 to i64
  // CHECK-NEXT: llvm.call @wrap_tensor_scatter(%{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %{{[^,]*}}, %[[DB]], %{{[^,]*}}, %{{[^,]*}}, %[[DS]], %{{[^,]*}}, %[[DC]], %[[DMM]])

  // ===== static output over dynamic data, dynamic trailing dims =====
  // Output's 16 rows are checked against data's runtime length, and each
  // trailing dim of output and updates on its own: [?, ?] dims with equal
  // products, such as [2, 6] and [3, 4], must not pass.
  func.func @dynamic_dims(%ctx: !hip.context, %data: memref<1x?x?x?xf16, 1>,
                          %updates: memref<1x2x?x?xf16, 1>,
                          %out: memref<1x16x?x?xf16, 1>) {
    hip.tensor_scatter(%ctx) ins(%data, %updates : memref<1x?x?x?xf16, 1>,
                                 memref<1x2x?x?xf16, 1>)
        outs(%out : memref<1x16x?x?xf16, 1>) {axis = 1 : i64}
    return
  }

  // CHECK-LABEL: llvm.func @dynamic_dims
  // CHECK: %[[C0:.*]] = llvm.mlir.constant(0 : i64) : i64
  // CHECK-NEXT: %[[O16:.*]] = llvm.mlir.constant(16 : i64) : i64
  // CHECK-NEXT: %[[P1:.*]] = llvm.extractvalue %[[P:[0-9]+]][3, 1]
  // CHECK-NEXT: %[[E1:.*]] = llvm.icmp "ne" %[[O16]], %[[P1]] : i64
  // CHECK-NEXT: %[[O2:.*]] = llvm.extractvalue %[[OUT:[0-9]+]][3, 2]
  // CHECK-NEXT: %[[P2:.*]] = llvm.extractvalue %[[P]][3, 2]
  // CHECK-NEXT: %[[E2:.*]] = llvm.icmp "ne" %[[O2]], %[[P2]] : i64
  // CHECK-NEXT: %[[R2:.*]] = llvm.or %[[E1]], %[[E2]] : i1
  // CHECK-NEXT: %[[U2:.*]] = llvm.extractvalue %[[U:[0-9]+]][3, 2]
  // CHECK-NEXT: %[[P2B:.*]] = llvm.extractvalue %[[P]][3, 2]
  // CHECK-NEXT: %[[E3:.*]] = llvm.icmp "ne" %[[U2]], %[[P2B]] : i64
  // CHECK-NEXT: %[[R3:.*]] = llvm.or %[[R2]], %[[E3]] : i1
  // CHECK-NEXT: %[[O3:.*]] = llvm.extractvalue %[[OUT]][3, 3]
  // CHECK-NEXT: %[[P3:.*]] = llvm.extractvalue %[[P]][3, 3]
  // CHECK-NEXT: %[[E4:.*]] = llvm.icmp "ne" %[[O3]], %[[P3]] : i64
  // CHECK-NEXT: %[[R4:.*]] = llvm.or %[[R3]], %[[E4]] : i1
  // CHECK-NEXT: %[[U3:.*]] = llvm.extractvalue %[[U]][3, 3]
  // CHECK-NEXT: %[[P3B:.*]] = llvm.extractvalue %[[P]][3, 3]
  // CHECK-NEXT: %[[E5:.*]] = llvm.icmp "ne" %[[U3]], %[[P3B]] : i64
  // CHECK-NEXT: %[[R5:.*]] = llvm.or %[[R4]], %[[E5]] : i1
  // CHECK-NEXT: %[[XMM:.*]] = llvm.zext %[[R5]] : i1 to i64
  // CHECK-NEXT: llvm.call @wrap_tensor_scatter({{.*}}, %[[C0]], %[[XMM]])
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --convert-hip-to-llvm %s | FileCheck %s

// hip.is_contiguous checks every dimension innermost-first: an extent of 1
// passes, otherwise the stride must equal the product of the inner extents.
// The first element of the view must also be aligned.

// CHECK-LABEL: llvm.func @is_contiguous
// CHECK: %[[ONE:.*]] = llvm.mlir.constant(1 : i64) : i64
// CHECK: %[[SIZE1:.*]] = llvm.extractvalue %{{.*}}[3, 1]
// CHECK: %[[UNIT1:.*]] = llvm.icmp "eq" %[[SIZE1]], %[[ONE]] : i64
// CHECK: %[[STRIDE1:.*]] = llvm.extractvalue %{{.*}}[4, 1]
// CHECK: %[[PACKED1:.*]] = llvm.icmp "eq" %[[STRIDE1]], %[[ONE]] : i64
// CHECK: llvm.or %[[UNIT1]], %[[PACKED1]]
// CHECK: %[[EXPECT0:.*]] = llvm.mul %[[ONE]], %[[SIZE1]]
// CHECK: %[[STRIDE0:.*]] = llvm.extractvalue %{{.*}}[4, 0]
// CHECK: llvm.icmp "eq" %[[STRIDE0]], %[[EXPECT0]] : i64
// CHECK: %[[ALIGNED:.*]] = llvm.extractvalue %{{.*}}[1]
// CHECK: %[[OFF:.*]] = llvm.extractvalue %{{.*}}[2]
// CHECK: %[[PTR:.*]] = llvm.getelementptr %[[ALIGNED]][%[[OFF]]] : (!llvm.ptr, i64) -> !llvm.ptr, f16
// CHECK: %[[ADDR:.*]] = llvm.ptrtoint %[[PTR]] : !llvm.ptr to i64
// CHECK: %[[MASK:.*]] = llvm.mlir.constant(15 : i64) : i64
// CHECK: llvm.and %[[ADDR]], %[[MASK]]
func.func @is_contiguous(%v: memref<?x2048xf16, strided<[6144, 1], offset: ?>>) -> i1 {
  %dense = hip.is_contiguous %v {alignment = 16 : i64}
      : memref<?x2048xf16, strided<[6144, 1], offset: ?>>
  return %dense : i1
}

// hip.contiguous_alias publishes the view's first element as the aligned
// pointer, a zero offset, the source extents, and packed strides.

// CHECK-LABEL: llvm.func @contiguous_alias
// CHECK: %[[ONE:.*]] = llvm.mlir.constant(1 : i64) : i64
// CHECK: %[[SIZE1:.*]] = llvm.extractvalue %{{.*}}[3, 1]
// CHECK: %[[STRIDE0:.*]] = llvm.mul %[[ONE]], %[[SIZE1]]
// CHECK: %[[SIZE0:.*]] = llvm.extractvalue %{{.*}}[3, 0]
// CHECK: %[[ALIGNED:.*]] = llvm.extractvalue %{{.*}}[1]
// CHECK: %[[OFF:.*]] = llvm.extractvalue %{{.*}}[2]
// CHECK: %[[PTR:.*]] = llvm.getelementptr %[[ALIGNED]][%[[OFF]]] : (!llvm.ptr, i64) -> !llvm.ptr, f16
// CHECK: %[[ALLOC:.*]] = llvm.extractvalue %{{.*}}[0]
// CHECK: llvm.insertvalue %[[ALLOC]], %{{.*}}[0]
// CHECK: llvm.insertvalue %[[PTR]], %{{.*}}[1]
// CHECK: %[[ZERO:.*]] = llvm.mlir.constant(0 : i64) : i64
// CHECK: llvm.insertvalue %[[ZERO]], %{{.*}}[2]
// CHECK: llvm.insertvalue %[[SIZE0]], %{{.*}}[3, 0]
// CHECK: llvm.insertvalue %[[SIZE1]], %{{.*}}[3, 1]
// CHECK: llvm.insertvalue %[[STRIDE0]], %{{.*}}[4, 0]
// CHECK: llvm.insertvalue %[[ONE]], %{{.*}}[4, 1]
func.func @contiguous_alias(%v: memref<?x2048xf16, strided<[6144, 1], offset: ?>>) -> memref<?x2048xf16> {
  %alias = hip.contiguous_alias %v
      : memref<?x2048xf16, strided<[6144, 1], offset: ?>> to memref<?x2048xf16>
  return %alias : memref<?x2048xf16>
}

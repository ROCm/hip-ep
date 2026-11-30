// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-use-output-allocator %s | FileCheck %s --check-prefix=OUTPUT
// RUN: hip-mlir-opt --pass-pipeline='builtin.module(func.func(hip-use-output-allocator),hip-materialize-host-scalars)' %s | FileCheck %s --check-prefix=MAPPED

// OUTPUT-LABEL: func.func @shape_output
// OUTPUT: %[[STAGING:.*]] = memref.alloc() : memref<2xi64>
// OUTPUT: memref.store {{.*}}, %[[STAGING]]
// OUTPUT: memref.store {{.*}}, %[[STAGING]]
// OUTPUT: %[[OUT:.*]] = hip.alloc_output({{.*}}) {out_idx = 0 : i64} : memref<2xi64>
// OUTPUT: memref.copy %[[STAGING]], %[[OUT]]
// OUTPUT: return %[[OUT]]
// MAPPED-LABEL: func.func @shape_output
// MAPPED: %[[SCRATCH:.*]] = hip.get_host_scratch
// MAPPED: %[[STAGING:.*]] = memref.view %[[SCRATCH]]{{.*}} to memref<2xi64>
// MAPPED: memref.store {{.*}}, %[[STAGING]]
// MAPPED: memref.store {{.*}}, %[[STAGING]]
// MAPPED: %[[OUT:.*]] = hip.alloc_output
// MAPPED: memref.copy %[[STAGING]], %[[OUT]]
// MAPPED: return %[[OUT]]
func.func @shape_output(%ctx: !hip.context, %m: i64, %n: i64) -> memref<2xi64> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %shape = memref.alloc() : memref<2xi64>
  memref.store %m, %shape[%c0] : memref<2xi64>
  memref.store %n, %shape[%c1] : memref<2xi64>
  return %shape : memref<2xi64>
}

// OUTPUT-LABEL: func.func @stored_alias
// OUTPUT: %[[STAGING:.*]] = memref.alloc() : memref<2xi64>
// OUTPUT: %[[VIEW:.*]] = memref.cast %[[STAGING]]
// OUTPUT: memref.store {{.*}}, %[[VIEW]]
// OUTPUT: %[[OUT:.*]] = hip.alloc_output
// OUTPUT: memref.copy %[[STAGING]], %[[OUT]]
// OUTPUT: return %[[OUT]]
// MAPPED-LABEL: func.func @stored_alias
// MAPPED: %[[SCRATCH:.*]] = hip.get_host_scratch
// MAPPED: %[[STAGING:.*]] = memref.view %[[SCRATCH]]{{.*}} to memref<2xi64>
// MAPPED: %[[VIEW:.*]] = memref.cast %[[STAGING]]
// MAPPED: memref.store {{.*}}, %[[VIEW]]
// MAPPED: %[[OUT:.*]] = hip.alloc_output
// MAPPED: memref.copy %[[STAGING]], %[[OUT]]
// MAPPED: return %[[OUT]]
func.func @stored_alias(%ctx: !hip.context, %n: i64) -> memref<2xi64> {
  %c0 = arith.constant 0 : index
  %shape = memref.alloc() : memref<2xi64>
  %view = memref.cast %shape : memref<2xi64> to memref<?xi64>
  memref.store %n, %view[%c0] : memref<?xi64>
  return %shape : memref<2xi64>
}

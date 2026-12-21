// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
// RUN: hip-mlir-opt %s --split-input-file --allow-unregistered-dialect --hip-resolve-pool-domain-conflicts --verify-diagnostics -o /dev/null
// RUN: hip-mlir-opt %s --split-input-file --allow-unregistered-dialect --hip-verify-pool-domains --verify-diagnostics -o /dev/null

// A new runtime driver references a function without declaring how it
// invokes that function. Neither pass may assume the body is another root.
func.func @caller(%ctx: !hip.context, %n: index) {
  %p = hip.get_pool(%ctx, %n) : memref<?xi8>
  // expected-error @+1 {{unmodeled function reference @body; expected HipOutlinedCallOpInterface or CallOpInterface}}
  "test.execute_body"(%ctx, %p) {body = @body} : (!hip.context, memref<?xi8>) -> ()
  return
}
func.func private @body(%ctx: !hip.context, %capture: memref<?xi8>) {
  %n = arith.constant 256 : index
  %p = hip.get_pool(%ctx, %n) : memref<?xi8>
  return
}

// -----

// A descriptor can outlive its last SSA use via memory.
func.func @stored(%ctx: !hip.context, %n: index) -> i8 {
  %zero = arith.constant 0 : index
  %p = hip.get_pool(%ctx, %n) : memref<?xi8>
  %slot = memref.alloca() : memref<1xmemref<?xi8>>
  // expected-error @+1 {{cannot track a stored memref descriptor}}
  memref.store %p, %slot[%zero] : memref<1xmemref<?xi8>>
  call @overwrite(%ctx, %n) : (!hip.context, index) -> ()
  %alias = memref.load %slot[%zero] : memref<1xmemref<?xi8>>
  %v = memref.load %alias[%zero] : memref<?xi8>
  return %v : i8
}
func.func private @overwrite(%ctx: !hip.context, %n: index) {
  %p = hip.get_pool(%ctx, %n) : memref<?xi8>
  return
}

// -----

func.func @unknown_view(%ctx: !hip.context, %n: index) -> memref<?xi8> {
  %p = hip.get_pool(%ctx, %n) : memref<?xi8>
  // expected-error @+1 {{cannot track memref alias of pool domain 0}}
  %view = "test.alias"(%p) : (memref<?xi8>) -> memref<?xi8>
  return %view : memref<?xi8>
}

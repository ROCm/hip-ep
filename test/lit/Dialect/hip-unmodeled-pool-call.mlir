// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
// RUN: hip-mlir-opt %s --allow-unregistered-dialect --hip-resolve-pool-domain-conflicts --verify-diagnostics -o /dev/null
// RUN: hip-mlir-opt %s --allow-unregistered-dialect --hip-verify-pool-domains --verify-diagnostics -o /dev/null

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

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
//
// RUN: hip-mlir-opt %s --split-input-file --hip-verify-pool-domains --verify-diagnostics
// Fused kernel references are device dispatches, not unmodeled host calls.
// RUN: hip-mlir-opt %S/hip-fuse-rocmlir-anchor.mlir --split-input-file \
// RUN:   --hip-rocmlir-prepare-quant --hip-fuse-rocmlir-elementwise \
// RUN:   --hip-fuse-rocmlir-anchor --hip-verify-pool-domains -o /dev/null

// A last-use capture is live even when only the second callee conflicts.
func.func @capture(%ctx: !hip.context, %cond: i1, %out: memref<1xi8>) {
  %size = arith.constant 256 : index
  %zero = arith.constant 0 : index
  %p = hip.get_pool(%ctx, %size) : memref<?xi8>
  %v = memref.view %p[%zero][] : memref<?xi8> to memref<4xi8>
  %s = memref.subview %v[0] [1] [1] : memref<4xi8> to memref<1xi8, strided<[1]>>
  // expected-error @+1 {{live caller pool domain 0 may be acquired by @take}}
  hip.if(%ctx, %cond) outs(%out : memref<1xi8>) captures(%s : memref<1xi8, strided<[1]>>)
      then @skip else @take {num_outputs = 1 : i32}
  return
}
func.func private @take(%ctx: !hip.context, %s: memref<1xi8, strided<[1]>>, %out: memref<1xi8>) {
  %size = arith.constant 256 : index
  %p = hip.get_pool(%ctx, %size) : memref<?xi8>
  return
}
func.func private @skip(%ctx: !hip.context, %s: memref<1xi8, strided<[1]>>, %out: memref<1xi8>) {
  return
}

// -----

// No live data at the call, but a later view needs the *old base*.
// The helper is also used by a safe caller, which must not hide this edge.
func.func @safe(%ctx: !hip.context) {
  call @shared(%ctx) : (!hip.context) -> ()
  return
}
func.func @late(%ctx: !hip.context) {
  %size = arith.constant 256 : index
  %zero = arith.constant 0 : index
  %p = hip.get_pool(%ctx, %size) : memref<?xi8>
  // expected-error @+1 {{live caller pool domain 0 may be acquired by @middle or a descendant}}
  call @middle(%ctx) : (!hip.context) -> ()
  %v = memref.view %p[%zero][] : memref<?xi8> to memref<4xi8>
  return
}
func.func private @middle(%ctx: !hip.context) {
  call @shared(%ctx) : (!hip.context) -> ()
  return
}
func.func private @shared(%ctx: !hip.context) {
  %size = arith.constant 1024 : index
  %p = hip.get_pool(%ctx, %size) : memref<?xi8>
  return
}

// -----

// The load precedes the call, but can run again on the next iteration.
func.func @backedge(%ctx: !hip.context, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %p = hip.get_pool(%ctx, %n) : memref<?xi8>
  scf.for %i = %c0 to %n step %c1 {
    %v = memref.load %p[%i] : memref<?xi8>
    // expected-error @+1 {{live caller pool domain 0 may be acquired by @inner}}
    func.call @inner(%ctx, %n) : (!hip.context, index) -> ()
  }
  return
}
func.func private @inner(%ctx: !hip.context, %n: index) {
  %p = hip.get_pool(%ctx, %n) : memref<?xi8>
  return
}

// -----

// A carried buffer alias through hip.packed_view and arith.select. The
// callee is invoked repeatedly even though there is a single SSA use.
func.func @carried(%ctx: !hip.context, %n: index, %cond: i1, %other: memref<4xi8>) {
  %zero = arith.constant 0 : index
  %size = arith.constant 256 : index
  %p = hip.get_pool(%ctx, %size) : memref<?xi8>
  %v = memref.view %p[%zero][] : memref<?xi8> to memref<8xi8>
  %packed = hip.packed_view %v[%zero] : memref<8xi8> to memref<4xi8>
  %selected = arith.select %cond, %other, %packed : memref<4xi8>
  // expected-error @+1 {{live caller pool domain 0 may be acquired by @body}}
  hip.loop(%ctx, %n, %cond) iter_args(%selected : memref<4xi8>)
      body @body {cond_is_passthrough, num_loop_carried = 1 : i32}
  return
}
func.func private @body(%ctx: !hip.context, %i: memref<i64>, %cond: memref<i1>,
                        %input: memref<4xi8>, %out: memref<4xi8>) {
  %size = arith.constant 512 : index
  %p = hip.get_pool(%ctx, %size) : memref<?xi8>
  return
}

// -----

// The ordinary and Scan slots with numeric ID 0 are different allocations.
// A call *within* the scan still indexes the Scan array.
func.func @scanning(%ctx: !hip.context, %in: memref<2xi32>, %out: memref<2xi32>) {
  %c8 = arith.constant 8 : index
  %p = hip.get_pool(%ctx, %c8) : memref<?xi8>
  hip.scan(%ctx) scan_inputs(%in : memref<2xi32>) outs(%out : memref<2xi32>)
      body @scan_body {num_scan_inputs = 1 : i32, num_scan_outputs = 1 : i32, num_state_variables = 0 : i32}
  %c0 = arith.constant 0 : index
  %v = memref.dim %p, %c0 : memref<?xi8>
  return
}
func.func private @scan_body(%ctx: !hip.context, %in: memref<i32>, %out: memref<i32>) {
  %c8 = arith.constant 8 : index
  %p = hip.get_pool(%ctx, %c8) : memref<?xi8>
  // expected-error @+1 {{live caller pool domain 0 may be acquired by @helper}}
  call @helper(%ctx, %p) : (!hip.context, memref<?xi8>) -> ()
  return
}
func.func private @helper(%ctx: !hip.context, %v: memref<?xi8>) {
  %c8 = arith.constant 8 : index
  %p = hip.get_pool(%ctx, %c8) : memref<?xi8>
  return
}

// -----

// expected-error @+1 {{recursive pool ownership is unsupported}}
module {
  func.func @cycle(%ctx: !hip.context) {
    call @cycle(%ctx) : (!hip.context) -> ()
    return
  }
}

// -----

func.func @tensor_alias(%ctx: !hip.context, %n: index) -> i8 {
  %zero = arith.constant 0 : index
  %p = hip.get_pool(%ctx, %n) : memref<?xi8>
  %v = memref.view %p[%zero][] : memref<?xi8> to memref<4xi8>
  // expected-error @+1 {{cannot track tensor alias of pool domain 0}}
  %t = bufferization.to_tensor %v : memref<4xi8> to tensor<4xi8>
  call @take(%ctx, %n) : (!hip.context, index) -> ()
  %x = tensor.extract %t[%zero] : tensor<4xi8>
  return %x : i8
}
func.func private @take(%ctx: !hip.context, %n: index) {
  %p = hip.get_pool(%ctx, %n) : memref<?xi8>
  return
}

// -----

func.func private @unknown(!hip.context)
func.func @caller(%ctx: !hip.context) {
  // expected-error @+1 {{external or unresolved callee @unknown}}
  call @unknown(%ctx) : (!hip.context) -> ()
  return
}

// -----

func.func @indirect(%f: () -> ()) {
  // expected-error @+1 {{cannot prove pool ownership for indirect call}}
  func.call_indirect %f() : () -> ()
  return
}

// -----

// A direct call from a different dialect is still a CallOpInterface.
llvm.func @external()
func.func @other_dialect() {
  // expected-error @+1 {{external or unresolved callee @external}}
  llvm.call @external() : () -> ()
  return
}

// -----

// The analysis cannot assume a function reference outside the two call
// interfaces is harmless, even if the operation is otherwise well formed.
func.func @address_taken() -> (() -> ()) {
  // expected-error @+1 {{unmodeled function reference @body; expected HipOutlinedCallOpInterface or CallOpInterface}}
  %f = func.constant @body : () -> ()
  return %f : () -> ()
}
func.func private @body() {
  return
}

// -----

// A data symbol is not a callee.
memref.global "private" @data : memref<1xi32>
func.func @global() {
  %g = memref.get_global @data : memref<1xi32>
  return
}

// -----

func.func @nested(%ctx: !hip.context, %n: index, %cond: i1) {
  scf.if %cond {
    // expected-error @+1 {{expected entry-block pool with valid runtime ID}}
    %p = hip.get_pool(%ctx, %n) : memref<?xi8>
  }
  return
}

// -----

func.func @invalid(%ctx: !hip.context, %n: index) {
  // expected-error @+1 {{expected entry-block pool with valid runtime ID}}
  %p = hip.get_pool(%ctx, %n) {domain_id = -1 : i64} : memref<?xi8>
  return
}

// -----

// expected-error @+1 {{pool ownership requires a single block}}
func.func @cfg(%ctx: !hip.context, %n: index) {
  %p = hip.get_pool(%ctx, %n) : memref<?xi8>
  cf.br ^bb1
^bb1:
  return
}

// -----

func.func @duplicate(%ctx: !hip.context, %n: index) {
  %p = hip.get_pool(%ctx, %n) : memref<?xi8>
  // expected-error @+1 {{duplicate local pool domain 0}}
  %q = hip.get_pool(%ctx, %n) : memref<?xi8>
  return
}

// -----

func.func @caller(%ctx: !hip.context, %n: index) {
  %r = call @escape(%ctx, %n) : (!hip.context, index) -> memref<?xi8>
  return
}
func.func private @escape(%ctx: !hip.context, %n: index) -> memref<?xi8> {
  %p = hip.get_pool(%ctx, %n) : memref<?xi8>
  // expected-error @+1 {{pool descriptor may escape its owner}}
  return %p : memref<?xi8>
}

// -----

func.func @ptr(%ctx: !hip.context, %n: index) -> index {
  %p = hip.get_pool(%ctx, %n) : memref<?xi8>
  // expected-error @+1 {{pool descriptor may escape its owner}}
  %r = memref.extract_aligned_pointer_as_index %p : memref<?xi8> -> index
  return %r : index
}

// -----

// Comparing pointers is not an escape, but a comparison after a call
// still needs the old allocation to be alive.
func.func @late_compare(%ctx: !hip.context, %n: index, %other: memref<?xi8>) -> i1 {
  %p = hip.get_pool(%ctx, %n) : memref<?xi8>
  %lhs = memref.extract_aligned_pointer_as_index %p : memref<?xi8> -> index
  // expected-error @+1 {{live caller pool domain 0 may be acquired by @grow}}
  call @grow(%ctx, %n) : (!hip.context, index) -> ()
  %rhs = memref.extract_aligned_pointer_as_index %other : memref<?xi8> -> index
  %same = arith.cmpi eq, %lhs, %rhs : index
  return %same : i1
}
func.func private @grow(%ctx: !hip.context, %n: index) {
  %q = hip.get_pool(%ctx, %n) : memref<?xi8>
  return
}

// -----

// One comparison does not excuse a second use that exports the address.
func.func @mixed(%ctx: !hip.context, %n: index) -> (i1, index) {
  %p = hip.get_pool(%ctx, %n) : memref<?xi8>
  // expected-error @+1 {{pool descriptor may escape its owner}}
  %ptr = memref.extract_aligned_pointer_as_index %p : memref<?xi8> -> index
  %same = arith.cmpi eq, %ptr, %ptr : index
  return %same, %ptr : i1, index
}

// -----

func.func @outer(%ctx: !hip.context, %in: memref<2xi32>, %out: memref<2xi32>) {
  hip.scan(%ctx) scan_inputs(%in : memref<2xi32>) outs(%out : memref<2xi32>)
      body @middle {num_scan_inputs = 1 : i32, num_scan_outputs = 1 : i32, num_state_variables = 0 : i32}
  return
}
func.func private @middle(%ctx: !hip.context, %a: memref<i32>, %b: memref<i32>) {
  %in = memref.alloca() : memref<2xi32>
  %out = memref.alloca() : memref<2xi32>
  // expected-error @+1 {{nested isolated calls have no separate pool array}}
  hip.scan(%ctx) scan_inputs(%in : memref<2xi32>) outs(%out : memref<2xi32>)
      body @leaf {num_scan_inputs = 1 : i32, num_scan_outputs = 1 : i32, num_state_variables = 0 : i32}
  return
}
func.func private @leaf(%ctx: !hip.context, %a: memref<i32>, %b: memref<i32>) {
  return
}

// -----

// Positive: D0 is dead in one caller, acquired later in another, and
// live across Scan in the third. D1 can stay live across a D0 request.
func.func @dead(%ctx: !hip.context, %n: index) {
  %zero = arith.constant 0 : index
  %p = hip.get_pool(%ctx, %n) : memref<?xi8>
  %x = memref.load %p[%zero] : memref<?xi8>
  call @shared(%ctx) : (!hip.context) -> ()
  return
}
func.func @later(%ctx: !hip.context, %n: index) {
  %zero = arith.constant 0 : index
  %q = hip.get_pool(%ctx, %n) {domain_id = 1 : i64} : memref<?xi8>
  call @shared(%ctx) : (!hip.context) -> ()
  %p = hip.get_pool(%ctx, %n) : memref<?xi8>
  %x = memref.load %p[%zero] : memref<?xi8>
  %y = memref.load %q[%zero] : memref<?xi8>
  return
}
func.func @scanning(%ctx: !hip.context, %in: memref<2xi32>, %out: memref<2xi32>) {
  %n = arith.constant 256 : index
  %zero = arith.constant 0 : index
  %p = hip.get_pool(%ctx, %n) : memref<?xi8>
  hip.scan(%ctx) scan_inputs(%in : memref<2xi32>) outs(%out : memref<2xi32>)
      body @scan_body {num_scan_inputs = 1 : i32, num_scan_outputs = 1 : i32, num_state_variables = 0 : i32}
  %x = memref.load %p[%zero] : memref<?xi8>
  return
}
func.func private @scan_body(%ctx: !hip.context, %a: memref<i32>, %b: memref<i32>) {
  call @shared(%ctx) : (!hip.context) -> ()
  return
}
func.func private @shared(%ctx: !hip.context) {
  %size = arith.constant 1024 : index
  %p = hip.get_pool(%ctx, %size) : memref<?xi8>
  return
}

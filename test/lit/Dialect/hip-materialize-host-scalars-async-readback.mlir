// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-materialize-host-scalars | FileCheck %s

// A host load of an element an async memref.copy wrote must wait for it.
// CHECK-LABEL: func.func @load_after_copy
// CHECK: %[[SHAPE:.*]] = memref.view {{.*}} to memref<4xi64>
// CHECK: memref.copy
// CHECK: %[[ELEM:.*]] = memref.subview %[[SHAPE]][%{{.*}}] [1] [1]
// CHECK: %[[SCALAR:.*]] = memref.collapse_shape %[[ELEM]] []
// CHECK: %[[V:.*]] = hip.readback_scalar(%{{.*}}, %[[SCALAR]]
// CHECK-NOT: memref.load
// CHECK: return %[[V]]
func.func @load_after_copy(%ctx: !hip.context, %src: memref<1xi64>) -> i64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %one = arith.constant 1 : i64
  %shape = memref.alloc() : memref<4xi64>
  memref.store %one, %shape[%c0] : memref<4xi64>
  %part = memref.subview %shape[1] [1] [1]
      : memref<4xi64> to memref<1xi64, strided<[1], offset: 1>>
  memref.copy %src, %part
      : memref<1xi64> to memref<1xi64, strided<[1], offset: 1>>
  %v = memref.load %shape[%c1] : memref<4xi64>
  return %v : i64
}

// -----

// A host load of a HIP kernel's output must wait for the kernel.
// CHECK-LABEL: func.func @load_after_kernel
// CHECK: %[[A:.*]] = memref.view {{.*}} to memref<1xi64>
// CHECK: hip.add{{.*}}outs(%[[A]]
// CHECK: %[[V:.*]] = hip.readback_scalar(%{{.*}}, %{{.*}} : memref<i64
// CHECK-NOT: memref.load
// CHECK: return %[[V]]
func.func @load_after_kernel(%ctx: !hip.context, %x: memref<1xi64>) -> i64 {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() : memref<1xi64>
  hip.add(%ctx) ins(%x, %x : memref<1xi64>, memref<1xi64>)
      outs(%a : memref<1xi64>)
  %v = memref.load %a[%c0] : memref<1xi64>
  return %v : i64
}

// -----

// A load before any async write reads what the host stored. Keep it.
// CHECK-LABEL: func.func @load_before_write
// CHECK: memref.store
// CHECK: memref.load
// CHECK-NOT: hip.readback_scalar
// CHECK: hip.add
func.func @load_before_write(%ctx: !hip.context, %x: memref<1xi64>,
    %out: memref<1xi64>) -> i64 {
  %c0 = arith.constant 0 : index
  %n = arith.constant 7 : i64
  %a = memref.alloc() : memref<1xi64>
  memref.store %n, %a[%c0] : memref<1xi64>
  %v = memref.load %a[%c0] : memref<1xi64>
  hip.add(%ctx) ins(%a, %x : memref<1xi64>, memref<1xi64>)
      outs(%out : memref<1xi64>)
  return %v : i64
}

// -----

// An index load through a view of an async-copied byte buffer must wait too.
// CHECK-LABEL: func.func @index_load_through_view
// CHECK: memref.copy
// CHECK: %[[N:.*]] = memref.view %{{.*}} to memref<1xindex>
// CHECK: %[[ELEM:.*]] = memref.subview %[[N]][%{{.*}}] [1] [1]
// CHECK: %[[SCALAR:.*]] = memref.collapse_shape %[[ELEM]] []
// CHECK: %[[V:.*]] = hip.readback_scalar(%{{.*}}, %[[SCALAR]] {{.*}} -> index
// CHECK-NOT: memref.load
// CHECK: return %[[V]]
func.func @index_load_through_view(%ctx: !hip.context, %src: memref<8xi8>)
    -> index {
  %c0 = arith.constant 0 : index
  %buf = memref.alloc() : memref<8xi8>
  memref.copy %src, %buf : memref<8xi8> to memref<8xi8>
  %n = memref.view %buf[%c0][] : memref<8xi8> to memref<1xindex>
  %v = memref.load %n[%c0] : memref<1xindex>
  return %v : index
}

// -----

// Block order does not prove a load in a successor block runs before the
// copy lands. Synchronize it.
// CHECK-LABEL: func.func @load_in_successor
// CHECK: memref.copy
// CHECK: cf.br ^bb1
// CHECK: ^bb1:
// CHECK: %[[V:.*]] = hip.readback_scalar
// CHECK-NOT: memref.load
// CHECK: return %[[V]]
func.func @load_in_successor(%ctx: !hip.context, %src: memref<1xi64>) -> i64 {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() : memref<1xi64>
  memref.copy %src, %a : memref<1xi64> to memref<1xi64>
  cf.br ^bb1
^bb1:
  %v = memref.load %a[%c0] : memref<1xi64>
  return %v : i64
}

// -----

// A loop-local slot is reused by the next iteration while this iteration's
// kernel may still be pending. Wait before the host initializes it again.
// The load precedes the kernel in its iteration, so it stays a plain load.
// CHECK-LABEL: func.func @loop_local_load_before_kernel
// CHECK: scf.for
// CHECK: hip.stream_wait(%{{.*}})
// CHECK: %[[A:.*]] = memref.view {{.*}} to memref<1xi64>
// CHECK: memref.store %{{.*}}, %[[A]]
// CHECK: memref.load %[[A]]
// CHECK: hip.add{{.*}}outs(%[[A]]
func.func @loop_local_load_before_kernel(%ctx: !hip.context,
    %x: memref<1xi64>, %out: memref<4xi64>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %n = arith.constant 7 : i64
  scf.for %i = %c0 to %c4 step %c1 {
    %a = memref.alloc() : memref<1xi64>
    memref.store %n, %a[%c0] : memref<1xi64>
    %v = memref.load %a[%c0] : memref<1xi64>
    memref.store %v, %out[%i] : memref<4xi64>
    hip.add(%ctx) ins(%x, %x : memref<1xi64>, memref<1xi64>)
        outs(%a : memref<1xi64>)
  }
  return
}

// -----

// A slot that is not loop-local needs no wait.
// CHECK-LABEL: func.func @no_wait_outside_loop
// CHECK-NOT: hip.stream_wait
// CHECK: return
func.func @no_wait_outside_loop(%ctx: !hip.context, %x: memref<1xi64>)
    -> i64 {
  %c0 = arith.constant 0 : index
  %n = arith.constant 7 : i64
  %a = memref.alloc() : memref<1xi64>
  memref.store %n, %a[%c0] : memref<1xi64>
  %v = memref.load %a[%c0] : memref<1xi64>
  hip.add(%ctx) ins(%x, %x : memref<1xi64>, memref<1xi64>)
      outs(%a : memref<1xi64>)
  return %v : i64
}

// -----

// A loop-local slot only read by an async copy is still in use by the queued
// copy when the next iteration stores into it. Wait before reusing it.
// CHECK-LABEL: func.func @loop_local_copy_source
// CHECK: scf.for
// CHECK: hip.stream_wait(%{{.*}})
// CHECK: %[[A:.*]] = memref.view {{.*}} to memref<1xi64>
// CHECK: memref.store %{{.*}}, %[[A]]
// CHECK: memref.copy %[[A]]
func.func @loop_local_copy_source(%ctx: !hip.context, %dst: memref<1xi64>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  scf.for %i = %c0 to %c4 step %c1 {
    %n = arith.index_cast %i : index to i64
    %a = memref.alloc() : memref<1xi64>
    memref.store %n, %a[%c0] : memref<1xi64>
    memref.copy %a, %dst : memref<1xi64> to memref<1xi64>
  }
  return
}

// -----

// A readback waits on the function's context only. A buffer written by a
// HIP op on another context stays a device allocation.
// CHECK-LABEL: func.func @kernel_on_other_context
// CHECK-NOT: hip.get_host_scratch
// CHECK: memref.alloc
// CHECK: hip.add
// CHECK: memref.load
// CHECK-NOT: hip.readback_scalar
func.func @kernel_on_other_context(%ctx: !hip.context, %other: !hip.context,
    %x: memref<1xi64>) -> i64 {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() : memref<1xi64>
  hip.add(%other) ins(%x, %x : memref<1xi64>, memref<1xi64>)
      outs(%a : memref<1xi64>)
  %v = memref.load %a[%c0] : memref<1xi64>
  return %v : i64
}

// -----

// A reshape that uses the slot as both source and shape is one user. Its
// lowering loads the extents on the host, so it waits for the copy first. Its
// downstream load is rewritten exactly once.
// CHECK-LABEL: func.func @reshape_shared_source_and_shape
// CHECK: memref.copy
// CHECK-NEXT: hip.stream_wait(%{{.*}})
// CHECK-NEXT: %[[R:.*]] = memref.reshape %[[A:[[:alnum:]_]+]](%[[A]])
// CHECK: %[[ELEM:.*]] = memref.subview %[[R]][%{{.*}}] [1] [1]
// CHECK: %[[SCALAR:.*]] = memref.collapse_shape %[[ELEM]] []
// CHECK: %[[V:.*]] = hip.readback_scalar(%{{.*}}, %[[SCALAR]] {{.*}} -> index
// CHECK-NOT: hip.readback_scalar
// CHECK-NOT: memref.load
// CHECK: return %[[V]]
func.func @reshape_shared_source_and_shape(%ctx: !hip.context,
    %src: memref<1xindex>) -> index {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() : memref<1xindex>
  memref.copy %src, %a : memref<1xindex> to memref<1xindex>
  %r = memref.reshape %a(%a)
      : (memref<1xindex>, memref<1xindex>) -> memref<?xindex>
  %v = memref.load %r[%c0] : memref<?xindex>
  return %v : index
}

// -----

// The runtime calls an outlined hip.loop body, and functions it references,
// once per iteration without waiting in between. Their slots are reused while
// the previous iteration's copy may be pending, so each waits first.
// CHECK-LABEL: func.func @outlined_loop
// CHECK-NOT: hip.stream_wait
// CHECK: hip.loop
// CHECK-LABEL: func.func private @outlined_loop_body
// CHECK: hip.stream_wait(%{{.*}})
// CHECK: %[[A:.*]] = memref.view {{.*}} to memref<1xi64>
// CHECK: memref.store %{{.*}}, %[[A]]
// CHECK: memref.copy %[[A]]
// CHECK: call @outlined_loop_helper
// CHECK-LABEL: func.func private @outlined_loop_helper
// CHECK: hip.stream_wait(%{{.*}})
// CHECK: %[[B:.*]] = memref.view {{.*}} to memref<1xi64>
// CHECK: memref.store %{{.*}}, %[[B]]
// CHECK: memref.copy %[[B]]
module {
  func.func @outlined_loop(%ctx: !hip.context, %cap: memref<1xi64>,
      %v: memref<1xi64>) {
    %c4 = arith.constant 4 : index
    %true = arith.constant true
    hip.loop(%ctx, %c4, %true) iter_args(%v : memref<1xi64>)
                               captures(%cap : memref<1xi64>)
                               body @outlined_loop_body
                               {cond_is_passthrough, num_loop_carried = 1 : i32}
    return
  }

  func.func private @outlined_loop_body(%ctx: !hip.context,
      %iter: memref<i64>, %cond_in: memref<i1>, %v_in: memref<1xi64>,
      %cap: memref<1xi64>, %v_out: memref<1xi64> {bufferize.result}) {
    %c0 = arith.constant 0 : index
    %n = arith.constant 7 : i64
    %a = memref.alloc() : memref<1xi64>
    memref.store %n, %a[%c0] : memref<1xi64>
    memref.copy %a, %v_out : memref<1xi64> to memref<1xi64>
    func.call @outlined_loop_helper(%ctx, %cap)
        : (!hip.context, memref<1xi64>) -> ()
    return
  }

  func.func private @outlined_loop_helper(%ctx: !hip.context,
      %dst: memref<1xi64>) {
    %c0 = arith.constant 0 : index
    %n = arith.constant 9 : i64
    %b = memref.alloc() : memref<1xi64>
    memref.store %n, %b[%c0] : memref<1xi64>
    memref.copy %b, %dst : memref<1xi64> to memref<1xi64>
    return
  }
}

// -----

// A helper called inside an scf.for runs once per iteration without a wait in
// between. Its slot is reused while the previous call's copy may be pending, so
// it waits first.
// CHECK-LABEL: func.func @scf_loop_calls_helper
// CHECK-NOT: hip.stream_wait
// CHECK: scf.for
// CHECK: call @scf_loop_helper
// CHECK-LABEL: func.func private @scf_loop_helper
// CHECK: hip.stream_wait(%{{.*}})
// CHECK: %[[A:.*]] = memref.view {{.*}} to memref<1xi64>
// CHECK: memref.store %{{.*}}, %[[A]]
// CHECK: memref.copy %[[A]]
module {
  func.func @scf_loop_calls_helper(%ctx: !hip.context, %dst: memref<1xi64>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    scf.for %i = %c0 to %c4 step %c1 {
      %n = arith.index_cast %i : index to i64
      func.call @scf_loop_helper(%ctx, %n, %dst)
          : (!hip.context, i64, memref<1xi64>) -> ()
    }
    return
  }

  func.func private @scf_loop_helper(%ctx: !hip.context, %n: i64,
      %dst: memref<1xi64>) {
    %c0 = arith.constant 0 : index
    %a = memref.alloc() : memref<1xi64>
    memref.store %n, %a[%c0] : memref<1xi64>
    memref.copy %a, %dst : memref<1xi64> to memref<1xi64>
    return
  }
}

// -----

// A loop formed by cf branches reuses its slot like an scf.for body. The slot
// is reused while the previous iteration's copy may be pending, so it waits
// first.
// CHECK-LABEL: func.func @cf_loop_local_copy_source
// CHECK: ^bb1
// CHECK: hip.stream_wait(%{{.*}})
// CHECK: %[[A:.*]] = memref.view {{.*}} to memref<1xi64>
// CHECK: memref.store %{{.*}}, %[[A]]
// CHECK: memref.copy %[[A]]
// CHECK: cf.cond_br
func.func @cf_loop_local_copy_source(%ctx: !hip.context,
    %dst: memref<1xi64>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  cf.br ^bb1(%c0 : index)
^bb1(%i: index):
  %n = arith.index_cast %i : index to i64
  %a = memref.alloc() : memref<1xi64>
  memref.store %n, %a[%c0] : memref<1xi64>
  memref.copy %a, %dst : memref<1xi64> to memref<1xi64>
  %next = arith.addi %i, %c1 : index
  %more = arith.cmpi slt, %next, %c4 : index
  cf.cond_br %more, ^bb1(%next : index), ^bb2
^bb2:
  return
}

// -----

// A helper called inside a cf-branch loop runs once per iteration, so its slot
// waits first.
// CHECK-LABEL: func.func @cf_loop_calls_helper
// CHECK-NOT: hip.stream_wait
// CHECK: call @cf_loop_helper
// CHECK-LABEL: func.func private @cf_loop_helper
// CHECK: hip.stream_wait(%{{.*}})
// CHECK: %[[A:.*]] = memref.view {{.*}} to memref<1xi64>
// CHECK: memref.store %{{.*}}, %[[A]]
// CHECK: memref.copy %[[A]]
module {
  func.func @cf_loop_calls_helper(%ctx: !hip.context, %dst: memref<1xi64>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    cf.br ^bb1(%c0 : index)
  ^bb1(%i: index):
    %n = arith.index_cast %i : index to i64
    func.call @cf_loop_helper(%ctx, %n, %dst)
        : (!hip.context, i64, memref<1xi64>) -> ()
    %next = arith.addi %i, %c1 : index
    %more = arith.cmpi slt, %next, %c4 : index
    cf.cond_br %more, ^bb1(%next : index), ^bb2
  ^bb2:
    return
  }

  func.func private @cf_loop_helper(%ctx: !hip.context, %n: i64,
      %dst: memref<1xi64>) {
    %c0 = arith.constant 0 : index
    %a = memref.alloc() : memref<1xi64>
    memref.store %n, %a[%c0] : memref<1xi64>
    memref.copy %a, %dst : memref<1xi64> to memref<1xi64>
    return
  }
}

// -----

// A slot allocated before the loop is not reallocated per iteration, so each
// iteration's store waits for the previous iteration's copy instead. A second
// store with no queued access since the wait needs none.
// CHECK-LABEL: func.func @alloc_outside_loop
// CHECK: %[[A:.*]] = memref.view {{.*}} to memref<2xi64>
// CHECK-NOT: hip.stream_wait
// CHECK: scf.for
// CHECK-NEXT: arith.index_cast
// CHECK-NEXT: hip.stream_wait(%{{.*}})
// CHECK-NEXT: memref.store %{{.*}}, %[[A]][%{{.*}}]
// CHECK-NEXT: memref.store %{{.*}}, %[[A]][%{{.*}}]
// CHECK-NEXT: memref.copy %[[A]]
func.func @alloc_outside_loop(%ctx: !hip.context, %dst: memref<2xi64>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %a = memref.alloc() : memref<2xi64>
  scf.for %i = %c0 to %c4 step %c1 {
    %n = arith.index_cast %i : index to i64
    memref.store %n, %a[%c0] : memref<2xi64>
    memref.store %n, %a[%c1] : memref<2xi64>
    memref.copy %a, %dst : memref<2xi64> to memref<2xi64>
  }
  return
}

// -----

// A load in a loop of a slot allocated before it may follow the kernel of the
// previous iteration, so it becomes a readback even though it precedes the
// kernel in the body.
// CHECK-LABEL: func.func @alloc_outside_loop_load_before_kernel
// CHECK: scf.for
// CHECK: hip.readback_scalar
// CHECK-NOT: memref.load
// CHECK: hip.add
func.func @alloc_outside_loop_load_before_kernel(%ctx: !hip.context,
    %x: memref<1xi64>, %out: memref<4xi64>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %a = memref.alloc() : memref<1xi64>
  scf.for %i = %c0 to %c4 step %c1 {
    %v = memref.load %a[%c0] : memref<1xi64>
    memref.store %v, %out[%i] : memref<4xi64>
    hip.add(%ctx) ins(%x, %x : memref<1xi64>, memref<1xi64>)
        outs(%a : memref<1xi64>)
  }
  return
}


// -----

// hip.expand only reads its shape operand, so a later host read of the slot
// cannot race with it and the reshape needs no wait.
// CHECK-LABEL: func.func @reshape_after_hip_reader
// CHECK: hip.expand
// CHECK-NOT: hip.stream_wait
// CHECK: memref.reshape
func.func @reshape_after_hip_reader(%ctx: !hip.context, %n: i64,
    %in: memref<1x?xf32>, %out: memref<4x?xf32>) -> memref<?x?xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %four = arith.constant 4 : i64
  %shape = memref.alloc() : memref<2xi64>
  memref.store %four, %shape[%c0] : memref<2xi64>
  memref.store %n, %shape[%c1] : memref<2xi64>
  hip.expand(%ctx) ins(%in, %shape : memref<1x?xf32>, memref<2xi64>)
      outs(%out : memref<4x?xf32>)
  %r = memref.reshape %out(%shape)
      : (memref<4x?xf32>, memref<2xi64>) -> memref<?x?xf32>
  return %r : memref<?x?xf32>
}

// -----

// A hip op writing the slot still makes a later host read of it wait.
// CHECK-LABEL: func.func @reshape_after_hip_writer
// CHECK: hip.expand
// CHECK-NEXT: hip.stream_wait(%{{.*}})
// CHECK-NEXT: memref.reshape
func.func @reshape_after_hip_writer(%ctx: !hip.context, %in: memref<1xi64>,
    %src: memref<?xf32>) -> memref<?x?xf32> {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : i64
  %s = memref.alloc() : memref<1xi64>
  memref.store %c2, %s[%c0] : memref<1xi64>
  %shape = memref.alloc() : memref<2xi64>
  memref.store %c2, %shape[%c0] : memref<2xi64>
  hip.expand(%ctx) ins(%in, %s : memref<1xi64>, memref<1xi64>)
      outs(%shape : memref<2xi64>)
  %r = memref.reshape %src(%shape)
      : (memref<?xf32>, memref<2xi64>) -> memref<?x?xf32>
  return %r : memref<?x?xf32>
}

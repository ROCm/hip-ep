// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.
// RUN: split-file %s %t
// RUN: cat %t/types %t/heads %t/scaled %t/cat %t/return | hip-mlir-opt --hip-fusion-transform | FileCheck %s --check-prefix=HEADS
// RUN: cat %t/types %t/token %t/trans %t/scaled %t/cat %t/return | hip-mlir-opt --hip-fusion-transform | FileCheck %s --check-prefix=TOKEN
// RUN: cat %t/types %t/token %t/trans %t/scaled %t/cat %t/shared_trans | hip-mlir-opt --hip-fusion-transform | FileCheck %s --check-prefix=KEEP
// RUN: cat %t/types %t/key %t/trans %t/plain %t/cat %t/outer | hip-mlir-opt --hip-fusion-transform | FileCheck %s --check-prefix=OUTER
// RUN: cat %t/types %t/key %t/trans %t/plain %t/cat %t/shared_outer | hip-mlir-opt --hip-fusion-transform | FileCheck %s --check-prefix=MISS
// RUN: cat %t/types %t/heads %t/scaled %t/cat %t/shared | hip-mlir-opt --hip-fusion-transform | FileCheck %s --check-prefix=MISS
// RUN: cat %t/types %t/heads %t/mismatch %t/cat %t/return | hip-mlir-opt --hip-fusion-transform | FileCheck %s --check-prefix=MISS
// RUN: cat %t/types %t/heads %t/plain %t/cat %t/init_only | hip-mlir-opt --hip-fusion-transform | FileCheck %s --check-prefix=MISS
// RUN: cat %t/types %t/key %t/trans %t/plain %t/cat %t/late | hip-mlir-opt --hip-fusion-transform | FileCheck %s --check-prefix=MISS
// RUN: cat %t/types %t/heads %t/scaled %t/cat %t/return | hip-mlir-opt --hipdnn-pipeline | FileCheck %s --check-prefix=ABI
// RUN: cat %t/types %t/invalid | hip-mlir-opt --verify-diagnostics
//
// HEADS: hip.joint_rounded_rms(%arg0) ins(%arg1, %arg3, %arg2, %arg4, %arg5 :
// HEADS-SAME: token_major = false
// TOKEN-NOT: hip.transpose
// TOKEN: hip.joint_rounded_rms(%arg0) ins(%arg1, %arg3, %arg2, %arg4, %arg5 :
// TOKEN-SAME: token_major = true
// TOKEN-NOT: hip.concat
// TOKEN: return
// KEEP: %[[T:[0-9]+]] = hip.transpose(%arg0) ins(%arg1
// KEEP: hip.transpose
// KEEP: hip.joint_rounded_rms(%arg0) ins(%[[T]],
// KEEP-SAME: token_major = false
// KEEP: return {{.*}}, %[[T]]
// OUTER-NOT: hip.transpose
// OUTER: %[[J:[0-9]+]] = hip.joint_rounded_rms
// OUTER-SAME: token_major = true
// OUTER: hip.transpose(%arg0) ins(%[[J]]
// OUTER-SAME: perm = [0, 1, 3, 2]
// OUTER-NOT: hip.mul
// OUTER: return
// MISS-NOT: hip.joint_rounded_rms
// MISS: hip.rounded_rms_norm
// MISS: hip.rounded_rms_norm
// MISS: hip.concat
// MISS-NOT: hip.joint_rounded_rms
// MISS: return
// ABI: llvm.call @wrap_joint_rounded_rms
// ABI-SAME: (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i32, i32, i32, i32, i32, f32) -> i32
//
//--- types
!a = tensor<2x3x5x64xf16>
!b = tensor<2x3x4x64xf16>
!at = tensor<2x5x3x64xf16>
!bt = tensor<2x4x3x64xf16>
!o = tensor<2x3x9x64xf16>
!ot = tensor<2x3x64x9xf16>
!g = tensor<64xf16>
!s = tensor<1xf16>
//--- heads
func.func @main_graph(%ctx: !hip.context, %x: !a, %y: !b, %g: !g, %h: !g, %s: !s, %other: !s, %passthrough: !a, %unrelated: !ot) -> (!o, !a) {
//--- token
func.func @main_graph(%ctx: !hip.context, %xt: !at, %yt: !bt, %g: !g, %h: !g, %s: !s, %other: !s, %passthrough: !a) -> (!o, !a) {
//--- key
func.func @main_graph(%ctx: !hip.context, %xt: !at, %yt: !bt, %g: !g, %h: !g, %s: !s, %other: !s, %passthrough: !a) -> (!ot, !a) {
//--- trans
  %ax = tensor.empty() : !a
  %by = tensor.empty() : !b
  %x = hip.transpose(%ctx) ins(%xt : !at) outs(%ax : !a) {perm = [0, 2, 1, 3]} : !a
  %y = hip.transpose(%ctx) ins(%yt : !bt) outs(%by : !b) {perm = [0, 2, 1, 3]} : !b
//--- scaled
  %ea = tensor.empty() : !a
  %eb = tensor.empty() : !b
  %r1 = hip.rounded_rms_norm(%ctx) ins(%y, %h, %s : !b, !g, !s) outs(%eb : !b) {epsilon = 1.0e-5 : f32} : !b
  %r0 = hip.rounded_rms_norm(%ctx) ins(%x, %g, %s : !a, !g, !s) outs(%ea : !a) {epsilon = 1.0e-5 : f32} : !a
//--- mismatch
  %ea = tensor.empty() : !a
  %eb = tensor.empty() : !b
  %r1 = hip.rounded_rms_norm(%ctx) ins(%y, %h, %other : !b, !g, !s) outs(%eb : !b) {epsilon = 1.0e-5 : f32} : !b
  %r0 = hip.rounded_rms_norm(%ctx) ins(%x, %g, %s : !a, !g, !s) outs(%ea : !a) {epsilon = 1.0e-5 : f32} : !a
//--- plain
  %ea = tensor.empty() : !a
  %eb = tensor.empty() : !b
  %r1 = hip.rounded_rms_norm(%ctx) ins(%y, %h : !b, !g) outs(%eb : !b) {epsilon = 1.0e-5 : f32} : !b
  %r0 = hip.rounded_rms_norm(%ctx) ins(%x, %g : !a, !g) outs(%ea : !a) {epsilon = 1.0e-5 : f32} : !a
//--- cat
  %eo = tensor.empty() : !o
  %j = hip.concat(%ctx) ins(%r0, %r1 : !a, !b) outs(%eo : !o) {axis = 2 : i64} : !o
//--- return
  return %j, %passthrough : !o, !a
}
//--- shared
  return %j, %r0 : !o, !a
}
//--- shared_trans
  return %j, %x : !o, !a
}
//--- init_only
  %t = hip.transpose(%ctx) ins(%unrelated : !ot) outs(%j : !o) {perm = [0, 1, 3, 2]} : !o
  %z = hip.mul(%ctx) ins(%t, %s : !o, !s) outs(%eo : !o) -> !o
  return %z, %passthrough : !o, !a
}
//--- outer
  %et = tensor.empty() : !ot
  %t = hip.transpose(%ctx) ins(%j : !o) outs(%et : !ot) {perm = [0, 1, 3, 2]} : !ot
  %z = hip.mul(%ctx) ins(%t, %s : !ot, !s) outs(%et : !ot) -> !ot
  return %z, %passthrough : !ot, !a
}
//--- invalid
func.func @badshape(%ctx: !hip.context, %a: !a, %b: !b, %g: !g, %s: !s) -> tensor<2x3x11x64xf16> {
  %e = tensor.empty() : tensor<2x3x11x64xf16>
  // expected-error @+1 {{sequence extents must sum to the output length}}
  %j = hip.joint_rounded_rms(%ctx) ins(%a, %g, %b, %g, %s : !a, !g, !b, !g, !s) outs(%e : tensor<2x3x11x64xf16>) {epsilon = 1.0e-5 : f32, token_major = false} : tensor<2x3x11x64xf16>
  return %j : tensor<2x3x11x64xf16>
}
//--- shared_outer
  %et = tensor.empty() : !ot
  %t = hip.transpose(%ctx) ins(%j : !o) outs(%et : !ot) {perm = [0, 1, 3, 2]} : !ot
  %z = hip.mul(%ctx) ins(%t, %s : !ot, !s) outs(%et : !ot) -> !ot
  %zz = hip.mul(%ctx) ins(%z, %t : !ot, !ot) outs(%et : !ot) -> !ot
  return %zz, %passthrough : !ot, !a
}
//--- late
  %et = tensor.empty() : !ot
  %t = hip.transpose(%ctx) ins(%j : !o) outs(%et : !ot) {perm = [0, 1, 3, 2]} : !ot
  %es = tensor.empty() : !s
  %late = hip.mul(%ctx) ins(%s, %other : !s, !s) outs(%es : !s) -> !s
  %z = hip.mul(%ctx) ins(%t, %late : !ot, !s) outs(%et : !ot) -> !ot
  return %z, %passthrough : !ot, !a
}

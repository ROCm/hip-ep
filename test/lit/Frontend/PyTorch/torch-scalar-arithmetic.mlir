// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt %s --split-input-file --hip-add-context-arg --convert-torch-to-hip | FileCheck %s

// Scalar and broadcast arithmetic lowerings that have no dedicated fixture.
// Rejected forms live in torch-scalar-arithmetic-invalid.mlir.

// Constant operands fold, so 7 // 2 becomes the constant 3.
// CHECK-LABEL: func.func @floordiv_const
// CHECK: %[[Q:.*]] = arith.constant 3 : i64
// CHECK-NEXT: return %[[Q]] : i64
// CHECK-NOT: torch.
module {
  func.func @floordiv_const(%x: !torch.int) -> !torch.int {
    %c7 = torch.constant.int 7
    %c2 = torch.constant.int 2
    %r = torch.aten.floordiv.int %c7, %c2 : !torch.int, !torch.int -> !torch.int
    return %r : !torch.int
  }
}

// -----

// Python floor semantics for negative operands: -7 // -2 == 3.
// CHECK-LABEL: func.func @floordiv_const_neg
// CHECK: %[[Q:.*]] = arith.constant 3 : i64
// CHECK-NEXT: return %[[Q]] : i64
module {
  func.func @floordiv_const_neg(%x: !torch.int) -> !torch.int {
    %c7 = torch.constant.int -7
    %c2 = torch.constant.int -2
    %r = torch.aten.floordiv.int %c7, %c2 : !torch.int, !torch.int -> !torch.int
    return %r : !torch.int
  }
}

// -----

// A dynamic dividend gets truncating divsi/remsi corrected towards -inf: the
// quotient is decremented when the remainder's sign differs from the
// divisor's (remainder < 0 for a positive divisor, > 0 for a negative one).
// CHECK-LABEL: func.func @floordiv_dynamic
// CHECK-SAME: %[[X:[a-z0-9]+]]: i64
// CHECK: %[[POS:.*]] = arith.constant 2 : i64
// CHECK-NEXT: %[[NEG:.*]] = arith.constant -2 : i64
// CHECK: %[[Q0:.*]] = arith.divsi %[[X]], %[[POS]] : i64
// CHECK-NEXT: %[[R0:.*]] = arith.remsi %[[X]], %[[POS]] : i64
// CHECK-NEXT: %[[Z0:.*]] = arith.constant 0 : i64
// CHECK-NEXT: %[[C0:.*]] = arith.cmpi slt, %[[R0]], %[[Z0]] : i64
// CHECK-NEXT: %[[E0:.*]] = arith.extui %[[C0]] : i1 to i64
// CHECK-NEXT: %[[F0:.*]] = arith.subi %[[Q0]], %[[E0]] : i64
// CHECK-NEXT: %[[Q1:.*]] = arith.divsi %[[X]], %[[NEG]] : i64
// CHECK-NEXT: %[[R1:.*]] = arith.remsi %[[X]], %[[NEG]] : i64
// CHECK-NEXT: %[[Z1:.*]] = arith.constant 0 : i64
// CHECK-NEXT: %[[C1:.*]] = arith.cmpi sgt, %[[R1]], %[[Z1]] : i64
// CHECK-NEXT: %[[E1:.*]] = arith.extui %[[C1]] : i1 to i64
// CHECK-NEXT: %[[F1:.*]] = arith.subi %[[Q1]], %[[E1]] : i64
// CHECK-NEXT: return %[[F0]], %[[F1]] : i64, i64
module {
  func.func @floordiv_dynamic(%x: !torch.int) -> (!torch.int, !torch.int) {
    %c2 = torch.constant.int 2
    %m2 = torch.constant.int -2
    %r = torch.aten.floordiv.int %x, %c2 : !torch.int, !torch.int -> !torch.int
    %q = torch.aten.floordiv.int %x, %m2 : !torch.int, !torch.int -> !torch.int
    return %r, %q : !torch.int, !torch.int
  }
}

// -----

// Scalar operands become rank-0 f32 constants. add/sub/mul/div keep the tensor
// first; rsub computes scalar - tensor, so the constant is the first operand
// of hip.sub.
// CHECK-LABEL: func.func @scalar_ops
// CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x3xf32>
// CHECK: %[[T2A:.*]] = hip.constant {value = dense<2.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.add(%[[CTX]]) ins(%[[X]], %[[T2A]] : tensor<2x3xf32>, tensor<f32>) outs({{.*}} : tensor<2x3xf32>) -> tensor<2x3xf32>
// CHECK: %[[T2B:.*]] = hip.constant {value = dense<2.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.sub(%[[CTX]]) ins(%[[X]], %[[T2B]] : tensor<2x3xf32>, tensor<f32>) outs({{.*}} : tensor<2x3xf32>) : tensor<2x3xf32>
// CHECK: %[[T5:.*]] = hip.constant {value = dense<5.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.sub(%[[CTX]]) ins(%[[T5]], %[[X]] : tensor<f32>, tensor<2x3xf32>) outs({{.*}} : tensor<2x3xf32>) : tensor<2x3xf32>
// CHECK: %[[T2C:.*]] = hip.constant {value = dense<2.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.mul(%[[CTX]]) ins(%[[X]], %[[T2C]] : tensor<2x3xf32>, tensor<f32>) outs({{.*}} : tensor<2x3xf32>) -> tensor<2x3xf32>
// CHECK: %[[T2D:.*]] = hip.constant {value = dense<2.000000e+00> : tensor<f32>} : tensor<f32>
// CHECK: hip.div(%[[CTX]]) ins(%[[X]], %[[T2D]] : tensor<2x3xf32>, tensor<f32>) outs({{.*}} : tensor<2x3xf32>) : tensor<2x3xf32>
// CHECK-NOT: torch.
module {
  func.func @scalar_ops(%x: !torch.vtensor<[2,3],f32>) -> (!torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>) {
    %one = torch.constant.int 1
    %two = torch.constant.float 2.0
    %five = torch.constant.float 5.0
    %a = torch.aten.add.Scalar %x, %two, %one : !torch.vtensor<[2,3],f32>, !torch.float, !torch.int -> !torch.vtensor<[2,3],f32>
    %s = torch.aten.sub.Scalar %x, %two, %one : !torch.vtensor<[2,3],f32>, !torch.float, !torch.int -> !torch.vtensor<[2,3],f32>
    %r = torch.aten.rsub.Scalar %x, %five, %one : !torch.vtensor<[2,3],f32>, !torch.float, !torch.int -> !torch.vtensor<[2,3],f32>
    %m = torch.aten.mul.Scalar %x, %two : !torch.vtensor<[2,3],f32>, !torch.float -> !torch.vtensor<[2,3],f32>
    %d = torch.aten.div.Scalar %x, %two : !torch.vtensor<[2,3],f32>, !torch.float -> !torch.vtensor<[2,3],f32>
    return %a, %s, %r, %m, %d : !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>, !torch.vtensor<[2,3],f32>
  }
}

// -----

// pow.Scalar(base, exponent_tensor) is base^e == exp(e * ln(base)): the
// constant is ln(2) in f32.
// CHECK-LABEL: func.func @pow_scalar
// CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[E:.*]]: tensor<4xf32>
// CHECK: %[[LN2:.*]] = hip.constant {value = dense<0.693147182> : tensor<f32>} : tensor<f32>
// CHECK: %[[PROD:.*]] = hip.mul(%[[CTX]]) ins(%[[E]], %[[LN2]] : tensor<4xf32>, tensor<f32>) outs({{.*}} : tensor<4xf32>) -> tensor<4xf32>
// CHECK: hip.exp(%[[CTX]]) ins(%[[PROD]] : tensor<4xf32>) outs({{.*}} : tensor<4xf32>) : tensor<4xf32>
// CHECK-NOT: torch.
module {
  func.func @pow_scalar(%e: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
    %two = torch.constant.float 2.0
    %r = torch.aten.pow.Scalar %two, %e : !torch.float, !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
    return %r : !torch.vtensor<[4],f32>
  }
}

// -----

// A base of one folds to ones: pow(1, NaN) is 1 in PyTorch, which
// exp(x * ln(1)) cannot reproduce.
// CHECK-LABEL: func.func @pow_scalar_base_one
// CHECK-NOT: hip.exp
// CHECK: [[ONES:%.*]] = hip.constant {value = dense<1.000000e+00> : tensor<4xf32>} : tensor<4xf32>
// CHECK-NOT: hip.exp
// CHECK: return [[ONES]] : tensor<4xf32>
module {
  func.func @pow_scalar_base_one(%e: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
    %one = torch.constant.float 1.0
    %r = torch.aten.pow.Scalar %one, %e : !torch.float, !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
    return %r : !torch.vtensor<[4],f32>
  }
}

// -----

// Floor division follows PyTorch's div_floor_floating: the quotient is derived
// from the exact fmod remainder instead of flooring the rounded quotient, so
// 1.0 // 0.1 is 9.0 rather than 10.0.
// CHECK-LABEL: func.func @div_floor
// CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<4xf32>, %[[Y:.*]]: tensor<4xf32>
// CHECK: %[[Q:.*]] = hip.div(%[[CTX]]) ins(%[[X]], %[[Y]] : tensor<4xf32>, tensor<4xf32>) outs({{.*}} : tensor<4xf32>) : tensor<4xf32>
// CHECK: %[[M:.*]] = hip.mod(%[[CTX]]) ins(%[[X]], %[[Y]] : tensor<4xf32>, tensor<4xf32>) outs({{.*}} : tensor<4xf32>) {fmod = 1 : i64} : tensor<4xf32>
// CHECK: hip.sub(%[[CTX]]) ins(%[[X]], %[[M]] :
// CHECK: hip.div(%[[CTX]])
// CHECK: hip.less(%[[CTX]])
// CHECK: hip.and(%[[CTX]])
// CHECK: hip.where(%[[CTX]])
// CHECK: hip.floor(%[[CTX]])
// CHECK: hip.where(%[[CTX]])
// CHECK: hip.mul(%[[CTX]]) ins(%[[Q]],
// CHECK: hip.where(%[[CTX]])
// CHECK: hip.equal(%[[CTX]]) ins(%[[Y]],
// CHECK: hip.where(%[[CTX]]) ins({{.*}}, %[[Q]],
// CHECK-NOT: torch.
module {
  func.func @div_floor(%x: !torch.vtensor<[4],f32>, %y: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
    %mode = torch.constant.str "floor"
    %r = torch.aten.div.Tensor_mode %x, %y, %mode : !torch.vtensor<[4],f32>, !torch.vtensor<[4],f32>, !torch.str -> !torch.vtensor<[4],f32>
    return %r : !torch.vtensor<[4],f32>
  }
}

// -----

// Rank 5 with a single broadcast axis packs into 3 groups: adjacent axes with
// the same broadcast pattern merge, so no hip.expand is needed.
// CHECK-LABEL: func.func @rank5_packed
// CHECK-SAME: %[[CTX:.*]]: !hip.context, %[[A:.*]]: tensor<2x3x1x4x5xf32>, %[[B:.*]]: tensor<2x3x6x4x5xf32>
// CHECK-NOT: hip.expand
// CHECK: %[[PA:.*]] = tensor.collapse_shape %[[A]] {{\[\[0, 1\], \[2\], \[3, 4\]\]}} : tensor<2x3x1x4x5xf32> into tensor<6x1x20xf32>
// CHECK: %[[PB:.*]] = tensor.collapse_shape %[[B]] {{\[\[0, 1\], \[2\], \[3, 4\]\]}} : tensor<2x3x6x4x5xf32> into tensor<6x6x20xf32>
// CHECK: %[[SUM:.*]] = hip.add(%[[CTX]]) ins(%[[PA]], %[[PB]] : tensor<6x1x20xf32>, tensor<6x6x20xf32>) outs({{.*}} : tensor<6x6x20xf32>) -> tensor<6x6x20xf32>
// CHECK: %[[OUT:.*]] = tensor.expand_shape %[[SUM]] {{\[\[0, 1\], \[2\], \[3, 4\]\]}} output_shape [2, 3, 6, 4, 5] : tensor<6x6x20xf32> into tensor<2x3x6x4x5xf32>
// CHECK: return %[[OUT]] : tensor<2x3x6x4x5xf32>
// CHECK-NOT: torch.
module {
  func.func @rank5_packed(%a: !torch.vtensor<[2,3,1,4,5],f32>, %b: !torch.vtensor<[2,3,6,4,5],f32>) -> !torch.vtensor<[2,3,6,4,5],f32> {
    %one = torch.constant.int 1
    %r = torch.aten.add.Tensor %a, %b, %one : !torch.vtensor<[2,3,1,4,5],f32>, !torch.vtensor<[2,3,6,4,5],f32>, !torch.int -> !torch.vtensor<[2,3,6,4,5],f32>
    return %r : !torch.vtensor<[2,3,6,4,5],f32>
  }
}

// -----

// An integer scalar is rounded once to f32. 4611686293305294849 is 2^62 plus
// just over half an f32 ulp (2^39), so it must round up to 2^62 + 2^39; going
// through double first would tie and round back down to 2^62.
// CHECK-LABEL: func.func @int_scalar_single_rounding
// CHECK: hip.constant {value = dense<4.61168657E+18> : tensor<f32>}
module {
  func.func @int_scalar_single_rounding(%x: !torch.vtensor<[2,3],f32>) -> !torch.vtensor<[2,3],f32> {
    %big = torch.constant.int 4611686293305294849
    %m = torch.aten.mul.Scalar %x, %big : !torch.vtensor<[2,3],f32>, !torch.int -> !torch.vtensor<[2,3],f32>
    return %m : !torch.vtensor<[2,3],f32>
  }
}

// -----

// Kernel limits are the runtime's concern: zero-extent tensors, element counts
// above 32 bits and broadcasts above rank 8 still lower to HIP ops.
// CHECK-LABEL: func.func @zero_extent_promotion
// CHECK: hip.cast(%{{.*}}) ins(%{{.*}} : tensor<0x3xf16>) outs(%{{.*}} : tensor<0x3xf32>) {to = 1 : i64} : tensor<0x3xf32>
// CHECK: hip.add(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<0x3xf32>, tensor<0x3xf32>) outs(%{{.*}} : tensor<0x3xf32>) -> tensor<0x3xf32>
// CHECK-NOT: torch.
module {
  func.func @zero_extent_promotion(%a: !torch.vtensor<[0,3],f16>, %b: !torch.vtensor<[0,3],f32>) -> !torch.vtensor<[0,3],f32> {
    %one = torch.constant.int 1
    %r = torch.aten.add.Tensor %a, %b, %one : !torch.vtensor<[0,3],f16>, !torch.vtensor<[0,3],f32>, !torch.int -> !torch.vtensor<[0,3],f32>
    return %r : !torch.vtensor<[0,3],f32>
  }
}

// -----

// CHECK-LABEL: func.func @large_volume
// CHECK: hip.add(%{{.*}}) ins(%{{.*}}, %{{.*}} : tensor<65536x65536xf32>, tensor<65536x65536xf32>) outs(%{{.*}} : tensor<65536x65536xf32>) -> tensor<65536x65536xf32>
// CHECK-NOT: torch.
module {
  func.func @large_volume(%a: !torch.vtensor<[65536,65536],f32>, %b: !torch.vtensor<[65536,65536],f32>) -> !torch.vtensor<[65536,65536],f32> {
    %one = torch.constant.int 1
    %r = torch.aten.add.Tensor %a, %b, %one : !torch.vtensor<[65536,65536],f32>, !torch.vtensor<[65536,65536],f32>, !torch.int -> !torch.vtensor<[65536,65536],f32>
    return %r : !torch.vtensor<[65536,65536],f32>
  }
}

// -----

// CHECK-LABEL: func.func @rank9
// CHECK: hip.expand
// CHECK: hip.add
// CHECK-NOT: torch.
module {
  func.func @rank9(%a: !torch.vtensor<[2,1,2,1,2,1,2,1,2],f32>, %b: !torch.vtensor<[1,2,1,2,1,2,1,2,1],f32>) -> !torch.vtensor<[2,2,2,2,2,2,2,2,2],f32> {
    %one = torch.constant.int 1
    %r = torch.aten.add.Tensor %a, %b, %one : !torch.vtensor<[2,1,2,1,2,1,2,1,2],f32>, !torch.vtensor<[1,2,1,2,1,2,1,2,1],f32>, !torch.int -> !torch.vtensor<[2,2,2,2,2,2,2,2,2],f32>
    return %r : !torch.vtensor<[2,2,2,2,2,2,2,2,2],f32>
  }
}

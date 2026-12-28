// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// `--hip-resolve-if-result-dims` on the post-conversion spelling of decoder
// head reshapes: a size read back from a shape tensor built as
// where(equal(target, 0), shape, target) (Reshape's "0 copies the input dim"),
// and a -1 entry inferred by division. Both must become caller-side host
// arithmetic on the captured dims, with no readback, and the division must be
// guarded because the untaken branch's size is computed too.

// RUN: hip-mlir-opt --hip-resolve-if-result-dims --cse --split-input-file %s | FileCheck %s

module {
  func.func @main_graph(%ctx: !hip.context, %c: i1, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %d0 = hip.if_result_dim(%c) captures(%x : tensor<?x?xf32>)
        then @then_n0 else @else_n1 {result_index = 0 : i32, dim = 0 : i64}
    %init = tensor.empty(%d0) : tensor<?x8x64xf32>
    %r = hip.if(%ctx, %c) outs(%init : tensor<?x8x64xf32>)
        captures(%x : tensor<?x?xf32>) -> (tensor<?x8x64xf32>)
        then @then_n0 else @else_n1 {num_outputs = 1 : i32}
    return %r : tensor<?x8x64xf32>
  }

  func.func private @then_n0(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %c0 = arith.constant 0 : index
    %n = tensor.dim %x, %c0 : tensor<?x?xf32>
    %n64 = arith.index_cast %n : index to i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %shape = tensor.from_elements %n64, %c8, %c64 : tensor<3xi64>
    %target = arith.constant dense<[0, 8, 64]> : tensor<3xi64>
    %zeros = arith.constant dense<0> : tensor<3xi64>
    %eq_init = tensor.empty() : tensor<3xui8>
    %eq = hip.equal(%ctx) ins(%target, %zeros : tensor<3xi64>, tensor<3xi64>)
        outs(%eq_init : tensor<3xui8>) : tensor<3xui8>
    %w_init = tensor.empty() : tensor<3xi64>
    %w = hip.where(%ctx) ins(%eq, %shape, %target
        : tensor<3xui8>, tensor<3xi64>, tensor<3xi64>)
        outs(%w_init : tensor<3xi64>) : tensor<3xi64>
    %first = tensor.extract_slice %w[0] [1] [1] : tensor<3xi64> to tensor<1xi64>
    %scalar = tensor.collapse_shape %first [] : tensor<1xi64> into tensor<i64>
    %rows = hip.readback_scalar(%ctx, %scalar : tensor<i64>) -> i64
    %rows_idx = arith.index_cast %rows : i64 to index
    %y = tensor.reshape %x(%w)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    %out_init = tensor.empty(%rows_idx) : tensor<?x8x64xf32>
    %out = hip.neg(%ctx) ins(%y : tensor<?x8x64xf32>)
        outs(%out_init : tensor<?x8x64xf32>) : tensor<?x8x64xf32>
    return %out : tensor<?x8x64xf32>
  }

  // -1 inference: rows = (n * m) / m with a run-time divisor.
  func.func private @else_n1(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %n = tensor.dim %x, %c0 : tensor<?x?xf32>
    %m = tensor.dim %x, %c1 : tensor<?x?xf32>
    %total = arith.muli %n, %m : index
    %rows = arith.divsi %total, %m : index
    %rows_i64 = arith.index_cast %rows : index to i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %shape = tensor.from_elements %rows_i64, %c8, %c64 : tensor<3xi64>
    %y = tensor.reshape %x(%shape)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }
}

// CHECK-LABEL: func.func @main_graph(
// CHECK-SAME: %{{.*}}: !hip.context, %[[COND:.*]]: i1, %[[X:.*]]: tensor<?x?xf32>)
// CHECK-NOT: hip.readback_scalar
// CHECK: %[[N:.*]] = tensor.dim %[[X]], %{{.*}} : tensor<?x?xf32>
// CHECK: %[[THEN:.*]] = arith.select %{{.*}}, %[[N]], %{{.*}} : index
// CHECK: %[[M:.*]] = tensor.dim %[[X]], %{{.*}} : tensor<?x?xf32>
// CHECK: %[[TOTAL:.*]] = arith.muli %[[N]], %[[M]] : index
// CHECK: %[[IS_ZERO:.*]] = arith.cmpi eq, %[[M]], %{{.*}} : index
// CHECK: %[[IS_NEG1:.*]] = arith.cmpi eq, %[[M]], %{{.*}} : index
// CHECK: %[[UNSAFE:.*]] = arith.ori %[[IS_ZERO]], %[[IS_NEG1]] : i1
// CHECK: %[[NEG:.*]] = arith.subi %{{.*}}, %[[TOTAL]] : index
// CHECK: %[[DIVISOR:.*]] = arith.select %[[UNSAFE]], %{{.*}}, %[[M]] : index
// CHECK: %[[QUOT:.*]] = arith.divsi %[[TOTAL]], %[[DIVISOR]] : index
// CHECK: %[[ELSE:.*]] = arith.select %[[IS_NEG1]], %[[NEG]], %[[QUOT]] : index
// CHECK: %[[SIZE:.*]] = arith.select %[[COND]], %{{.*}}, %[[ELSE]] : index
// CHECK: tensor.empty(%[[SIZE]]) : tensor<?x8x64xf32>
// CHECK-NOT: hip.if_result_dim
// CHECK: hip.if
// CHECK-LABEL: func.func private @then_n0
// CHECK: hip.readback_scalar

// -----

// A shape entry narrowed to i32 before it reaches the shape tensor keeps the
// truncation: the caller re-extends the narrowed value instead of reusing the
// index.
module {
  func.func @narrow_from_elements(%ctx: !hip.context, %c: i1,
                                  %x: tensor<?x?xf32>) -> tensor<?x8x64xf32> {
    %d0 = hip.if_result_dim(%c) captures(%x : tensor<?x?xf32>)
        then @narrow_then else @narrow_else {result_index = 0 : i32, dim = 0 : i64}
    %init = tensor.empty(%d0) : tensor<?x8x64xf32>
    %r = hip.if(%ctx, %c) outs(%init : tensor<?x8x64xf32>)
        captures(%x : tensor<?x?xf32>) -> (tensor<?x8x64xf32>)
        then @narrow_then else @narrow_else {num_outputs = 1 : i32}
    return %r : tensor<?x8x64xf32>
  }

  func.func private @narrow_then(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %c0 = arith.constant 0 : index
    %n = tensor.dim %x, %c0 : tensor<?x?xf32>
    %n32 = arith.index_cast %n : index to i32
    %c8 = arith.constant 8 : i32
    %c64 = arith.constant 64 : i32
    %shape = tensor.from_elements %n32, %c8, %c64 : tensor<3xi32>
    %y = tensor.reshape %x(%shape)
        : (tensor<?x?xf32>, tensor<3xi32>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }

  func.func private @narrow_else(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %shape = arith.constant dense<[4, 8, 64]> : tensor<3xi64>
    %y = tensor.reshape %x(%shape)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }
}

// CHECK-LABEL: func.func @narrow_from_elements(
// CHECK-SAME: %{{.*}}: !hip.context, %[[COND:.*]]: i1, %[[X:.*]]: tensor<?x?xf32>)
// CHECK: %[[N:.*]] = tensor.dim %[[X]], %{{.*}} : tensor<?x?xf32>
// CHECK: %[[N32:.*]] = arith.index_cast %[[N]] : index to i32
// CHECK: %[[THEN:.*]] = arith.index_cast %[[N32]] : i32 to index
// CHECK: %[[SIZE:.*]] = arith.select %[[COND]], %[[THEN]], %{{.*}} : index
// CHECK: tensor.empty(%[[SIZE]]) : tensor<?x8x64xf32>

// -----

// hip.cast to i32 truncates and sign-extends, rather than passing the i64
// value through.
module {
  func.func @narrow_hip_cast(%ctx: !hip.context, %c: i1,
                             %x: tensor<?x?xf32>) -> tensor<?x8x64xf32> {
    %d0 = hip.if_result_dim(%c) captures(%x : tensor<?x?xf32>)
        then @cast_then else @cast_else {result_index = 0 : i32, dim = 0 : i64}
    %init = tensor.empty(%d0) : tensor<?x8x64xf32>
    %r = hip.if(%ctx, %c) outs(%init : tensor<?x8x64xf32>)
        captures(%x : tensor<?x?xf32>) -> (tensor<?x8x64xf32>)
        then @cast_then else @cast_else {num_outputs = 1 : i32}
    return %r : tensor<?x8x64xf32>
  }

  func.func private @cast_then(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %c0 = arith.constant 0 : index
    %n = tensor.dim %x, %c0 : tensor<?x?xf32>
    %n64 = arith.index_cast %n : index to i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %shape = tensor.from_elements %n64, %c8, %c64 : tensor<3xi64>
    %cast_init = tensor.empty() : tensor<3xi32>
    %shape32 = hip.cast(%ctx) ins(%shape : tensor<3xi64>)
        outs(%cast_init : tensor<3xi32>) {to = 6 : i64} : tensor<3xi32>
    %y = tensor.reshape %x(%shape32)
        : (tensor<?x?xf32>, tensor<3xi32>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }

  func.func private @cast_else(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %shape = arith.constant dense<[4, 8, 64]> : tensor<3xi64>
    %y = tensor.reshape %x(%shape)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }
}

// CHECK-LABEL: func.func @narrow_hip_cast(
// CHECK-SAME: %{{.*}}: !hip.context, %[[COND:.*]]: i1, %[[X:.*]]: tensor<?x?xf32>)
// CHECK: %[[N:.*]] = tensor.dim %[[X]], %{{.*}} : tensor<?x?xf32>
// CHECK: %[[N32:.*]] = arith.index_cast %[[N]] : index to i32
// CHECK: %[[THEN:.*]] = arith.index_cast %[[N32]] : i32 to index
// CHECK: %[[SIZE:.*]] = arith.select %[[COND]], %[[THEN]], %{{.*}} : index
// CHECK: tensor.empty(%[[SIZE]]) : tensor<?x8x64xf32>
// CHECK-NOT: hip.if_result_dim
// CHECK: hip.if

// -----

// hip.div on a shape tensor: the untaken branch's divisor may be zero (an
// empty input), and its size is computed anyway, so the divisor is guarded.
module {
  func.func @guarded_hip_div(%ctx: !hip.context, %c: i1,
                             %x: tensor<?x?xf32>) -> tensor<?x8x64xf32> {
    %d0 = hip.if_result_dim(%c) captures(%x : tensor<?x?xf32>)
        then @div_then else @div_else {result_index = 0 : i32, dim = 0 : i64}
    %init = tensor.empty(%d0) : tensor<?x8x64xf32>
    %r = hip.if(%ctx, %c) outs(%init : tensor<?x8x64xf32>)
        captures(%x : tensor<?x?xf32>) -> (tensor<?x8x64xf32>)
        then @div_then else @div_else {num_outputs = 1 : i32}
    return %r : tensor<?x8x64xf32>
  }

  func.func private @div_then(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %n = tensor.dim %x, %c0 : tensor<?x?xf32>
    %m = tensor.dim %x, %c1 : tensor<?x?xf32>
    %n64 = arith.index_cast %n : index to i64
    %m64 = arith.index_cast %m : index to i64
    %one = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %num = tensor.from_elements %n64, %c8, %c64 : tensor<3xi64>
    %den = tensor.from_elements %m64, %one, %one : tensor<3xi64>
    %q_init = tensor.empty() : tensor<3xi64>
    %q = hip.div(%ctx) ins(%num, %den : tensor<3xi64>, tensor<3xi64>)
        outs(%q_init : tensor<3xi64>) : tensor<3xi64>
    %y = tensor.reshape %x(%q)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }

  func.func private @div_else(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %shape = arith.constant dense<[4, 8, 64]> : tensor<3xi64>
    %y = tensor.reshape %x(%shape)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }
}

// CHECK-LABEL: func.func @guarded_hip_div(
// CHECK-SAME: %{{.*}}: !hip.context, %[[COND:.*]]: i1, %[[X:.*]]: tensor<?x?xf32>)
// CHECK-DAG: %[[N:.*]] = tensor.dim %[[X]], %c0
// CHECK-DAG: %[[M:.*]] = tensor.dim %[[X]], %c1
// CHECK: %[[IS_ZERO:.*]] = arith.cmpi eq, %[[M]], %{{.*}} : index
// CHECK: %[[IS_NEG1:.*]] = arith.cmpi eq, %[[M]], %{{.*}} : index
// CHECK: %[[UNSAFE:.*]] = arith.ori %[[IS_ZERO]], %[[IS_NEG1]] : i1
// CHECK: %[[DIVISOR:.*]] = arith.select %[[UNSAFE]], %{{.*}}, %[[M]] : index
// CHECK: %[[QUOT:.*]] = arith.divsi %[[N]], %[[DIVISOR]] : index
// CHECK: %[[NEG:.*]] = arith.subi %{{.*}}, %[[N]] : index
// CHECK: %[[THEN:.*]] = arith.select %[[IS_NEG1]], %[[NEG]], %[[QUOT]] : index
// CHECK: %[[SIZE:.*]] = arith.select %[[COND]], %[[THEN]], %{{.*}} : index
// CHECK: tensor.empty(%[[SIZE]]) : tensor<?x8x64xf32>

// -----

// i32 shape arithmetic that overflows before the cast to i64: the branch
// computes Mul(n, n) + 1 in 32 bits, so each step wraps to i32 in the caller
// too rather than evaluating at index width.
module {
  func.func @narrow_overflow_before_widening(%ctx: !hip.context, %c: i1,
      %x: tensor<?x?xf32>) -> tensor<?x8x64xf32> {
    %d0 = hip.if_result_dim(%c) captures(%x : tensor<?x?xf32>)
        then @ovf_then else @ovf_else {result_index = 0 : i32, dim = 0 : i64}
    %init = tensor.empty(%d0) : tensor<?x8x64xf32>
    %r = hip.if(%ctx, %c) outs(%init : tensor<?x8x64xf32>)
        captures(%x : tensor<?x?xf32>) -> (tensor<?x8x64xf32>)
        then @ovf_then else @ovf_else {num_outputs = 1 : i32}
    return %r : tensor<?x8x64xf32>
  }

  func.func private @ovf_then(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %c0 = arith.constant 0 : index
    %n = tensor.dim %x, %c0 : tensor<?x?xf32>
    %n64 = arith.index_cast %n : index to i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %shape = tensor.from_elements %n64, %c8, %c64 : tensor<3xi64>
    %i32_init = tensor.empty() : tensor<3xi32>
    %s32 = hip.cast(%ctx) ins(%shape : tensor<3xi64>)
        outs(%i32_init : tensor<3xi32>) {to = 6 : i64} : tensor<3xi32>
    %sq = hip.mul(%ctx) ins(%s32, %s32 : tensor<3xi32>, tensor<3xi32>)
        outs(%i32_init : tensor<3xi32>) -> tensor<3xi32>
    %one = arith.constant dense<1> : tensor<3xi32>
    %sum = hip.add(%ctx) ins(%sq, %one : tensor<3xi32>, tensor<3xi32>)
        outs(%i32_init : tensor<3xi32>) -> tensor<3xi32>
    %i64_init = tensor.empty() : tensor<3xi64>
    %wide = hip.cast(%ctx) ins(%sum : tensor<3xi32>)
        outs(%i64_init : tensor<3xi64>) {to = 7 : i64} : tensor<3xi64>
    %y = tensor.reshape %x(%wide)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }

  func.func private @ovf_else(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %shape = arith.constant dense<[4, 8, 64]> : tensor<3xi64>
    %y = tensor.reshape %x(%shape)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }
}

// CHECK-LABEL: func.func @narrow_overflow_before_widening(
// CHECK-SAME: %{{.*}}: !hip.context, %[[COND:.*]]: i1, %[[X:.*]]: tensor<?x?xf32>)
// CHECK: %[[N:.*]] = tensor.dim %[[X]], %{{.*}} : tensor<?x?xf32>
// CHECK: %[[N32:.*]] = arith.index_cast %[[N]] : index to i32
// CHECK: %[[NW:.*]] = arith.index_cast %[[N32]] : i32 to index
// CHECK: %[[SQ:.*]] = arith.muli %[[NW]], %[[NW]] : index
// CHECK: %[[SQ32:.*]] = arith.index_cast %[[SQ]] : index to i32
// CHECK: %[[SQW:.*]] = arith.index_cast %[[SQ32]] : i32 to index
// CHECK: %[[SUM:.*]] = arith.addi %[[SQW]], %{{.*}} : index
// CHECK: %[[SUM32:.*]] = arith.index_cast %[[SUM]] : index to i32
// CHECK: %[[THEN:.*]] = arith.index_cast %[[SUM32]] : i32 to index
// CHECK: %[[SIZE:.*]] = arith.select %[[COND]], %[[THEN]], %{{.*}} : index
// CHECK: tensor.empty(%[[SIZE]]) : tensor<?x8x64xf32>

// -----

// An unsigned shape constant is zero-extended: ui8 255 cast to i64 is 255,
// not the -1 its bit pattern reads as when sign-extended.
module {
  func.func @unsigned_constant(%ctx: !hip.context, %c: i1,
                               %x: tensor<?x?xf32>) -> tensor<?x8x64xf32> {
    %d0 = hip.if_result_dim(%c) captures(%x : tensor<?x?xf32>)
        then @u8_then else @u8_else {result_index = 0 : i32, dim = 0 : i64}
    %init = tensor.empty(%d0) : tensor<?x8x64xf32>
    %r = hip.if(%ctx, %c) outs(%init : tensor<?x8x64xf32>)
        captures(%x : tensor<?x?xf32>) -> (tensor<?x8x64xf32>)
        then @u8_then else @u8_else {num_outputs = 1 : i32}
    return %r : tensor<?x8x64xf32>
  }

  func.func private @u8_then(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %shape8 = hip.constant {value = dense<[255, 8, 64]> : tensor<3xui8>}
        : tensor<3xui8>
    %i64_init = tensor.empty() : tensor<3xi64>
    %shape = hip.cast(%ctx) ins(%shape8 : tensor<3xui8>)
        outs(%i64_init : tensor<3xi64>) {to = 7 : i64} : tensor<3xi64>
    %y = tensor.reshape %x(%shape)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }

  func.func private @u8_else(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %shape = arith.constant dense<[4, 8, 64]> : tensor<3xi64>
    %y = tensor.reshape %x(%shape)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }
}

// CHECK-LABEL: func.func @unsigned_constant(
// CHECK-SAME: %{{.*}}: !hip.context, %[[COND:.*]]: i1, %{{.*}}: tensor<?x?xf32>)
// CHECK-DAG: %[[C255:.*]] = arith.constant 255 : index
// CHECK-DAG: %[[C4:.*]] = arith.constant 4 : index
// CHECK-NOT: arith.constant -1 : index
// CHECK: %[[SIZE:.*]] = arith.select %[[COND]], %[[C255]], %[[C4]] : index
// CHECK: tensor.empty(%[[SIZE]]) : tensor<?x8x64xf32>

// -----

// Gather(Shape(x), Cast(0)): the constant index reaches the Gather through a
// hip.cast to i32. The rebuilt cast folds, so the index is still a constant
// and the size resolves to dim 0 of x.
module {
  func.func @casted_gather_index(%ctx: !hip.context, %c: i1,
                                 %x: tensor<?x?xf32>) -> tensor<?x8x64xf32> {
    %d0 = hip.if_result_dim(%c) captures(%x : tensor<?x?xf32>)
        then @gather_then else @gather_else {result_index = 0 : i32, dim = 0 : i64}
    %init = tensor.empty(%d0) : tensor<?x8x64xf32>
    %r = hip.if(%ctx, %c) outs(%init : tensor<?x8x64xf32>)
        captures(%x : tensor<?x?xf32>) -> (tensor<?x8x64xf32>)
        then @gather_then else @gather_else {num_outputs = 1 : i32}
    return %r : tensor<?x8x64xf32>
  }

  func.func private @gather_then(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %c0 = arith.constant 0 : index
    %n = tensor.dim %x, %c0 : tensor<?x?xf32>
    %n64 = arith.index_cast %n : index to i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %shape = tensor.from_elements %n64, %c8, %c64 : tensor<3xi64>
    %idx64 = arith.constant dense<0> : tensor<1xi64>
    %idx_init = tensor.empty() : tensor<1xi32>
    %idx = hip.cast(%ctx) ins(%idx64 : tensor<1xi64>)
        outs(%idx_init : tensor<1xi32>) {to = 6 : i64} : tensor<1xi32>
    %rows_init = tensor.empty() : tensor<1xi64>
    %rows = hip.gather(%ctx) ins(%shape, %idx : tensor<3xi64>, tensor<1xi32>)
        outs(%rows_init : tensor<1xi64>) {axis = 0 : i64} : tensor<1xi64>
    %base = arith.constant dense<[1, 8, 64]> : tensor<3xi64>
    %target = tensor.insert_slice %rows into %base[0] [1] [1]
        : tensor<1xi64> into tensor<3xi64>
    %y = tensor.reshape %x(%target)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }

  func.func private @gather_else(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %shape = arith.constant dense<[4, 8, 64]> : tensor<3xi64>
    %y = tensor.reshape %x(%shape)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }
}

// CHECK-LABEL: func.func @casted_gather_index(
// CHECK-SAME: %{{.*}}: !hip.context, %[[COND:.*]]: i1, %[[X:.*]]: tensor<?x?xf32>)
// CHECK: %[[N:.*]] = tensor.dim %[[X]], %{{.*}} : tensor<?x?xf32>
// CHECK: %[[SIZE:.*]] = arith.select %[[COND]], %[[N]], %{{.*}} : index
// CHECK: tensor.empty(%[[SIZE]]) : tensor<?x8x64xf32>
// CHECK-NOT: hip.if_result_dim

// -----

// Gather(Shape(x), [trunci(1 + -1)]): the index is scalar arith packed with
// from_elements. The resolver clones that arith without folding it, so the
// index must be evaluated before the Gather can pick element 0.
module {
  func.func @computed_gather_index(%ctx: !hip.context, %c: i1,
                                   %x: tensor<?x?xf32>) -> tensor<?x8x64xf32> {
    %d0 = hip.if_result_dim(%c) captures(%x : tensor<?x?xf32>)
        then @computed_then else @computed_else {result_index = 0 : i32, dim = 0 : i64}
    %init = tensor.empty(%d0) : tensor<?x8x64xf32>
    %r = hip.if(%ctx, %c) outs(%init : tensor<?x8x64xf32>)
        captures(%x : tensor<?x?xf32>) -> (tensor<?x8x64xf32>)
        then @computed_then else @computed_else {num_outputs = 1 : i32}
    return %r : tensor<?x8x64xf32>
  }

  func.func private @computed_then(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %c0 = arith.constant 0 : index
    %n = tensor.dim %x, %c0 : tensor<?x?xf32>
    %n64 = arith.index_cast %n : index to i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %shape = tensor.from_elements %n64, %c8, %c64 : tensor<3xi64>
    %one = arith.constant 1 : i64
    %minus_one = arith.constant -1 : i64
    %k64 = arith.addi %one, %minus_one : i64
    %k = arith.trunci %k64 : i64 to i32
    %idx = tensor.from_elements %k : tensor<1xi32>
    %rows_init = tensor.empty() : tensor<1xi64>
    %rows = hip.gather(%ctx) ins(%shape, %idx : tensor<3xi64>, tensor<1xi32>)
        outs(%rows_init : tensor<1xi64>) {axis = 0 : i64} : tensor<1xi64>
    %base = arith.constant dense<[1, 8, 64]> : tensor<3xi64>
    %target = tensor.insert_slice %rows into %base[0] [1] [1]
        : tensor<1xi64> into tensor<3xi64>
    %y = tensor.reshape %x(%target)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }

  func.func private @computed_else(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %shape = arith.constant dense<[4, 8, 64]> : tensor<3xi64>
    %y = tensor.reshape %x(%shape)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }
}

// CHECK-LABEL: func.func @computed_gather_index(
// CHECK-SAME: %{{.*}}: !hip.context, %[[COND:.*]]: i1, %[[X:.*]]: tensor<?x?xf32>)
// CHECK: %[[N:.*]] = tensor.dim %[[X]], %{{.*}} : tensor<?x?xf32>
// CHECK: %[[SIZE:.*]] = arith.select %[[COND]], %[[N]], %{{.*}} : index
// CHECK: tensor.empty(%[[SIZE]]) : tensor<?x8x64xf32>
// CHECK-NOT: hip.if_result_dim

// -----

// Gather(Shape(x), [dim 1 of x]): the index is known only at run time but is
// host-computable, so the Gather becomes a select among the shape elements,
// with a negative index counted from the end.
module {
  func.func @host_gather_index(%ctx: !hip.context, %c: i1,
                               %x: tensor<?x?xf32>) -> tensor<?x8x64xf32> {
    %d0 = hip.if_result_dim(%c) captures(%x : tensor<?x?xf32>)
        then @host_index_then else @host_index_else {result_index = 0 : i32, dim = 0 : i64}
    %init = tensor.empty(%d0) : tensor<?x8x64xf32>
    %r = hip.if(%ctx, %c) outs(%init : tensor<?x8x64xf32>)
        captures(%x : tensor<?x?xf32>) -> (tensor<?x8x64xf32>)
        then @host_index_then else @host_index_else {num_outputs = 1 : i32}
    return %r : tensor<?x8x64xf32>
  }

  func.func private @host_index_then(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %n = tensor.dim %x, %c0 : tensor<?x?xf32>
    %n64 = arith.index_cast %n : index to i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %shape = tensor.from_elements %n64, %c8, %c64 : tensor<3xi64>
    %m = tensor.dim %x, %c1 : tensor<?x?xf32>
    %k = arith.index_cast %m : index to i32
    %idx = tensor.from_elements %k : tensor<1xi32>
    %rows_init = tensor.empty() : tensor<1xi64>
    %rows = hip.gather(%ctx) ins(%shape, %idx : tensor<3xi64>, tensor<1xi32>)
        outs(%rows_init : tensor<1xi64>) {axis = 0 : i64} : tensor<1xi64>
    %base = arith.constant dense<[1, 8, 64]> : tensor<3xi64>
    %target = tensor.insert_slice %rows into %base[0] [1] [1]
        : tensor<1xi64> into tensor<3xi64>
    %y = tensor.reshape %x(%target)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }

  func.func private @host_index_else(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %shape = arith.constant dense<[4, 8, 64]> : tensor<3xi64>
    %y = tensor.reshape %x(%shape)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }
}

// CHECK-LABEL: func.func @host_gather_index(
// CHECK-SAME: %{{.*}}: !hip.context, %[[COND:.*]]: i1, %[[X:.*]]: tensor<?x?xf32>)
// CHECK: %[[M:.*]] = tensor.dim %[[X]], %{{.*}} : tensor<?x?xf32>
// CHECK: arith.cmpi slt
// CHECK: %[[AT:.*]] = arith.select
// CHECK: arith.cmpi eq, %[[AT]]
// CHECK: arith.select
// CHECK: arith.cmpi eq, %[[AT]]
// CHECK: %[[PICK:.*]] = arith.select
// CHECK: %[[SIZE:.*]] = arith.select %[[COND]], %[[PICK]], %{{.*}} : index
// CHECK: tensor.empty(%[[SIZE]]) : tensor<?x8x64xf32>
// CHECK-NOT: hip.if_result_dim

// -----

// A bool shape predicate packed with from_elements is 0/1, like a dense bool
// constant: comparing it with dense<true> must see true == true, so the
// predicate is zero-extended (index_castui), not sign-extended to -1.
module {
  func.func @bool_from_elements(%ctx: !hip.context, %c: i1,
                                %x: tensor<?x?xf32>) -> tensor<?x8x64xf32> {
    %d0 = hip.if_result_dim(%c) captures(%x : tensor<?x?xf32>)
        then @bool_then else @bool_else {result_index = 0 : i32, dim = 0 : i64}
    %init = tensor.empty(%d0) : tensor<?x8x64xf32>
    %r = hip.if(%ctx, %c) outs(%init : tensor<?x8x64xf32>)
        captures(%x : tensor<?x?xf32>) -> (tensor<?x8x64xf32>)
        then @bool_then else @bool_else {num_outputs = 1 : i32}
    return %r : tensor<?x8x64xf32>
  }

  func.func private @bool_then(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %c0 = arith.constant 0 : index
    %n = tensor.dim %x, %c0 : tensor<?x?xf32>
    %pos = arith.cmpi sgt, %n, %c0 : index
    %t = arith.constant true
    %mask = tensor.from_elements %pos, %t, %t : tensor<3xi1>
    %trues = arith.constant dense<true> : tensor<3xi1>
    %eq_init = tensor.empty() : tensor<3xui8>
    %eq = hip.equal(%ctx) ins(%mask, %trues : tensor<3xi1>, tensor<3xi1>)
        outs(%eq_init : tensor<3xui8>) : tensor<3xui8>
    %n64 = arith.index_cast %n : index to i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %shape = tensor.from_elements %n64, %c8, %c64 : tensor<3xi64>
    %fallback = arith.constant dense<[1, 8, 64]> : tensor<3xi64>
    %w_init = tensor.empty() : tensor<3xi64>
    %w = hip.where(%ctx) ins(%eq, %shape, %fallback
        : tensor<3xui8>, tensor<3xi64>, tensor<3xi64>)
        outs(%w_init : tensor<3xi64>) : tensor<3xi64>
    %y = tensor.reshape %x(%w)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }

  func.func private @bool_else(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %shape = arith.constant dense<[4, 8, 64]> : tensor<3xi64>
    %y = tensor.reshape %x(%shape)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }
}

// CHECK-LABEL: func.func @bool_from_elements(
// CHECK-SAME: %{{.*}}: !hip.context, %[[COND:.*]]: i1, %[[X:.*]]: tensor<?x?xf32>)
// CHECK: %[[N:.*]] = tensor.dim %[[X]], %{{.*}} : tensor<?x?xf32>
// CHECK: %[[POS:.*]] = arith.cmpi sgt, %[[N]], %{{.*}} : index
// CHECK-NOT: arith.index_cast %[[POS]] : i1 to index
// CHECK: %[[B:.*]] = arith.index_castui %[[POS]] : i1 to index
// CHECK: %[[EQ:.*]] = arith.cmpi eq, %[[B]], %{{.*}} : index
// CHECK: %[[SIZE:.*]] = arith.select %[[COND]], %{{.*}}, %{{.*}} : index
// CHECK: tensor.empty(%[[SIZE]]) : tensor<?x8x64xf32>
// CHECK-NOT: hip.if_result_dim

// -----

// A scalar predicate reshaped to tensor<1xui8> is a ui8 readback packed with
// from_elements. arith takes only signless integers, so the ui8 is carried as
// i8 and zero-extended (index_castui) when it selects the reshape size.
module {
  func.func @ui8_scalar_mask(%ctx: !hip.context, %c: i1,
                             %x: tensor<?x?xf32>) -> tensor<?xf32> {
    %d0 = hip.if_result_dim(%c) captures(%x : tensor<?x?xf32>)
        then @ui8_then else @ui8_else {result_index = 0 : i32, dim = 0 : i64}
    %init = tensor.empty(%d0) : tensor<?xf32>
    %r = hip.if(%ctx, %c) outs(%init : tensor<?xf32>)
        captures(%x : tensor<?x?xf32>) -> (tensor<?xf32>)
        then @ui8_then else @ui8_else {num_outputs = 1 : i32}
    return %r : tensor<?xf32>
  }

  func.func private @ui8_then(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?xf32> {
    %c0 = arith.constant 0 : index
    %n = tensor.dim %x, %c0 : tensor<?x?xf32>
    %n64 = arith.index_cast %n : index to i64
    %s = tensor.from_elements %n64 : tensor<i64>
    %four = arith.constant dense<4> : tensor<i64>
    %eq_init = tensor.empty() : tensor<ui8>
    %eq = hip.equal(%ctx) ins(%s, %four : tensor<i64>, tensor<i64>)
        outs(%eq_init : tensor<ui8>) : tensor<ui8>
    %p = hip.readback_scalar(%ctx, %eq : tensor<ui8>) -> ui8
    %mask = tensor.from_elements %p : tensor<1xui8>
    %shape = tensor.from_elements %n64 : tensor<1xi64>
    %fallback = arith.constant dense<16> : tensor<1xi64>
    %w_init = tensor.empty() : tensor<1xi64>
    %w = hip.where(%ctx) ins(%mask, %shape, %fallback
        : tensor<1xui8>, tensor<1xi64>, tensor<1xi64>)
        outs(%w_init : tensor<1xi64>) : tensor<1xi64>
    %y = tensor.reshape %x(%w)
        : (tensor<?x?xf32>, tensor<1xi64>) -> tensor<?xf32>
    return %y : tensor<?xf32>
  }

  func.func private @ui8_else(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?xf32> {
    %shape = arith.constant dense<32> : tensor<1xi64>
    %y = tensor.reshape %x(%shape)
        : (tensor<?x?xf32>, tensor<1xi64>) -> tensor<?xf32>
    return %y : tensor<?xf32>
  }
}

// CHECK-LABEL: func.func @ui8_scalar_mask(
// CHECK-SAME: %{{.*}}: !hip.context, %[[COND:.*]]: i1, %[[X:.*]]: tensor<?x?xf32>)
// CHECK-NOT: hip.readback_scalar
// CHECK: %[[N:.*]] = tensor.dim %[[X]], %{{.*}} : tensor<?x?xf32>
// CHECK: %[[P8:.*]] = arith.index_cast %{{.*}} : index to i8
// CHECK: %[[P:.*]] = arith.index_castui %[[P8]] : i8 to index
// CHECK: %[[PICK:.*]] = arith.cmpi ne, %[[P]], %{{.*}} : index
// CHECK: %[[THEN:.*]] = arith.select %[[PICK]], %{{.*}}, %{{.*}} : index
// CHECK: %[[SIZE:.*]] = arith.select %[[COND]], %[[THEN]], %{{.*}} : index
// CHECK: tensor.empty(%[[SIZE]]) : tensor<?xf32>
// CHECK-NOT: hip.if_result_dim

// -----

// A collapse_shape branch result reifies its size as an affine.apply over the
// collapsed dims, which is rebuilt in the caller.
module {
  func.func @collapse_result(%ctx: !hip.context, %c: i1, %x: tensor<?x?xf32>)
      -> tensor<?xf32> {
    %d0 = hip.if_result_dim(%c) captures(%x : tensor<?x?xf32>)
        then @collapse_then else @collapse_else {result_index = 0 : i32, dim = 0 : i64}
    %init = tensor.empty(%d0) : tensor<?xf32>
    %r = hip.if(%ctx, %c) outs(%init : tensor<?xf32>)
        captures(%x : tensor<?x?xf32>) -> (tensor<?xf32>)
        then @collapse_then else @collapse_else {num_outputs = 1 : i32}
    return %r : tensor<?xf32>
  }

  func.func private @collapse_then(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?xf32> {
    %y = tensor.collapse_shape %x [[0, 1]] : tensor<?x?xf32> into tensor<?xf32>
    return %y : tensor<?xf32>
  }

  func.func private @collapse_else(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?xf32> {
    %shape = arith.constant dense<16> : tensor<1xi64>
    %y = tensor.reshape %x(%shape)
        : (tensor<?x?xf32>, tensor<1xi64>) -> tensor<?xf32>
    return %y : tensor<?xf32>
  }
}

// CHECK-LABEL: func.func @collapse_result(
// CHECK-SAME: %{{.*}}: !hip.context, %[[COND:.*]]: i1, %[[X:.*]]: tensor<?x?xf32>)
// CHECK-DAG: tensor.dim %[[X]], %{{.*}} : tensor<?x?xf32>
// CHECK: %[[THEN:.*]] = affine.apply
// CHECK: %[[SIZE:.*]] = arith.select %[[COND]], %[[THEN]], %{{.*}} : index
// CHECK: tensor.empty(%[[SIZE]]) : tensor<?xf32>
// CHECK-NOT: hip.if_result_dim

// -----

// A broadcasting add: tensor<1x3xi64> [n, 8, 64] + tensor<3xi64> [1, 0, 0],
// flattened into the Reshape target. Element 0 pairs with element 0 of the
// rank-1 operand under right-aligned broadcasting.
module {
  func.func @broadcast_add(%ctx: !hip.context, %c: i1, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %d0 = hip.if_result_dim(%c) captures(%x : tensor<?x?xf32>)
        then @bcast_then else @bcast_else {result_index = 0 : i32, dim = 0 : i64}
    %init = tensor.empty(%d0) : tensor<?x8x64xf32>
    %r = hip.if(%ctx, %c) outs(%init : tensor<?x8x64xf32>)
        captures(%x : tensor<?x?xf32>) -> (tensor<?x8x64xf32>)
        then @bcast_then else @bcast_else {num_outputs = 1 : i32}
    return %r : tensor<?x8x64xf32>
  }

  func.func private @bcast_then(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %c0 = arith.constant 0 : index
    %n = tensor.dim %x, %c0 : tensor<?x?xf32>
    %n64 = arith.index_cast %n : index to i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %shape = tensor.from_elements %n64, %c8, %c64 : tensor<1x3xi64>
    %delta = arith.constant dense<[1, 0, 0]> : tensor<3xi64>
    %sum_init = tensor.empty() : tensor<1x3xi64>
    %sum = hip.add(%ctx) ins(%shape, %delta : tensor<1x3xi64>, tensor<3xi64>)
        outs(%sum_init : tensor<1x3xi64>) -> tensor<1x3xi64>
    %flat = tensor.collapse_shape %sum [[0, 1]]
        : tensor<1x3xi64> into tensor<3xi64>
    %y = tensor.reshape %x(%flat)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }

  func.func private @bcast_else(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x8x64xf32> {
    %shape = arith.constant dense<[4, 8, 64]> : tensor<3xi64>
    %y = tensor.reshape %x(%shape)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }
}

// CHECK-LABEL: func.func @broadcast_add(
// CHECK-SAME: %{{.*}}: !hip.context, %[[COND:.*]]: i1, %[[X:.*]]: tensor<?x?xf32>)
// CHECK: %[[N:.*]] = tensor.dim %[[X]], %{{.*}} : tensor<?x?xf32>
// CHECK: %[[THEN:.*]] = arith.addi %{{.*}}, %{{.*}} : index
// CHECK: %[[SIZE:.*]] = arith.select %[[COND]], %[[THEN]], %{{.*}} : index
// CHECK: tensor.empty(%[[SIZE]]) : tensor<?x8x64xf32>
// CHECK-NOT: hip.if_result_dim

// -----

// The Reshape target is computed before the If by a hip op on the caller's
// dims and captured as an i32 shape tensor: the caller's arithmetic is
// followed through the capture.
module {
  func.func @caller_computed_shape(%ctx: !hip.context, %c: i1,
                                   %x: tensor<?x?xf32>) -> tensor<?x8x64xf32> {
    %c0 = arith.constant 0 : index
    %n = tensor.dim %x, %c0 : tensor<?x?xf32>
    %n32 = arith.index_cast %n : index to i32
    %c8 = arith.constant 8 : i32
    %c64 = arith.constant 64 : i32
    %base = tensor.from_elements %n32, %c8, %c64 : tensor<3xi32>
    %delta = arith.constant dense<[2, 0, 0]> : tensor<3xi32>
    %add_init = tensor.empty() : tensor<3xi32>
    %shape = hip.add(%ctx) ins(%base, %delta : tensor<3xi32>, tensor<3xi32>)
        outs(%add_init : tensor<3xi32>) -> tensor<3xi32>
    %d0 = hip.if_result_dim(%c) captures(%x, %shape : tensor<?x?xf32>, tensor<3xi32>)
        then @captured_then else @captured_else {result_index = 0 : i32, dim = 0 : i64}
    %init = tensor.empty(%d0) : tensor<?x8x64xf32>
    %r = hip.if(%ctx, %c) outs(%init : tensor<?x8x64xf32>)
        captures(%x, %shape : tensor<?x?xf32>, tensor<3xi32>) -> (tensor<?x8x64xf32>)
        then @captured_then else @captured_else {num_outputs = 1 : i32}
    return %r : tensor<?x8x64xf32>
  }

  func.func private @captured_then(%ctx: !hip.context, %x: tensor<?x?xf32>,
                                   %shape: tensor<3xi32>) -> tensor<?x8x64xf32> {
    %y = tensor.reshape %x(%shape)
        : (tensor<?x?xf32>, tensor<3xi32>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }

  func.func private @captured_else(%ctx: !hip.context, %x: tensor<?x?xf32>,
                                   %shape: tensor<3xi32>) -> tensor<?x8x64xf32> {
    %target = arith.constant dense<[4, 8, 64]> : tensor<3xi64>
    %y = tensor.reshape %x(%target)
        : (tensor<?x?xf32>, tensor<3xi64>) -> tensor<?x8x64xf32>
    return %y : tensor<?x8x64xf32>
  }
}

// CHECK-LABEL: func.func @caller_computed_shape(
// CHECK-SAME: %{{.*}}: !hip.context, %[[COND:.*]]: i1, %[[X:.*]]: tensor<?x?xf32>)
// CHECK: hip.add
// CHECK-NOT: hip.readback
// CHECK: arith.addi
// CHECK: %[[SIZE:.*]] = arith.select %[[COND]], %{{.*}}, %{{.*}} : index
// CHECK: tensor.empty(%[[SIZE]]) : tensor<?x8x64xf32>
// CHECK-NOT: hip.if_result_dim

// -----

// A constant positive stride: element i of the slice is element
// offset + i * stride of the source.
module {
  func.func @strided_slice(%ctx: !hip.context, %c: i1, %x: tensor<?x?xf32>)
      -> tensor<?x?xf32> {
    %d0 = hip.if_result_dim(%c) captures(%x : tensor<?x?xf32>)
        then @strided_then else @strided_else {result_index = 0 : i32, dim = 0 : i64}
    %d1 = hip.if_result_dim(%c) captures(%x : tensor<?x?xf32>)
        then @strided_then else @strided_else {result_index = 0 : i32, dim = 1 : i64}
    %init = tensor.empty(%d0, %d1) : tensor<?x?xf32>
    %r = hip.if(%ctx, %c) outs(%init : tensor<?x?xf32>)
        captures(%x : tensor<?x?xf32>) -> (tensor<?x?xf32>)
        then @strided_then else @strided_else {num_outputs = 1 : i32}
    return %r : tensor<?x?xf32>
  }

  func.func private @strided_then(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x?xf32> {
    %c0 = arith.constant 0 : index
    %n = tensor.dim %x, %c0 : tensor<?x?xf32>
    %n64 = arith.index_cast %n : index to i64
    %c99 = arith.constant 99 : i64
    %c8 = arith.constant 8 : i64
    %packed = tensor.from_elements %n64, %c99, %c8, %c99 : tensor<4xi64>
    %shape = tensor.extract_slice %packed[0] [2] [2]
        : tensor<4xi64> to tensor<2xi64>
    %y = tensor.reshape %x(%shape)
        : (tensor<?x?xf32>, tensor<2xi64>) -> tensor<?x?xf32>
    return %y : tensor<?x?xf32>
  }

  func.func private @strided_else(%ctx: !hip.context, %x: tensor<?x?xf32>)
      -> tensor<?x?xf32> {
    %shape = arith.constant dense<[4, 16]> : tensor<2xi64>
    %y = tensor.reshape %x(%shape)
        : (tensor<?x?xf32>, tensor<2xi64>) -> tensor<?x?xf32>
    return %y : tensor<?x?xf32>
  }
}

// CHECK-LABEL: func.func @strided_slice(
// CHECK-SAME: %{{.*}}: !hip.context, %[[COND:.*]]: i1, %[[X:.*]]: tensor<?x?xf32>)
// CHECK: %[[N:.*]] = tensor.dim %[[X]], %{{.*}} : tensor<?x?xf32>
// CHECK: %[[S0:.*]] = arith.select %[[COND]], %[[N]], %{{.*}} : index
// CHECK-DAG: %[[C8:.*]] = arith.constant 8 : index
// CHECK-DAG: %[[C16:.*]] = arith.constant 16 : index
// CHECK: %[[S1:.*]] = arith.select %[[COND]], %[[C8]], %[[C16]] : index
// CHECK: tensor.empty(%[[S0]], %[[S1]]) : tensor<?x?xf32>
// CHECK-NOT: hip.if_result_dim

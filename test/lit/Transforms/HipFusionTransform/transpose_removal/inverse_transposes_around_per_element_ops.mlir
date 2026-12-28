// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// A per-element op sandwiched between a transpose and its inverse computes the
// same values in either layout, so both transposes are removed and the op runs
// on the original tensor. Only unary elementwise ops qualify, and the
// ops that convert the element type are covered by their own cases below.
//
// RUN: hip-mlir-opt --hip-fusion-transform --split-input-file %s | FileCheck %s

// Fires: [0, 2, 1] is its own inverse and the types round-trip.
// CHECK-LABEL: func.func @gelu
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<1x49x768xf32>) -> tensor<1x49x768xf32> {
// CHECK-NEXT:    %[[INIT:.*]] = tensor.empty() : tensor<1x49x768xf32>
// CHECK-NEXT:    %[[G:.*]] = hip.gelu(%[[CTX]]) ins(%[[X]] : tensor<1x49x768xf32>) outs(%[[INIT]] : tensor<1x49x768xf32>) {{.*}}: tensor<1x49x768xf32>
// CHECK-NEXT:    return %[[G]] : tensor<1x49x768xf32>
// CHECK-NEXT:  }
func.func @gelu(%ctx: !hip.context,
                %x: tensor<1x49x768xf32>) -> tensor<1x49x768xf32> {
  %e1 = tensor.empty() : tensor<1x768x49xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<1x49x768xf32>)
      outs(%e1 : tensor<1x768x49xf32>) {perm = [0, 2, 1]}
      : tensor<1x768x49xf32>
  %e2 = tensor.empty() : tensor<1x768x49xf32>
  %g = hip.gelu(%ctx) ins(%t1 : tensor<1x768x49xf32>)
      outs(%e2 : tensor<1x768x49xf32>) : tensor<1x768x49xf32>
  %e3 = tensor.empty() : tensor<1x49x768xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<1x768x49xf32>)
      outs(%e3 : tensor<1x49x768xf32>) {perm = [0, 2, 1]}
      : tensor<1x49x768xf32>
  return %t2 : tensor<1x49x768xf32>
}

// -----

// Fires: [1, 2, 0] is not its own inverse, so this only matches when the
// second perm is compared with the inverse of the first, here [2, 0, 1].
// CHECK-LABEL: func.func @three_cycle
// CHECK-SAME:  (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
// CHECK-NEXT:    %[[INIT:.*]] = tensor.empty() : tensor<2x3x4xf32>
// CHECK-NEXT:    %[[G:.*]] = hip.gelu(%[[CTX]]) ins(%[[X]] : tensor<2x3x4xf32>) outs(%[[INIT]] : tensor<2x3x4xf32>) {{.*}}: tensor<2x3x4xf32>
// CHECK-NEXT:    return %[[G]] : tensor<2x3x4xf32>
// CHECK-NEXT:  }
func.func @three_cycle(%ctx: !hip.context,
                       %x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %e1 = tensor.empty() : tensor<3x4x2xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xf32>)
      outs(%e1 : tensor<3x4x2xf32>) {perm = [1, 2, 0]}
      : tensor<3x4x2xf32>
  %e2 = tensor.empty() : tensor<3x4x2xf32>
  %g = hip.gelu(%ctx) ins(%t1 : tensor<3x4x2xf32>)
      outs(%e2 : tensor<3x4x2xf32>) : tensor<3x4x2xf32>
  %e3 = tensor.empty() : tensor<2x3x4xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xf32>)
      outs(%e3 : tensor<2x3x4xf32>) {perm = [2, 0, 1]}
      : tensor<2x3x4xf32>
  return %t2 : tensor<2x3x4xf32>
}

// -----

// Stays: the types round-trip on a cube, so only the perm comparison can
// reject [1, 2, 0] followed by [1, 2, 0], which is not its inverse.
// CHECK-LABEL: func.func @not_inverse
// CHECK:       hip.transpose
// CHECK:       hip.gelu
// CHECK:       hip.transpose
func.func @not_inverse(%ctx: !hip.context,
                       %x: tensor<4x4x4xf32>) -> tensor<4x4x4xf32> {
  %e1 = tensor.empty() : tensor<4x4x4xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<4x4x4xf32>)
      outs(%e1 : tensor<4x4x4xf32>) {perm = [1, 2, 0]}
      : tensor<4x4x4xf32>
  %e2 = tensor.empty() : tensor<4x4x4xf32>
  %g = hip.gelu(%ctx) ins(%t1 : tensor<4x4x4xf32>)
      outs(%e2 : tensor<4x4x4xf32>) : tensor<4x4x4xf32>
  %e3 = tensor.empty() : tensor<4x4x4xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<4x4x4xf32>)
      outs(%e3 : tensor<4x4x4xf32>) {perm = [1, 2, 0]}
      : tensor<4x4x4xf32>
  return %t2 : tensor<4x4x4xf32>
}

// -----

// Stays: the first transpose has a second user, so it would not go away.
// CHECK-LABEL: func.func @first_transpose_shared
// CHECK:       hip.transpose
// CHECK:       hip.gelu
// CHECK:       hip.transpose
func.func @first_transpose_shared(%ctx: !hip.context,
                                  %x: tensor<1x49x768xf32>)
    -> (tensor<1x49x768xf32>, tensor<1x768x49xf32>) {
  %e1 = tensor.empty() : tensor<1x768x49xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<1x49x768xf32>)
      outs(%e1 : tensor<1x768x49xf32>) {perm = [0, 2, 1]}
      : tensor<1x768x49xf32>
  %e2 = tensor.empty() : tensor<1x768x49xf32>
  %g = hip.gelu(%ctx) ins(%t1 : tensor<1x768x49xf32>)
      outs(%e2 : tensor<1x768x49xf32>) : tensor<1x768x49xf32>
  %e3 = tensor.empty() : tensor<1x49x768xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<1x768x49xf32>)
      outs(%e3 : tensor<1x49x768xf32>) {perm = [0, 2, 1]}
      : tensor<1x49x768xf32>
  return %t2, %t1 : tensor<1x49x768xf32>, tensor<1x768x49xf32>
}

// -----

// Stays: the gelu result has a second user that needs the transposed layout.
// CHECK-LABEL: func.func @gelu_shared
// CHECK:       hip.transpose
// CHECK:       hip.gelu
// CHECK:       hip.transpose
func.func @gelu_shared(%ctx: !hip.context,
                       %x: tensor<1x49x768xf32>)
    -> (tensor<1x49x768xf32>, tensor<1x768x49xf32>) {
  %e1 = tensor.empty() : tensor<1x768x49xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<1x49x768xf32>)
      outs(%e1 : tensor<1x768x49xf32>) {perm = [0, 2, 1]}
      : tensor<1x768x49xf32>
  %e2 = tensor.empty() : tensor<1x768x49xf32>
  %g = hip.gelu(%ctx) ins(%t1 : tensor<1x768x49xf32>)
      outs(%e2 : tensor<1x768x49xf32>) : tensor<1x768x49xf32>
  %e3 = tensor.empty() : tensor<1x49x768xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<1x768x49xf32>)
      outs(%e3 : tensor<1x49x768xf32>) {perm = [0, 2, 1]}
      : tensor<1x49x768xf32>
  return %t2, %g : tensor<1x49x768xf32>, tensor<1x768x49xf32>
}

// -----

// Fires: per-element.
// CHECK-LABEL: func.func @fast_gelu
// CHECK-NOT:   hip.transpose
// CHECK:       hip.fast_gelu
// CHECK-NOT:   hip.transpose
func.func @fast_gelu(%ctx: !hip.context,
                    %x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %e1 = tensor.empty() : tensor<3x4x2xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xf32>)
      outs(%e1 : tensor<3x4x2xf32>) {perm = [1, 2, 0]}
      : tensor<3x4x2xf32>
  %e2 = tensor.empty() : tensor<3x4x2xf32>
  %g = hip.fast_gelu(%ctx) ins(%t1 : tensor<3x4x2xf32>)
      outs(%e2 : tensor<3x4x2xf32>) : tensor<3x4x2xf32>
  %e3 = tensor.empty() : tensor<2x3x4xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xf32>)
      outs(%e3 : tensor<2x3x4xf32>) {perm = [2, 0, 1]}
      : tensor<2x3x4xf32>
  return %t2 : tensor<2x3x4xf32>
}

// -----

// Fires: per-element.
// CHECK-LABEL: func.func @silu
// CHECK-NOT:   hip.transpose
// CHECK:       hip.silu
// CHECK-NOT:   hip.transpose
func.func @silu(%ctx: !hip.context,
               %x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %e1 = tensor.empty() : tensor<3x4x2xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xf32>)
      outs(%e1 : tensor<3x4x2xf32>) {perm = [1, 2, 0]}
      : tensor<3x4x2xf32>
  %e2 = tensor.empty() : tensor<3x4x2xf32>
  %g = hip.silu(%ctx) ins(%t1 : tensor<3x4x2xf32>)
      outs(%e2 : tensor<3x4x2xf32>) -> tensor<3x4x2xf32>
  %e3 = tensor.empty() : tensor<2x3x4xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xf32>)
      outs(%e3 : tensor<2x3x4xf32>) {perm = [2, 0, 1]}
      : tensor<2x3x4xf32>
  return %t2 : tensor<2x3x4xf32>
}

// -----

// Fires: per-element, attributes carry over.
// CHECK-LABEL: func.func @swish
// CHECK-NOT:   hip.transpose
// CHECK:       hip.swish{{.*}}alpha = 5.000000e-01
// CHECK-NOT:   hip.transpose
func.func @swish(%ctx: !hip.context,
                %x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %e1 = tensor.empty() : tensor<3x4x2xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xf32>)
      outs(%e1 : tensor<3x4x2xf32>) {perm = [1, 2, 0]}
      : tensor<3x4x2xf32>
  %e2 = tensor.empty() : tensor<3x4x2xf32>
  %g = hip.swish(%ctx) ins(%t1 : tensor<3x4x2xf32>)
      outs(%e2 : tensor<3x4x2xf32>) {alpha = 0.5 : f64, input_scale = 2.000000e+00 : f64} : tensor<3x4x2xf32>
  %e3 = tensor.empty() : tensor<2x3x4xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xf32>)
      outs(%e3 : tensor<2x3x4xf32>) {perm = [2, 0, 1]}
      : tensor<2x3x4xf32>
  return %t2 : tensor<2x3x4xf32>
}

// -----

// Fires: per-element.
// CHECK-LABEL: func.func @sigmoid
// CHECK-NOT:   hip.transpose
// CHECK:       hip.sigmoid
// CHECK-NOT:   hip.transpose
func.func @sigmoid(%ctx: !hip.context,
                  %x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %e1 = tensor.empty() : tensor<3x4x2xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xf32>)
      outs(%e1 : tensor<3x4x2xf32>) {perm = [1, 2, 0]}
      : tensor<3x4x2xf32>
  %e2 = tensor.empty() : tensor<3x4x2xf32>
  %g = hip.sigmoid(%ctx) ins(%t1 : tensor<3x4x2xf32>)
      outs(%e2 : tensor<3x4x2xf32>) : tensor<3x4x2xf32>
  %e3 = tensor.empty() : tensor<2x3x4xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xf32>)
      outs(%e3 : tensor<2x3x4xf32>) {perm = [2, 0, 1]}
      : tensor<2x3x4xf32>
  return %t2 : tensor<2x3x4xf32>
}

// -----

// Fires: per-element.
// CHECK-LABEL: func.func @tanh
// CHECK-NOT:   hip.transpose
// CHECK:       hip.tanh
// CHECK-NOT:   hip.transpose
func.func @tanh(%ctx: !hip.context,
               %x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %e1 = tensor.empty() : tensor<3x4x2xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xf32>)
      outs(%e1 : tensor<3x4x2xf32>) {perm = [1, 2, 0]}
      : tensor<3x4x2xf32>
  %e2 = tensor.empty() : tensor<3x4x2xf32>
  %g = hip.tanh(%ctx) ins(%t1 : tensor<3x4x2xf32>)
      outs(%e2 : tensor<3x4x2xf32>) : tensor<3x4x2xf32>
  %e3 = tensor.empty() : tensor<2x3x4xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xf32>)
      outs(%e3 : tensor<2x3x4xf32>) {perm = [2, 0, 1]}
      : tensor<2x3x4xf32>
  return %t2 : tensor<2x3x4xf32>
}

// -----

// Fires: per-element.
// CHECK-LABEL: func.func @softplus
// CHECK-NOT:   hip.transpose
// CHECK:       hip.softplus
// CHECK-NOT:   hip.transpose
func.func @softplus(%ctx: !hip.context,
                   %x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %e1 = tensor.empty() : tensor<3x4x2xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xf32>)
      outs(%e1 : tensor<3x4x2xf32>) {perm = [1, 2, 0]}
      : tensor<3x4x2xf32>
  %e2 = tensor.empty() : tensor<3x4x2xf32>
  %g = hip.softplus(%ctx) ins(%t1 : tensor<3x4x2xf32>)
      outs(%e2 : tensor<3x4x2xf32>) : tensor<3x4x2xf32>
  %e3 = tensor.empty() : tensor<2x3x4xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xf32>)
      outs(%e3 : tensor<2x3x4xf32>) {perm = [2, 0, 1]}
      : tensor<2x3x4xf32>
  return %t2 : tensor<2x3x4xf32>
}

// -----

// Fires: per-element, attributes carry over.
// CHECK-LABEL: func.func @leaky_relu
// CHECK-NOT:   hip.transpose
// CHECK:       hip.leaky_relu{{.*}}alpha = 2.000000e-01
// CHECK-NOT:   hip.transpose
func.func @leaky_relu(%ctx: !hip.context,
                     %x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %e1 = tensor.empty() : tensor<3x4x2xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xf32>)
      outs(%e1 : tensor<3x4x2xf32>) {perm = [1, 2, 0]}
      : tensor<3x4x2xf32>
  %e2 = tensor.empty() : tensor<3x4x2xf32>
  %g = hip.leaky_relu(%ctx) ins(%t1 : tensor<3x4x2xf32>)
      outs(%e2 : tensor<3x4x2xf32>) {alpha = 2.000000e-01 : f64} : tensor<3x4x2xf32>
  %e3 = tensor.empty() : tensor<2x3x4xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xf32>)
      outs(%e3 : tensor<2x3x4xf32>) {perm = [2, 0, 1]}
      : tensor<2x3x4xf32>
  return %t2 : tensor<2x3x4xf32>
}

// -----

// Fires: per-element.
// CHECK-LABEL: func.func @reciprocal
// CHECK-NOT:   hip.transpose
// CHECK:       hip.reciprocal
// CHECK-NOT:   hip.transpose
func.func @reciprocal(%ctx: !hip.context,
                     %x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %e1 = tensor.empty() : tensor<3x4x2xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xf32>)
      outs(%e1 : tensor<3x4x2xf32>) {perm = [1, 2, 0]}
      : tensor<3x4x2xf32>
  %e2 = tensor.empty() : tensor<3x4x2xf32>
  %g = hip.reciprocal(%ctx) ins(%t1 : tensor<3x4x2xf32>)
      outs(%e2 : tensor<3x4x2xf32>) : tensor<3x4x2xf32>
  %e3 = tensor.empty() : tensor<2x3x4xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xf32>)
      outs(%e3 : tensor<2x3x4xf32>) {perm = [2, 0, 1]}
      : tensor<2x3x4xf32>
  return %t2 : tensor<2x3x4xf32>
}

// -----

// Fires: per-element.
// CHECK-LABEL: func.func @sqrt
// CHECK-NOT:   hip.transpose
// CHECK:       hip.sqrt
// CHECK-NOT:   hip.transpose
func.func @sqrt(%ctx: !hip.context,
               %x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %e1 = tensor.empty() : tensor<3x4x2xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xf32>)
      outs(%e1 : tensor<3x4x2xf32>) {perm = [1, 2, 0]}
      : tensor<3x4x2xf32>
  %e2 = tensor.empty() : tensor<3x4x2xf32>
  %g = hip.sqrt(%ctx) ins(%t1 : tensor<3x4x2xf32>)
      outs(%e2 : tensor<3x4x2xf32>) : tensor<3x4x2xf32>
  %e3 = tensor.empty() : tensor<2x3x4xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xf32>)
      outs(%e3 : tensor<2x3x4xf32>) {perm = [2, 0, 1]}
      : tensor<2x3x4xf32>
  return %t2 : tensor<2x3x4xf32>
}

// -----

// Fires: per-element, attributes carry over.
// CHECK-LABEL: func.func @pow
// CHECK-NOT:   hip.transpose
// CHECK:       hip.pow{{.*}}exponent = 2.200000e+00
// CHECK-NOT:   hip.transpose
func.func @pow(%ctx: !hip.context,
              %x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %e1 = tensor.empty() : tensor<3x4x2xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xf32>)
      outs(%e1 : tensor<3x4x2xf32>) {perm = [1, 2, 0]}
      : tensor<3x4x2xf32>
  %e2 = tensor.empty() : tensor<3x4x2xf32>
  %g = hip.pow(%ctx) ins(%t1 : tensor<3x4x2xf32>)
      outs(%e2 : tensor<3x4x2xf32>) {exponent = 2.200000e+00 : f64} : tensor<3x4x2xf32>
  %e3 = tensor.empty() : tensor<2x3x4xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xf32>)
      outs(%e3 : tensor<2x3x4xf32>) {perm = [2, 0, 1]}
      : tensor<2x3x4xf32>
  return %t2 : tensor<2x3x4xf32>
}

// -----

// Fires: per-element.
// CHECK-LABEL: func.func @exp
// CHECK-NOT:   hip.transpose
// CHECK:       hip.exp
// CHECK-NOT:   hip.transpose
func.func @exp(%ctx: !hip.context,
              %x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %e1 = tensor.empty() : tensor<3x4x2xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xf32>)
      outs(%e1 : tensor<3x4x2xf32>) {perm = [1, 2, 0]}
      : tensor<3x4x2xf32>
  %e2 = tensor.empty() : tensor<3x4x2xf32>
  %g = hip.exp(%ctx) ins(%t1 : tensor<3x4x2xf32>)
      outs(%e2 : tensor<3x4x2xf32>) : tensor<3x4x2xf32>
  %e3 = tensor.empty() : tensor<2x3x4xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xf32>)
      outs(%e3 : tensor<2x3x4xf32>) {perm = [2, 0, 1]}
      : tensor<2x3x4xf32>
  return %t2 : tensor<2x3x4xf32>
}

// -----

// Fires: per-element.
// CHECK-LABEL: func.func @log
// CHECK-NOT:   hip.transpose
// CHECK:       hip.log
// CHECK-NOT:   hip.transpose
func.func @log(%ctx: !hip.context,
              %x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %e1 = tensor.empty() : tensor<3x4x2xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xf32>)
      outs(%e1 : tensor<3x4x2xf32>) {perm = [1, 2, 0]}
      : tensor<3x4x2xf32>
  %e2 = tensor.empty() : tensor<3x4x2xf32>
  %g = hip.log(%ctx) ins(%t1 : tensor<3x4x2xf32>)
      outs(%e2 : tensor<3x4x2xf32>) : tensor<3x4x2xf32>
  %e3 = tensor.empty() : tensor<2x3x4xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xf32>)
      outs(%e3 : tensor<2x3x4xf32>) {perm = [2, 0, 1]}
      : tensor<2x3x4xf32>
  return %t2 : tensor<2x3x4xf32>
}

// -----

// Fires: per-element.
// CHECK-LABEL: func.func @abs
// CHECK-NOT:   hip.transpose
// CHECK:       hip.abs
// CHECK-NOT:   hip.transpose
func.func @abs(%ctx: !hip.context,
              %x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %e1 = tensor.empty() : tensor<3x4x2xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xf32>)
      outs(%e1 : tensor<3x4x2xf32>) {perm = [1, 2, 0]}
      : tensor<3x4x2xf32>
  %e2 = tensor.empty() : tensor<3x4x2xf32>
  %g = hip.abs(%ctx) ins(%t1 : tensor<3x4x2xf32>)
      outs(%e2 : tensor<3x4x2xf32>) : tensor<3x4x2xf32>
  %e3 = tensor.empty() : tensor<2x3x4xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xf32>)
      outs(%e3 : tensor<2x3x4xf32>) {perm = [2, 0, 1]}
      : tensor<2x3x4xf32>
  return %t2 : tensor<2x3x4xf32>
}

// -----

// Fires: per-element.
// CHECK-LABEL: func.func @neg
// CHECK-NOT:   hip.transpose
// CHECK:       hip.neg
// CHECK-NOT:   hip.transpose
func.func @neg(%ctx: !hip.context,
              %x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %e1 = tensor.empty() : tensor<3x4x2xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xf32>)
      outs(%e1 : tensor<3x4x2xf32>) {perm = [1, 2, 0]}
      : tensor<3x4x2xf32>
  %e2 = tensor.empty() : tensor<3x4x2xf32>
  %g = hip.neg(%ctx) ins(%t1 : tensor<3x4x2xf32>)
      outs(%e2 : tensor<3x4x2xf32>) : tensor<3x4x2xf32>
  %e3 = tensor.empty() : tensor<2x3x4xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xf32>)
      outs(%e3 : tensor<2x3x4xf32>) {perm = [2, 0, 1]}
      : tensor<2x3x4xf32>
  return %t2 : tensor<2x3x4xf32>
}

// -----

// Fires: per-element.
// CHECK-LABEL: func.func @sign
// CHECK-NOT:   hip.transpose
// CHECK:       hip.sign
// CHECK-NOT:   hip.transpose
func.func @sign(%ctx: !hip.context,
               %x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %e1 = tensor.empty() : tensor<3x4x2xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xf32>)
      outs(%e1 : tensor<3x4x2xf32>) {perm = [1, 2, 0]}
      : tensor<3x4x2xf32>
  %e2 = tensor.empty() : tensor<3x4x2xf32>
  %g = hip.sign(%ctx) ins(%t1 : tensor<3x4x2xf32>)
      outs(%e2 : tensor<3x4x2xf32>) : tensor<3x4x2xf32>
  %e3 = tensor.empty() : tensor<2x3x4xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xf32>)
      outs(%e3 : tensor<2x3x4xf32>) {perm = [2, 0, 1]}
      : tensor<2x3x4xf32>
  return %t2 : tensor<2x3x4xf32>
}

// -----

// Fires: per-element.
// CHECK-LABEL: func.func @erf
// CHECK-NOT:   hip.transpose
// CHECK:       hip.erf
// CHECK-NOT:   hip.transpose
func.func @erf(%ctx: !hip.context,
              %x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %e1 = tensor.empty() : tensor<3x4x2xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xf32>)
      outs(%e1 : tensor<3x4x2xf32>) {perm = [1, 2, 0]}
      : tensor<3x4x2xf32>
  %e2 = tensor.empty() : tensor<3x4x2xf32>
  %g = hip.erf(%ctx) ins(%t1 : tensor<3x4x2xf32>)
      outs(%e2 : tensor<3x4x2xf32>) : tensor<3x4x2xf32>
  %e3 = tensor.empty() : tensor<2x3x4xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xf32>)
      outs(%e3 : tensor<2x3x4xf32>) {perm = [2, 0, 1]}
      : tensor<2x3x4xf32>
  return %t2 : tensor<2x3x4xf32>
}

// -----

// Fires: per-element.
// CHECK-LABEL: func.func @sin
// CHECK-NOT:   hip.transpose
// CHECK:       hip.sin
// CHECK-NOT:   hip.transpose
func.func @sin(%ctx: !hip.context,
              %x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %e1 = tensor.empty() : tensor<3x4x2xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xf32>)
      outs(%e1 : tensor<3x4x2xf32>) {perm = [1, 2, 0]}
      : tensor<3x4x2xf32>
  %e2 = tensor.empty() : tensor<3x4x2xf32>
  %g = hip.sin(%ctx) ins(%t1 : tensor<3x4x2xf32>)
      outs(%e2 : tensor<3x4x2xf32>) : tensor<3x4x2xf32>
  %e3 = tensor.empty() : tensor<2x3x4xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xf32>)
      outs(%e3 : tensor<2x3x4xf32>) {perm = [2, 0, 1]}
      : tensor<2x3x4xf32>
  return %t2 : tensor<2x3x4xf32>
}

// -----

// Fires: per-element.
// CHECK-LABEL: func.func @cos
// CHECK-NOT:   hip.transpose
// CHECK:       hip.cos
// CHECK-NOT:   hip.transpose
func.func @cos(%ctx: !hip.context,
              %x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %e1 = tensor.empty() : tensor<3x4x2xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xf32>)
      outs(%e1 : tensor<3x4x2xf32>) {perm = [1, 2, 0]}
      : tensor<3x4x2xf32>
  %e2 = tensor.empty() : tensor<3x4x2xf32>
  %g = hip.cos(%ctx) ins(%t1 : tensor<3x4x2xf32>)
      outs(%e2 : tensor<3x4x2xf32>) : tensor<3x4x2xf32>
  %e3 = tensor.empty() : tensor<2x3x4xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xf32>)
      outs(%e3 : tensor<2x3x4xf32>) {perm = [2, 0, 1]}
      : tensor<2x3x4xf32>
  return %t2 : tensor<2x3x4xf32>
}

// -----

// Fires: per-element.
// CHECK-LABEL: func.func @atan
// CHECK-NOT:   hip.transpose
// CHECK:       hip.atan
// CHECK-NOT:   hip.transpose
func.func @atan(%ctx: !hip.context,
               %x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %e1 = tensor.empty() : tensor<3x4x2xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xf32>)
      outs(%e1 : tensor<3x4x2xf32>) {perm = [1, 2, 0]}
      : tensor<3x4x2xf32>
  %e2 = tensor.empty() : tensor<3x4x2xf32>
  %g = hip.atan(%ctx) ins(%t1 : tensor<3x4x2xf32>)
      outs(%e2 : tensor<3x4x2xf32>) : tensor<3x4x2xf32>
  %e3 = tensor.empty() : tensor<2x3x4xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xf32>)
      outs(%e3 : tensor<2x3x4xf32>) {perm = [2, 0, 1]}
      : tensor<2x3x4xf32>
  return %t2 : tensor<2x3x4xf32>
}

// -----

// Fires: per-element.
// CHECK-LABEL: func.func @ceil
// CHECK-NOT:   hip.transpose
// CHECK:       hip.ceil
// CHECK-NOT:   hip.transpose
func.func @ceil(%ctx: !hip.context,
               %x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %e1 = tensor.empty() : tensor<3x4x2xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xf32>)
      outs(%e1 : tensor<3x4x2xf32>) {perm = [1, 2, 0]}
      : tensor<3x4x2xf32>
  %e2 = tensor.empty() : tensor<3x4x2xf32>
  %g = hip.ceil(%ctx) ins(%t1 : tensor<3x4x2xf32>)
      outs(%e2 : tensor<3x4x2xf32>) : tensor<3x4x2xf32>
  %e3 = tensor.empty() : tensor<2x3x4xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xf32>)
      outs(%e3 : tensor<2x3x4xf32>) {perm = [2, 0, 1]}
      : tensor<2x3x4xf32>
  return %t2 : tensor<2x3x4xf32>
}

// -----

// Fires: per-element.
// CHECK-LABEL: func.func @floor
// CHECK-NOT:   hip.transpose
// CHECK:       hip.floor
// CHECK-NOT:   hip.transpose
func.func @floor(%ctx: !hip.context,
                %x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %e1 = tensor.empty() : tensor<3x4x2xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xf32>)
      outs(%e1 : tensor<3x4x2xf32>) {perm = [1, 2, 0]}
      : tensor<3x4x2xf32>
  %e2 = tensor.empty() : tensor<3x4x2xf32>
  %g = hip.floor(%ctx) ins(%t1 : tensor<3x4x2xf32>)
      outs(%e2 : tensor<3x4x2xf32>) : tensor<3x4x2xf32>
  %e3 = tensor.empty() : tensor<2x3x4xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xf32>)
      outs(%e3 : tensor<2x3x4xf32>) {perm = [2, 0, 1]}
      : tensor<2x3x4xf32>
  return %t2 : tensor<2x3x4xf32>
}

// -----

// Fires: per-element.
// CHECK-LABEL: func.func @round
// CHECK-NOT:   hip.transpose
// CHECK:       hip.round
// CHECK-NOT:   hip.transpose
func.func @round(%ctx: !hip.context,
                %x: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %e1 = tensor.empty() : tensor<3x4x2xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xf32>)
      outs(%e1 : tensor<3x4x2xf32>) {perm = [1, 2, 0]}
      : tensor<3x4x2xf32>
  %e2 = tensor.empty() : tensor<3x4x2xf32>
  %g = hip.round(%ctx) ins(%t1 : tensor<3x4x2xf32>)
      outs(%e2 : tensor<3x4x2xf32>) : tensor<3x4x2xf32>
  %e3 = tensor.empty() : tensor<2x3x4xf32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xf32>)
      outs(%e3 : tensor<2x3x4xf32>) {perm = [2, 0, 1]}
      : tensor<2x3x4xf32>
  return %t2 : tensor<2x3x4xf32>
}

// -----

// Fires: per-element.
// CHECK-LABEL: func.func @not
// CHECK-NOT:   hip.transpose
// CHECK:       hip.not
// CHECK-NOT:   hip.transpose
func.func @not(%ctx: !hip.context,
              %x: tensor<2x3x4xi1>) -> tensor<2x3x4xi1> {
  %e1 = tensor.empty() : tensor<3x4x2xi1>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xi1>)
      outs(%e1 : tensor<3x4x2xi1>) {perm = [1, 2, 0]}
      : tensor<3x4x2xi1>
  %e2 = tensor.empty() : tensor<3x4x2xi1>
  %g = hip.not(%ctx) ins(%t1 : tensor<3x4x2xi1>)
      outs(%e2 : tensor<3x4x2xi1>) : tensor<3x4x2xi1>
  %e3 = tensor.empty() : tensor<2x3x4xi1>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xi1>)
      outs(%e3 : tensor<2x3x4xi1>) {perm = [2, 0, 1]}
      : tensor<2x3x4xi1>
  return %t2 : tensor<2x3x4xi1>
}

// -----

// Fires: per-element.
// CHECK-LABEL: func.func @bitwise_not
// CHECK-NOT:   hip.transpose
// CHECK:       hip.bitwise_not
// CHECK-NOT:   hip.transpose
func.func @bitwise_not(%ctx: !hip.context,
                      %x: tensor<2x3x4xi32>) -> tensor<2x3x4xi32> {
  %e1 = tensor.empty() : tensor<3x4x2xi32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xi32>)
      outs(%e1 : tensor<3x4x2xi32>) {perm = [1, 2, 0]}
      : tensor<3x4x2xi32>
  %e2 = tensor.empty() : tensor<3x4x2xi32>
  %g = hip.bitwise_not(%ctx) ins(%t1 : tensor<3x4x2xi32>)
      outs(%e2 : tensor<3x4x2xi32>) : tensor<3x4x2xi32>
  %e3 = tensor.empty() : tensor<2x3x4xi32>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xi32>)
      outs(%e3 : tensor<2x3x4xi32>) {perm = [2, 0, 1]}
      : tensor<2x3x4xi32>
  return %t2 : tensor<2x3x4xi32>
}

// -----

// Fires: the result is bool, so the loop closes on shape alone.
// CHECK-LABEL: func.func @isnan
// CHECK-NOT:   hip.transpose
// CHECK:       hip.isnan
// CHECK-NOT:   hip.transpose
func.func @isnan(%ctx: !hip.context,
                %x: tensor<2x3x4xf32>) -> tensor<2x3x4xi1> {
  %e1 = tensor.empty() : tensor<3x4x2xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xf32>)
      outs(%e1 : tensor<3x4x2xf32>) {perm = [1, 2, 0]}
      : tensor<3x4x2xf32>
  %e2 = tensor.empty() : tensor<3x4x2xi1>
  %g = hip.isnan(%ctx) ins(%t1 : tensor<3x4x2xf32>)
      outs(%e2 : tensor<3x4x2xi1>) : tensor<3x4x2xi1>
  %e3 = tensor.empty() : tensor<2x3x4xi1>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xi1>)
      outs(%e3 : tensor<2x3x4xi1>) {perm = [2, 0, 1]}
      : tensor<2x3x4xi1>
  return %t2 : tensor<2x3x4xi1>
}

// -----

// Fires: the result element type differs from the input's, so the loop closes on shape alone.
// CHECK-LABEL: func.func @cast
// CHECK-NOT:   hip.transpose
// CHECK:       hip.cast{{.*}}to = 10 : i64
// CHECK-NOT:   hip.transpose
func.func @cast(%ctx: !hip.context,
               %x: tensor<2x3x4xf32>) -> tensor<2x3x4xf16> {
  %e1 = tensor.empty() : tensor<3x4x2xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x3x4xf32>)
      outs(%e1 : tensor<3x4x2xf32>) {perm = [1, 2, 0]}
      : tensor<3x4x2xf32>
  %e2 = tensor.empty() : tensor<3x4x2xf16>
  %g = hip.cast(%ctx) ins(%t1 : tensor<3x4x2xf32>)
      outs(%e2 : tensor<3x4x2xf16>) {to = 10 : i64} : tensor<3x4x2xf16>
  %e3 = tensor.empty() : tensor<2x3x4xf16>
  %t2 = hip.transpose(%ctx) ins(%g : tensor<3x4x2xf16>)
      outs(%e3 : tensor<2x3x4xf16>) {perm = [2, 0, 1]}
      : tensor<2x3x4xf16>
  return %t2 : tensor<2x3x4xf16>
}

// -----

// Stays: hip.reverse has the same (ctx, input, init) shape as the per-element
// ops, but reversing axis 1 of the transposed tensor reverses a different axis
// of the original one, so the transposes must not be removed. Only
// isPerElementOp can reject it.
// CHECK-LABEL: func.func @reverse_not_per_element
// CHECK:       hip.transpose
// CHECK:       hip.reverse
// CHECK:       hip.transpose
func.func @reverse_not_per_element(%ctx: !hip.context,
                                   %x: tensor<1x49x768xf32>)
    -> tensor<1x49x768xf32> {
  %e1 = tensor.empty() : tensor<1x768x49xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<1x49x768xf32>)
      outs(%e1 : tensor<1x768x49xf32>) {perm = [0, 2, 1]}
      : tensor<1x768x49xf32>
  %e2 = tensor.empty() : tensor<1x768x49xf32>
  %r = hip.reverse(%ctx) ins(%t1 : tensor<1x768x49xf32>)
      outs(%e2 : tensor<1x768x49xf32>) {axes = [1]} : tensor<1x768x49xf32>
  %e3 = tensor.empty() : tensor<1x49x768xf32>
  %t2 = hip.transpose(%ctx) ins(%r : tensor<1x768x49xf32>)
      outs(%e3 : tensor<1x49x768xf32>) {perm = [0, 2, 1]}
      : tensor<1x49x768xf32>
  return %t2 : tensor<1x49x768xf32>
}

// -----

// Stays: hip.trilu keeps a triangle of the last two dimensions, which a
// transpose swaps, so it does not commute with one.
// CHECK-LABEL: func.func @trilu_not_per_element
// CHECK:       hip.transpose
// CHECK:       hip.trilu
// CHECK:       hip.transpose
func.func @trilu_not_per_element(%ctx: !hip.context,
                                 %x: tensor<2x4x4xf32>) -> tensor<2x4x4xf32> {
  %e1 = tensor.empty() : tensor<2x4x4xf32>
  %t1 = hip.transpose(%ctx) ins(%x : tensor<2x4x4xf32>)
      outs(%e1 : tensor<2x4x4xf32>) {perm = [0, 2, 1]}
      : tensor<2x4x4xf32>
  %e2 = tensor.empty() : tensor<2x4x4xf32>
  %t = hip.trilu(%ctx) ins(%t1 : tensor<2x4x4xf32>)
      outs(%e2 : tensor<2x4x4xf32>) {k = 0 : si64, upper = 1 : si64}
      : tensor<2x4x4xf32>
  %e3 = tensor.empty() : tensor<2x4x4xf32>
  %t2 = hip.transpose(%ctx) ins(%t : tensor<2x4x4xf32>)
      outs(%e3 : tensor<2x4x4xf32>) {perm = [0, 2, 1]}
      : tensor<2x4x4xf32>
  return %t2 : tensor<2x4x4xf32>
}

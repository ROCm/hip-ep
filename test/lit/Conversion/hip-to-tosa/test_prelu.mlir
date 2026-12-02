// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify hip.prelu lowers to TOSA inside a rock.kernel function, so rocMLIR
// can absorb it into a fused kernel, and verify the forms the conversion
// rejects.
//
// hip.prelu is y = x >= 0 ? x : slope * x with a slope tensor that broadcasts
// onto x. TOSA has no matching op, and the slope may have any sign, so the
// lowering is tosa.select(tosa.greater(0, x), tosa.mul(x, slope), x). A slope
// of lower rank is reshaped to the result's rank first, as for the binary
// ops.
//
// FILE LAYOUT:
// Converting cases in the first chunk; each rejection in its own chunk.
// ============================================================================

// RUN: hip-mlir-opt --convert-hip-to-tosa --split-input-file \
// RUN:   --verify-diagnostics %s | FileCheck %s

// A slope per channel, written at the rank of x.
// CHECK-LABEL: func.func @prelu_per_channel
// CHECK-SAME: (%{{.*}}: !hip.context, %[[X:.*]]: tensor<1x16x8x8xf16>, %[[SLOPE:.*]]: tensor<1x16x1x1xf16>,
// CHECK: %[[SHIFT:.*]] = tosa.const{{.*}}dense<0> : tensor<1xi8>
// CHECK: %[[SCALED:.*]] = tosa.mul %[[X]], %[[SLOPE]], %[[SHIFT]]
// CHECK: %[[ZERO:.*]] = tosa.const{{.*}}dense<0.000000e+00> : tensor<1x16x8x8xf16>
// CHECK: %[[NEG:.*]] = tosa.greater %[[ZERO]], %[[X]]
// CHECK: %[[Y:.*]] = tosa.select %[[NEG]], %[[SCALED]], %[[X]]
// CHECK: return %[[Y]]
// CHECK-NOT: hip.prelu
func.func @prelu_per_channel(%ctx: !hip.context, %x: tensor<1x16x8x8xf16>,
                             %slope: tensor<1x16x1x1xf16>,
                             %init: tensor<1x16x8x8xf16>)
    -> tensor<1x16x8x8xf16> attributes {rock.kernel} {
  %r = hip.prelu(%ctx) ins(%x, %slope : tensor<1x16x8x8xf16>, tensor<1x16x1x1xf16>)
                       outs(%init : tensor<1x16x8x8xf16>) : tensor<1x16x8x8xf16>
  return %r : tensor<1x16x8x8xf16>
}

// The ONNX form of a per-channel slope, Cx1x1, is reshaped with a leading 1.
// CHECK-LABEL: func.func @prelu_rank_extend
// CHECK: %[[SLOPE:.*]] = tosa.reshape %arg2, %{{.*}} : (tensor<16x1x1xf32>, !tosa.shape<4>) -> tensor<1x16x1x1xf32>
// CHECK: tosa.mul %arg1, %[[SLOPE]]
// CHECK: tosa.greater
// CHECK: tosa.select
// CHECK-NOT: hip.prelu
func.func @prelu_rank_extend(%ctx: !hip.context, %x: tensor<2x16x8x8xf32>,
                             %slope: tensor<16x1x1xf32>,
                             %init: tensor<2x16x8x8xf32>)
    -> tensor<2x16x8x8xf32> attributes {rock.kernel} {
  %r = hip.prelu(%ctx) ins(%x, %slope : tensor<2x16x8x8xf32>, tensor<16x1x1xf32>)
                       outs(%init : tensor<2x16x8x8xf32>) : tensor<2x16x8x8xf32>
  return %r : tensor<2x16x8x8xf32>
}

// One slope for all elements, and a slope with a value per element.
// CHECK-LABEL: func.func @prelu_scalar_and_full
// CHECK: tosa.mul
// CHECK: tosa.select
// CHECK: tosa.mul
// CHECK: tosa.select
// CHECK-NOT: hip.prelu
func.func @prelu_scalar_and_full(%ctx: !hip.context, %x: tensor<4x8xf32>,
                                 %one: tensor<1xf32>, %full: tensor<4x8xf32>,
                                 %i0: tensor<4x8xf32>, %i1: tensor<4x8xf32>)
    -> tensor<4x8xf32> attributes {rock.kernel} {
  %a = hip.prelu(%ctx) ins(%x, %one : tensor<4x8xf32>, tensor<1xf32>)
                       outs(%i0 : tensor<4x8xf32>) : tensor<4x8xf32>
  %b = hip.prelu(%ctx) ins(%a, %full : tensor<4x8xf32>, tensor<4x8xf32>)
                       outs(%i1 : tensor<4x8xf32>) : tensor<4x8xf32>
  return %b : tensor<4x8xf32>
}

// The shape the rocMLIR fusion actually produces: the !hip.context is a
// ub.poison materialized inside the outlined kernel rather than a block
// argument.
// CHECK-LABEL: func.func @prelu_outlined_kernel
// CHECK: tosa.select
// CHECK-NOT: hip.prelu
func.func @prelu_outlined_kernel(%x: tensor<1x16x8x8xf16>,
                                 %slope: tensor<16x1x1xf16>,
                                 %init: tensor<1x16x8x8xf16>)
    -> tensor<1x16x8x8xf16> attributes {rock.kernel} {
  %ctx = ub.poison : !hip.context
  %r = hip.prelu(%ctx) ins(%x, %slope : tensor<1x16x8x8xf16>, tensor<16x1x1xf16>)
                       outs(%init : tensor<1x16x8x8xf16>) : tensor<1x16x8x8xf16>
  return %r : tensor<1x16x8x8xf16>
}

// -----

// Dynamic shapes give the pattern no static shape to reason about.
func.func @dynamic_shape(%ctx: !hip.context, %x: tensor<?x16x8x8xf16>,
                         %slope: tensor<16x1x1xf16>,
                         %init: tensor<?x16x8x8xf16>) -> tensor<?x16x8x8xf16>
    attributes {rock.kernel} {
  // expected-error @+1 {{failed to legalize operation 'hip.prelu'}}
  %r = hip.prelu(%ctx) ins(%x, %slope : tensor<?x16x8x8xf16>, tensor<16x1x1xf16>)
                       outs(%init : tensor<?x16x8x8xf16>) : tensor<?x16x8x8xf16>
  return %r : tensor<?x16x8x8xf16>
}

// -----

// Integer operands have no TOSA float-profile lowering for the mul.
func.func @integer_operand(%ctx: !hip.context, %x: tensor<4xi32>,
                           %slope: tensor<1xi32>,
                           %init: tensor<4xi32>) -> tensor<4xi32>
    attributes {rock.kernel} {
  // expected-error @+1 {{failed to legalize operation 'hip.prelu'}}
  %r = hip.prelu(%ctx) ins(%x, %slope : tensor<4xi32>, tensor<1xi32>)
                       outs(%init : tensor<4xi32>) : tensor<4xi32>
  return %r : tensor<4xi32>
}

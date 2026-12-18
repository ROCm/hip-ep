// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// ============================================================================
// TEST PURPOSE:
// Verify hip.where lowers to tosa.select inside a rock.kernel function, so
// rocMLIR can absorb it into a fused kernel, and verify the forms the
// conversion rejects.
//
// hip.where is ternary (cond, x, y) and cannot use BinaryConverter: the
// predicate is i1 while the result is not. Rank equalization is the same
// pairwise EqualizeRanks used for the binary ops, applied to all three
// operands.
//
// FILE LAYOUT:
// Converting cases in the first chunk; each rejection in its own chunk.
// ============================================================================

// RUN: hip-mlir-opt --convert-hip-to-tosa --split-input-file \
// RUN:   --verify-diagnostics %s | FileCheck %s

// CHECK-LABEL: func.func @where
// CHECK: tosa.select %arg1, %arg2, %arg3
// CHECK-NOT: hip.where
func.func @where(%ctx: !hip.context, %cond: tensor<2x8xi1>,
                 %x: tensor<2x8xf16>, %y: tensor<2x8xf16>,
                 %init: tensor<2x8xf16>) -> tensor<2x8xf16>
    attributes {rock.kernel} {
  %r = hip.where(%ctx) ins(%cond, %x, %y :
                           tensor<2x8xi1>, tensor<2x8xf16>, tensor<2x8xf16>)
                       outs(%init : tensor<2x8xf16>) : tensor<2x8xf16>
  return %r : tensor<2x8xf16>
}

// Size-1 condition relies on TOSA's implicit broadcast after ranks match.
// CHECK-LABEL: func.func @where_size1_cond
// CHECK: tosa.select
// CHECK-NOT: hip.where
func.func @where_size1_cond(%ctx: !hip.context, %cond: tensor<2x1xi1>,
                             %x: tensor<2x8xf16>, %y: tensor<2x8xf16>,
                             %init: tensor<2x8xf16>) -> tensor<2x8xf16>
    attributes {rock.kernel} {
  %r = hip.where(%ctx) ins(%cond, %x, %y :
                           tensor<2x1xi1>, tensor<2x8xf16>, tensor<2x8xf16>)
                       outs(%init : tensor<2x8xf16>) : tensor<2x8xf16>
  return %r : tensor<2x8xf16>
}

// A lower-rank true-value is reshaped with leading 1s first.
// CHECK-LABEL: func.func @where_rank_extend
// CHECK: tosa.reshape
// CHECK: tosa.select
// CHECK-NOT: hip.where
func.func @where_rank_extend(%ctx: !hip.context, %cond: tensor<2x8xi1>,
                             %x: tensor<8xf16>, %y: tensor<2x8xf16>,
                             %init: tensor<2x8xf16>) -> tensor<2x8xf16>
    attributes {rock.kernel} {
  %r = hip.where(%ctx) ins(%cond, %x, %y :
                           tensor<2x8xi1>, tensor<8xf16>, tensor<2x8xf16>)
                       outs(%init : tensor<2x8xf16>) : tensor<2x8xf16>
  return %r : tensor<2x8xf16>
}

// The shape the rocMLIR fusion actually produces.
// CHECK-LABEL: func.func @where_outlined_kernel
// CHECK: tosa.select
// CHECK-NOT: hip.where
func.func @where_outlined_kernel(%cond: tensor<2x8xi1>, %x: tensor<2x8xf16>,
                                 %y: tensor<2x8xf16>, %init: tensor<2x8xf16>)
    -> tensor<2x8xf16> attributes {rock.kernel} {
  %ctx = ub.poison : !hip.context
  %r = hip.where(%ctx) ins(%cond, %x, %y :
                           tensor<2x8xi1>, tensor<2x8xf16>, tensor<2x8xf16>)
                       outs(%init : tensor<2x8xf16>) : tensor<2x8xf16>
  return %r : tensor<2x8xf16>
}

// The rocMLIR fusion normalizes MorphiZen's ui8 Where condition to signless i8
// in the private kernel ABI. Compare it with zero and invert the i1 result so
// tosa.select gets a predicate. No unsigned cast is involved.
// CHECK-LABEL: func.func @where_i8_predicate
// CHECK: tosa.equal
// CHECK: tosa.bitwise_xor
// CHECK: tosa.select
// CHECK-NOT: tosa.custom
// CHECK-NOT: hip.where
func.func @where_i8_predicate(%ctx: !hip.context,
                          %cond: tensor<1x1x60x60xi8>, %x: tensor<f32>,
                          %y: tensor<1x2x60x60xf32>,
                          %init: tensor<1x2x60x60xf32>)
    -> tensor<1x2x60x60xf32> attributes {rock.kernel} {
  %r = hip.where(%ctx) ins(%cond, %x, %y :
      tensor<1x1x60x60xi8>, tensor<f32>, tensor<1x2x60x60xf32>)
      outs(%init : tensor<1x2x60x60xf32>) : tensor<1x2x60x60xf32>
  return %r : tensor<1x2x60x60xf32>
}

// A ui8 condition computed inside the kernel (here a float mask cast to BOOL)
// is not a kernel argument, so the fusion does not view it as i8 and it reaches
// this pass as ui8. The zero compare that feeds the select is the only op
// that depends on the type, and equality does not depend on signedness, so the
// kernel is still relabeled to signless: rocMLIR lowers the unsigned_cast to an
// i8 conversion instead of rejecting a ui8 result type.
// CHECK-LABEL: func.func @where_ui8_cast_condition
// CHECK-SAME: (%{{.*}}: tensor<1x1x4x4xf32>, %{{.*}}: tensor<1x1x4x4xf32>) -> tensor<1x1x4x4xf32>
// CHECK: tosa.custom {{.*}}operator_name("unsigned_cast"){{.*}}-> tensor<1x1x4x4xi8>
// CHECK: tosa.equal {{.*}} : (tensor<1x1x4x4xi8>, tensor<1x1x4x4xi8>) -> tensor<1x1x4x4xi1>
// CHECK: tosa.bitwise_xor
// CHECK: tosa.select
// CHECK-NOT: ui8
func.func @where_ui8_cast_condition(%mask: tensor<1x1x4x4xf32>,
                                    %y: tensor<1x1x4x4xf32>)
    -> tensor<1x1x4x4xf32> attributes {rock.kernel} {
  %ctx = ub.poison : !hip.context
  %x = hip.constant {value = dense<-1.0e+9> : tensor<f32>} : tensor<f32>
  %cinit = tensor.empty() : tensor<1x1x4x4xui8>
  %cond = hip.cast(%ctx) ins(%mask : tensor<1x1x4x4xf32>)
                         outs(%cinit : tensor<1x1x4x4xui8>) {to = 9 : i64}
                         : tensor<1x1x4x4xui8>
  %init = tensor.empty() : tensor<1x1x4x4xf32>
  %r = hip.where(%ctx) ins(%cond, %x, %y :
      tensor<1x1x4x4xui8>, tensor<f32>, tensor<1x1x4x4xf32>)
      outs(%init : tensor<1x1x4x4xf32>) : tensor<1x1x4x4xf32>
  return %r : tensor<1x1x4x4xf32>
}

// Equality being neutral must not hide an op that does depend on signedness. A
// 32-bit unsigned max stays a plain tosa.maximum, so a kernel that also has the
// ui8 Where condition above keeps all of its unsigned types.
// CHECK-LABEL: func.func @equal_does_not_hide_unsigned_max
// CHECK-SAME: (%{{.*}}: tensor<1x1x4x4xf32>, %{{.*}}: tensor<4xui32>, %{{.*}}: tensor<4xui32>)
// CHECK: tosa.custom {{.*}}operator_name("unsigned_cast"){{.*}}-> tensor<1x1x4x4xui8>
// CHECK: tosa.equal {{.*}} : (tensor<1x1x4x4xui8>, tensor<1x1x4x4xui8>) -> tensor<1x1x4x4xi1>
// CHECK: tosa.maximum {{.*}} -> tensor<4xui32>
func.func @equal_does_not_hide_unsigned_max(%mask: tensor<1x1x4x4xf32>,
                                            %a: tensor<4xui32>,
                                            %b: tensor<4xui32>)
    -> (tensor<1x1x4x4xf32>, tensor<4xui32>) attributes {rock.kernel} {
  %ctx = ub.poison : !hip.context
  %x = hip.constant {value = dense<-1.0e+9> : tensor<f32>} : tensor<f32>
  %y = hip.constant {value = dense<0.0> : tensor<1x1x4x4xf32>}
         : tensor<1x1x4x4xf32>
  %cinit = tensor.empty() : tensor<1x1x4x4xui8>
  %cond = hip.cast(%ctx) ins(%mask : tensor<1x1x4x4xf32>)
                         outs(%cinit : tensor<1x1x4x4xui8>) {to = 9 : i64}
                         : tensor<1x1x4x4xui8>
  %winit = tensor.empty() : tensor<1x1x4x4xf32>
  %w = hip.where(%ctx) ins(%cond, %x, %y :
      tensor<1x1x4x4xui8>, tensor<f32>, tensor<1x1x4x4xf32>)
      outs(%winit : tensor<1x1x4x4xf32>) : tensor<1x1x4x4xf32>
  %minit = tensor.empty() : tensor<4xui32>
  %m = hip.max(%ctx) ins(%a, %b : tensor<4xui32>, tensor<4xui32>)
         outs(%minit : tensor<4xui32>) : tensor<4xui32>
  return %w, %m : tensor<1x1x4x4xf32>, tensor<4xui32>
}

// -----

func.func @dynamic_shape(%ctx: !hip.context, %cond: tensor<?x8xi1>,
                          %x: tensor<?x8xf16>, %y: tensor<?x8xf16>,
                          %init: tensor<?x8xf16>) -> tensor<?x8xf16>
    attributes {rock.kernel} {
  // expected-error @+1 {{failed to legalize operation 'hip.where'}}
  %r = hip.where(%ctx) ins(%cond, %x, %y :
                           tensor<?x8xi1>, tensor<?x8xf16>, tensor<?x8xf16>)
                       outs(%init : tensor<?x8xf16>) : tensor<?x8xf16>
  return %r : tensor<?x8xf16>
}

// -----

// hip.where requires an i1 condition; an i32 mask is not tosa.select.
func.func @cond_not_i1(%ctx: !hip.context, %cond: tensor<2x8xi32>,
                        %x: tensor<2x8xf16>, %y: tensor<2x8xf16>,
                        %init: tensor<2x8xf16>) -> tensor<2x8xf16>
    attributes {rock.kernel} {
  // expected-error @+1 {{failed to legalize operation 'hip.where'}}
  %r = hip.where(%ctx) ins(%cond, %x, %y :
                           tensor<2x8xi32>, tensor<2x8xf16>, tensor<2x8xf16>)
                       outs(%init : tensor<2x8xf16>) : tensor<2x8xf16>
  return %r : tensor<2x8xf16>
}

// -----

func.func @incompatible_broadcast(%ctx: !hip.context, %cond: tensor<2x8xi1>,
                                  %x: tensor<2x8xf16>, %y: tensor<4xf16>,
                                  %init: tensor<2x8xf16>) -> tensor<2x8xf16>
    attributes {rock.kernel} {
  // expected-error @+1 {{failed to legalize operation 'hip.where'}}
  %r = hip.where(%ctx) ins(%cond, %x, %y :
                           tensor<2x8xi1>, tensor<2x8xf16>, tensor<4xf16>)
                       outs(%init : tensor<2x8xf16>) : tensor<2x8xf16>
  return %r : tensor<2x8xf16>
}

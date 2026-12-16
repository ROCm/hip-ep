// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-fusion %s \
// RUN:   | hip-mlir-opt --split-input-file | FileCheck %s

// hip.pow is not a fusable pointwise op, so the rocMLIR fusion starts with
// hip-decompose-pow. A square between two pointwise ops is then a hip.mul
// inside the same elementwise kernel.

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME: (%[[X:.*]]: tensor<4x8xf16>, %[[Y:.*]]: tensor<4x8xf16>) -> tensor<4x8xf16>
// CHECK-SAME: attributes {rock.elementwise, rock.kernel}
// CHECK: %[[A:.*]] = hip.add({{.*}}) ins(%[[X]], %[[Y]] :
// CHECK: %[[M:.*]] = hip.mul({{.*}}) ins(%[[A]], %[[A]] :
// CHECK: %[[N:.*]] = hip.neg({{.*}}) ins(%[[M]] :
// CHECK: return %[[N]]
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.pow
// CHECK: hip.rocmlir

func.func @main_graph(%ctx: !hip.context, %x: tensor<4x8xf16>,
                      %y: tensor<4x8xf16>) -> tensor<4x8xf16> {
  %ae = tensor.empty() : tensor<4x8xf16>
  %a = hip.add(%ctx) ins(%x, %y : tensor<4x8xf16>, tensor<4x8xf16>)
      outs(%ae : tensor<4x8xf16>) -> tensor<4x8xf16>
  %pe = tensor.empty() : tensor<4x8xf16>
  %p = hip.pow(%ctx) ins(%a : tensor<4x8xf16>) outs(%pe : tensor<4x8xf16>)
      {exponent = 2.0 : f64} : tensor<4x8xf16>
  %ne = tensor.empty() : tensor<4x8xf16>
  %n = hip.neg(%ctx) ins(%p : tensor<4x8xf16>)
      outs(%ne : tensor<4x8xf16>) : tensor<4x8xf16>
  return %n : tensor<4x8xf16>
}

// -----

// An exponent outside the shared rule stays hip.pow, outside any kernel.

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.pow
// CHECK-SAME: {exponent = 2.500000e+00 : f64}

func.func @main_graph(%ctx: !hip.context, %x: tensor<4x8xf16>,
                      %y: tensor<4x8xf16>) -> tensor<4x8xf16> {
  %ae = tensor.empty() : tensor<4x8xf16>
  %a = hip.add(%ctx) ins(%x, %y : tensor<4x8xf16>, tensor<4x8xf16>)
      outs(%ae : tensor<4x8xf16>) -> tensor<4x8xf16>
  %pe = tensor.empty() : tensor<4x8xf16>
  %p = hip.pow(%ctx) ins(%a : tensor<4x8xf16>) outs(%pe : tensor<4x8xf16>)
      {exponent = 2.5 : f64} : tensor<4x8xf16>
  %ne = tensor.empty() : tensor<4x8xf16>
  %n = hip.neg(%ctx) ins(%p : tensor<4x8xf16>)
      outs(%ne : tensor<4x8xf16>) : tensor<4x8xf16>
  return %n : tensor<4x8xf16>
}

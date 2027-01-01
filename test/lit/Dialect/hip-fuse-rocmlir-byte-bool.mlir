// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The ops that give an ONNX BOOL as ui8 enter a kernel without an anchor, and
// no other kernel.

// RUN: hip-mlir-opt --split-input-file --hip-rocmlir-fusion %s | FileCheck %s
// RUN: hip-mlir-opt --split-input-file \
// RUN:   --hip-rocmlir-fusion="standalone-elementwise=false" %s \
// RUN:   | FileCheck %s --check-prefix=OFF

// A mask chain becomes one kernel. The second compare is read only by the
// kernel and joins it from above.

// CHECK-LABEL: func.func @mlir_less_equal_and_where_0
// CHECK-SAME: (%{{.*}}: tensor<4xf32>, %{{.*}}: tensor<4xf32>) -> tensor<4xf32>
// CHECK-SAME: rock.nongemm
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.{{less|equal|and|where}}
// CHECK: return

// OFF-LABEL: func.func @main_graph
// OFF-NOT: hip.rocmlir
// OFF: return

func.func @main_graph(%ctx: !hip.context, %x: tensor<4xf32>,
                      %y: tensor<4xf32>) -> tensor<4xf32> {
  %zero = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
  %e = tensor.empty() : tensor<4xf32>
  %be = tensor.empty() : tensor<4xui8>
  %p = hip.less(%ctx) ins(%x, %y : tensor<4xf32>, tensor<4xf32>)
      outs(%be : tensor<4xui8>) : tensor<4xui8>
  %q = hip.equal(%ctx) ins(%y, %zero : tensor<4xf32>, tensor<f32>)
      outs(%be : tensor<4xui8>) : tensor<4xui8>
  %b = hip.and(%ctx) ins(%p, %q : tensor<4xui8>, tensor<4xui8>)
      outs(%be : tensor<4xui8>) : tensor<4xui8>
  %w = hip.where(%ctx) ins(%b, %x, %y : tensor<4xui8>, tensor<4xf32>,
                                        tensor<4xf32>)
      outs(%e : tensor<4xf32>) : tensor<4xf32>
  return %w : tensor<4xf32>
}

// -----

// A kernel with an anchor ends before the compare, as before. The compare and
// the where after it are a kernel of their own.

// CHECK-DAG: func.func @mlir_matmul_neg_{{[0-9]+}}({{.*}}) -> tensor<4x4xf16>
// CHECK-DAG: func.func @mlir_less_where_{{[0-9]+}}({{.*}}) -> tensor<4x4xf16> attributes {rock.kernel, rock.nongemm}
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[M:.*]] = hip.rocmlir(%{{.*}}) @mlir_matmul_neg_
// CHECK: hip.rocmlir(%{{.*}}) @mlir_less_where_{{[0-9]+}} ins(%[[M]],

// OFF: func.func @mlir_matmul_neg_{{[0-9]+}}({{.*}}) -> tensor<4x4xf16>
// OFF-LABEL: func.func @main_graph
// OFF: hip.rocmlir(%{{.*}}) @mlir_matmul_neg_
// OFF: hip.less
// OFF: hip.where

func.func @main_graph(%ctx: !hip.context, %x: tensor<4x8xf16>,
                      %y: tensor<8x4xf16>, %b: tensor<4x4xf16>)
    -> tensor<4x4xf16> {
  %e = tensor.empty() : tensor<4x4xf16>
  %m = hip.matmul(%ctx) ins(%x, %y : tensor<4x8xf16>, tensor<8x4xf16>)
      outs(%e : tensor<4x4xf16>) : tensor<4x4xf16>
  %n = hip.neg(%ctx) ins(%m : tensor<4x4xf16>)
      outs(%e : tensor<4x4xf16>) : tensor<4x4xf16>
  %be = tensor.empty() : tensor<4x4xui8>
  %p = hip.less(%ctx) ins(%n, %b : tensor<4x4xf16>, tensor<4x4xf16>)
      outs(%be : tensor<4x4xui8>) : tensor<4x4xui8>
  %w = hip.where(%ctx) ins(%p, %n, %b : tensor<4x4xui8>, tensor<4x4xf16>,
                                        tensor<4x4xf16>)
      outs(%e : tensor<4x4xf16>) : tensor<4x4xf16>
  return %w : tensor<4x4xf16>
}

// -----

// One op saves no launch, a 64-bit integer cannot be loaded, and rocMLIR takes
// no tensor without elements. All of these stay HIP ops.

// CHECK-NOT: rock.nongemm
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.rocmlir
// CHECK: return

func.func @main_graph(%ctx: !hip.context, %x: tensor<4xf32>,
                      %i: tensor<4xi64>, %z: tensor<0xf32>)
    -> (tensor<4xui8>, tensor<4xui8>, tensor<0xui8>) {
  %be = tensor.empty() : tensor<4xui8>
  %one = hip.less(%ctx) ins(%x, %x : tensor<4xf32>, tensor<4xf32>)
      outs(%be : tensor<4xui8>) : tensor<4xui8>
  %p = hip.less(%ctx) ins(%i, %i : tensor<4xi64>, tensor<4xi64>)
      outs(%be : tensor<4xui8>) : tensor<4xui8>
  %n = hip.not(%ctx) ins(%p : tensor<4xui8>)
      outs(%be : tensor<4xui8>) : tensor<4xui8>
  %ze = tensor.empty() : tensor<0xui8>
  %z1 = hip.less(%ctx) ins(%z, %z : tensor<0xf32>, tensor<0xf32>)
      outs(%ze : tensor<0xui8>) : tensor<0xui8>
  %z2 = hip.not(%ctx) ins(%z1 : tensor<0xui8>)
      outs(%ze : tensor<0xui8>) : tensor<0xui8>
  return %one, %n, %z2 : tensor<4xui8>, tensor<4xui8>, tensor<0xui8>
}

// -----

// A module without a BOOL result keeps its kernel.

// CHECK-LABEL: func.func @mlir_add_neg_0
// CHECK-SAME: rock.nongemm
// CHECK-LABEL: func.func @main_graph
// CHECK: hip.rocmlir(%{{.*}}) @mlir_add_neg_0
// CHECK: hip.less

func.func @main_graph(%ctx: !hip.context, %x: tensor<4xf32>,
                      %y: tensor<8xf32>) -> (tensor<4xf32>, tensor<8xui8>) {
  %e = tensor.empty() : tensor<4xf32>
  %a = hip.add(%ctx) ins(%x, %x : tensor<4xf32>, tensor<4xf32>)
      outs(%e : tensor<4xf32>) -> tensor<4xf32>
  %n = hip.neg(%ctx) ins(%a : tensor<4xf32>)
      outs(%e : tensor<4xf32>) : tensor<4xf32>
  %be = tensor.empty() : tensor<8xui8>
  %p = hip.less(%ctx) ins(%y, %y : tensor<8xf32>, tensor<8xf32>)
      outs(%be : tensor<8xui8>) : tensor<8xui8>
  return %n, %p : tensor<4xf32>, tensor<8xui8>
}

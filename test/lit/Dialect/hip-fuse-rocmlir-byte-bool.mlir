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

// -----

// A group with the compare would have the transpose of an input next to a
// second result, which rocMLIR cannot store. The old module keeps its kernel.

// CHECK-LABEL: func.func @mlir_add_sigmoid_0
// CHECK-SAME: rock.nongemm
// CHECK-LABEL: func.func @main_graph
// CHECK-DAG: hip.transpose
// CHECK-DAG: hip.rocmlir(%{{.*}}) @mlir_add_sigmoid_0
// CHECK: hip.equal

func.func @main_graph(%ctx: !hip.context, %x: tensor<1x8x8x4xf32>,
                      %y: tensor<1x4x8x8xf32>, %z: tensor<1x4x8x8xf32>)
    -> (tensor<1x4x8x8xf32>, tensor<1x4x8x8xui8>) {
  %e = tensor.empty() : tensor<1x4x8x8xf32>
  %be = tensor.empty() : tensor<1x4x8x8xui8>
  %t = hip.transpose(%ctx) ins(%x : tensor<1x8x8x4xf32>)
      outs(%e : tensor<1x4x8x8xf32>) {perm = [0, 3, 1, 2]}
      : tensor<1x4x8x8xf32>
  %a = hip.add(%ctx) ins(%y, %z : tensor<1x4x8x8xf32>, tensor<1x4x8x8xf32>)
      outs(%e : tensor<1x4x8x8xf32>) -> tensor<1x4x8x8xf32>
  %b = hip.sigmoid(%ctx) ins(%a : tensor<1x4x8x8xf32>)
      outs(%e : tensor<1x4x8x8xf32>) : tensor<1x4x8x8xf32>
  %c = hip.equal(%ctx)
      ins(%t, %b : tensor<1x4x8x8xf32>, tensor<1x4x8x8xf32>)
      outs(%be : tensor<1x4x8x8xui8>) : tensor<1x4x8x8xui8>
  return %t, %c : tensor<1x4x8x8xf32>, tensor<1x4x8x8xui8>
}

// -----

// %d is above the group, and the group reads its value a second time through the
// expand. So %d stays outside, and the rest is a kernel.

// CHECK-LABEL: func.func @mlir_less_and_or_0
// CHECK-SAME: rock.nongemm
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[D:.*]] = hip.less
// CHECK: %[[W:.*]] = hip.expand
// CHECK: hip.rocmlir(%{{.*}}) @mlir_less_and_or_0

func.func @main_graph(%ctx: !hip.context, %a: tensor<1x4xf32>,
                      %b: tensor<1x4xf32>, %s: tensor<2xi64>)
    -> tensor<1x4xui8> {
  %be = tensor.empty() : tensor<1x4xui8>
  %l = hip.less(%ctx) ins(%a, %b : tensor<1x4xf32>, tensor<1x4xf32>)
      outs(%be : tensor<1x4xui8>) : tensor<1x4xui8>
  %d = hip.less(%ctx) ins(%b, %a : tensor<1x4xf32>, tensor<1x4xf32>)
      outs(%be : tensor<1x4xui8>) : tensor<1x4xui8>
  %w = hip.expand(%ctx) ins(%d, %s : tensor<1x4xui8>, tensor<2xi64>)
      outs(%be : tensor<1x4xui8>) : tensor<1x4xui8>
  %u = hip.and(%ctx) ins(%l, %w : tensor<1x4xui8>, tensor<1x4xui8>)
      outs(%be : tensor<1x4xui8>) : tensor<1x4xui8>
  %r = hip.or(%ctx) ins(%u, %d : tensor<1x4xui8>, tensor<1x4xui8>)
      outs(%be : tensor<1x4xui8>) : tensor<1x4xui8>
  return %r : tensor<1x4xui8>
}

// -----

// The kernel would view the condition %x as i8, where a less reads 200 as -56.
// The importer types UINT8 like BOOL, so %x can hold 200.

// The module of the two where ops keeps its kernel, as without the less.

// CHECK-LABEL: func.func @mlir_where_where_0
// CHECK-SAME: rock.nongemm
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[P:.*]] = hip.less
// CHECK: hip.rocmlir(%{{.*}}) @mlir_where_where_0 ins(%[[P]],

func.func @main_graph(%ctx: !hip.context, %x: tensor<4xui8>, %y: tensor<4xui8>,
                      %c: tensor<4xf32>, %f: tensor<4xf32>) -> tensor<4xf32> {
  %be = tensor.empty() : tensor<4xui8>
  %e = tensor.empty() : tensor<4xf32>
  %p = hip.less(%ctx) ins(%x, %y : tensor<4xui8>, tensor<4xui8>)
      outs(%be : tensor<4xui8>) : tensor<4xui8>
  %w = hip.where(%ctx) ins(%p, %c, %f : tensor<4xui8>, tensor<4xf32>,
                                        tensor<4xf32>)
      outs(%e : tensor<4xf32>) : tensor<4xf32>
  %z = hip.where(%ctx) ins(%x, %w, %f : tensor<4xui8>, tensor<4xf32>,
                                        tensor<4xf32>)
      outs(%e : tensor<4xf32>) : tensor<4xf32>
  return %z : tensor<4xf32>
}

// -----

// A group of the add, %n, the less and the not would feed the module {%g, %h,
// %k} through %h, and read it through the slice of %k. Both cannot be kernels,
// so the two modules keep theirs.

// CHECK-DAG: func.func @mlir_add_sigmoid_{{[0-9]+}}(
// CHECK-DAG: func.func @mlir_exp_mul_neg_{{[0-9]+}}(
// CHECK-LABEL: func.func @main_graph
// CHECK: hip.rocmlir(%{{.*}}) @mlir_add_sigmoid_
// CHECK: hip.rocmlir(%{{.*}}) @mlir_exp_mul_neg_
// CHECK: hip.less
// CHECK: hip.not

func.func @main_graph(%ctx: !hip.context, %a: tensor<1x4xf32>,
                      %b: tensor<1x4xf32>, %x: tensor<3x4xf32>)
    -> (tensor<3x4xf32>, tensor<1x4xui8>) {
  %e = tensor.empty() : tensor<1x4xf32>
  %f = tensor.empty() : tensor<3x4xf32>
  %be = tensor.empty() : tensor<1x4xui8>
  %m = hip.add(%ctx) ins(%a, %b : tensor<1x4xf32>, tensor<1x4xf32>)
      outs(%e : tensor<1x4xf32>) -> tensor<1x4xf32>
  %n = hip.sigmoid(%ctx) ins(%m : tensor<1x4xf32>)
      outs(%e : tensor<1x4xf32>) : tensor<1x4xf32>
  %g = hip.exp(%ctx) ins(%x : tensor<3x4xf32>)
      outs(%f : tensor<3x4xf32>) : tensor<3x4xf32>
  %h = hip.mul(%ctx) ins(%g, %n : tensor<3x4xf32>, tensor<1x4xf32>)
      outs(%f : tensor<3x4xf32>) -> tensor<3x4xf32>
  %k = hip.neg(%ctx) ins(%g : tensor<3x4xf32>)
      outs(%f : tensor<3x4xf32>) : tensor<3x4xf32>
  %s = tensor.extract_slice %k[1, 0] [1, 4] [1, 1]
      : tensor<3x4xf32> to tensor<1x4xf32>
  %l = hip.less(%ctx) ins(%n, %s : tensor<1x4xf32>, tensor<1x4xf32>)
      outs(%be : tensor<1x4xui8>) : tensor<1x4xui8>
  %r = hip.not(%ctx) ins(%l : tensor<1x4xui8>)
      outs(%be : tensor<1x4xui8>) : tensor<1x4xui8>
  return %h, %r : tensor<3x4xf32>, tensor<1x4xui8>
}

// -----

// An op above the group joins it also when it has another reader. Its value is
// then a second result of the kernel.

// CHECK-LABEL: func.func @mlir_less_less_or_0
// CHECK-SAME: -> (tensor<1x4xui8>, tensor<1x4xui8>)
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.less
// CHECK: hip.expand

func.func @main_graph(%ctx: !hip.context, %a: tensor<1x4xf32>,
                      %b: tensor<1x4xf32>, %s: tensor<2xi64>)
    -> (tensor<1x4xui8>, tensor<3x4xui8>) {
  %be = tensor.empty() : tensor<1x4xui8>
  %we = tensor.empty() : tensor<3x4xui8>
  %l = hip.less(%ctx) ins(%a, %b : tensor<1x4xf32>, tensor<1x4xf32>)
      outs(%be : tensor<1x4xui8>) : tensor<1x4xui8>
  %d = hip.less(%ctx) ins(%b, %a : tensor<1x4xf32>, tensor<1x4xf32>)
      outs(%be : tensor<1x4xui8>) : tensor<1x4xui8>
  %w = hip.expand(%ctx) ins(%d, %s : tensor<1x4xui8>, tensor<2xi64>)
      outs(%we : tensor<3x4xui8>) : tensor<3x4xui8>
  %r = hip.or(%ctx) ins(%l, %d : tensor<1x4xui8>, tensor<1x4xui8>)
      outs(%be : tensor<1x4xui8>) : tensor<1x4xui8>
  return %r, %w : tensor<1x4xui8>, tensor<3x4xui8>
}

// -----

// %n is above the group and smaller than it, and the graph returns it. The
// kernel cannot store it next to the larger result, so it stays outside.

// CHECK-LABEL: func.func @mlir_less_less_and_0
// CHECK-SAME: tensor<4x1xf32>
// CHECK-SAME: -> tensor<4x4xui8>
// CHECK-LABEL: func.func @main_graph
// CHECK: %[[N:.*]] = hip.neg
// CHECK: %[[R:.*]] = hip.rocmlir(%{{.*}}) @mlir_less_less_and_0
// CHECK: return %[[R]], %[[N]]

func.func @main_graph(%ctx: !hip.context, %x: tensor<4x4xf32>,
                      %y: tensor<4x4xf32>, %b: tensor<4x1xf32>)
    -> (tensor<4x4xui8>, tensor<4x1xf32>) {
  %be = tensor.empty() : tensor<4x4xui8>
  %e = tensor.empty() : tensor<4x1xf32>
  %p = hip.less(%ctx) ins(%x, %y : tensor<4x4xf32>, tensor<4x4xf32>)
      outs(%be : tensor<4x4xui8>) : tensor<4x4xui8>
  %n = hip.neg(%ctx) ins(%b : tensor<4x1xf32>)
      outs(%e : tensor<4x1xf32>) : tensor<4x1xf32>
  %q = hip.less(%ctx) ins(%n, %x : tensor<4x1xf32>, tensor<4x4xf32>)
      outs(%be : tensor<4x4xui8>) : tensor<4x4xui8>
  %r = hip.and(%ctx) ins(%p, %q : tensor<4x4xui8>, tensor<4x4xui8>)
      outs(%be : tensor<4x4xui8>) : tensor<4x4xui8>
  return %r, %n : tensor<4x4xui8>, tensor<4x1xf32>
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// The rocMLIR anchor fusion outlines a matmul together with the transpose
// that feeds it into a `rock.kernel` function, and rocMLIR fuses that
// transpose into its kernel. hip-fold-transpose-into-matmul, which runs in the
// shared tail after the fusion, must leave the kernel body as the fusion made
// it: no transB flag, the transpose still there. The call in the caller
// still reads the untransposed operand.

// RUN: hip-mlir-opt --hip-fuse-rocmlir-anchor %s \
// RUN:   | hip-mlir-opt --pass-pipeline="builtin.module(func.func(hip-fold-transpose-into-matmul))" \
// RUN:   | FileCheck %s

// CHECK-LABEL: func.func @mlir_{{[a-z0-9_]+}}
// CHECK-SAME:    attributes {rock.kernel}
// CHECK:         %[[T:.*]] = hip.transpose
// CHECK:         hip.matmul(%{{.*}}) ins(%{{.*}}, %[[T]] :
// CHECK-NOT:     transB
// CHECK-LABEL: func.func @main_graph
// CHECK-NOT:     hip.transpose
// CHECK:         hip.rocmlir
func.func @main_graph(%ctx: !hip.context, %a: tensor<4x8xf32>,
                      %b: tensor<16x8xf32>) -> tensor<4x16xf32> {
  %e = tensor.empty() : tensor<8x16xf32>
  %bt = hip.transpose(%ctx) ins(%b : tensor<16x8xf32>)
                            outs(%e : tensor<8x16xf32>)
                            {perm = [1, 0]} : tensor<8x16xf32>
  %o = tensor.empty() : tensor<4x16xf32>
  %r = hip.matmul(%ctx) ins(%a, %bt : tensor<4x8xf32>, tensor<8x16xf32>)
                        outs(%o : tensor<4x16xf32>) : tensor<4x16xf32>
  return %r : tensor<4x16xf32>
}

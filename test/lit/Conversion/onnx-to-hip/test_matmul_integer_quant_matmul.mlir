// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip=conv-integer-quant-conv --split-input-file %s | FileCheck %s
// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip --split-input-file %s | FileCheck %s --check-prefix=OFF

// hip.quant_matmul is outlined only from @main_graph's entry block, so each
// case below is its own @main_graph. The last case is a different function.
//
// With zp offsets offA/offB (128 for ui8, 0 for i8), za = azp - offA and
// zb = bzp - offB:
//   sum_k (a - azp)(b - bzp)
//     = qmm(a, b') - za * colsum(b') - zb * rowsum(a') + za * zb * K

// A signed int8 MatMulInteger with no zero points is one quant_matmul. There
// is no rebase and no correction. Without the option it stays on hip.matmul.
module {
  func.func @main_graph(%a: tensor<4x8xi8>, %b: tensor<8x6xi8>)
      -> tensor<4x6xi32> {
    %y = "onnx.MatMulInteger"(%a, %b) : (tensor<4x8xi8>, tensor<8x6xi8>)
        -> tensor<4x6xi32>
    return %y : tensor<4x6xi32>
  }
}

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.cast
// CHECK: hip.quant_matmul
// CHECK-SAME: tensor<4x8xi8>
// CHECK-SAME: tensor<8x6xi8>
// CHECK-SAME: tensor<4x6xi32>
// CHECK-NOT: hip.quant_matmul
// CHECK-NOT: hip.matmul
// CHECK-NOT: onnx.MatMulInteger

// OFF-LABEL: func.func @main_graph
// OFF-NOT: hip.quant_matmul
// OFF: hip.matmul

// -----

// A runtime a_zero_point on signed A adds the column-sum term
// za * colsum(B), computed by a quant_matmul against a ones row. There is no
// row-sum term because b_zero_point is omitted.
module {
  func.func @main_graph(%a: tensor<4x8xi8>, %b: tensor<8x6xi8>,
                        %azp: tensor<i8>) -> tensor<4x6xi32> {
    %y = "onnx.MatMulInteger"(%a, %b, %azp) : (
        tensor<4x8xi8>, tensor<8x6xi8>, tensor<i8>) -> tensor<4x6xi32>
    return %y : tensor<4x6xi32>
  }
}

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.quant_matmul
// CHECK-SAME: tensor<4x8xi8>
// CHECK-SAME: tensor<8x6xi8>
// CHECK-SAME: tensor<4x6xi32>
// CHECK: hip.constant {{.*}}dense<1> : tensor<1x8xi8>
// CHECK: hip.quant_matmul
// CHECK-SAME: tensor<1x8xi8>
// CHECK-SAME: tensor<1x6xi32>
// CHECK: hip.mul
// CHECK: hip.sub
// CHECK-SAME: tensor<4x6xi32>
// CHECK-NOT: hip.quant_matmul
// CHECK-NOT: hip.matmul

// -----

// A constant zero point equal to its rebase offset has no term: a signed
// zero point of 0 is the same as omitting it.
module {
  func.func @main_graph(%a: tensor<4x8xi8>, %b: tensor<8x6xi8>)
      -> tensor<4x6xi32> {
    %azp = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
    %bzp = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
    %y = "onnx.MatMulInteger"(%a, %b, %azp, %bzp) : (
        tensor<4x8xi8>, tensor<8x6xi8>, tensor<i8>, tensor<i8>)
        -> tensor<4x6xi32>
    return %y : tensor<4x6xi32>
  }
}

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.quant_matmul
// CHECK-NOT: hip.quant_matmul
// CHECK-NOT: hip.sub
// CHECK-NOT: hip.matmul

// -----

// uint8 with both zero points omitted. A stays ui8 and the quant op applies
// its own 128 offset. B is rebased by 128 into i8. An omitted uint8 zero
// point is numeric 0, which is -128 after the rebase, so both correction
// terms and the za * zb * K term are required.
module {
  func.func @main_graph(%a: tensor<4x8xui8>, %b: tensor<8x6xui8>)
      -> tensor<4x6xi32> {
    %y = "onnx.MatMulInteger"(%a, %b) : (tensor<4x8xui8>, tensor<8x6xui8>)
        -> tensor<4x6xi32>
    return %y : tensor<4x6xi32>
  }
}

// CHECK-LABEL: func.func @main_graph
// The omitted zero points are materialized as 0 and rebased by 128, which is
// -128; both are known, so they become i32 constants.
// CHECK: hip.constant {{.*}}dense<-128> : tensor<i32>
// CHECK: hip.constant {{.*}}dense<-128> : tensor<i32>
// B is a function argument, so it is rebased at run time: cast to i32,
// subtract 128, cast to i8.
// CHECK: hip.cast{{.*}}tensor<8x6xui8>
// CHECK: hip.constant {{.*}}dense<128> : tensor<i32>
// CHECK: hip.sub{{.*}}tensor<8x6xi32>
// CHECK: hip.cast{{.*}}outs({{.*}} : tensor<8x6xi8>)
// CHECK: hip.quant_matmul
// CHECK-SAME: tensor<4x8xui8>, tensor<8x6xi8>
// CHECK-SAME: tensor<4x6xi32>
// colsum(B') with a ones row, then rowsum(A') with a ones column.
// CHECK: hip.quant_matmul
// CHECK-SAME: tensor<1x8xi8>, tensor<8x6xi8>
// CHECK: hip.quant_matmul
// CHECK-SAME: tensor<4x8xui8>, tensor<8x1xi8>
// CHECK-SAME: tensor<4x1xi32>
// za * zb * K, with K = 8 and both zero points known: (-128) * (-128) * 8
// as one [1, N] constant, with no runtime multiply.
// CHECK: hip.constant {{.*}}dense<131072> : tensor<1x6xi32>
// CHECK: hip.add
// CHECK-SAME: tensor<4x6xi32>
// CHECK-NOT: hip.matmul

// -----

// A constant uint8 B and constant zero points are folded. B is rebased to an
// int8 constant once, and B's column sums and za * zb * K become one [1, N]
// i32 bias, so only the product and the row sum remain. For a = 7 and
// b_zp = [9, 130, 200] (za = -121, zb = [-119, 2, 72]) and the B below
// (rebased column sums [-68, 6, 1], K = 4):
//   bias = -za * colsum + za * zb * K = [49368, -242, -34727].
module {
  func.func @main_graph(%a: tensor<2x4xui8>) -> tensor<2x3xi32> {
    %b = hip.constant {value = dense<[[3, 200, 128], [250, 0, 129], [127, 128, 255], [64, 190, 1]]> : tensor<4x3xui8>} : tensor<4x3xui8>
    %azp = hip.constant {value = dense<7> : tensor<ui8>} : tensor<ui8>
    %bzp = hip.constant {value = dense<[9, 130, 200]> : tensor<3xui8>} : tensor<3xui8>
    %y = "onnx.MatMulInteger"(%a, %b, %azp, %bzp) : (
        tensor<2x4xui8>, tensor<4x3xui8>, tensor<ui8>, tensor<3xui8>)
        -> tensor<2x3xi32>
    return %y : tensor<2x3xi32>
  }
}

// CHECK-LABEL: func.func @main_graph
// No runtime rebase of B or of the zero points.
// CHECK-NOT: hip.cast
// CHECK-NOT: hip.sub
// The zero points are i32 constants, per column for b_zero_point (-119 = 9 -
// 128), and B is the rebased int8 constant.
// CHECK: hip.constant {{.*}}dense<{{\[\[}}-119, 2, 72]]> : tensor<1x3xi32>}
// CHECK: hip.constant {{.*}}dense<{{\[\[}}-125, 72, 0], [122, -128, 1], [-1, 0, 127], [-64, 62, -127]]> : tensor<4x3xi8>}
// The row sum a * ones is the only product besides the main one.
// CHECK: hip.quant_matmul
// CHECK-SAME: tensor<2x4xui8>, tensor<4x3xi8>
// CHECK: hip.quant_matmul
// CHECK-SAME: tensor<2x4xui8>, tensor<4x1xi8>
// CHECK-NOT: hip.quant_matmul
// CHECK: hip.constant {{.*}}dense<{{\[\[}}49368, -242, -34727]]> : tensor<1x3xi32>}
// CHECK: hip.add
// CHECK-NOT: hip.quant_matmul

// -----

// A constant B with a runtime a_zero_point: B's column sums are still
// computed once, as a constant, and a product against a ones row is not
// emitted. The a_zero_point multiply stays at run time.
module {
  func.func @main_graph(%a: tensor<2x4xi8>, %azp: tensor<i8>)
      -> tensor<2x3xi32> {
    %b = hip.constant {value = dense<[[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]> : tensor<4x3xi8>} : tensor<4x3xi8>
    %y = "onnx.MatMulInteger"(%a, %b, %azp) : (
        tensor<2x4xi8>, tensor<4x3xi8>, tensor<i8>) -> tensor<2x3xi32>
    return %y : tensor<2x3xi32>
  }
}

// CHECK-LABEL: func.func @main_graph
// The column sums of B, [22, 26, 30].
// CHECK: hip.quant_matmul
// CHECK-SAME: tensor<2x4xi8>, tensor<4x3xi8>
// CHECK-NOT: hip.quant_matmul
// CHECK: hip.constant {{.*}}dense<{{\[\[}}22, 26, 30]]> : tensor<1x3xi32>}
// CHECK: hip.mul
// CHECK: hip.sub
// CHECK-NOT: hip.quant_matmul

// -----

// A batch on A folds into M, a per-column b_zero_point becomes [1, N], and
// the result is expanded back. The row-sum term is [M, 1] * [1, N].
module {
  func.func @main_graph(%a: tensor<2x4x8xi8>, %b: tensor<8x6xi8>,
                        %bzp: tensor<6xi8>) -> tensor<2x4x6xi32> {
    %none = "onnx.NoValue"() {value} : () -> none
    %y = "onnx.MatMulInteger"(%a, %b, %none, %bzp) : (
        tensor<2x4x8xi8>, tensor<8x6xi8>, none, tensor<6xi8>)
        -> tensor<2x4x6xi32>
    return %y : tensor<2x4x6xi32>
  }
}

// CHECK-LABEL: func.func @main_graph
// CHECK: tensor.collapse_shape
// CHECK-SAME: tensor<2x4x8xi8> into tensor<8x8xi8>
// CHECK: hip.quant_matmul
// CHECK-SAME: tensor<8x8xi8>
// CHECK-SAME: tensor<8x6xi32>
// CHECK: hip.quant_matmul
// CHECK-SAME: tensor<8x8xi8>
// CHECK-SAME: tensor<8x1xi8>
// CHECK-SAME: tensor<8x1xi32>
// CHECK: hip.mul
// CHECK-SAME: tensor<8x6xi32>
// CHECK: hip.sub
// CHECK: tensor.expand_shape
// CHECK-SAME: tensor<8x6xi32> into tensor<2x4x6xi32>
// CHECK-NOT: hip.matmul

// -----

// A per-row a_zero_point would need its own M-wide term, so it stays on
// the cast/sub/hip.matmul lowering.
module {
  func.func @main_graph(%a: tensor<4x8xi8>, %b: tensor<8x6xi8>,
                        %azp: tensor<4xi8>) -> tensor<4x6xi32> {
    %y = "onnx.MatMulInteger"(%a, %b, %azp) : (
        tensor<4x8xi8>, tensor<8x6xi8>, tensor<4xi8>) -> tensor<4x6xi32>
    return %y : tensor<4x6xi32>
  }
}

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.quant_matmul
// CHECK: hip.matmul

// -----

// A dynamic M stays on hip.matmul: the quant path needs static shapes.
module {
  func.func @main_graph(%a: tensor<?x8xi8>, %b: tensor<8x6xi8>)
      -> tensor<?x6xi32> {
    %y = "onnx.MatMulInteger"(%a, %b) : (tensor<?x8xi8>, tensor<8x6xi8>)
        -> tensor<?x6xi32>
    return %y : tensor<?x6xi32>
  }
}

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.quant_matmul
// CHECK: hip.matmul

// -----

// A rank-3 B stays on hip.matmul: hip.quant_matmul is rank 2.
module {
  func.func @main_graph(%a: tensor<2x4x8xi8>, %b: tensor<2x8x6xi8>)
      -> tensor<2x4x6xi32> {
    %y = "onnx.MatMulInteger"(%a, %b) : (
        tensor<2x4x8xi8>, tensor<2x8x6xi8>) -> tensor<2x4x6xi32>
    return %y : tensor<2x4x6xi32>
  }
}

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: hip.quant_matmul
// CHECK: hip.matmul

// -----

// si8 operands stay on hip.matmul: retyping them to i8 would need a
// tensor.bitcast that rocMLIR cannot bufferize.
module {
  func.func @main_graph(%a: tensor<4x8xsi8>, %b: tensor<8x6xsi8>)
      -> tensor<4x6xi32> {
    %y = "onnx.MatMulInteger"(%a, %b) : (tensor<4x8xsi8>, tensor<8x6xsi8>)
        -> tensor<4x6xi32>
    return %y : tensor<4x6xi32>
  }
}

// CHECK-LABEL: func.func @main_graph
// CHECK-NOT: tensor.bitcast
// CHECK-NOT: hip.quant_matmul
// CHECK: hip.matmul

// -----

// Outside @main_graph's entry block hip.quant_matmul has no lowering, so a
// MatMulInteger in any other function stays on hip.matmul.
module {
  func.func @main_graph(%x: tensor<1x4xui8>) -> tensor<1x4xui8> {
    return %x : tensor<1x4xui8>
  }
  func.func @not_main(%a: tensor<4x8xi8>, %b: tensor<8x6xi8>)
      -> tensor<4x6xi32> {
    %y = "onnx.MatMulInteger"(%a, %b) : (tensor<4x8xi8>, tensor<8x6xi8>)
        -> tensor<4x6xi32>
    return %y : tensor<4x6xi32>
  }
}

// CHECK-LABEL: func.func @not_main
// CHECK-NOT: hip.quant_matmul
// CHECK: hip.matmul
// -----

// N past the folding limit keeps the zero-point terms at run time: B is
// 1 x (2^26 + 1), so neither the column sums nor the za * zb * K bias is
// built as an N-element constant, even though both zero points are constant.
module {
  func.func @main_graph(%a: tensor<1x1xi8>) -> tensor<1x67108865xi32> {
    %b = hip.constant {value = dense<1> : tensor<1x67108865xi8>} : tensor<1x67108865xi8>
    %azp = hip.constant {value = dense<2> : tensor<i8>} : tensor<i8>
    %bzp = hip.constant {value = dense<3> : tensor<i8>} : tensor<i8>
    %y = "onnx.MatMulInteger"(%a, %b, %azp, %bzp) : (
        tensor<1x1xi8>, tensor<1x67108865xi8>, tensor<i8>, tensor<i8>)
        -> tensor<1x67108865xi32>
    return %y : tensor<1x67108865xi32>
  }
}

// CHECK-LABEL: func.func @main_graph
// CHECK: hip.quant_matmul
// CHECK: hip.quant_matmul
// CHECK: hip.quant_matmul
// CHECK-NOT: hip.constant {{.*}}tensor<1x67108865xi32>}
// CHECK: hip.add

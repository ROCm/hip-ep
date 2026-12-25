// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --convert-hip-to-llvm %s | FileCheck %s

// ----- Rank-2 broadcast B [K, N] ---------------------------------------------
// b_batch_stride MUST be a constant 0 (no leading dims to multiply).
// `CHECK-NOT` between the label and the call asserts the compile-time
// constant path was taken (no runtime `llvm.icmp` / `llvm.select` over a
// leading-dim product).

module {
  func.func @test_matmul_rank2_b(%ctx: !hip.context,
                                  %A: memref<1x128x4096xf16, 1>,
                                  %B: memref<4096x1024xf16, 1>,
                                  %output: memref<1x128x1024xf16, 1>) {
    hip.matmul(%ctx)
        ins(%A, %B : memref<1x128x4096xf16, 1>, memref<4096x1024xf16, 1>)
        outs(%output : memref<1x128x1024xf16, 1>)
    return
  }
}

// CHECK-LABEL: llvm.func @test_matmul_rank2_b
// CHECK-NOT: llvm.icmp
// CHECK-NOT: llvm.select
// CHECK: llvm.call @wrap_hipblasLtMatmul({{.*}}) : (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i32
// Verify 11 parameters:
// - 4 pointers: state, A, B, output
// - 6 i64: M=128, N=1024, K=4096, batch_count=1, data_type=1 (HALF),
//   b_batch_stride=0
//   (B is rank-2 [K, N] = broadcast weight → stride = 0, compile-time const)
// - 1 i32: op_state_slot (-1 here — --assign-op-state-slots not run in this RUN)

// ----- Rank-3 leading-one B [1, K, N] ----------------------------------------
// Leading dim is statically 1: still ONE [K, N] matrix in the buffer, so
// b_batch_stride must be 0 (NOT K*N). The compiler folds this at compile
// time when all leading dims are static — verified via CHECK-NOT for icmp /
// select. Encoding this case as "rank > 2 ⇒ per-batch" (the prior `b_batched`
// bool rule) caused hipBLASLt to step K*N elements past the end of the
// weight buffer on batch > 0 and feed garbage into the GEMM.

module {
  func.func @test_matmul_rank3_leading_one_b(%ctx: !hip.context,
                                              %A: memref<2x128x4096xf16, 1>,
                                              %B: memref<1x4096x1024xf16, 1>,
                                              %output: memref<2x128x1024xf16, 1>) {
    hip.matmul(%ctx)
        ins(%A, %B : memref<2x128x4096xf16, 1>, memref<1x4096x1024xf16, 1>)
        outs(%output : memref<2x128x1024xf16, 1>)
    return
  }
}

// CHECK-LABEL: llvm.func @test_matmul_rank3_leading_one_b
// CHECK-NOT: llvm.icmp
// CHECK-NOT: llvm.select
// CHECK: llvm.call @wrap_hipblasLtMatmul({{.*}}) : (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i32

// ----- transB=1 (fused Q @ K^T) ----------------------------------------------
module {
  func.func @test_matmul_trans_b(%ctx: !hip.context,
                                  %A: memref<2x3x8x16xf16, 1>,
                                  %B: memref<2x3x8x16xf16, 1>,
                                  %output: memref<2x3x8x8xf16, 1>) {
    hip.matmul(%ctx)
        ins(%A, %B : memref<2x3x8x16xf16, 1>, memref<2x3x8x16xf16, 1>)
        outs(%output : memref<2x3x8x8xf16, 1>)
        {transB = 1 : i64}
    return
  }
}

// CHECK-LABEL: llvm.func @test_matmul_trans_b
// CHECK: llvm.mlir.constant(1 : i64)
// CHECK: llvm.call @wrap_hipblasLtMatmul({{.*}}) : (!llvm.ptr, i32, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64) -> i32

// ----- i32 matmul, rank-2 B --------------------------------------------------
// batchCount comes from A. B holds one matrix, so b_batch_stride is the
// compile-time constant 0 rather than K*N.

module {
  func.func @test_matmul_i32_rank2_b(%ctx: !hip.context,
                                     %A: memref<2x1x2xi32, 1>,
                                     %B: memref<2x1xi32, 1>,
                                     %output: memref<2x1x1xi32, 1>) {
    hip.matmul(%ctx)
        ins(%A, %B : memref<2x1x2xi32, 1>, memref<2x1xi32, 1>)
        outs(%output : memref<2x1x1xi32, 1>)
    return
  }
}

// CHECK-LABEL: llvm.func @test_matmul_i32_rank2_b
// CHECK-NOT: llvm.icmp
// CHECK-NOT: llvm.select
// CHECK: %[[STRIDE:.*]] = llvm.mlir.constant(0 : i64) : i64
// CHECK: llvm.call @wrap_matmul_i32(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %[[STRIDE]]) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64) -> i32

// The uniform flat call carries HIPDNN_EP_DATATYPE_BFLOAT16 (2); the
// broadcast and typed entries below carry the dense GEMM element kind (-2).
// CHECK-LABEL: llvm.func @matmul_bf16
// CHECK: llvm.mlir.constant(2 : i64)
// CHECK: llvm.call @wrap_hipblasLtMatmul
func.func @matmul_bf16(%ctx: !hip.context, %a: memref<19x37xbf16, 1>, %b: memref<37x21xbf16, 1>, %y: memref<19x21xbf16, 1>) {
  hip.matmul(%ctx) ins(%a, %b : memref<19x37xbf16, 1>, memref<37x21xbf16, 1>) outs(%y : memref<19x21xbf16, 1>)
  return
}
// CHECK-LABEL: llvm.func @matmul_partial_broadcast
// CHECK: llvm.alloca
// CHECK: llvm.store
// CHECK: llvm.call @wrap_matmul_broadcast
func.func @matmul_partial_broadcast(%ctx: !hip.context, %a: memref<2x3x19x37xf16, 1>, %b: memref<1x3x37x21xf16, 1>, %y: memref<2x3x19x21xf16, 1>) {
  hip.matmul(%ctx) ins(%a, %b : memref<2x3x19x37xf16, 1>, memref<1x3x37x21xf16, 1>) outs(%y : memref<2x3x19x21xf16, 1>)
  return
}
// CHECK-LABEL: llvm.func @matmul_cross_broadcast
// CHECK: llvm.alloca
// CHECK: llvm.store
// CHECK: llvm.call @wrap_matmul_broadcast
func.func @matmul_cross_broadcast(%ctx: !hip.context, %a: memref<2x1x19x37xf16, 1>, %b: memref<1x3x37x21xf16, 1>, %y: memref<2x3x19x21xf16, 1>) {
  hip.matmul(%ctx) ins(%a, %b : memref<2x1x19x37xf16, 1>, memref<1x3x37x21xf16, 1>) outs(%y : memref<2x3x19x21xf16, 1>)
  return
}
// CHECK-LABEL: llvm.func @matmul_unbatched_a
// CHECK: llvm.alloca
// CHECK: llvm.store
// CHECK: llvm.call @wrap_matmul_broadcast
func.func @matmul_unbatched_a(%ctx: !hip.context, %a: memref<19x37xf16, 1>, %b: memref<3x37x21xf16, 1>, %y: memref<3x19x21xf16, 1>) {
  hip.matmul(%ctx) ins(%a, %b : memref<19x37xf16, 1>, memref<3x37x21xf16, 1>) outs(%y : memref<3x19x21xf16, 1>)
  return
}

// CHECK-LABEL: llvm.func @matmul_vector_a_bf16
// CHECK: llvm.mlir.constant(-2 : i64)
// CHECK: llvm.call @wrap_matmul_broadcast
func.func @matmul_vector_a_bf16(%ctx: !hip.context, %a: memref<37xbf16, 1>, %b: memref<3x37x21xbf16, 1>, %y: memref<3x21xbf16, 1>) {
  hip.matmul(%ctx) ins(%a, %b : memref<37xbf16, 1>, memref<3x37x21xbf16, 1>) outs(%y : memref<3x21xbf16, 1>)
  return
}

// CHECK-LABEL: llvm.func @matmul_vector_b
// CHECK: llvm.call @wrap_hipblasLtMatmul
func.func @matmul_vector_b(%ctx: !hip.context, %a: memref<2x19x37xf32, 1>, %b: memref<37xf32, 1>, %y: memref<2x19xf32, 1>) {
  hip.matmul(%ctx) ins(%a, %b : memref<2x19x37xf32, 1>, memref<37xf32, 1>) outs(%y : memref<2x19xf32, 1>)
  return
}

// ----- bf16 -------------------------------------------------------------------
// bf16 and f16 are both 2 bytes, so the call must carry the element type
// HIPDNN_EP_DATATYPE_BFLOAT16 (2), not a byte size. The CHECK-NEXT chain pins
// the constant to the data_type slot (4th argument from the end).

module {
  func.func @test_matmul_bf16(%ctx: !hip.context,
                               %A: memref<1x128x4096xbf16, 1>,
                               %B: memref<4096x1024xbf16, 1>,
                               %output: memref<1x128x1024xbf16, 1>) {
    hip.matmul(%ctx)
        ins(%A, %B : memref<1x128x4096xbf16, 1>, memref<4096x1024xbf16, 1>)
        outs(%output : memref<1x128x1024xbf16, 1>)
    return
  }
}

// CHECK-LABEL: llvm.func @test_matmul_bf16
// CHECK: %[[DT:.*]] = llvm.mlir.constant(2 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(-1 : i32) : i32
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.mlir.constant(0 : i64) : i64
// CHECK-NEXT: llvm.call @wrap_hipblasLtMatmul({{.*}}, %[[DT]], %{{[0-9]+}}, %{{[0-9]+}}, %{{[0-9]+}}) :

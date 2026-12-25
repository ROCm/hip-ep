// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: hip-mlir-opt --hip-to-llvm-pipeline %s | FileCheck %s

// Verify that >256 checked calls separated by non-escaping fixed-size metadata
// allocas (e.g. QdqLowering shape slots) outline cleanly into bounded chunks
// without hoisting allocas ahead of earlier status checks.
// CHECK-LABEL: llvm.func private @main_graph_internal__status_chunk_0(
// CHECK-SAME: no_inline
// CHECK: llvm.call @wrap_meta
// CHECK: llvm.cond_br
// CHECK: llvm.alloca
// CHECK-LABEL: llvm.func private @main_graph_internal__status_chunk_1(
// CHECK-SAME: no_inline
// CHECK-LABEL: llvm.func private @main_graph_internal(
// CHECK: llvm.call @main_graph_internal__status_chunk_0
// CHECK: llvm.call @main_graph_internal__status_chunk_1
module attributes {hipdnn.input_count = 0 : i64, hipdnn.input_shapes = [],
                   hipdnn.output_count = 0 : i64, hipdnn.output_shapes = []} {
  llvm.func @wrap_meta(!llvm.ptr, !llvm.ptr) -> i32
  llvm.func @main_graph(%state: !llvm.ptr) -> i32 {
    %c4 = llvm.mlir.constant(4 : i64) : i64
    %dim = llvm.mlir.constant(64 : i64) : i64
    %sh0 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh0 : i64, !llvm.ptr
    %r0 = llvm.call @wrap_meta(%state, %sh0) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh1 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh1 : i64, !llvm.ptr
    %r1 = llvm.call @wrap_meta(%state, %sh1) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh2 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh2 : i64, !llvm.ptr
    %r2 = llvm.call @wrap_meta(%state, %sh2) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh3 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh3 : i64, !llvm.ptr
    %r3 = llvm.call @wrap_meta(%state, %sh3) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh4 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh4 : i64, !llvm.ptr
    %r4 = llvm.call @wrap_meta(%state, %sh4) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh5 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh5 : i64, !llvm.ptr
    %r5 = llvm.call @wrap_meta(%state, %sh5) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh6 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh6 : i64, !llvm.ptr
    %r6 = llvm.call @wrap_meta(%state, %sh6) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh7 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh7 : i64, !llvm.ptr
    %r7 = llvm.call @wrap_meta(%state, %sh7) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh8 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh8 : i64, !llvm.ptr
    %r8 = llvm.call @wrap_meta(%state, %sh8) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh9 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh9 : i64, !llvm.ptr
    %r9 = llvm.call @wrap_meta(%state, %sh9) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh10 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh10 : i64, !llvm.ptr
    %r10 = llvm.call @wrap_meta(%state, %sh10) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh11 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh11 : i64, !llvm.ptr
    %r11 = llvm.call @wrap_meta(%state, %sh11) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh12 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh12 : i64, !llvm.ptr
    %r12 = llvm.call @wrap_meta(%state, %sh12) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh13 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh13 : i64, !llvm.ptr
    %r13 = llvm.call @wrap_meta(%state, %sh13) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh14 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh14 : i64, !llvm.ptr
    %r14 = llvm.call @wrap_meta(%state, %sh14) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh15 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh15 : i64, !llvm.ptr
    %r15 = llvm.call @wrap_meta(%state, %sh15) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh16 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh16 : i64, !llvm.ptr
    %r16 = llvm.call @wrap_meta(%state, %sh16) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh17 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh17 : i64, !llvm.ptr
    %r17 = llvm.call @wrap_meta(%state, %sh17) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh18 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh18 : i64, !llvm.ptr
    %r18 = llvm.call @wrap_meta(%state, %sh18) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh19 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh19 : i64, !llvm.ptr
    %r19 = llvm.call @wrap_meta(%state, %sh19) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh20 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh20 : i64, !llvm.ptr
    %r20 = llvm.call @wrap_meta(%state, %sh20) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh21 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh21 : i64, !llvm.ptr
    %r21 = llvm.call @wrap_meta(%state, %sh21) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh22 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh22 : i64, !llvm.ptr
    %r22 = llvm.call @wrap_meta(%state, %sh22) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh23 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh23 : i64, !llvm.ptr
    %r23 = llvm.call @wrap_meta(%state, %sh23) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh24 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh24 : i64, !llvm.ptr
    %r24 = llvm.call @wrap_meta(%state, %sh24) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh25 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh25 : i64, !llvm.ptr
    %r25 = llvm.call @wrap_meta(%state, %sh25) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh26 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh26 : i64, !llvm.ptr
    %r26 = llvm.call @wrap_meta(%state, %sh26) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh27 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh27 : i64, !llvm.ptr
    %r27 = llvm.call @wrap_meta(%state, %sh27) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh28 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh28 : i64, !llvm.ptr
    %r28 = llvm.call @wrap_meta(%state, %sh28) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh29 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh29 : i64, !llvm.ptr
    %r29 = llvm.call @wrap_meta(%state, %sh29) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh30 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh30 : i64, !llvm.ptr
    %r30 = llvm.call @wrap_meta(%state, %sh30) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh31 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh31 : i64, !llvm.ptr
    %r31 = llvm.call @wrap_meta(%state, %sh31) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh32 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh32 : i64, !llvm.ptr
    %r32 = llvm.call @wrap_meta(%state, %sh32) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh33 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh33 : i64, !llvm.ptr
    %r33 = llvm.call @wrap_meta(%state, %sh33) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh34 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh34 : i64, !llvm.ptr
    %r34 = llvm.call @wrap_meta(%state, %sh34) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh35 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh35 : i64, !llvm.ptr
    %r35 = llvm.call @wrap_meta(%state, %sh35) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh36 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh36 : i64, !llvm.ptr
    %r36 = llvm.call @wrap_meta(%state, %sh36) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh37 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh37 : i64, !llvm.ptr
    %r37 = llvm.call @wrap_meta(%state, %sh37) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh38 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh38 : i64, !llvm.ptr
    %r38 = llvm.call @wrap_meta(%state, %sh38) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh39 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh39 : i64, !llvm.ptr
    %r39 = llvm.call @wrap_meta(%state, %sh39) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh40 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh40 : i64, !llvm.ptr
    %r40 = llvm.call @wrap_meta(%state, %sh40) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh41 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh41 : i64, !llvm.ptr
    %r41 = llvm.call @wrap_meta(%state, %sh41) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh42 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh42 : i64, !llvm.ptr
    %r42 = llvm.call @wrap_meta(%state, %sh42) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh43 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh43 : i64, !llvm.ptr
    %r43 = llvm.call @wrap_meta(%state, %sh43) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh44 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh44 : i64, !llvm.ptr
    %r44 = llvm.call @wrap_meta(%state, %sh44) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh45 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh45 : i64, !llvm.ptr
    %r45 = llvm.call @wrap_meta(%state, %sh45) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh46 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh46 : i64, !llvm.ptr
    %r46 = llvm.call @wrap_meta(%state, %sh46) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh47 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh47 : i64, !llvm.ptr
    %r47 = llvm.call @wrap_meta(%state, %sh47) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh48 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh48 : i64, !llvm.ptr
    %r48 = llvm.call @wrap_meta(%state, %sh48) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh49 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh49 : i64, !llvm.ptr
    %r49 = llvm.call @wrap_meta(%state, %sh49) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh50 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh50 : i64, !llvm.ptr
    %r50 = llvm.call @wrap_meta(%state, %sh50) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh51 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh51 : i64, !llvm.ptr
    %r51 = llvm.call @wrap_meta(%state, %sh51) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh52 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh52 : i64, !llvm.ptr
    %r52 = llvm.call @wrap_meta(%state, %sh52) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh53 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh53 : i64, !llvm.ptr
    %r53 = llvm.call @wrap_meta(%state, %sh53) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh54 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh54 : i64, !llvm.ptr
    %r54 = llvm.call @wrap_meta(%state, %sh54) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh55 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh55 : i64, !llvm.ptr
    %r55 = llvm.call @wrap_meta(%state, %sh55) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh56 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh56 : i64, !llvm.ptr
    %r56 = llvm.call @wrap_meta(%state, %sh56) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh57 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh57 : i64, !llvm.ptr
    %r57 = llvm.call @wrap_meta(%state, %sh57) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh58 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh58 : i64, !llvm.ptr
    %r58 = llvm.call @wrap_meta(%state, %sh58) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh59 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh59 : i64, !llvm.ptr
    %r59 = llvm.call @wrap_meta(%state, %sh59) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh60 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh60 : i64, !llvm.ptr
    %r60 = llvm.call @wrap_meta(%state, %sh60) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh61 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh61 : i64, !llvm.ptr
    %r61 = llvm.call @wrap_meta(%state, %sh61) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh62 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh62 : i64, !llvm.ptr
    %r62 = llvm.call @wrap_meta(%state, %sh62) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh63 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh63 : i64, !llvm.ptr
    %r63 = llvm.call @wrap_meta(%state, %sh63) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh64 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh64 : i64, !llvm.ptr
    %r64 = llvm.call @wrap_meta(%state, %sh64) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh65 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh65 : i64, !llvm.ptr
    %r65 = llvm.call @wrap_meta(%state, %sh65) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh66 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh66 : i64, !llvm.ptr
    %r66 = llvm.call @wrap_meta(%state, %sh66) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh67 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh67 : i64, !llvm.ptr
    %r67 = llvm.call @wrap_meta(%state, %sh67) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh68 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh68 : i64, !llvm.ptr
    %r68 = llvm.call @wrap_meta(%state, %sh68) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh69 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh69 : i64, !llvm.ptr
    %r69 = llvm.call @wrap_meta(%state, %sh69) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh70 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh70 : i64, !llvm.ptr
    %r70 = llvm.call @wrap_meta(%state, %sh70) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh71 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh71 : i64, !llvm.ptr
    %r71 = llvm.call @wrap_meta(%state, %sh71) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh72 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh72 : i64, !llvm.ptr
    %r72 = llvm.call @wrap_meta(%state, %sh72) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh73 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh73 : i64, !llvm.ptr
    %r73 = llvm.call @wrap_meta(%state, %sh73) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh74 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh74 : i64, !llvm.ptr
    %r74 = llvm.call @wrap_meta(%state, %sh74) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh75 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh75 : i64, !llvm.ptr
    %r75 = llvm.call @wrap_meta(%state, %sh75) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh76 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh76 : i64, !llvm.ptr
    %r76 = llvm.call @wrap_meta(%state, %sh76) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh77 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh77 : i64, !llvm.ptr
    %r77 = llvm.call @wrap_meta(%state, %sh77) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh78 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh78 : i64, !llvm.ptr
    %r78 = llvm.call @wrap_meta(%state, %sh78) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh79 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh79 : i64, !llvm.ptr
    %r79 = llvm.call @wrap_meta(%state, %sh79) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh80 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh80 : i64, !llvm.ptr
    %r80 = llvm.call @wrap_meta(%state, %sh80) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh81 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh81 : i64, !llvm.ptr
    %r81 = llvm.call @wrap_meta(%state, %sh81) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh82 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh82 : i64, !llvm.ptr
    %r82 = llvm.call @wrap_meta(%state, %sh82) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh83 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh83 : i64, !llvm.ptr
    %r83 = llvm.call @wrap_meta(%state, %sh83) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh84 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh84 : i64, !llvm.ptr
    %r84 = llvm.call @wrap_meta(%state, %sh84) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh85 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh85 : i64, !llvm.ptr
    %r85 = llvm.call @wrap_meta(%state, %sh85) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh86 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh86 : i64, !llvm.ptr
    %r86 = llvm.call @wrap_meta(%state, %sh86) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh87 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh87 : i64, !llvm.ptr
    %r87 = llvm.call @wrap_meta(%state, %sh87) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh88 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh88 : i64, !llvm.ptr
    %r88 = llvm.call @wrap_meta(%state, %sh88) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh89 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh89 : i64, !llvm.ptr
    %r89 = llvm.call @wrap_meta(%state, %sh89) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh90 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh90 : i64, !llvm.ptr
    %r90 = llvm.call @wrap_meta(%state, %sh90) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh91 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh91 : i64, !llvm.ptr
    %r91 = llvm.call @wrap_meta(%state, %sh91) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh92 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh92 : i64, !llvm.ptr
    %r92 = llvm.call @wrap_meta(%state, %sh92) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh93 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh93 : i64, !llvm.ptr
    %r93 = llvm.call @wrap_meta(%state, %sh93) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh94 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh94 : i64, !llvm.ptr
    %r94 = llvm.call @wrap_meta(%state, %sh94) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh95 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh95 : i64, !llvm.ptr
    %r95 = llvm.call @wrap_meta(%state, %sh95) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh96 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh96 : i64, !llvm.ptr
    %r96 = llvm.call @wrap_meta(%state, %sh96) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh97 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh97 : i64, !llvm.ptr
    %r97 = llvm.call @wrap_meta(%state, %sh97) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh98 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh98 : i64, !llvm.ptr
    %r98 = llvm.call @wrap_meta(%state, %sh98) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh99 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh99 : i64, !llvm.ptr
    %r99 = llvm.call @wrap_meta(%state, %sh99) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh100 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh100 : i64, !llvm.ptr
    %r100 = llvm.call @wrap_meta(%state, %sh100) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh101 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh101 : i64, !llvm.ptr
    %r101 = llvm.call @wrap_meta(%state, %sh101) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh102 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh102 : i64, !llvm.ptr
    %r102 = llvm.call @wrap_meta(%state, %sh102) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh103 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh103 : i64, !llvm.ptr
    %r103 = llvm.call @wrap_meta(%state, %sh103) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh104 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh104 : i64, !llvm.ptr
    %r104 = llvm.call @wrap_meta(%state, %sh104) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh105 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh105 : i64, !llvm.ptr
    %r105 = llvm.call @wrap_meta(%state, %sh105) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh106 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh106 : i64, !llvm.ptr
    %r106 = llvm.call @wrap_meta(%state, %sh106) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh107 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh107 : i64, !llvm.ptr
    %r107 = llvm.call @wrap_meta(%state, %sh107) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh108 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh108 : i64, !llvm.ptr
    %r108 = llvm.call @wrap_meta(%state, %sh108) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh109 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh109 : i64, !llvm.ptr
    %r109 = llvm.call @wrap_meta(%state, %sh109) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh110 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh110 : i64, !llvm.ptr
    %r110 = llvm.call @wrap_meta(%state, %sh110) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh111 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh111 : i64, !llvm.ptr
    %r111 = llvm.call @wrap_meta(%state, %sh111) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh112 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh112 : i64, !llvm.ptr
    %r112 = llvm.call @wrap_meta(%state, %sh112) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh113 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh113 : i64, !llvm.ptr
    %r113 = llvm.call @wrap_meta(%state, %sh113) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh114 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh114 : i64, !llvm.ptr
    %r114 = llvm.call @wrap_meta(%state, %sh114) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh115 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh115 : i64, !llvm.ptr
    %r115 = llvm.call @wrap_meta(%state, %sh115) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh116 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh116 : i64, !llvm.ptr
    %r116 = llvm.call @wrap_meta(%state, %sh116) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh117 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh117 : i64, !llvm.ptr
    %r117 = llvm.call @wrap_meta(%state, %sh117) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh118 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh118 : i64, !llvm.ptr
    %r118 = llvm.call @wrap_meta(%state, %sh118) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh119 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh119 : i64, !llvm.ptr
    %r119 = llvm.call @wrap_meta(%state, %sh119) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh120 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh120 : i64, !llvm.ptr
    %r120 = llvm.call @wrap_meta(%state, %sh120) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh121 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh121 : i64, !llvm.ptr
    %r121 = llvm.call @wrap_meta(%state, %sh121) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh122 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh122 : i64, !llvm.ptr
    %r122 = llvm.call @wrap_meta(%state, %sh122) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh123 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh123 : i64, !llvm.ptr
    %r123 = llvm.call @wrap_meta(%state, %sh123) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh124 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh124 : i64, !llvm.ptr
    %r124 = llvm.call @wrap_meta(%state, %sh124) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh125 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh125 : i64, !llvm.ptr
    %r125 = llvm.call @wrap_meta(%state, %sh125) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh126 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh126 : i64, !llvm.ptr
    %r126 = llvm.call @wrap_meta(%state, %sh126) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh127 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh127 : i64, !llvm.ptr
    %r127 = llvm.call @wrap_meta(%state, %sh127) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh128 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh128 : i64, !llvm.ptr
    %r128 = llvm.call @wrap_meta(%state, %sh128) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh129 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh129 : i64, !llvm.ptr
    %r129 = llvm.call @wrap_meta(%state, %sh129) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh130 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh130 : i64, !llvm.ptr
    %r130 = llvm.call @wrap_meta(%state, %sh130) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh131 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh131 : i64, !llvm.ptr
    %r131 = llvm.call @wrap_meta(%state, %sh131) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh132 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh132 : i64, !llvm.ptr
    %r132 = llvm.call @wrap_meta(%state, %sh132) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh133 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh133 : i64, !llvm.ptr
    %r133 = llvm.call @wrap_meta(%state, %sh133) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh134 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh134 : i64, !llvm.ptr
    %r134 = llvm.call @wrap_meta(%state, %sh134) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh135 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh135 : i64, !llvm.ptr
    %r135 = llvm.call @wrap_meta(%state, %sh135) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh136 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh136 : i64, !llvm.ptr
    %r136 = llvm.call @wrap_meta(%state, %sh136) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh137 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh137 : i64, !llvm.ptr
    %r137 = llvm.call @wrap_meta(%state, %sh137) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh138 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh138 : i64, !llvm.ptr
    %r138 = llvm.call @wrap_meta(%state, %sh138) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh139 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh139 : i64, !llvm.ptr
    %r139 = llvm.call @wrap_meta(%state, %sh139) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh140 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh140 : i64, !llvm.ptr
    %r140 = llvm.call @wrap_meta(%state, %sh140) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh141 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh141 : i64, !llvm.ptr
    %r141 = llvm.call @wrap_meta(%state, %sh141) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh142 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh142 : i64, !llvm.ptr
    %r142 = llvm.call @wrap_meta(%state, %sh142) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh143 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh143 : i64, !llvm.ptr
    %r143 = llvm.call @wrap_meta(%state, %sh143) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh144 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh144 : i64, !llvm.ptr
    %r144 = llvm.call @wrap_meta(%state, %sh144) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh145 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh145 : i64, !llvm.ptr
    %r145 = llvm.call @wrap_meta(%state, %sh145) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh146 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh146 : i64, !llvm.ptr
    %r146 = llvm.call @wrap_meta(%state, %sh146) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh147 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh147 : i64, !llvm.ptr
    %r147 = llvm.call @wrap_meta(%state, %sh147) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh148 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh148 : i64, !llvm.ptr
    %r148 = llvm.call @wrap_meta(%state, %sh148) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh149 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh149 : i64, !llvm.ptr
    %r149 = llvm.call @wrap_meta(%state, %sh149) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh150 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh150 : i64, !llvm.ptr
    %r150 = llvm.call @wrap_meta(%state, %sh150) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh151 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh151 : i64, !llvm.ptr
    %r151 = llvm.call @wrap_meta(%state, %sh151) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh152 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh152 : i64, !llvm.ptr
    %r152 = llvm.call @wrap_meta(%state, %sh152) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh153 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh153 : i64, !llvm.ptr
    %r153 = llvm.call @wrap_meta(%state, %sh153) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh154 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh154 : i64, !llvm.ptr
    %r154 = llvm.call @wrap_meta(%state, %sh154) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh155 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh155 : i64, !llvm.ptr
    %r155 = llvm.call @wrap_meta(%state, %sh155) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh156 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh156 : i64, !llvm.ptr
    %r156 = llvm.call @wrap_meta(%state, %sh156) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh157 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh157 : i64, !llvm.ptr
    %r157 = llvm.call @wrap_meta(%state, %sh157) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh158 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh158 : i64, !llvm.ptr
    %r158 = llvm.call @wrap_meta(%state, %sh158) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh159 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh159 : i64, !llvm.ptr
    %r159 = llvm.call @wrap_meta(%state, %sh159) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh160 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh160 : i64, !llvm.ptr
    %r160 = llvm.call @wrap_meta(%state, %sh160) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh161 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh161 : i64, !llvm.ptr
    %r161 = llvm.call @wrap_meta(%state, %sh161) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh162 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh162 : i64, !llvm.ptr
    %r162 = llvm.call @wrap_meta(%state, %sh162) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh163 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh163 : i64, !llvm.ptr
    %r163 = llvm.call @wrap_meta(%state, %sh163) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh164 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh164 : i64, !llvm.ptr
    %r164 = llvm.call @wrap_meta(%state, %sh164) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh165 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh165 : i64, !llvm.ptr
    %r165 = llvm.call @wrap_meta(%state, %sh165) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh166 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh166 : i64, !llvm.ptr
    %r166 = llvm.call @wrap_meta(%state, %sh166) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh167 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh167 : i64, !llvm.ptr
    %r167 = llvm.call @wrap_meta(%state, %sh167) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh168 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh168 : i64, !llvm.ptr
    %r168 = llvm.call @wrap_meta(%state, %sh168) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh169 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh169 : i64, !llvm.ptr
    %r169 = llvm.call @wrap_meta(%state, %sh169) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh170 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh170 : i64, !llvm.ptr
    %r170 = llvm.call @wrap_meta(%state, %sh170) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh171 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh171 : i64, !llvm.ptr
    %r171 = llvm.call @wrap_meta(%state, %sh171) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh172 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh172 : i64, !llvm.ptr
    %r172 = llvm.call @wrap_meta(%state, %sh172) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh173 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh173 : i64, !llvm.ptr
    %r173 = llvm.call @wrap_meta(%state, %sh173) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh174 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh174 : i64, !llvm.ptr
    %r174 = llvm.call @wrap_meta(%state, %sh174) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh175 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh175 : i64, !llvm.ptr
    %r175 = llvm.call @wrap_meta(%state, %sh175) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh176 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh176 : i64, !llvm.ptr
    %r176 = llvm.call @wrap_meta(%state, %sh176) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh177 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh177 : i64, !llvm.ptr
    %r177 = llvm.call @wrap_meta(%state, %sh177) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh178 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh178 : i64, !llvm.ptr
    %r178 = llvm.call @wrap_meta(%state, %sh178) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh179 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh179 : i64, !llvm.ptr
    %r179 = llvm.call @wrap_meta(%state, %sh179) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh180 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh180 : i64, !llvm.ptr
    %r180 = llvm.call @wrap_meta(%state, %sh180) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh181 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh181 : i64, !llvm.ptr
    %r181 = llvm.call @wrap_meta(%state, %sh181) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh182 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh182 : i64, !llvm.ptr
    %r182 = llvm.call @wrap_meta(%state, %sh182) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh183 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh183 : i64, !llvm.ptr
    %r183 = llvm.call @wrap_meta(%state, %sh183) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh184 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh184 : i64, !llvm.ptr
    %r184 = llvm.call @wrap_meta(%state, %sh184) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh185 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh185 : i64, !llvm.ptr
    %r185 = llvm.call @wrap_meta(%state, %sh185) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh186 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh186 : i64, !llvm.ptr
    %r186 = llvm.call @wrap_meta(%state, %sh186) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh187 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh187 : i64, !llvm.ptr
    %r187 = llvm.call @wrap_meta(%state, %sh187) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh188 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh188 : i64, !llvm.ptr
    %r188 = llvm.call @wrap_meta(%state, %sh188) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh189 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh189 : i64, !llvm.ptr
    %r189 = llvm.call @wrap_meta(%state, %sh189) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh190 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh190 : i64, !llvm.ptr
    %r190 = llvm.call @wrap_meta(%state, %sh190) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh191 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh191 : i64, !llvm.ptr
    %r191 = llvm.call @wrap_meta(%state, %sh191) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh192 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh192 : i64, !llvm.ptr
    %r192 = llvm.call @wrap_meta(%state, %sh192) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh193 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh193 : i64, !llvm.ptr
    %r193 = llvm.call @wrap_meta(%state, %sh193) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh194 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh194 : i64, !llvm.ptr
    %r194 = llvm.call @wrap_meta(%state, %sh194) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh195 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh195 : i64, !llvm.ptr
    %r195 = llvm.call @wrap_meta(%state, %sh195) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh196 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh196 : i64, !llvm.ptr
    %r196 = llvm.call @wrap_meta(%state, %sh196) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh197 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh197 : i64, !llvm.ptr
    %r197 = llvm.call @wrap_meta(%state, %sh197) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh198 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh198 : i64, !llvm.ptr
    %r198 = llvm.call @wrap_meta(%state, %sh198) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh199 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh199 : i64, !llvm.ptr
    %r199 = llvm.call @wrap_meta(%state, %sh199) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh200 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh200 : i64, !llvm.ptr
    %r200 = llvm.call @wrap_meta(%state, %sh200) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh201 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh201 : i64, !llvm.ptr
    %r201 = llvm.call @wrap_meta(%state, %sh201) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh202 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh202 : i64, !llvm.ptr
    %r202 = llvm.call @wrap_meta(%state, %sh202) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh203 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh203 : i64, !llvm.ptr
    %r203 = llvm.call @wrap_meta(%state, %sh203) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh204 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh204 : i64, !llvm.ptr
    %r204 = llvm.call @wrap_meta(%state, %sh204) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh205 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh205 : i64, !llvm.ptr
    %r205 = llvm.call @wrap_meta(%state, %sh205) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh206 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh206 : i64, !llvm.ptr
    %r206 = llvm.call @wrap_meta(%state, %sh206) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh207 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh207 : i64, !llvm.ptr
    %r207 = llvm.call @wrap_meta(%state, %sh207) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh208 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh208 : i64, !llvm.ptr
    %r208 = llvm.call @wrap_meta(%state, %sh208) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh209 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh209 : i64, !llvm.ptr
    %r209 = llvm.call @wrap_meta(%state, %sh209) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh210 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh210 : i64, !llvm.ptr
    %r210 = llvm.call @wrap_meta(%state, %sh210) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh211 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh211 : i64, !llvm.ptr
    %r211 = llvm.call @wrap_meta(%state, %sh211) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh212 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh212 : i64, !llvm.ptr
    %r212 = llvm.call @wrap_meta(%state, %sh212) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh213 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh213 : i64, !llvm.ptr
    %r213 = llvm.call @wrap_meta(%state, %sh213) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh214 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh214 : i64, !llvm.ptr
    %r214 = llvm.call @wrap_meta(%state, %sh214) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh215 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh215 : i64, !llvm.ptr
    %r215 = llvm.call @wrap_meta(%state, %sh215) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh216 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh216 : i64, !llvm.ptr
    %r216 = llvm.call @wrap_meta(%state, %sh216) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh217 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh217 : i64, !llvm.ptr
    %r217 = llvm.call @wrap_meta(%state, %sh217) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh218 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh218 : i64, !llvm.ptr
    %r218 = llvm.call @wrap_meta(%state, %sh218) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh219 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh219 : i64, !llvm.ptr
    %r219 = llvm.call @wrap_meta(%state, %sh219) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh220 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh220 : i64, !llvm.ptr
    %r220 = llvm.call @wrap_meta(%state, %sh220) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh221 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh221 : i64, !llvm.ptr
    %r221 = llvm.call @wrap_meta(%state, %sh221) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh222 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh222 : i64, !llvm.ptr
    %r222 = llvm.call @wrap_meta(%state, %sh222) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh223 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh223 : i64, !llvm.ptr
    %r223 = llvm.call @wrap_meta(%state, %sh223) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh224 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh224 : i64, !llvm.ptr
    %r224 = llvm.call @wrap_meta(%state, %sh224) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh225 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh225 : i64, !llvm.ptr
    %r225 = llvm.call @wrap_meta(%state, %sh225) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh226 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh226 : i64, !llvm.ptr
    %r226 = llvm.call @wrap_meta(%state, %sh226) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh227 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh227 : i64, !llvm.ptr
    %r227 = llvm.call @wrap_meta(%state, %sh227) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh228 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh228 : i64, !llvm.ptr
    %r228 = llvm.call @wrap_meta(%state, %sh228) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh229 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh229 : i64, !llvm.ptr
    %r229 = llvm.call @wrap_meta(%state, %sh229) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh230 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh230 : i64, !llvm.ptr
    %r230 = llvm.call @wrap_meta(%state, %sh230) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh231 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh231 : i64, !llvm.ptr
    %r231 = llvm.call @wrap_meta(%state, %sh231) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh232 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh232 : i64, !llvm.ptr
    %r232 = llvm.call @wrap_meta(%state, %sh232) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh233 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh233 : i64, !llvm.ptr
    %r233 = llvm.call @wrap_meta(%state, %sh233) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh234 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh234 : i64, !llvm.ptr
    %r234 = llvm.call @wrap_meta(%state, %sh234) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh235 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh235 : i64, !llvm.ptr
    %r235 = llvm.call @wrap_meta(%state, %sh235) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh236 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh236 : i64, !llvm.ptr
    %r236 = llvm.call @wrap_meta(%state, %sh236) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh237 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh237 : i64, !llvm.ptr
    %r237 = llvm.call @wrap_meta(%state, %sh237) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh238 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh238 : i64, !llvm.ptr
    %r238 = llvm.call @wrap_meta(%state, %sh238) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh239 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh239 : i64, !llvm.ptr
    %r239 = llvm.call @wrap_meta(%state, %sh239) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh240 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh240 : i64, !llvm.ptr
    %r240 = llvm.call @wrap_meta(%state, %sh240) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh241 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh241 : i64, !llvm.ptr
    %r241 = llvm.call @wrap_meta(%state, %sh241) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh242 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh242 : i64, !llvm.ptr
    %r242 = llvm.call @wrap_meta(%state, %sh242) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh243 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh243 : i64, !llvm.ptr
    %r243 = llvm.call @wrap_meta(%state, %sh243) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh244 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh244 : i64, !llvm.ptr
    %r244 = llvm.call @wrap_meta(%state, %sh244) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh245 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh245 : i64, !llvm.ptr
    %r245 = llvm.call @wrap_meta(%state, %sh245) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh246 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh246 : i64, !llvm.ptr
    %r246 = llvm.call @wrap_meta(%state, %sh246) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh247 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh247 : i64, !llvm.ptr
    %r247 = llvm.call @wrap_meta(%state, %sh247) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh248 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh248 : i64, !llvm.ptr
    %r248 = llvm.call @wrap_meta(%state, %sh248) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh249 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh249 : i64, !llvm.ptr
    %r249 = llvm.call @wrap_meta(%state, %sh249) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh250 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh250 : i64, !llvm.ptr
    %r250 = llvm.call @wrap_meta(%state, %sh250) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh251 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh251 : i64, !llvm.ptr
    %r251 = llvm.call @wrap_meta(%state, %sh251) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh252 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh252 : i64, !llvm.ptr
    %r252 = llvm.call @wrap_meta(%state, %sh252) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh253 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh253 : i64, !llvm.ptr
    %r253 = llvm.call @wrap_meta(%state, %sh253) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh254 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh254 : i64, !llvm.ptr
    %r254 = llvm.call @wrap_meta(%state, %sh254) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh255 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh255 : i64, !llvm.ptr
    %r255 = llvm.call @wrap_meta(%state, %sh255) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh256 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh256 : i64, !llvm.ptr
    %r256 = llvm.call @wrap_meta(%state, %sh256) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh257 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh257 : i64, !llvm.ptr
    %r257 = llvm.call @wrap_meta(%state, %sh257) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh258 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh258 : i64, !llvm.ptr
    %r258 = llvm.call @wrap_meta(%state, %sh258) : (!llvm.ptr, !llvm.ptr) -> i32
    %sh259 = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %dim, %sh259 : i64, !llvm.ptr
    %r259 = llvm.call @wrap_meta(%state, %sh259) : (!llvm.ptr, !llvm.ptr) -> i32
    %zero = llvm.mlir.constant(0 : i32) : i32
    llvm.return %zero : i32
  }
}

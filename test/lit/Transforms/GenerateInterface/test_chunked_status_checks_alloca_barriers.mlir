// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: not hip-mlir-opt --hip-to-llvm-pipeline %s 2>&1 | FileCheck %s

// Verify that >256 checked calls separated by escaping llvm.alloca barriers
// emit a diagnostic rather than leaving an unbounded inline branch chain.
// CHECK: cannot bound graph status-check chain to 256 checks (260 remain after splitting at llvm.alloca barriers)
module attributes {hipdnn.input_count = 0 : i64, hipdnn.input_shapes = [],
                   hipdnn.output_count = 0 : i64, hipdnn.output_shapes = []} {
  llvm.func @wrap_op(!llvm.ptr) -> i32
  llvm.func @get_dyn_size(!llvm.ptr) -> i64
  llvm.func @main_graph(%state: !llvm.ptr) -> i32 {
    %n = llvm.call @get_dyn_size(%state) : (!llvm.ptr) -> i64
    %r0 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s0 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s0, %state : !llvm.ptr, !llvm.ptr
    %r1 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s1 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s1, %state : !llvm.ptr, !llvm.ptr
    %r2 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s2 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s2, %state : !llvm.ptr, !llvm.ptr
    %r3 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s3 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s3, %state : !llvm.ptr, !llvm.ptr
    %r4 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s4 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s4, %state : !llvm.ptr, !llvm.ptr
    %r5 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s5 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s5, %state : !llvm.ptr, !llvm.ptr
    %r6 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s6 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s6, %state : !llvm.ptr, !llvm.ptr
    %r7 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s7 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s7, %state : !llvm.ptr, !llvm.ptr
    %r8 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s8 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s8, %state : !llvm.ptr, !llvm.ptr
    %r9 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s9 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s9, %state : !llvm.ptr, !llvm.ptr
    %r10 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s10 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s10, %state : !llvm.ptr, !llvm.ptr
    %r11 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s11 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s11, %state : !llvm.ptr, !llvm.ptr
    %r12 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s12 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s12, %state : !llvm.ptr, !llvm.ptr
    %r13 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s13 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s13, %state : !llvm.ptr, !llvm.ptr
    %r14 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s14 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s14, %state : !llvm.ptr, !llvm.ptr
    %r15 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s15 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s15, %state : !llvm.ptr, !llvm.ptr
    %r16 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s16 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s16, %state : !llvm.ptr, !llvm.ptr
    %r17 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s17 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s17, %state : !llvm.ptr, !llvm.ptr
    %r18 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s18 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s18, %state : !llvm.ptr, !llvm.ptr
    %r19 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s19 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s19, %state : !llvm.ptr, !llvm.ptr
    %r20 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s20 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s20, %state : !llvm.ptr, !llvm.ptr
    %r21 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s21 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s21, %state : !llvm.ptr, !llvm.ptr
    %r22 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s22 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s22, %state : !llvm.ptr, !llvm.ptr
    %r23 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s23 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s23, %state : !llvm.ptr, !llvm.ptr
    %r24 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s24 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s24, %state : !llvm.ptr, !llvm.ptr
    %r25 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s25 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s25, %state : !llvm.ptr, !llvm.ptr
    %r26 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s26 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s26, %state : !llvm.ptr, !llvm.ptr
    %r27 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s27 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s27, %state : !llvm.ptr, !llvm.ptr
    %r28 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s28 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s28, %state : !llvm.ptr, !llvm.ptr
    %r29 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s29 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s29, %state : !llvm.ptr, !llvm.ptr
    %r30 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s30 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s30, %state : !llvm.ptr, !llvm.ptr
    %r31 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s31 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s31, %state : !llvm.ptr, !llvm.ptr
    %r32 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s32 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s32, %state : !llvm.ptr, !llvm.ptr
    %r33 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s33 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s33, %state : !llvm.ptr, !llvm.ptr
    %r34 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s34 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s34, %state : !llvm.ptr, !llvm.ptr
    %r35 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s35 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s35, %state : !llvm.ptr, !llvm.ptr
    %r36 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s36 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s36, %state : !llvm.ptr, !llvm.ptr
    %r37 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s37 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s37, %state : !llvm.ptr, !llvm.ptr
    %r38 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s38 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s38, %state : !llvm.ptr, !llvm.ptr
    %r39 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s39 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s39, %state : !llvm.ptr, !llvm.ptr
    %r40 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s40 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s40, %state : !llvm.ptr, !llvm.ptr
    %r41 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s41 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s41, %state : !llvm.ptr, !llvm.ptr
    %r42 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s42 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s42, %state : !llvm.ptr, !llvm.ptr
    %r43 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s43 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s43, %state : !llvm.ptr, !llvm.ptr
    %r44 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s44 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s44, %state : !llvm.ptr, !llvm.ptr
    %r45 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s45 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s45, %state : !llvm.ptr, !llvm.ptr
    %r46 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s46 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s46, %state : !llvm.ptr, !llvm.ptr
    %r47 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s47 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s47, %state : !llvm.ptr, !llvm.ptr
    %r48 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s48 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s48, %state : !llvm.ptr, !llvm.ptr
    %r49 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s49 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s49, %state : !llvm.ptr, !llvm.ptr
    %r50 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s50 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s50, %state : !llvm.ptr, !llvm.ptr
    %r51 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s51 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s51, %state : !llvm.ptr, !llvm.ptr
    %r52 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s52 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s52, %state : !llvm.ptr, !llvm.ptr
    %r53 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s53 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s53, %state : !llvm.ptr, !llvm.ptr
    %r54 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s54 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s54, %state : !llvm.ptr, !llvm.ptr
    %r55 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s55 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s55, %state : !llvm.ptr, !llvm.ptr
    %r56 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s56 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s56, %state : !llvm.ptr, !llvm.ptr
    %r57 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s57 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s57, %state : !llvm.ptr, !llvm.ptr
    %r58 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s58 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s58, %state : !llvm.ptr, !llvm.ptr
    %r59 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s59 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s59, %state : !llvm.ptr, !llvm.ptr
    %r60 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s60 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s60, %state : !llvm.ptr, !llvm.ptr
    %r61 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s61 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s61, %state : !llvm.ptr, !llvm.ptr
    %r62 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s62 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s62, %state : !llvm.ptr, !llvm.ptr
    %r63 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s63 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s63, %state : !llvm.ptr, !llvm.ptr
    %r64 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s64 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s64, %state : !llvm.ptr, !llvm.ptr
    %r65 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s65 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s65, %state : !llvm.ptr, !llvm.ptr
    %r66 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s66 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s66, %state : !llvm.ptr, !llvm.ptr
    %r67 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s67 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s67, %state : !llvm.ptr, !llvm.ptr
    %r68 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s68 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s68, %state : !llvm.ptr, !llvm.ptr
    %r69 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s69 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s69, %state : !llvm.ptr, !llvm.ptr
    %r70 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s70 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s70, %state : !llvm.ptr, !llvm.ptr
    %r71 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s71 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s71, %state : !llvm.ptr, !llvm.ptr
    %r72 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s72 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s72, %state : !llvm.ptr, !llvm.ptr
    %r73 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s73 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s73, %state : !llvm.ptr, !llvm.ptr
    %r74 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s74 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s74, %state : !llvm.ptr, !llvm.ptr
    %r75 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s75 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s75, %state : !llvm.ptr, !llvm.ptr
    %r76 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s76 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s76, %state : !llvm.ptr, !llvm.ptr
    %r77 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s77 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s77, %state : !llvm.ptr, !llvm.ptr
    %r78 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s78 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s78, %state : !llvm.ptr, !llvm.ptr
    %r79 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s79 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s79, %state : !llvm.ptr, !llvm.ptr
    %r80 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s80 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s80, %state : !llvm.ptr, !llvm.ptr
    %r81 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s81 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s81, %state : !llvm.ptr, !llvm.ptr
    %r82 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s82 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s82, %state : !llvm.ptr, !llvm.ptr
    %r83 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s83 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s83, %state : !llvm.ptr, !llvm.ptr
    %r84 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s84 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s84, %state : !llvm.ptr, !llvm.ptr
    %r85 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s85 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s85, %state : !llvm.ptr, !llvm.ptr
    %r86 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s86 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s86, %state : !llvm.ptr, !llvm.ptr
    %r87 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s87 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s87, %state : !llvm.ptr, !llvm.ptr
    %r88 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s88 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s88, %state : !llvm.ptr, !llvm.ptr
    %r89 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s89 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s89, %state : !llvm.ptr, !llvm.ptr
    %r90 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s90 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s90, %state : !llvm.ptr, !llvm.ptr
    %r91 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s91 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s91, %state : !llvm.ptr, !llvm.ptr
    %r92 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s92 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s92, %state : !llvm.ptr, !llvm.ptr
    %r93 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s93 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s93, %state : !llvm.ptr, !llvm.ptr
    %r94 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s94 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s94, %state : !llvm.ptr, !llvm.ptr
    %r95 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s95 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s95, %state : !llvm.ptr, !llvm.ptr
    %r96 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s96 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s96, %state : !llvm.ptr, !llvm.ptr
    %r97 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s97 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s97, %state : !llvm.ptr, !llvm.ptr
    %r98 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s98 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s98, %state : !llvm.ptr, !llvm.ptr
    %r99 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s99 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s99, %state : !llvm.ptr, !llvm.ptr
    %r100 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s100 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s100, %state : !llvm.ptr, !llvm.ptr
    %r101 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s101 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s101, %state : !llvm.ptr, !llvm.ptr
    %r102 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s102 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s102, %state : !llvm.ptr, !llvm.ptr
    %r103 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s103 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s103, %state : !llvm.ptr, !llvm.ptr
    %r104 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s104 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s104, %state : !llvm.ptr, !llvm.ptr
    %r105 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s105 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s105, %state : !llvm.ptr, !llvm.ptr
    %r106 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s106 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s106, %state : !llvm.ptr, !llvm.ptr
    %r107 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s107 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s107, %state : !llvm.ptr, !llvm.ptr
    %r108 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s108 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s108, %state : !llvm.ptr, !llvm.ptr
    %r109 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s109 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s109, %state : !llvm.ptr, !llvm.ptr
    %r110 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s110 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s110, %state : !llvm.ptr, !llvm.ptr
    %r111 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s111 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s111, %state : !llvm.ptr, !llvm.ptr
    %r112 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s112 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s112, %state : !llvm.ptr, !llvm.ptr
    %r113 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s113 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s113, %state : !llvm.ptr, !llvm.ptr
    %r114 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s114 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s114, %state : !llvm.ptr, !llvm.ptr
    %r115 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s115 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s115, %state : !llvm.ptr, !llvm.ptr
    %r116 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s116 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s116, %state : !llvm.ptr, !llvm.ptr
    %r117 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s117 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s117, %state : !llvm.ptr, !llvm.ptr
    %r118 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s118 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s118, %state : !llvm.ptr, !llvm.ptr
    %r119 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s119 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s119, %state : !llvm.ptr, !llvm.ptr
    %r120 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s120 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s120, %state : !llvm.ptr, !llvm.ptr
    %r121 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s121 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s121, %state : !llvm.ptr, !llvm.ptr
    %r122 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s122 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s122, %state : !llvm.ptr, !llvm.ptr
    %r123 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s123 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s123, %state : !llvm.ptr, !llvm.ptr
    %r124 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s124 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s124, %state : !llvm.ptr, !llvm.ptr
    %r125 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s125 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s125, %state : !llvm.ptr, !llvm.ptr
    %r126 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s126 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s126, %state : !llvm.ptr, !llvm.ptr
    %r127 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s127 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s127, %state : !llvm.ptr, !llvm.ptr
    %r128 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s128 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s128, %state : !llvm.ptr, !llvm.ptr
    %r129 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s129 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s129, %state : !llvm.ptr, !llvm.ptr
    %r130 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s130 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s130, %state : !llvm.ptr, !llvm.ptr
    %r131 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s131 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s131, %state : !llvm.ptr, !llvm.ptr
    %r132 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s132 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s132, %state : !llvm.ptr, !llvm.ptr
    %r133 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s133 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s133, %state : !llvm.ptr, !llvm.ptr
    %r134 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s134 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s134, %state : !llvm.ptr, !llvm.ptr
    %r135 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s135 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s135, %state : !llvm.ptr, !llvm.ptr
    %r136 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s136 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s136, %state : !llvm.ptr, !llvm.ptr
    %r137 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s137 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s137, %state : !llvm.ptr, !llvm.ptr
    %r138 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s138 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s138, %state : !llvm.ptr, !llvm.ptr
    %r139 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s139 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s139, %state : !llvm.ptr, !llvm.ptr
    %r140 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s140 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s140, %state : !llvm.ptr, !llvm.ptr
    %r141 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s141 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s141, %state : !llvm.ptr, !llvm.ptr
    %r142 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s142 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s142, %state : !llvm.ptr, !llvm.ptr
    %r143 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s143 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s143, %state : !llvm.ptr, !llvm.ptr
    %r144 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s144 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s144, %state : !llvm.ptr, !llvm.ptr
    %r145 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s145 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s145, %state : !llvm.ptr, !llvm.ptr
    %r146 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s146 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s146, %state : !llvm.ptr, !llvm.ptr
    %r147 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s147 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s147, %state : !llvm.ptr, !llvm.ptr
    %r148 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s148 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s148, %state : !llvm.ptr, !llvm.ptr
    %r149 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s149 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s149, %state : !llvm.ptr, !llvm.ptr
    %r150 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s150 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s150, %state : !llvm.ptr, !llvm.ptr
    %r151 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s151 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s151, %state : !llvm.ptr, !llvm.ptr
    %r152 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s152 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s152, %state : !llvm.ptr, !llvm.ptr
    %r153 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s153 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s153, %state : !llvm.ptr, !llvm.ptr
    %r154 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s154 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s154, %state : !llvm.ptr, !llvm.ptr
    %r155 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s155 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s155, %state : !llvm.ptr, !llvm.ptr
    %r156 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s156 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s156, %state : !llvm.ptr, !llvm.ptr
    %r157 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s157 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s157, %state : !llvm.ptr, !llvm.ptr
    %r158 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s158 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s158, %state : !llvm.ptr, !llvm.ptr
    %r159 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s159 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s159, %state : !llvm.ptr, !llvm.ptr
    %r160 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s160 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s160, %state : !llvm.ptr, !llvm.ptr
    %r161 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s161 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s161, %state : !llvm.ptr, !llvm.ptr
    %r162 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s162 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s162, %state : !llvm.ptr, !llvm.ptr
    %r163 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s163 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s163, %state : !llvm.ptr, !llvm.ptr
    %r164 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s164 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s164, %state : !llvm.ptr, !llvm.ptr
    %r165 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s165 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s165, %state : !llvm.ptr, !llvm.ptr
    %r166 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s166 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s166, %state : !llvm.ptr, !llvm.ptr
    %r167 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s167 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s167, %state : !llvm.ptr, !llvm.ptr
    %r168 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s168 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s168, %state : !llvm.ptr, !llvm.ptr
    %r169 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s169 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s169, %state : !llvm.ptr, !llvm.ptr
    %r170 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s170 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s170, %state : !llvm.ptr, !llvm.ptr
    %r171 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s171 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s171, %state : !llvm.ptr, !llvm.ptr
    %r172 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s172 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s172, %state : !llvm.ptr, !llvm.ptr
    %r173 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s173 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s173, %state : !llvm.ptr, !llvm.ptr
    %r174 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s174 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s174, %state : !llvm.ptr, !llvm.ptr
    %r175 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s175 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s175, %state : !llvm.ptr, !llvm.ptr
    %r176 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s176 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s176, %state : !llvm.ptr, !llvm.ptr
    %r177 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s177 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s177, %state : !llvm.ptr, !llvm.ptr
    %r178 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s178 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s178, %state : !llvm.ptr, !llvm.ptr
    %r179 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s179 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s179, %state : !llvm.ptr, !llvm.ptr
    %r180 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s180 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s180, %state : !llvm.ptr, !llvm.ptr
    %r181 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s181 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s181, %state : !llvm.ptr, !llvm.ptr
    %r182 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s182 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s182, %state : !llvm.ptr, !llvm.ptr
    %r183 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s183 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s183, %state : !llvm.ptr, !llvm.ptr
    %r184 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s184 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s184, %state : !llvm.ptr, !llvm.ptr
    %r185 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s185 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s185, %state : !llvm.ptr, !llvm.ptr
    %r186 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s186 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s186, %state : !llvm.ptr, !llvm.ptr
    %r187 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s187 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s187, %state : !llvm.ptr, !llvm.ptr
    %r188 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s188 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s188, %state : !llvm.ptr, !llvm.ptr
    %r189 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s189 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s189, %state : !llvm.ptr, !llvm.ptr
    %r190 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s190 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s190, %state : !llvm.ptr, !llvm.ptr
    %r191 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s191 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s191, %state : !llvm.ptr, !llvm.ptr
    %r192 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s192 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s192, %state : !llvm.ptr, !llvm.ptr
    %r193 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s193 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s193, %state : !llvm.ptr, !llvm.ptr
    %r194 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s194 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s194, %state : !llvm.ptr, !llvm.ptr
    %r195 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s195 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s195, %state : !llvm.ptr, !llvm.ptr
    %r196 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s196 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s196, %state : !llvm.ptr, !llvm.ptr
    %r197 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s197 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s197, %state : !llvm.ptr, !llvm.ptr
    %r198 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s198 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s198, %state : !llvm.ptr, !llvm.ptr
    %r199 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s199 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s199, %state : !llvm.ptr, !llvm.ptr
    %r200 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s200 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s200, %state : !llvm.ptr, !llvm.ptr
    %r201 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s201 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s201, %state : !llvm.ptr, !llvm.ptr
    %r202 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s202 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s202, %state : !llvm.ptr, !llvm.ptr
    %r203 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s203 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s203, %state : !llvm.ptr, !llvm.ptr
    %r204 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s204 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s204, %state : !llvm.ptr, !llvm.ptr
    %r205 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s205 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s205, %state : !llvm.ptr, !llvm.ptr
    %r206 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s206 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s206, %state : !llvm.ptr, !llvm.ptr
    %r207 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s207 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s207, %state : !llvm.ptr, !llvm.ptr
    %r208 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s208 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s208, %state : !llvm.ptr, !llvm.ptr
    %r209 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s209 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s209, %state : !llvm.ptr, !llvm.ptr
    %r210 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s210 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s210, %state : !llvm.ptr, !llvm.ptr
    %r211 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s211 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s211, %state : !llvm.ptr, !llvm.ptr
    %r212 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s212 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s212, %state : !llvm.ptr, !llvm.ptr
    %r213 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s213 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s213, %state : !llvm.ptr, !llvm.ptr
    %r214 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s214 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s214, %state : !llvm.ptr, !llvm.ptr
    %r215 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s215 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s215, %state : !llvm.ptr, !llvm.ptr
    %r216 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s216 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s216, %state : !llvm.ptr, !llvm.ptr
    %r217 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s217 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s217, %state : !llvm.ptr, !llvm.ptr
    %r218 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s218 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s218, %state : !llvm.ptr, !llvm.ptr
    %r219 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s219 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s219, %state : !llvm.ptr, !llvm.ptr
    %r220 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s220 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s220, %state : !llvm.ptr, !llvm.ptr
    %r221 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s221 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s221, %state : !llvm.ptr, !llvm.ptr
    %r222 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s222 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s222, %state : !llvm.ptr, !llvm.ptr
    %r223 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s223 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s223, %state : !llvm.ptr, !llvm.ptr
    %r224 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s224 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s224, %state : !llvm.ptr, !llvm.ptr
    %r225 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s225 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s225, %state : !llvm.ptr, !llvm.ptr
    %r226 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s226 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s226, %state : !llvm.ptr, !llvm.ptr
    %r227 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s227 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s227, %state : !llvm.ptr, !llvm.ptr
    %r228 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s228 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s228, %state : !llvm.ptr, !llvm.ptr
    %r229 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s229 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s229, %state : !llvm.ptr, !llvm.ptr
    %r230 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s230 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s230, %state : !llvm.ptr, !llvm.ptr
    %r231 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s231 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s231, %state : !llvm.ptr, !llvm.ptr
    %r232 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s232 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s232, %state : !llvm.ptr, !llvm.ptr
    %r233 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s233 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s233, %state : !llvm.ptr, !llvm.ptr
    %r234 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s234 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s234, %state : !llvm.ptr, !llvm.ptr
    %r235 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s235 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s235, %state : !llvm.ptr, !llvm.ptr
    %r236 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s236 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s236, %state : !llvm.ptr, !llvm.ptr
    %r237 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s237 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s237, %state : !llvm.ptr, !llvm.ptr
    %r238 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s238 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s238, %state : !llvm.ptr, !llvm.ptr
    %r239 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s239 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s239, %state : !llvm.ptr, !llvm.ptr
    %r240 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s240 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s240, %state : !llvm.ptr, !llvm.ptr
    %r241 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s241 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s241, %state : !llvm.ptr, !llvm.ptr
    %r242 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s242 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s242, %state : !llvm.ptr, !llvm.ptr
    %r243 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s243 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s243, %state : !llvm.ptr, !llvm.ptr
    %r244 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s244 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s244, %state : !llvm.ptr, !llvm.ptr
    %r245 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s245 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s245, %state : !llvm.ptr, !llvm.ptr
    %r246 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s246 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s246, %state : !llvm.ptr, !llvm.ptr
    %r247 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s247 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s247, %state : !llvm.ptr, !llvm.ptr
    %r248 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s248 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s248, %state : !llvm.ptr, !llvm.ptr
    %r249 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s249 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s249, %state : !llvm.ptr, !llvm.ptr
    %r250 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s250 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s250, %state : !llvm.ptr, !llvm.ptr
    %r251 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s251 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s251, %state : !llvm.ptr, !llvm.ptr
    %r252 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s252 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s252, %state : !llvm.ptr, !llvm.ptr
    %r253 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s253 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s253, %state : !llvm.ptr, !llvm.ptr
    %r254 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s254 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s254, %state : !llvm.ptr, !llvm.ptr
    %r255 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s255 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s255, %state : !llvm.ptr, !llvm.ptr
    %r256 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s256 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s256, %state : !llvm.ptr, !llvm.ptr
    %r257 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s257 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s257, %state : !llvm.ptr, !llvm.ptr
    %r258 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s258 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.store %s258, %state : !llvm.ptr, !llvm.ptr
    %r259 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %zero = llvm.mlir.constant(0 : i32) : i32
    llvm.return %zero : i32
  }
}

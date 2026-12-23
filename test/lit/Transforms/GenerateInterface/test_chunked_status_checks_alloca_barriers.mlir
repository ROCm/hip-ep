// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// RUN: not hip-mlir-opt --hip-to-llvm-pipeline %s 2>&1 | FileCheck %s

// Verify that >256 checked calls separated by dynamic llvm.alloca barriers
// emit a diagnostic rather than leaving an unbounded inline branch chain.
// CHECK: cannot bound graph status-check chain to 256 checks (260 remain after splitting at llvm.alloca barriers)
module attributes {hipdnn.input_count = 0 : i64, hipdnn.input_shapes = [],
                   hipdnn.output_count = 0 : i64, hipdnn.output_shapes = []} {
  llvm.func @wrap_op(!llvm.ptr) -> i32
  llvm.func @get_dyn_size(!llvm.ptr) -> i64
  llvm.func @consume_ptr(!llvm.ptr)
  llvm.func @main_graph(%state: !llvm.ptr) -> i32 {
    %n = llvm.call @get_dyn_size(%state) : (!llvm.ptr) -> i64
    %r0 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s0 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s0) : (!llvm.ptr) -> ()
    %r1 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s1 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s1) : (!llvm.ptr) -> ()
    %r2 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s2 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s2) : (!llvm.ptr) -> ()
    %r3 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s3 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s3) : (!llvm.ptr) -> ()
    %r4 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s4 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s4) : (!llvm.ptr) -> ()
    %r5 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s5 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s5) : (!llvm.ptr) -> ()
    %r6 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s6 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s6) : (!llvm.ptr) -> ()
    %r7 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s7 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s7) : (!llvm.ptr) -> ()
    %r8 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s8 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s8) : (!llvm.ptr) -> ()
    %r9 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s9 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s9) : (!llvm.ptr) -> ()
    %r10 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s10 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s10) : (!llvm.ptr) -> ()
    %r11 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s11 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s11) : (!llvm.ptr) -> ()
    %r12 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s12 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s12) : (!llvm.ptr) -> ()
    %r13 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s13 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s13) : (!llvm.ptr) -> ()
    %r14 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s14 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s14) : (!llvm.ptr) -> ()
    %r15 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s15 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s15) : (!llvm.ptr) -> ()
    %r16 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s16 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s16) : (!llvm.ptr) -> ()
    %r17 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s17 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s17) : (!llvm.ptr) -> ()
    %r18 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s18 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s18) : (!llvm.ptr) -> ()
    %r19 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s19 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s19) : (!llvm.ptr) -> ()
    %r20 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s20 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s20) : (!llvm.ptr) -> ()
    %r21 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s21 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s21) : (!llvm.ptr) -> ()
    %r22 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s22 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s22) : (!llvm.ptr) -> ()
    %r23 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s23 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s23) : (!llvm.ptr) -> ()
    %r24 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s24 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s24) : (!llvm.ptr) -> ()
    %r25 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s25 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s25) : (!llvm.ptr) -> ()
    %r26 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s26 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s26) : (!llvm.ptr) -> ()
    %r27 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s27 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s27) : (!llvm.ptr) -> ()
    %r28 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s28 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s28) : (!llvm.ptr) -> ()
    %r29 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s29 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s29) : (!llvm.ptr) -> ()
    %r30 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s30 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s30) : (!llvm.ptr) -> ()
    %r31 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s31 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s31) : (!llvm.ptr) -> ()
    %r32 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s32 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s32) : (!llvm.ptr) -> ()
    %r33 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s33 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s33) : (!llvm.ptr) -> ()
    %r34 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s34 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s34) : (!llvm.ptr) -> ()
    %r35 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s35 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s35) : (!llvm.ptr) -> ()
    %r36 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s36 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s36) : (!llvm.ptr) -> ()
    %r37 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s37 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s37) : (!llvm.ptr) -> ()
    %r38 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s38 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s38) : (!llvm.ptr) -> ()
    %r39 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s39 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s39) : (!llvm.ptr) -> ()
    %r40 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s40 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s40) : (!llvm.ptr) -> ()
    %r41 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s41 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s41) : (!llvm.ptr) -> ()
    %r42 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s42 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s42) : (!llvm.ptr) -> ()
    %r43 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s43 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s43) : (!llvm.ptr) -> ()
    %r44 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s44 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s44) : (!llvm.ptr) -> ()
    %r45 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s45 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s45) : (!llvm.ptr) -> ()
    %r46 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s46 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s46) : (!llvm.ptr) -> ()
    %r47 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s47 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s47) : (!llvm.ptr) -> ()
    %r48 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s48 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s48) : (!llvm.ptr) -> ()
    %r49 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s49 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s49) : (!llvm.ptr) -> ()
    %r50 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s50 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s50) : (!llvm.ptr) -> ()
    %r51 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s51 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s51) : (!llvm.ptr) -> ()
    %r52 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s52 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s52) : (!llvm.ptr) -> ()
    %r53 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s53 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s53) : (!llvm.ptr) -> ()
    %r54 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s54 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s54) : (!llvm.ptr) -> ()
    %r55 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s55 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s55) : (!llvm.ptr) -> ()
    %r56 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s56 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s56) : (!llvm.ptr) -> ()
    %r57 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s57 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s57) : (!llvm.ptr) -> ()
    %r58 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s58 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s58) : (!llvm.ptr) -> ()
    %r59 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s59 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s59) : (!llvm.ptr) -> ()
    %r60 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s60 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s60) : (!llvm.ptr) -> ()
    %r61 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s61 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s61) : (!llvm.ptr) -> ()
    %r62 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s62 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s62) : (!llvm.ptr) -> ()
    %r63 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s63 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s63) : (!llvm.ptr) -> ()
    %r64 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s64 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s64) : (!llvm.ptr) -> ()
    %r65 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s65 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s65) : (!llvm.ptr) -> ()
    %r66 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s66 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s66) : (!llvm.ptr) -> ()
    %r67 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s67 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s67) : (!llvm.ptr) -> ()
    %r68 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s68 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s68) : (!llvm.ptr) -> ()
    %r69 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s69 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s69) : (!llvm.ptr) -> ()
    %r70 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s70 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s70) : (!llvm.ptr) -> ()
    %r71 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s71 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s71) : (!llvm.ptr) -> ()
    %r72 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s72 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s72) : (!llvm.ptr) -> ()
    %r73 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s73 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s73) : (!llvm.ptr) -> ()
    %r74 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s74 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s74) : (!llvm.ptr) -> ()
    %r75 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s75 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s75) : (!llvm.ptr) -> ()
    %r76 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s76 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s76) : (!llvm.ptr) -> ()
    %r77 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s77 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s77) : (!llvm.ptr) -> ()
    %r78 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s78 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s78) : (!llvm.ptr) -> ()
    %r79 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s79 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s79) : (!llvm.ptr) -> ()
    %r80 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s80 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s80) : (!llvm.ptr) -> ()
    %r81 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s81 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s81) : (!llvm.ptr) -> ()
    %r82 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s82 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s82) : (!llvm.ptr) -> ()
    %r83 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s83 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s83) : (!llvm.ptr) -> ()
    %r84 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s84 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s84) : (!llvm.ptr) -> ()
    %r85 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s85 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s85) : (!llvm.ptr) -> ()
    %r86 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s86 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s86) : (!llvm.ptr) -> ()
    %r87 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s87 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s87) : (!llvm.ptr) -> ()
    %r88 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s88 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s88) : (!llvm.ptr) -> ()
    %r89 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s89 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s89) : (!llvm.ptr) -> ()
    %r90 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s90 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s90) : (!llvm.ptr) -> ()
    %r91 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s91 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s91) : (!llvm.ptr) -> ()
    %r92 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s92 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s92) : (!llvm.ptr) -> ()
    %r93 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s93 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s93) : (!llvm.ptr) -> ()
    %r94 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s94 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s94) : (!llvm.ptr) -> ()
    %r95 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s95 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s95) : (!llvm.ptr) -> ()
    %r96 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s96 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s96) : (!llvm.ptr) -> ()
    %r97 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s97 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s97) : (!llvm.ptr) -> ()
    %r98 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s98 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s98) : (!llvm.ptr) -> ()
    %r99 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s99 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s99) : (!llvm.ptr) -> ()
    %r100 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s100 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s100) : (!llvm.ptr) -> ()
    %r101 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s101 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s101) : (!llvm.ptr) -> ()
    %r102 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s102 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s102) : (!llvm.ptr) -> ()
    %r103 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s103 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s103) : (!llvm.ptr) -> ()
    %r104 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s104 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s104) : (!llvm.ptr) -> ()
    %r105 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s105 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s105) : (!llvm.ptr) -> ()
    %r106 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s106 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s106) : (!llvm.ptr) -> ()
    %r107 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s107 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s107) : (!llvm.ptr) -> ()
    %r108 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s108 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s108) : (!llvm.ptr) -> ()
    %r109 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s109 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s109) : (!llvm.ptr) -> ()
    %r110 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s110 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s110) : (!llvm.ptr) -> ()
    %r111 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s111 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s111) : (!llvm.ptr) -> ()
    %r112 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s112 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s112) : (!llvm.ptr) -> ()
    %r113 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s113 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s113) : (!llvm.ptr) -> ()
    %r114 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s114 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s114) : (!llvm.ptr) -> ()
    %r115 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s115 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s115) : (!llvm.ptr) -> ()
    %r116 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s116 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s116) : (!llvm.ptr) -> ()
    %r117 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s117 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s117) : (!llvm.ptr) -> ()
    %r118 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s118 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s118) : (!llvm.ptr) -> ()
    %r119 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s119 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s119) : (!llvm.ptr) -> ()
    %r120 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s120 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s120) : (!llvm.ptr) -> ()
    %r121 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s121 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s121) : (!llvm.ptr) -> ()
    %r122 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s122 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s122) : (!llvm.ptr) -> ()
    %r123 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s123 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s123) : (!llvm.ptr) -> ()
    %r124 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s124 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s124) : (!llvm.ptr) -> ()
    %r125 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s125 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s125) : (!llvm.ptr) -> ()
    %r126 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s126 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s126) : (!llvm.ptr) -> ()
    %r127 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s127 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s127) : (!llvm.ptr) -> ()
    %r128 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s128 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s128) : (!llvm.ptr) -> ()
    %r129 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s129 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s129) : (!llvm.ptr) -> ()
    %r130 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s130 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s130) : (!llvm.ptr) -> ()
    %r131 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s131 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s131) : (!llvm.ptr) -> ()
    %r132 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s132 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s132) : (!llvm.ptr) -> ()
    %r133 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s133 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s133) : (!llvm.ptr) -> ()
    %r134 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s134 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s134) : (!llvm.ptr) -> ()
    %r135 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s135 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s135) : (!llvm.ptr) -> ()
    %r136 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s136 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s136) : (!llvm.ptr) -> ()
    %r137 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s137 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s137) : (!llvm.ptr) -> ()
    %r138 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s138 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s138) : (!llvm.ptr) -> ()
    %r139 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s139 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s139) : (!llvm.ptr) -> ()
    %r140 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s140 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s140) : (!llvm.ptr) -> ()
    %r141 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s141 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s141) : (!llvm.ptr) -> ()
    %r142 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s142 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s142) : (!llvm.ptr) -> ()
    %r143 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s143 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s143) : (!llvm.ptr) -> ()
    %r144 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s144 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s144) : (!llvm.ptr) -> ()
    %r145 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s145 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s145) : (!llvm.ptr) -> ()
    %r146 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s146 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s146) : (!llvm.ptr) -> ()
    %r147 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s147 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s147) : (!llvm.ptr) -> ()
    %r148 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s148 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s148) : (!llvm.ptr) -> ()
    %r149 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s149 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s149) : (!llvm.ptr) -> ()
    %r150 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s150 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s150) : (!llvm.ptr) -> ()
    %r151 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s151 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s151) : (!llvm.ptr) -> ()
    %r152 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s152 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s152) : (!llvm.ptr) -> ()
    %r153 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s153 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s153) : (!llvm.ptr) -> ()
    %r154 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s154 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s154) : (!llvm.ptr) -> ()
    %r155 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s155 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s155) : (!llvm.ptr) -> ()
    %r156 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s156 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s156) : (!llvm.ptr) -> ()
    %r157 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s157 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s157) : (!llvm.ptr) -> ()
    %r158 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s158 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s158) : (!llvm.ptr) -> ()
    %r159 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s159 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s159) : (!llvm.ptr) -> ()
    %r160 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s160 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s160) : (!llvm.ptr) -> ()
    %r161 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s161 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s161) : (!llvm.ptr) -> ()
    %r162 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s162 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s162) : (!llvm.ptr) -> ()
    %r163 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s163 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s163) : (!llvm.ptr) -> ()
    %r164 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s164 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s164) : (!llvm.ptr) -> ()
    %r165 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s165 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s165) : (!llvm.ptr) -> ()
    %r166 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s166 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s166) : (!llvm.ptr) -> ()
    %r167 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s167 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s167) : (!llvm.ptr) -> ()
    %r168 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s168 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s168) : (!llvm.ptr) -> ()
    %r169 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s169 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s169) : (!llvm.ptr) -> ()
    %r170 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s170 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s170) : (!llvm.ptr) -> ()
    %r171 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s171 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s171) : (!llvm.ptr) -> ()
    %r172 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s172 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s172) : (!llvm.ptr) -> ()
    %r173 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s173 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s173) : (!llvm.ptr) -> ()
    %r174 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s174 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s174) : (!llvm.ptr) -> ()
    %r175 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s175 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s175) : (!llvm.ptr) -> ()
    %r176 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s176 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s176) : (!llvm.ptr) -> ()
    %r177 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s177 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s177) : (!llvm.ptr) -> ()
    %r178 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s178 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s178) : (!llvm.ptr) -> ()
    %r179 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s179 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s179) : (!llvm.ptr) -> ()
    %r180 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s180 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s180) : (!llvm.ptr) -> ()
    %r181 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s181 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s181) : (!llvm.ptr) -> ()
    %r182 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s182 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s182) : (!llvm.ptr) -> ()
    %r183 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s183 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s183) : (!llvm.ptr) -> ()
    %r184 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s184 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s184) : (!llvm.ptr) -> ()
    %r185 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s185 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s185) : (!llvm.ptr) -> ()
    %r186 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s186 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s186) : (!llvm.ptr) -> ()
    %r187 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s187 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s187) : (!llvm.ptr) -> ()
    %r188 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s188 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s188) : (!llvm.ptr) -> ()
    %r189 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s189 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s189) : (!llvm.ptr) -> ()
    %r190 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s190 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s190) : (!llvm.ptr) -> ()
    %r191 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s191 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s191) : (!llvm.ptr) -> ()
    %r192 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s192 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s192) : (!llvm.ptr) -> ()
    %r193 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s193 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s193) : (!llvm.ptr) -> ()
    %r194 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s194 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s194) : (!llvm.ptr) -> ()
    %r195 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s195 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s195) : (!llvm.ptr) -> ()
    %r196 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s196 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s196) : (!llvm.ptr) -> ()
    %r197 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s197 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s197) : (!llvm.ptr) -> ()
    %r198 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s198 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s198) : (!llvm.ptr) -> ()
    %r199 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s199 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s199) : (!llvm.ptr) -> ()
    %r200 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s200 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s200) : (!llvm.ptr) -> ()
    %r201 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s201 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s201) : (!llvm.ptr) -> ()
    %r202 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s202 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s202) : (!llvm.ptr) -> ()
    %r203 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s203 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s203) : (!llvm.ptr) -> ()
    %r204 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s204 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s204) : (!llvm.ptr) -> ()
    %r205 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s205 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s205) : (!llvm.ptr) -> ()
    %r206 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s206 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s206) : (!llvm.ptr) -> ()
    %r207 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s207 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s207) : (!llvm.ptr) -> ()
    %r208 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s208 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s208) : (!llvm.ptr) -> ()
    %r209 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s209 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s209) : (!llvm.ptr) -> ()
    %r210 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s210 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s210) : (!llvm.ptr) -> ()
    %r211 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s211 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s211) : (!llvm.ptr) -> ()
    %r212 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s212 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s212) : (!llvm.ptr) -> ()
    %r213 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s213 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s213) : (!llvm.ptr) -> ()
    %r214 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s214 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s214) : (!llvm.ptr) -> ()
    %r215 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s215 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s215) : (!llvm.ptr) -> ()
    %r216 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s216 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s216) : (!llvm.ptr) -> ()
    %r217 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s217 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s217) : (!llvm.ptr) -> ()
    %r218 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s218 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s218) : (!llvm.ptr) -> ()
    %r219 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s219 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s219) : (!llvm.ptr) -> ()
    %r220 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s220 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s220) : (!llvm.ptr) -> ()
    %r221 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s221 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s221) : (!llvm.ptr) -> ()
    %r222 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s222 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s222) : (!llvm.ptr) -> ()
    %r223 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s223 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s223) : (!llvm.ptr) -> ()
    %r224 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s224 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s224) : (!llvm.ptr) -> ()
    %r225 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s225 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s225) : (!llvm.ptr) -> ()
    %r226 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s226 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s226) : (!llvm.ptr) -> ()
    %r227 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s227 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s227) : (!llvm.ptr) -> ()
    %r228 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s228 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s228) : (!llvm.ptr) -> ()
    %r229 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s229 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s229) : (!llvm.ptr) -> ()
    %r230 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s230 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s230) : (!llvm.ptr) -> ()
    %r231 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s231 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s231) : (!llvm.ptr) -> ()
    %r232 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s232 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s232) : (!llvm.ptr) -> ()
    %r233 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s233 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s233) : (!llvm.ptr) -> ()
    %r234 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s234 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s234) : (!llvm.ptr) -> ()
    %r235 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s235 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s235) : (!llvm.ptr) -> ()
    %r236 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s236 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s236) : (!llvm.ptr) -> ()
    %r237 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s237 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s237) : (!llvm.ptr) -> ()
    %r238 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s238 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s238) : (!llvm.ptr) -> ()
    %r239 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s239 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s239) : (!llvm.ptr) -> ()
    %r240 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s240 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s240) : (!llvm.ptr) -> ()
    %r241 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s241 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s241) : (!llvm.ptr) -> ()
    %r242 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s242 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s242) : (!llvm.ptr) -> ()
    %r243 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s243 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s243) : (!llvm.ptr) -> ()
    %r244 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s244 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s244) : (!llvm.ptr) -> ()
    %r245 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s245 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s245) : (!llvm.ptr) -> ()
    %r246 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s246 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s246) : (!llvm.ptr) -> ()
    %r247 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s247 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s247) : (!llvm.ptr) -> ()
    %r248 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s248 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s248) : (!llvm.ptr) -> ()
    %r249 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s249 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s249) : (!llvm.ptr) -> ()
    %r250 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s250 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s250) : (!llvm.ptr) -> ()
    %r251 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s251 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s251) : (!llvm.ptr) -> ()
    %r252 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s252 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s252) : (!llvm.ptr) -> ()
    %r253 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s253 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s253) : (!llvm.ptr) -> ()
    %r254 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s254 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s254) : (!llvm.ptr) -> ()
    %r255 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s255 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s255) : (!llvm.ptr) -> ()
    %r256 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s256 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s256) : (!llvm.ptr) -> ()
    %r257 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s257 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s257) : (!llvm.ptr) -> ()
    %r258 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %s258 = llvm.alloca %n x i8 : (i64) -> !llvm.ptr
    llvm.call @consume_ptr(%s258) : (!llvm.ptr) -> ()
    %r259 = llvm.call @wrap_op(%state) : (!llvm.ptr) -> i32
    %zero = llvm.mlir.constant(0 : i32) : i32
    llvm.return %zero : i32
  }
}

// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// Licensed under the MIT License.

// onnx.LSTM has no HIP op of its own: it is unrolled over its sequence length
// into Gemm, Sigmoid, Tanh, Mul and Add, joined by slices. A converted LSTM is
// therefore observable as one input-projection hip.gemm per direction, then
// per step a recurrent hip.gemm and the gate arithmetic. See
// LstmConversion.cpp; the forms left unconverted are in
// test_lstm_unconverted.mlir.
//
// The parameters are small enough to read: hidden size 1, so W and R hold one
// row per gate in the ONNX order i, o, f, c, and B holds Wb then Rb.
//
// Nothing here may leave an onnx.* op behind, and no direction or step may be
// selected by a slice kernel: every selection is a view.

// RUN: hip-mlir-opt --hip-add-context-arg --convert-onnx-to-hip %s | FileCheck %s --implicit-check-not=onnx. --implicit-check-not=hip.slice

module {
  func.func @main_graph(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }

  // Two steps, all three outputs, non-zero initial states. Checks the whole
  // shape of a step: which block of the gates feeds which activation, which
  // gate multiplies which state, and where each state leaves.
  func.func @test_lstm_forward(%x: tensor<2x3x2xf32>, %h0: tensor<1x3x1xf32>,
                               %c0: tensor<1x3x1xf32>)
      -> (tensor<2x1x3x1xf32>, tensor<1x3x1xf32>, tensor<1x3x1xf32>) {
    // CHECK-LABEL: func.func @test_lstm_forward
    // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x3x2xf32>, %[[H0:.*]]: tensor<1x3x1xf32>, %[[C0:.*]]: tensor<1x3x1xf32>)
    %none = "onnx.NoValue"() {value} : () -> none
    %w = "onnx.Constant"() {value = dense<[[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]]> : tensor<1x4x2xf32>} : () -> tensor<1x4x2xf32>
    %r = "onnx.Constant"() {value = dense<[[[0.1], [0.2], [0.3], [0.4]]]> : tensor<1x4x1xf32>} : () -> tensor<1x4x1xf32>
    %b = "onnx.Constant"() {value = dense<[[1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]]> : tensor<1x8xf32>} : () -> tensor<1x8xf32>
    %y, %yh, %yc = "onnx.LSTM"(%x, %w, %r, %b, %none, %h0, %c0) {direction = "forward", hidden_size = 1 : si64}
        : (tensor<2x3x2xf32>, tensor<1x4x2xf32>, tensor<1x4x1xf32>, tensor<1x8xf32>, none, tensor<1x3x1xf32>, tensor<1x3x1xf32>)
        -> (tensor<2x1x3x1xf32>, tensor<1x3x1xf32>, tensor<1x3x1xf32>)

    // The input projection of both steps: X as [S * batch, I] against W, with
    // Wb + Rb as the Gemm bias.
    // CHECK: %[[XF:.*]] = tensor.collapse_shape %[[X]] {{\[\[}}0, 1], [2]] : tensor<2x3x2xf32> into tensor<6x2xf32>
    // CHECK-DAG: %[[W:.*]] = hip.constant {{.*}}value = dense<{{\[\[}}1.000000e+00, 2.000000e+00], [3.000000e+00, 4.000000e+00], [5.000000e+00, 6.000000e+00], [7.000000e+00, 8.000000e+00]]> : tensor<4x2xf32>
    // CHECK-DAG: %[[R:.*]] = hip.constant {{.*}}: tensor<4x1xf32>
    // CHECK-DAG: %[[BIAS:.*]] = hip.constant {{.*}}value = dense<[1.100000e+01, 2.200000e+01, 3.300000e+01, 4.400000e+01]> : tensor<4xf32>
    // CHECK: %[[P:.*]] = hip.gemm(%[[CTX]]) ins(%[[XF]], %[[W]], %[[BIAS]] : tensor<6x2xf32>, tensor<4x2xf32>, tensor<4xf32>) outs({{.*}}) {transB = 1 : i64}
    // CHECK: %[[P0:.*]] = tensor.extract_slice %[[P]][0, 0] [3, 4] [1, 1]
    // CHECK: %[[P1:.*]] = tensor.extract_slice %[[P]][3, 0] [3, 4] [1, 1]
    // CHECK-DAG: %[[H:.*]] = tensor.collapse_shape %[[H0]] {{\[\[}}0, 1], [2]] : tensor<1x3x1xf32> into tensor<3x1xf32>
    // CHECK-DAG: %[[C:.*]] = tensor.collapse_shape %[[C0]] {{\[\[}}0, 1], [2]] : tensor<1x3x1xf32> into tensor<3x1xf32>

    // Step 0. Sigmoid over the i, o, f blocks, Tanh over the c block.
    // CHECK: %[[G0:.*]] = hip.gemm(%[[CTX]]) ins(%[[H]], %[[R]], %[[P0]] : tensor<3x1xf32>, tensor<4x1xf32>, tensor<3x4xf32>) outs({{.*}}) {transB = 1 : i64}
    // CHECK: %[[IOF_IN:.*]] = tensor.extract_slice %[[G0]][0, 0] [3, 3] [1, 1]
    // CHECK: %[[C_IN:.*]] = tensor.extract_slice %[[G0]][0, 3] [3, 1] [1, 1]
    // CHECK: %[[IOF:.*]] = hip.sigmoid(%[[CTX]]) ins(%[[IOF_IN]] : tensor<3x3xf32>)
    // CHECK: %[[CAND:.*]] = hip.tanh(%[[CTX]]) ins(%[[C_IN]] : tensor<3x1xf32>)
    // CHECK: %[[I:.*]] = tensor.extract_slice %[[IOF]][0, 0] [3, 1] [1, 1]
    // CHECK: %[[O:.*]] = tensor.extract_slice %[[IOF]][0, 1] [3, 1] [1, 1]
    // CHECK: %[[F:.*]] = tensor.extract_slice %[[IOF]][0, 2] [3, 1] [1, 1]
    // C_1 = f * C_0 + i * g, H_1 = o * tanh(C_1).
    // CHECK: %[[IG:.*]] = hip.mul(%[[CTX]]) ins(%[[I]], %[[CAND]] :
    // CHECK: %[[FC:.*]] = hip.mul(%[[CTX]]) ins(%[[F]], %[[C]] :
    // CHECK: %[[C1:.*]] = hip.add(%[[CTX]]) ins(%[[FC]], %[[IG]] :
    // CHECK: %[[TC1:.*]] = hip.tanh(%[[CTX]]) ins(%[[C1]] :
    // CHECK: %[[H1:.*]] = hip.mul(%[[CTX]]) ins(%[[O]], %[[TC1]] :

    // Step 1 reads H_1, C_1 and the second half of the projection.
    // CHECK: %[[G1:.*]] = hip.gemm(%[[CTX]]) ins(%[[H1]], %[[R]], %[[P1]] :
    // CHECK: %[[F1:.*]] = tensor.extract_slice %{{.*}}[0, 2] [3, 1] [1, 1]
    // CHECK: %[[FC1:.*]] = hip.mul(%[[CTX]]) ins(%[[F1]], %[[C1]] :
    // CHECK: %[[C2:.*]] = hip.add(%[[CTX]]) ins(%[[FC1]],
    // CHECK: %[[TC2:.*]] = hip.tanh(%[[CTX]]) ins(%[[C2]] :
    // CHECK: %[[H2:.*]] = hip.mul(%[[CTX]]) ins(%{{.*}}, %[[TC2]] :

    // Y stacks H_1 then H_2; Y_h is H_2 and Y_c is C_2.
    // CHECK-DAG: %[[Y0:.*]] = tensor.expand_shape %[[H1]] {{.*}} into tensor<1x1x3x1xf32>
    // CHECK-DAG: %[[Y1:.*]] = tensor.expand_shape %[[H2]] {{.*}} into tensor<1x1x3x1xf32>
    // CHECK: %[[S0:.*]] = tensor.insert_slice %[[Y0]] into %{{.*}}[0, 0, 0, 0] [1, 1, 3, 1] [1, 1, 1, 1]
    // CHECK: %[[Y:.*]] = tensor.insert_slice %[[Y1]] into %[[S0]][1, 0, 0, 0] [1, 1, 3, 1] [1, 1, 1, 1]
    // CHECK-DAG: %[[YH:.*]] = tensor.expand_shape %[[H2]] {{.*}} into tensor<1x3x1xf32>
    // CHECK-DAG: %[[YC:.*]] = tensor.expand_shape %[[C2]] {{.*}} into tensor<1x3x1xf32>
    // CHECK: return %[[Y]], %[[YH]], %[[YC]]
    return %y, %yh, %yc : tensor<2x1x3x1xf32>, tensor<1x3x1xf32>, tensor<1x3x1xf32>
  }

  // The steps run from last to first: the first recurrent Gemm reads the
  // projection of step 1, and its hidden state is slot 1 of Y. Without B the
  // projection has no bias operand. The unread Y_c is the `none` an exporter
  // leaves for an output it does not name.
  func.func @test_lstm_reverse(%x: tensor<2x3x2xf32>, %h0: tensor<1x3x1xf32>,
                               %c0: tensor<1x3x1xf32>)
      -> (tensor<2x1x3x1xf32>, tensor<1x3x1xf32>) {
    // CHECK-LABEL: func.func @test_lstm_reverse
    // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x3x2xf32>, %[[H0:.*]]: tensor<1x3x1xf32>, %[[C0:.*]]: tensor<1x3x1xf32>)
    %none = "onnx.NoValue"() {value} : () -> none
    %w = "onnx.Constant"() {value = dense<[[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]]> : tensor<1x4x2xf32>} : () -> tensor<1x4x2xf32>
    %r = "onnx.Constant"() {value = dense<[[[0.1], [0.2], [0.3], [0.4]]]> : tensor<1x4x1xf32>} : () -> tensor<1x4x1xf32>
    %y, %yh, %yc = "onnx.LSTM"(%x, %w, %r, %none, %none, %h0, %c0) {direction = "reverse", hidden_size = 1 : si64}
        : (tensor<2x3x2xf32>, tensor<1x4x2xf32>, tensor<1x4x1xf32>, none, none, tensor<1x3x1xf32>, tensor<1x3x1xf32>)
        -> (tensor<2x1x3x1xf32>, tensor<1x3x1xf32>, none)

    // CHECK: %[[P:.*]] = hip.gemm(%[[CTX]]) ins(%{{.*}}, %{{.*}} : tensor<6x2xf32>, tensor<4x2xf32>) outs
    // CHECK: %[[P0:.*]] = tensor.extract_slice %[[P]][0, 0] [3, 4] [1, 1]
    // CHECK: %[[P1:.*]] = tensor.extract_slice %[[P]][3, 0] [3, 4] [1, 1]
    // CHECK: %[[H:.*]] = tensor.collapse_shape %[[H0]]
    // CHECK: hip.gemm(%[[CTX]]) ins(%[[H]], %[[R:.*]], %[[P1]] :
    // CHECK: %[[CA:.*]] = hip.add
    // CHECK: %[[TA:.*]] = hip.tanh(%[[CTX]]) ins(%[[CA]] :
    // CHECK: %[[HA:.*]] = hip.mul(%[[CTX]]) ins(%{{.*}}, %[[TA]] :
    // CHECK: hip.gemm(%[[CTX]]) ins(%[[HA]], %[[R]], %[[P0]] :
    // CHECK: %[[CB:.*]] = hip.add
    // CHECK: %[[TB:.*]] = hip.tanh(%[[CTX]]) ins(%[[CB]] :
    // CHECK: %[[HB:.*]] = hip.mul(%[[CTX]]) ins(%{{.*}}, %[[TB]] :
    // CHECK: %[[Y0:.*]] = tensor.expand_shape %[[HB]] {{.*}} into tensor<1x1x3x1xf32>
    // CHECK: %[[Y1:.*]] = tensor.expand_shape %[[HA]] {{.*}} into tensor<1x1x3x1xf32>
    // CHECK: %[[S0:.*]] = tensor.insert_slice %[[Y0]] into %{{.*}}[0, 0, 0, 0]
    // CHECK: %[[Y:.*]] = tensor.insert_slice %[[Y1]] into %[[S0]][1, 0, 0, 0]
    // The final state is the one of the last step run, which is step 0.
    // CHECK: %[[YH:.*]] = tensor.expand_shape %[[HB]] {{.*}} into tensor<1x3x1xf32>
    // CHECK: return %[[Y]], %[[YH]]
    return %y, %yh : tensor<2x1x3x1xf32>, tensor<1x3x1xf32>
  }

  // Each direction gets its own slice of the constant parameters and its own
  // Wb + Rb, the second walks the steps backwards, and the two sequences are
  // joined along the direction axis. With no initial state, the first step of
  // each direction has no recurrent Gemm.
  func.func @test_lstm_bidirectional(%x: tensor<2x3x2xf32>) -> tensor<2x2x3x1xf32> {
    // CHECK-LABEL: func.func @test_lstm_bidirectional
    // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x3x2xf32>)
    %w = "onnx.Constant"() {value = dense<[[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], [[9.0, 10.0], [11.0, 12.0], [13.0, 14.0], [15.0, 16.0]]]> : tensor<2x4x2xf32>} : () -> tensor<2x4x2xf32>
    %r = "onnx.Constant"() {value = dense<[[[0.1], [0.2], [0.3], [0.4]], [[0.5], [0.6], [0.7], [0.8]]]> : tensor<2x4x1xf32>} : () -> tensor<2x4x1xf32>
    %b = "onnx.Constant"() {value = dense<[[1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0], [5.0, 6.0, 7.0, 8.0, 50.0, 60.0, 70.0, 80.0]]> : tensor<2x8xf32>} : () -> tensor<2x8xf32>
    %y, %yh, %yc = "onnx.LSTM"(%x, %w, %r, %b) {direction = "bidirectional", hidden_size = 1 : si64}
        : (tensor<2x3x2xf32>, tensor<2x4x2xf32>, tensor<2x4x1xf32>, tensor<2x8xf32>)
        -> (tensor<2x2x3x1xf32>, none, none)

    // CHECK: %[[XF:.*]] = tensor.collapse_shape %[[X]]
    // Forward.
    // CHECK-DAG: %[[WF:.*]] = hip.constant {{.*}}value = dense<{{\[\[}}1.000000e+00, 2.000000e+00], [3.000000e+00, 4.000000e+00], [5.000000e+00, 6.000000e+00], [7.000000e+00, 8.000000e+00]]> : tensor<4x2xf32>
    // CHECK-DAG: %[[RF:.*]] = hip.constant {{.*}}value = dense<{{\[\[}}1.000000e-01], [2.000000e-01], [3.000000e-01], [4.000000e-01]]> : tensor<4x1xf32>
    // CHECK-DAG: %[[BF:.*]] = hip.constant {{.*}}value = dense<[1.100000e+01, 2.200000e+01, 3.300000e+01, 4.400000e+01]> : tensor<4xf32>
    // CHECK: %[[PF:.*]] = hip.gemm(%[[CTX]]) ins(%[[XF]], %[[WF]], %[[BF]] :
    // CHECK: %[[PF0:.*]] = tensor.extract_slice %[[PF]][0, 0] [3, 4] [1, 1]
    // CHECK: %[[PF1:.*]] = tensor.extract_slice %[[PF]][3, 0] [3, 4] [1, 1]
    // Step 0 splits the projection itself.
    // CHECK-NEXT: tensor.extract_slice %[[PF0]][0, 0] [3, 3] [1, 1]
    // CHECK: hip.gemm(%[[CTX]]) ins(%{{.*}}, %[[RF]], %[[PF1]] :
    // CHECK: %[[YF:.*]] = tensor.insert_slice %{{.*}} into %{{.*}}[1, 0, 0, 0] [1, 1, 3, 1] [1, 1, 1, 1]
    // Reverse.
    // CHECK-DAG: %[[WR:.*]] = hip.constant {{.*}}value = dense<{{\[\[}}9.000000e+00, 1.000000e+01], [1.100000e+01, 1.200000e+01], [1.300000e+01, 1.400000e+01], [1.500000e+01, 1.600000e+01]]> : tensor<4x2xf32>
    // CHECK-DAG: %[[RR:.*]] = hip.constant {{.*}}value = dense<{{\[\[}}5.000000e-01], [6.000000e-01], [0.699999988], [8.000000e-01]]> : tensor<4x1xf32>
    // CHECK-DAG: %[[BR:.*]] = hip.constant {{.*}}value = dense<[5.500000e+01, 6.600000e+01, 7.700000e+01, 8.800000e+01]> : tensor<4xf32>
    // CHECK: %[[PR:.*]] = hip.gemm(%[[CTX]]) ins(%[[XF]], %[[WR]], %[[BR]] :
    // CHECK: %[[PR0:.*]] = tensor.extract_slice %[[PR]][0, 0] [3, 4] [1, 1]
    // CHECK: %[[PR1:.*]] = tensor.extract_slice %[[PR]][3, 0] [3, 4] [1, 1]
    // CHECK-NEXT: tensor.extract_slice %[[PR1]][0, 0] [3, 3] [1, 1]
    // CHECK: hip.gemm(%[[CTX]]) ins(%{{.*}}, %[[RR]], %[[PR0]] :
    // CHECK: %[[YR:.*]] = tensor.insert_slice %{{.*}} into %{{.*}}[1, 0, 0, 0] [1, 1, 3, 1] [1, 1, 1, 1]
    // CHECK: %[[YD0:.*]] = tensor.insert_slice %[[YF]] into %{{.*}}[0, 0, 0, 0] [2, 1, 3, 1] [1, 1, 1, 1]
    // CHECK: %[[Y:.*]] = tensor.insert_slice %[[YR]] into %[[YD0]][0, 1, 0, 0] [2, 1, 3, 1] [1, 1, 1, 1]
    // CHECK: return %[[Y]]
    return %y : tensor<2x2x3x1xf32>
  }

  // A constant-zero initial state is the same as an omitted one. With R
  // finite, 0 * R is exactly 0, so the first step has no recurrent Gemm. The
  // forget product stays, as f - f: f is NaN for some inputs, and ONNX takes
  // NaN * 0 as NaN.
  func.func @test_lstm_zero_state(%x: tensor<2x3x2xf32>) -> tensor<2x1x3x1xf32> {
    // CHECK-LABEL: func.func @test_lstm_zero_state
    // CHECK-SAME: (%[[CTX:.*]]: !hip.context,
    %none = "onnx.NoValue"() {value} : () -> none
    %w = "onnx.Constant"() {value = dense<[[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]]> : tensor<1x4x2xf32>} : () -> tensor<1x4x2xf32>
    %r = "onnx.Constant"() {value = dense<[[[0.1], [0.2], [0.3], [0.4]]]> : tensor<1x4x1xf32>} : () -> tensor<1x4x1xf32>
    %zero = "onnx.Constant"() {value = dense<0.0> : tensor<1x3x1xf32>} : () -> tensor<1x3x1xf32>
    %y, %yh, %yc = "onnx.LSTM"(%x, %w, %r, %none, %none, %zero, %zero) {hidden_size = 1 : si64}
        : (tensor<2x3x2xf32>, tensor<1x4x2xf32>, tensor<1x4x1xf32>, none, none, tensor<1x3x1xf32>, tensor<1x3x1xf32>)
        -> (tensor<2x1x3x1xf32>, none, none)

    // CHECK-NOT: tensor<f32>
    // CHECK: %[[P:.*]] = hip.gemm(%[[CTX]])
    // CHECK: %[[P0:.*]] = tensor.extract_slice %[[P]][0, 0] [3, 4] [1, 1]
    // CHECK: %[[P1:.*]] = tensor.extract_slice %[[P]][3, 0] [3, 4] [1, 1]
    // CHECK-NOT: hip.gemm
    // CHECK: hip.sigmoid
    // CHECK: hip.tanh
    // CHECK: %[[F:.*]] = tensor.extract_slice %{{.*}}[0, 2] [3, 1] [1, 1]
    // C_1 = (f - f) + i * g, H_1 = o * tanh(C_1).
    // CHECK: %[[IG:.*]] = hip.mul
    // CHECK: %[[FC:.*]] = hip.sub(%[[CTX]]) ins(%[[F]], %[[F]] : tensor<3x1xf32>, tensor<3x1xf32>)
    // CHECK: %[[C1:.*]] = hip.add(%[[CTX]]) ins(%[[FC]], %[[IG]] :
    // CHECK: %[[TC1:.*]] = hip.tanh(%[[CTX]]) ins(%[[C1]] :
    // CHECK: %[[H1:.*]] = hip.mul(%[[CTX]]) ins(%{{.*}}, %[[TC1]] :
    // CHECK: hip.gemm(%[[CTX]]) ins(%[[H1]], %{{.*}}, %[[P1]] :
    // CHECK: hip.mul(%[[CTX]]) ins(%{{.*}}, %[[C1]] :
    // CHECK: hip.add
    return %y : tensor<2x1x3x1xf32>
  }

  // An R holding a NaN makes 0 * R NaN in its row, so an omitted initial_h
  // becomes a zero constant that the first step's recurrent Gemm reads.
  func.func @test_lstm_zero_state_nonfinite_r(%x: tensor<2x3x2xf32>) -> tensor<2x1x3x1xf32> {
    // CHECK-LABEL: func.func @test_lstm_zero_state_nonfinite_r
    // CHECK-SAME: (%[[CTX:.*]]: !hip.context,
    %w = "onnx.Constant"() {value = dense<[[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]]> : tensor<1x4x2xf32>} : () -> tensor<1x4x2xf32>
    %r = "onnx.Constant"() {value = dense<[[[0.1], [0x7FC00000], [0.3], [0.4]]]> : tensor<1x4x1xf32>} : () -> tensor<1x4x1xf32>
    %y, %yh, %yc = "onnx.LSTM"(%x, %w, %r) {hidden_size = 1 : si64}
        : (tensor<2x3x2xf32>, tensor<1x4x2xf32>, tensor<1x4x1xf32>)
        -> (tensor<2x1x3x1xf32>, none, none)

    // CHECK: %[[R:.*]] = hip.constant {{.*}}value = dense<{{\[\[}}1.000000e-01], [0x7FC00000], {{.*}} : tensor<4x1xf32>
    // CHECK: %[[P:.*]] = hip.gemm(%[[CTX]])
    // CHECK: %[[P0:.*]] = tensor.extract_slice %[[P]][0, 0] [3, 4] [1, 1]
    // CHECK: %[[H0:.*]] = hip.constant {{.*}}value = dense<0.000000e+00> : tensor<3x1xf32>
    // CHECK: hip.gemm(%[[CTX]]) ins(%[[H0]], %[[R]], %[[P0]] : tensor<3x1xf32>, tensor<4x1xf32>, tensor<3x4xf32>)
    return %y : tensor<2x1x3x1xf32>
  }

  // A dynamic batch, with initial states whose every extent is unknown: the
  // form an exporter writes when it builds the zero state from the runtime
  // batch. The single direction of such a state is dropped by a view, and the
  // step split divides the runtime row count.
  func.func @test_lstm_dynamic_batch(%x: tensor<2x?x2xf32>, %h0: tensor<?x?x?xf32>,
                                     %c0: tensor<?x?x?xf32>) -> tensor<2x1x?x1xf32> {
    // CHECK-LABEL: func.func @test_lstm_dynamic_batch
    // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x?x2xf32>, %[[H0:.*]]: tensor<?x?x?xf32>, %[[C0:.*]]: tensor<?x?x?xf32>)
    %none = "onnx.NoValue"() {value} : () -> none
    %w = "onnx.Constant"() {value = dense<[[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]]> : tensor<1x4x2xf32>} : () -> tensor<1x4x2xf32>
    %r = "onnx.Constant"() {value = dense<[[[0.1], [0.2], [0.3], [0.4]]]> : tensor<1x4x1xf32>} : () -> tensor<1x4x1xf32>
    %b = "onnx.Constant"() {value = dense<[[1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]]> : tensor<1x8xf32>} : () -> tensor<1x8xf32>
    %y, %yh, %yc = "onnx.LSTM"(%x, %w, %r, %b, %none, %h0, %c0) {hidden_size = 1 : si64}
        : (tensor<2x?x2xf32>, tensor<1x4x2xf32>, tensor<1x4x1xf32>, tensor<1x8xf32>, none, tensor<?x?x?xf32>, tensor<?x?x?xf32>)
        -> (tensor<2x1x?x1xf32>, none, none)

    // CHECK: %[[XF:.*]] = tensor.collapse_shape %[[X]] {{\[\[}}0, 1], [2]] : tensor<2x?x2xf32> into tensor<?x2xf32>
    // CHECK: %[[P:.*]] = hip.gemm(%[[CTX]]) ins(%[[XF]], %{{.*}}, %{{.*}} : tensor<?x2xf32>, tensor<4x2xf32>, tensor<4xf32>) outs(%{{.*}} : tensor<?x4xf32>)
    // CHECK: %[[ROWS:.*]] = arith.divui %{{.*}}, %{{.*}} : index
    // CHECK: %[[P0:.*]] = tensor.extract_slice %[[P]][0, 0] [%[[ROWS]], 4] [1, 1] : tensor<?x4xf32> to tensor<?x4xf32>
    // CHECK: %[[H0S:.*]] = tensor.extract_slice %[[H0]][0, 0, 0] [1, %{{.*}}, 1] [1, 1, 1] : tensor<?x?x?xf32> to tensor<1x?x1xf32>
    // CHECK: %[[H:.*]] = tensor.collapse_shape %[[H0S]] {{\[\[}}0, 1], [2]] : tensor<1x?x1xf32> into tensor<?x1xf32>
    // CHECK: %[[C0S:.*]] = tensor.extract_slice %[[C0]][0, 0, 0] [1, %{{.*}}, 1] [1, 1, 1] : tensor<?x?x?xf32> to tensor<1x?x1xf32>
    // CHECK: %[[C:.*]] = tensor.collapse_shape %[[C0S]]
    // CHECK: hip.gemm(%[[CTX]]) ins(%[[H]], %{{.*}}, %[[P0]] : tensor<?x1xf32>, tensor<4x1xf32>, tensor<?x4xf32>) outs(%{{.*}} : tensor<?x4xf32>)
    // CHECK: hip.mul(%[[CTX]]) ins(%{{.*}}, %[[C]] : tensor<?x1xf32>, tensor<?x1xf32>)
    // CHECK: tensor.insert_slice %{{.*}} into %{{.*}}[1, 0, 0, 0] [1, 1, %{{.*}}, 1] [1, 1, 1, 1] : tensor<1x1x?x1xf32> into tensor<2x1x?x1xf32>
    return %y : tensor<2x1x?x1xf32>
  }

  // An omitted initial_h over a dynamic batch, with an R that may hold a NaN
  // or an infinity: here one known only at run time, the way the EP passes an
  // initializer. Every row of 0 * R^T is the same, so the first step adds one
  // [1, 4H] Gemm of a zero row to its projection instead of reading a zero
  // state, which would need the batch.
  func.func @test_lstm_zero_state_runtime_r_dynamic_batch(
      %x: tensor<2x?x2xf32>, %w: tensor<1x4x2xf32>, %r: tensor<1x4x1xf32>)
      -> tensor<2x1x?x1xf32> {
    // CHECK-LABEL: func.func @test_lstm_zero_state_runtime_r_dynamic_batch
    // CHECK-SAME: (%[[CTX:.*]]: !hip.context,
    %y, %yh, %yc = "onnx.LSTM"(%x, %w, %r) {hidden_size = 1 : si64}
        : (tensor<2x?x2xf32>, tensor<1x4x2xf32>, tensor<1x4x1xf32>)
        -> (tensor<2x1x?x1xf32>, none, none)

    // CHECK: %[[P:.*]] = hip.gemm(%[[CTX]])
    // CHECK: %[[P0:.*]] = tensor.extract_slice %[[P]][0, 0]
    // CHECK: %[[Z:.*]] = hip.constant {{.*}}value = dense<0.000000e+00> : tensor<1x1xf32>
    // CHECK: %[[V:.*]] = hip.gemm(%[[CTX]]) ins(%[[Z]], %{{.*}} : tensor<1x1xf32>, tensor<4x1xf32>) outs(%{{.*}} : tensor<1x4xf32>)
    // CHECK: hip.add(%[[CTX]]) ins(%[[P0]], %[[V]] : tensor<?x4xf32>, tensor<1x4xf32>)
    return %y : tensor<2x1x?x1xf32>
  }

  // The same with a constant R that holds a NaN.
  func.func @test_lstm_zero_state_nonfinite_r_dynamic_batch(
      %x: tensor<2x?x2xf32>) -> tensor<2x1x?x1xf32> {
    // CHECK-LABEL: func.func @test_lstm_zero_state_nonfinite_r_dynamic_batch
    // CHECK-SAME: (%[[CTX:.*]]: !hip.context,
    %w = "onnx.Constant"() {value = dense<1.0> : tensor<1x4x2xf32>} : () -> tensor<1x4x2xf32>
    %r = "onnx.Constant"() {value = dense<[[[0.1], [0x7FC00000], [0.3], [0.4]]]> : tensor<1x4x1xf32>} : () -> tensor<1x4x1xf32>
    %y, %yh, %yc = "onnx.LSTM"(%x, %w, %r) {hidden_size = 1 : si64}
        : (tensor<2x?x2xf32>, tensor<1x4x2xf32>, tensor<1x4x1xf32>)
        -> (tensor<2x1x?x1xf32>, none, none)

    // CHECK: %[[R:.*]] = hip.constant {{.*}}value = dense<{{\[\[}}1.000000e-01], [0x7FC00000], {{.*}} : tensor<4x1xf32>
    // CHECK: %[[Z:.*]] = hip.constant {{.*}}value = dense<0.000000e+00> : tensor<1x1xf32>
    // CHECK: %[[V:.*]] = hip.gemm(%[[CTX]]) ins(%[[Z]], %[[R]] : tensor<1x1xf32>, tensor<4x1xf32>) outs(%{{.*}} : tensor<1x4xf32>)
    // CHECK: hip.add(%[[CTX]]) ins(%{{.*}}, %[[V]] : tensor<?x4xf32>, tensor<1x4xf32>)
    return %y : tensor<2x1x?x1xf32>
  }

  // The same initial states for two directions. Their leading extent is the
  // direction count, so each direction is a view of them even though the type
  // does not say so.
  func.func @test_lstm_bidirectional_dynamic_state(%x: tensor<2x?x2xf32>, %h0: tensor<?x?x?xf32>,
                                                   %c0: tensor<?x?x?xf32>) -> tensor<2x2x?x1xf32> {
    // CHECK-LABEL: func.func @test_lstm_bidirectional_dynamic_state
    // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x?x2xf32>, %[[H0:.*]]: tensor<?x?x?xf32>, %[[C0:.*]]: tensor<?x?x?xf32>)
    %none = "onnx.NoValue"() {value} : () -> none
    %w = "onnx.Constant"() {value = dense<[[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], [[9.0, 10.0], [11.0, 12.0], [13.0, 14.0], [15.0, 16.0]]]> : tensor<2x4x2xf32>} : () -> tensor<2x4x2xf32>
    %r = "onnx.Constant"() {value = dense<[[[0.1], [0.2], [0.3], [0.4]], [[0.5], [0.6], [0.7], [0.8]]]> : tensor<2x4x1xf32>} : () -> tensor<2x4x1xf32>
    %y, %yh, %yc = "onnx.LSTM"(%x, %w, %r, %none, %none, %h0, %c0) {direction = "bidirectional", hidden_size = 1 : si64}
        : (tensor<2x?x2xf32>, tensor<2x4x2xf32>, tensor<2x4x1xf32>, none, none, tensor<?x?x?xf32>, tensor<?x?x?xf32>)
        -> (tensor<2x2x?x1xf32>, none, none)

    // Forward.
    // CHECK: %[[HF:.*]] = tensor.cast %[[H0]] : tensor<?x?x?xf32> to tensor<2x?x1xf32>
    // CHECK: tensor.extract_slice %[[HF]][0, 0, 0] [1, %{{.*}}, 1] [1, 1, 1] : tensor<2x?x1xf32> to tensor<1x?x1xf32>
    // CHECK: %[[CF:.*]] = tensor.cast %[[C0]] : tensor<?x?x?xf32> to tensor<2x?x1xf32>
    // CHECK: tensor.extract_slice %[[CF]][0, 0, 0] [1, %{{.*}}, 1] [1, 1, 1] : tensor<2x?x1xf32> to tensor<1x?x1xf32>
    // Reverse.
    // CHECK: %[[HR:.*]] = tensor.cast %[[H0]] : tensor<?x?x?xf32> to tensor<2x?x1xf32>
    // CHECK: tensor.extract_slice %[[HR]][1, 0, 0] [1, %{{.*}}, 1] [1, 1, 1] : tensor<2x?x1xf32> to tensor<1x?x1xf32>
    // CHECK: %[[CR:.*]] = tensor.cast %[[C0]] : tensor<?x?x?xf32> to tensor<2x?x1xf32>
    // CHECK: tensor.extract_slice %[[CR]][1, 0, 0] [1, %{{.*}}, 1] [1, 1, 1] : tensor<2x?x1xf32> to tensor<1x?x1xf32>
    // CHECK: return
    return %y : tensor<2x2x?x1xf32>
  }

  // W, R and B computed at run time: nothing can be sliced at compile time, so
  // each direction reads views of them and adds its two biases on the device.
  func.func @test_lstm_runtime_parameters(%x: tensor<2x3x2xf32>, %w: tensor<2x4x2xf32>,
                                          %r: tensor<2x4x1xf32>, %b: tensor<2x8xf32>)
      -> tensor<2x3x1xf32> {
    // CHECK-LABEL: func.func @test_lstm_runtime_parameters
    // CHECK-SAME: (%[[CTX:.*]]: !hip.context, %[[X:.*]]: tensor<2x3x2xf32>, %[[W:.*]]: tensor<2x4x2xf32>, %[[R:.*]]: tensor<2x4x1xf32>, %[[B:.*]]: tensor<2x8xf32>)
    %y, %yh, %yc = "onnx.LSTM"(%x, %w, %r, %b) {direction = "bidirectional", hidden_size = 1 : si64}
        : (tensor<2x3x2xf32>, tensor<2x4x2xf32>, tensor<2x4x1xf32>, tensor<2x8xf32>)
        -> (none, tensor<2x3x1xf32>, none)

    // CHECK-DAG: %[[W0S:.*]] = tensor.extract_slice %[[W]][0, 0, 0] [1, 4, 2] [1, 1, 1]
    // CHECK-DAG: %[[W0:.*]] = tensor.collapse_shape %[[W0S]] {{.*}} into tensor<4x2xf32>
    // CHECK-DAG: %[[R0S:.*]] = tensor.extract_slice %[[R]][0, 0, 0] [1, 4, 1] [1, 1, 1]
    // CHECK-DAG: %[[R0:.*]] = tensor.collapse_shape %[[R0S]] {{.*}} into tensor<4x1xf32>
    // CHECK-DAG: %[[WB0:.*]] = tensor.extract_slice %[[B]][0, 0] [1, 4] [1, 1]
    // CHECK-DAG: %[[RB0:.*]] = tensor.extract_slice %[[B]][0, 4] [1, 4] [1, 1]
    // CHECK: %[[B0:.*]] = hip.add(%[[CTX]]) ins(%[[WB0]], %[[RB0]] : tensor<1x4xf32>, tensor<1x4xf32>)
    // CHECK: hip.gemm(%[[CTX]]) ins(%{{.*}}, %[[W0]], %[[B0]] : tensor<6x2xf32>, tensor<4x2xf32>, tensor<1x4xf32>)
    // CHECK: hip.gemm(%[[CTX]]) ins(%{{.*}}, %[[R0]], %{{.*}} : tensor<3x1xf32>, tensor<4x1xf32>, tensor<3x4xf32>)
    // CHECK-DAG: %[[W1S:.*]] = tensor.extract_slice %[[W]][1, 0, 0] [1, 4, 2] [1, 1, 1]
    // CHECK-DAG: %[[W1:.*]] = tensor.collapse_shape %[[W1S]] {{.*}} into tensor<4x2xf32>
    // CHECK-DAG: %[[R1S:.*]] = tensor.extract_slice %[[R]][1, 0, 0] [1, 4, 1] [1, 1, 1]
    // CHECK-DAG: %[[R1:.*]] = tensor.collapse_shape %[[R1S]] {{.*}} into tensor<4x1xf32>
    // CHECK-DAG: %[[WB1:.*]] = tensor.extract_slice %[[B]][1, 0] [1, 4] [1, 1]
    // CHECK-DAG: %[[RB1:.*]] = tensor.extract_slice %[[B]][1, 4] [1, 4] [1, 1]
    // CHECK: %[[B1:.*]] = hip.add(%[[CTX]]) ins(%[[WB1]], %[[RB1]] : tensor<1x4xf32>, tensor<1x4xf32>)
    // CHECK: hip.gemm(%[[CTX]]) ins(%{{.*}}, %[[W1]], %[[B1]] :
    // CHECK: hip.gemm(%[[CTX]]) ins(%{{.*}}, %[[R1]], %{{.*}} :
    // CHECK: tensor.insert_slice %{{.*}} into %{{.*}}[1, 0, 0] [1, 3, 1] [1, 1, 1] : tensor<1x3x1xf32> into tensor<2x3x1xf32>
    return %yh : tensor<2x3x1xf32>
  }

  // f16 parameters are sliced and summed in their own semantics.
  func.func @test_lstm_f16(%x: tensor<1x2x1xf16>) -> tensor<1x2x1xf16> {
    // CHECK-LABEL: func.func @test_lstm_f16
    %w = "onnx.Constant"() {value = dense<[[[1.0], [2.0], [3.0], [4.0]]]> : tensor<1x4x1xf16>} : () -> tensor<1x4x1xf16>
    %r = "onnx.Constant"() {value = dense<[[[0.5], [0.5], [0.5], [0.5]]]> : tensor<1x4x1xf16>} : () -> tensor<1x4x1xf16>
    %b = "onnx.Constant"() {value = dense<[[1.0, 2.0, 3.0, 4.0, 0.5, 0.5, 0.5, 0.5]]> : tensor<1x8xf16>} : () -> tensor<1x8xf16>
    %y, %yh, %yc = "onnx.LSTM"(%x, %w, %r, %b) {hidden_size = 1 : si64}
        : (tensor<1x2x1xf16>, tensor<1x4x1xf16>, tensor<1x4x1xf16>, tensor<1x8xf16>)
        -> (none, tensor<1x2x1xf16>, none)

    // CHECK-DAG: hip.constant {{.*}}value = dense<{{\[\[}}1.000000e+00], [2.000000e+00], [3.000000e+00], [4.000000e+00]]> : tensor<4x1xf16>
    // CHECK-DAG: hip.constant {{.*}}value = dense<[1.500000e+00, 2.500000e+00, 3.500000e+00, 4.500000e+00]> : tensor<4xf16>
    // CHECK: hip.gemm
    // CHECK: hip.sigmoid
    return %yh : tensor<1x2x1xf16>
  }
}

#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Numeric verification for the LSTM op, against ORT on the CPU.

LSTM has no kernel of its own: it is unrolled over the sequence into Gemm,
Sigmoid, Tanh, Mul and Add (see LstmConversion.cpp). The cases below cover
what that unrolling has to get right: the i, o, f, c gate order, the two
biases, the direction of the walk, where each state enters and leaves, and
the forms of the optional inputs and outputs.
"""

import json
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type

# Present only when LibHipCompiler is built with ENABLE_ROCMLIRTRITON; a build
# without it ignores HIPDNN_EP_ROCMLIR and would pass on the HIP kernels.
_ROCMLIR_BUILD_MARKER = b"rocMLIR kernel compilation failed"


def _dll_contains(path: Path, needle: bytes) -> bool:
    if not path.is_file():
        return False
    overlap = b""
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                return False
            if needle in overlap + chunk:
                return True
            overlap = chunk[1 - len(needle) :]


def _parameters(
    rng, directions, input_size, hidden, dtype, trained_scale=False, weight_scale=1.0
):
    """W [D, 4H, I], R [D, 4H, H] and B [D, 8H].

    Each gate gets its own bias offset, so reading one gate's block as
    another's moves the result well past the tolerance.

    ``trained_scale`` divides W and R by the square root of their fan-in, the
    scale a trained layer keeps: the gate preactivations stay O(1) however wide
    the layer is, instead of growing with it. ``weight_scale`` then multiplies
    W and R.
    """
    w = rng.uniform(-0.6, 0.6, [directions, 4 * hidden, input_size])
    r = rng.uniform(-0.6, 0.6, [directions, 4 * hidden, hidden])
    if trained_scale:
        w /= np.sqrt(input_size)
        r /= np.sqrt(hidden)
    w *= weight_scale
    r *= weight_scale
    b = rng.uniform(-0.3, 0.3, [directions, 8 * hidden])
    offsets = np.repeat([0.5, -0.4, 1.0, 0.2], hidden)
    b += np.concatenate([offsets, 0.5 * offsets])
    return w.astype(dtype), r.astype(dtype), b.astype(dtype)


def _lstm_model(
    seq,
    batch,
    input_size,
    hidden,
    *,
    direction="forward",
    bias=True,
    initial_state=False,
    outputs=("Y", "Y_h", "Y_c"),
    dtype=np.float32,
    runtime_parameters=False,
    trained_scale=False,
    weight_scale=1.0,
    symbolic_state=False,
    dynamic_batch=False,
    edit=None,
    seed=0,
):
    """One LSTM node; returns (model, feeds).

    ``initial_state`` feeds initial_h and initial_c as graph inputs, or with
    "zero" passes them as zero initializers; ``symbolic_state`` declares every
    extent of the inputs symbolic. ``dynamic_batch`` declares the batch of X
    and of the outputs symbolic. ``runtime_parameters`` feeds W, R and B as
    graph inputs instead of initializers. ``outputs`` are the graph outputs. A
    trailing output missing from it is left unnamed, the way an exporter marks
    one it does not use; a leading one keeps its name and is simply not read.
    ``trained_scale`` and ``weight_scale`` are passed to ``_parameters``.
    ``edit(x, w, r, b)`` may change X, W, R and B in place before they are used.
    """
    directions = 2 if direction == "bidirectional" else 1
    elem = np_to_onnx_type(dtype)
    rng = np.random.default_rng(seed)
    w, r, b = _parameters(
        rng, directions, input_size, hidden, dtype, trained_scale, weight_scale
    )

    feeds = [rng.uniform(-1, 1, [seq, batch, input_size]).astype(dtype)]
    if edit:
        edit(feeds[0], w, r, b)
    declared_batch = "batch" if dynamic_batch else batch
    graph_inputs = [
        helper.make_tensor_value_info("X", elem, [seq, declared_batch, input_size])
    ]
    initializers = []
    lstm_inputs = ["X"]
    for name, value in (("W", w), ("R", r), ("B", b)):
        if name == "B" and not bias:
            lstm_inputs.append("")
        elif runtime_parameters:
            graph_inputs.append(
                helper.make_tensor_value_info(name, elem, list(value.shape))
            )
            feeds.append(value)
            lstm_inputs.append(name)
        else:
            initializers.append(numpy_helper.from_array(value, name=name))
            lstm_inputs.append(name)
    if initial_state == "zero":
        lstm_inputs.append("")  # sequence_lens
        for name in ("initial_h", "initial_c"):
            state = np.zeros([directions, batch, hidden], dtype)
            initializers.append(numpy_helper.from_array(state, name=name))
            lstm_inputs.append(name)
    elif initial_state:
        lstm_inputs.append("")  # sequence_lens
        for name in ("initial_h", "initial_c"):
            state = rng.uniform(-1, 1, [directions, batch, hidden]).astype(dtype)
            dims = (
                ["state_d", "state_b", "state_h"]
                if symbolic_state
                else list(state.shape)
            )
            graph_inputs.append(helper.make_tensor_value_info(name, elem, dims))
            feeds.append(state)
            lstm_inputs.append(name)

    shapes = {
        "Y": [seq, directions, declared_batch, hidden],
        "Y_h": [directions, declared_batch, hidden],
        "Y_c": [directions, declared_batch, hidden],
    }
    last = max(list(shapes).index(name) for name in outputs)
    node = helper.make_node(
        "LSTM",
        lstm_inputs,
        list(shapes)[: last + 1],
        direction=direction,
        hidden_size=hidden,
    )
    graph_outputs = [
        helper.make_tensor_value_info(name, elem, shapes[name]) for name in outputs
    ]
    model = make_model_from_nodes(
        [node], graph_inputs, graph_outputs, initializers=initializers
    )
    return model, feeds


def _stacked_batch_first_model(seq, input_size, hidden, layers=2):
    """A stacked, batch-first LSTM over a dynamic batch, as exporters write it.

    X [batch, seq, I] is transposed to sequence-major. One zero tensor
    [layers, batch, H], built from the runtime batch, is sliced per layer into
    initial_h and initial_c. Each layer squeezes the direction axis out of Y
    before the next reads it.
    """
    rng = np.random.default_rng(7)
    inits = [
        numpy_helper.from_array(np.array([0], np.int64), "axis0"),
        numpy_helper.from_array(np.array([1], np.int64), "axis1"),
        numpy_helper.from_array(np.array([layers], np.int64), "layers"),
        numpy_helper.from_array(np.array([hidden], np.int64), "hidden"),
        numpy_helper.from_array(np.array(0, np.int64), "zero"),
    ]
    zeros = helper.make_tensor("value", TensorProto.FLOAT, [1], [0.0])
    nodes = [
        helper.make_node("Transpose", ["X"], ["seq_major"], perm=[1, 0, 2]),
        helper.make_node("Shape", ["X"], ["x_shape"]),
        helper.make_node("Gather", ["x_shape", "zero"], ["batch"], axis=0),
        helper.make_node("Unsqueeze", ["batch", "axis0"], ["batch_1d"]),
        helper.make_node(
            "Concat", ["layers", "batch_1d", "hidden"], ["state_shape"], axis=0
        ),
        helper.make_node("ConstantOfShape", ["state_shape"], ["state"], value=zeros),
    ]
    current, width = "seq_major", input_size
    for layer in range(layers):
        w, r, b = _parameters(rng, 1, width, hidden, np.float32)
        tag = f"l{layer}"
        inits += [
            numpy_helper.from_array(w, f"{tag}_W"),
            numpy_helper.from_array(r, f"{tag}_R"),
            numpy_helper.from_array(b, f"{tag}_B"),
            numpy_helper.from_array(np.array([layer], np.int64), f"{tag}_begin"),
            numpy_helper.from_array(np.array([layer + 1], np.int64), f"{tag}_end"),
        ]
        nodes += [
            helper.make_node(
                "Slice",
                ["state", f"{tag}_begin", f"{tag}_end", "axis0"],
                [f"{tag}_state"],
            ),
            helper.make_node(
                "LSTM",
                [
                    current,
                    f"{tag}_W",
                    f"{tag}_R",
                    f"{tag}_B",
                    "",
                    f"{tag}_state",
                    f"{tag}_state",
                ],
                [f"{tag}_Y"],
                hidden_size=hidden,
            ),
            helper.make_node("Squeeze", [f"{tag}_Y", "axis1"], [f"{tag}_out"]),
        ]
        current, width = f"{tag}_out", hidden
    nodes.append(helper.make_node("Transpose", [current], ["Y"], perm=[1, 0, 2]))
    x = helper.make_tensor_value_info(
        "X", TensorProto.FLOAT, ["batch", seq, input_size]
    )
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["batch", seq, hidden])
    return make_model_from_nodes(nodes, [x], [y], initializers=inits)


def _run_against_onnx_reference(model_runner, tmp_path, model, feeds):
    """(the EP's outputs, the ONNX reference evaluator's) for a case with NaN.

    The ONNX Runtime CPU LSTM is no reference for these cases: given B, it
    returns finite values where ONNX arithmetic gives NaN. The reference
    evaluator returns only Y and Y_h, so the model must output just those."""
    path = tmp_path / "lstm.onnx"
    onnx.save(model, str(path))
    actual = model_runner.backend.run(str(path), feeds)
    names = [value.name for value in model.graph.input]
    expected = ReferenceEvaluator(model).run(None, dict(zip(names, feeds)))
    return actual, expected


def _compare_nonfinite(actual, expected):
    """NaN and infinite elements in the same places, the finite ones close."""
    for act, exp in zip(actual, expected, strict=True):
        assert np.isnan(exp).any(), "the case must reach a NaN"
        np.testing.assert_array_equal(np.isnan(act), np.isnan(exp))
        np.testing.assert_array_equal(np.isposinf(act), np.isposinf(exp))
        np.testing.assert_array_equal(np.isneginf(act), np.isneginf(exp))
        finite = np.isfinite(exp)
        np.testing.assert_allclose(act[finite], exp[finite], atol=1e-4, rtol=1e-3)


class TestLstm:
    @pytest.mark.parametrize("direction", ["forward", "reverse", "bidirectional"])
    def test_lstm_directions(self, model_runner, direction):
        """Y, Y_h and Y_c of each direction, from non-zero initial states."""
        model, feeds = _lstm_model(5, 3, 6, 8, direction=direction, initial_state=True)
        actual, expected = model_runner.run_sample(model, feeds, reference="cpu")
        compare_outputs(actual, expected, atol=1e-4)

    @pytest.mark.parametrize("direction", ["forward", "bidirectional"])
    def test_lstm_defaults(self, model_runner, direction):
        """No bias and no initial state: both default to zero."""
        model, feeds = _lstm_model(4, 2, 5, 7, direction=direction, bias=False)
        actual, expected = model_runner.run_sample(model, feeds, reference="cpu")
        compare_outputs(actual, expected, atol=1e-4)

    @pytest.mark.parametrize("direction", ["forward", "reverse", "bidirectional"])
    def test_lstm_final_state_only(self, model_runner, direction):
        """Only Y_h and Y_c are read; nothing consumes Y."""
        model, feeds = _lstm_model(
            6, 2, 4, 8, direction=direction, outputs=("Y_h", "Y_c")
        )
        actual, expected = model_runner.run_sample(model, feeds, reference="cpu")
        compare_outputs(actual, expected, atol=1e-4)

    def test_lstm_single_step(self, model_runner):
        """A sequence of one step has nothing to split or stack."""
        model, feeds = _lstm_model(1, 4, 6, 8, initial_state=True)
        actual, expected = model_runner.run_sample(model, feeds, reference="cpu")
        compare_outputs(actual, expected, atol=1e-4)

    def test_lstm_long_sequence(self, model_runner):
        """Thirty steps at hidden size 128: the state error must not build up."""
        model, feeds = _lstm_model(30, 1, 128, 128, outputs=("Y",))
        actual, expected = model_runner.run_sample(model, feeds, reference="cpu")
        compare_outputs(actual, expected, atol=1e-4)

    def test_lstm_fp16(self, model_runner):
        model, feeds = _lstm_model(
            6, 2, 8, 16, direction="bidirectional", dtype=np.float16
        )
        actual, expected = model_runner.run_sample(model, feeds, reference="cpu")
        compare_outputs(actual, expected, atol=2e-2, rtol=2e-2)

    def test_lstm_fp16_trained_scale(self, model_runner):
        """f16 arithmetic over thirty steps, at the weight scale of a trained layer.

        An f16 LSTM is evaluated in f16: every Gemm and every gate rounds to
        f16, and the projection of a step is rounded before its recurrent term
        is added. The reference evaluates the f16 node in f32 and rounds only
        its outputs. At this weight scale the two stay within a few f16
        rounding steps of each other over the whole sequence, which the
        tolerance of test_lstm_fp16 is too loose to show.
        """
        model, feeds = _lstm_model(
            30,
            4,
            64,
            128,
            direction="bidirectional",
            initial_state=True,
            dtype=np.float16,
            trained_scale=True,
        )
        actual, expected = model_runner.run_sample(model, feeds, reference="cpu")
        compare_outputs(actual, expected, atol=4e-3, rtol=4e-3)

    def test_lstm_fp16_large_preactivation(self, model_runner):
        """As test_lstm_fp16_trained_scale with W and R four times larger.

        The gate preactivations then reach the tens, where an f16 rounding
        step of a projection is several times larger and the per-op rounding
        moves furthest from the reference's f32 evaluation."""
        model, feeds = _lstm_model(
            30,
            4,
            64,
            128,
            direction="bidirectional",
            initial_state=True,
            dtype=np.float16,
            trained_scale=True,
            weight_scale=4.0,
        )
        actual, expected = model_runner.run_sample(model, feeds, reference="cpu")
        compare_outputs(actual, expected, atol=4e-3, rtol=4e-3)

    @pytest.mark.parametrize(
        "runtime_parameters", [False, True], ids=["constant", "runtime"]
    )
    def test_lstm_fp16_cancelling_bias_halves(self, model_runner, runtime_parameters):
        """f16 bias halves near the top of the f16 range that cancel.

        Wb + Rb is exactly 0. Adding the halves to the projection one at a
        time would lose X * W^T to the f16 spacing of 32 at 60000."""
        hidden = 8

        def edit(x, w, r, b):
            b[:, : 4 * hidden] = 60000
            b[:, 4 * hidden :] = -60000

        model, feeds = _lstm_model(
            6,
            2,
            8,
            hidden,
            direction="bidirectional",
            dtype=np.float16,
            runtime_parameters=runtime_parameters,
            edit=edit,
        )
        actual, expected = model_runner.run_sample(model, feeds, reference="cpu")
        compare_outputs(actual, expected, atol=2e-2, rtol=2e-2)

    @pytest.mark.parametrize("value", [np.nan, np.inf], ids=["nan", "inf"])
    @pytest.mark.parametrize("initial_state", [False, "zero"], ids=["omitted", "zero"])
    def test_lstm_nonfinite_recurrent_weight(
        self, model_runner, tmp_path, initial_state, value
    ):
        """An R with a NaN or an infinity, from a zero initial state.

        ONNX takes 0 * R as NaN in that row, so the first step is already NaN;
        dropping the recurrent Gemm of the zero state would leave it finite,
        and with an infinity every later step too."""

        def edit(x, w, r, b):
            r[0, 3, 2] = value

        model, feeds = _lstm_model(
            3, 2, 4, 5, initial_state=initial_state, outputs=("Y", "Y_h"), edit=edit
        )
        _compare_nonfinite(
            *_run_against_onnx_reference(model_runner, tmp_path, model, feeds)
        )

    @pytest.mark.parametrize("initial_state", [False, "zero"], ids=["omitted", "zero"])
    def test_lstm_infinite_input_zero_state(
        self, model_runner, tmp_path, initial_state
    ):
        """An infinite input that meets a zero weight in the forget block.

        f is then NaN in the first step while i and g are finite, and ONNX
        takes f * 0 as NaN: C_1 is NaN, which leaving out the forget product
        of the zero initial_c would not give."""
        hidden = 5

        def edit(x, w, r, b):
            x[0, 0, 1] = np.inf
            w[0, 2 * hidden : 3 * hidden, 1] = 0

        model, feeds = _lstm_model(
            3,
            2,
            4,
            hidden,
            initial_state=initial_state,
            outputs=("Y", "Y_h"),
            edit=edit,
        )
        _compare_nonfinite(
            *_run_against_onnx_reference(model_runner, tmp_path, model, feeds)
        )

    @pytest.mark.parametrize("direction", ["forward", "bidirectional"])
    def test_lstm_runtime_parameters(self, model_runner, direction):
        """W, R and B as graph inputs: nothing is sliced at compile time."""
        model, feeds = _lstm_model(
            4,
            2,
            5,
            6,
            direction=direction,
            initial_state=True,
            runtime_parameters=True,
        )
        actual, expected = model_runner.run_sample(model, feeds, reference="cpu")
        compare_outputs(actual, expected, atol=1e-4)

    @pytest.mark.parametrize("direction", ["forward", "bidirectional"])
    def test_lstm_symbolic_state(self, model_runner, direction):
        """Initial states whose declared extents are all symbolic."""
        model, feeds = _lstm_model(
            4, 3, 5, 6, direction=direction, initial_state=True, symbolic_state=True
        )
        actual, expected = model_runner.run_sample(model, feeds, reference="cpu")
        compare_outputs(actual, expected, atol=1e-4)

    @pytest.mark.parametrize("batch", [1, 3])
    @pytest.mark.parametrize("direction", ["forward", "reverse", "bidirectional"])
    def test_lstm_dynamic_batch_omitted_state(self, model_runner, direction, batch):
        """A batch known only at run time, with initial_h and initial_c omitted.

        The EP passes R as an external constant whose values the conversion
        cannot read, so 0 * R^T of the zero initial_h is kept, as one [1, 4H]
        row added to the first step; the zero initial_c is never materialized.
        Nothing needs the batch at compile time."""
        model, feeds = _lstm_model(
            6, batch, 5, 8, direction=direction, dynamic_batch=True
        )
        actual, expected = model_runner.run_sample(model, feeds, reference="cpu")
        compare_outputs(actual, expected, atol=1e-4)

    @pytest.mark.parametrize("batch", [1, 3])
    def test_lstm_stacked_dynamic_batch(self, model_runner, batch):
        """Two stacked batch-first layers over a batch known only at run time."""
        seq, input_size, hidden = 8, 12, 16
        model = _stacked_batch_first_model(seq, input_size, hidden)
        rng = np.random.default_rng(11)
        x = rng.uniform(-1, 1, [batch, seq, input_size]).astype(np.float32)
        actual, expected = model_runner.run_sample(model, [x], reference="cpu")
        compare_outputs(actual, expected, atol=1e-4)

    @pytest.mark.parametrize("direction", ["forward", "bidirectional"])
    def test_lstm_rocmlir(
        self, model_runner, monkeypatch, request, tmp_path, direction
    ):
        """With the rocMLIR path on, the Gemms of the unrolled steps are kernels."""
        dll = request.config.getoption("--ep-dll")
        if not dll or not _dll_contains(Path(dll), _ROCMLIR_BUILD_MARKER):
            pytest.skip(
                "EP was built without ENABLE_ROCMLIRTRITON; "
                "HIPDNN_EP_ROCMLIR would not run the rocMLIR fusion"
            )
        report = tmp_path / "fusion.jsonl"
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR", "1")
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR_FUSION_REPORT", str(report))
        model, feeds = _lstm_model(
            4, 2, 16, 32, direction=direction, initial_state=True
        )
        actual, expected = model_runner.run_sample(model, feeds, reference="cpu")

        # One JSON line per kernel and per host function. Without the report
        # the fusion did not run, and the comparison below would only show
        # that the HIP kernels are right.
        assert report.is_file(), "the rocMLIR fusion wrote no report"
        records = [json.loads(line) for line in report.read_text().splitlines() if line]
        kernels = [r for r in records if r.get("kind") == "kernel"]
        host_gemms = sum(
            r.get("ops", {}).get("hip.gemm", 0)
            for r in records
            if r.get("kind") == "host"
        )
        assert kernels, "the rocMLIR fusion formed no kernel"
        assert host_gemms == 0, f"{host_gemms} Gemm(s) were left on the HIP kernels"
        compare_outputs(actual, expected, atol=1e-4)

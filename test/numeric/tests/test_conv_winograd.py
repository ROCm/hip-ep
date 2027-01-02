#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Numeric checks for fp16 3x3 convs run as fused Winograd F(2x2, 3x3) kernels.

With HIPDNN_EP_ROCMLIR=1, on gfx1151, gfx1200 and gfx1201 by default and on
gfx117x (gfx1170-gfx1172) and the other gfx12 parts with HIPDNN_EP_WINOGRAD=1
(HIPDNN_EP_WINOGRAD=0 turns it off), an fp16
3x3 stride-1 pad-1 conv that the shape gate admits, with the LeakyRelu or ReLU
that alone consumes it, runs as one hip.winograd_conv kernel compiled ahead of
time. These cases cover each epilogue (bias + LeakyRelu, ReLU without a bias,
bias alone), odd spatial sizes (partial 2x2 output tiles), a batch of two, an
input channel count that is not a multiple of 16, and small images whose
output has few tiles. The reference is the ORT CPU EP.

The kernel reads a few bytes before and after its input (guard bytes), so its
input must live in a runtime memory pool. A graph input reaches the conv
through a pooled copy; the pooled cases feed the conv from a Relu or an Add
instead, so the conv reads a buffer the pool planner placed, possibly at
either end of a pool. Those cases also check the corner output tiles, the
ones a lost edge load would corrupt, element by element, and that the conv
was configured as exactly one Winograd conv. One case also returns the conv
input as a graph output (a runtime-owned buffer, copied).

Winograd accumulates in fp32 through WMMA but transforms the input in fp16,
so the tolerance is that of an fp16 conv.

The module runs unless Winograd is switched off. The compiler decides from
the GPU whether a conv becomes a Winograd conv, so a case that requires one
skips when the compiled IR has none and nothing says it must: that is a GPU
without the kernels, or a gfx117x / gfx12 part whose parameter set leaves
Winograd off and without the opt-in. With HIPDNN_EP_WINOGRAD set on, or
ROCK_ARCH naming gfx1151, gfx1200 or gfx1201, a missing Winograd conv is a
failure.

The channels-last layout (HIPDNN_EP_ROCMLIR_CHANNELS_LAST, on by default on
gfx1150-gfx1153, gfx117x, gfx1200 and gfx1201; gfx1150, gfx1152 and gfx1153
have no Winograd kernels, and gfx117x runs Winograd only when opted in)
changes which convs the gate admits and which instance runs them.
The cases that test the kernel as such run with the layout off (the fixture
below sets the switch to 0); the classes at the end turn it on and compare
with the layout off.
"""

import os
import re

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import bitwise_equal, compare_outputs
from framework.conv_layout_params import (
    has_layout_forms,
    has_view_reads,
    layout_set,
    loads_behind_winograd,
    loads_nhwc,
)
from framework.onnx_utils import make_model_from_nodes

# HIPDNN_EP_WINOGRAD as the compiler reads it (winogradRequested in
# lib/Compiler/CompilerDriver.cpp): unset is on for gfx1151, gfx1200 and
# gfx1201, empty and the usual negatives are off, anything else is on wherever
# the kernels exist.
_WINOGRAD_ENV = os.environ.get("HIPDNN_EP_WINOGRAD")
_WINOGRAD_OFF = _WINOGRAD_ENV is not None and _WINOGRAD_ENV.lower() in (
    "",
    "0",
    "false",
    "off",
    "no",
)

pytestmark = pytest.mark.skipif(
    os.environ.get("HIPDNN_EP_ROCMLIR") != "1" or _WINOGRAD_OFF,
    reason="Winograd convs run only with HIPDNN_EP_ROCMLIR=1 and without "
    "HIPDNN_EP_WINOGRAD=0",
)


@pytest.fixture(autouse=True)
def _layout_off(monkeypatch):
    """The layout off unless a test turns it on: the gate and the instances are then those of the channels-first
    path, whatever the arch's default is."""
    monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", "0")


def _winograd_required():
    """Whether a missing Winograd conv is a failure, not a GPU without the
    kernels: the variable is set on, or ROCK_ARCH names an arch with a
    parameter set that has Winograd on by default."""
    arch = os.environ.get("ROCK_ARCH", "").split(":")[0]
    return bool(_WINOGRAD_ENV) or arch in (
        "gfx1151",
        "gfx1200",
        "gfx1201",
    )


def _make_model(n, in_c, out_c, h, w, bias, activation, seed=7):
    """fp16 Conv 3x3, stride 1, pad 1, then the optional activation."""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT16, [n, in_c, h, w])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT16, [n, out_c, h, w])
    rng = np.random.default_rng(seed)
    scale = 1.0 / np.sqrt(9.0 * in_c)
    inits = [
        numpy_helper.from_array(
            rng.uniform(-scale, scale, [out_c, in_c, 3, 3]).astype(np.float16), "w"
        )
    ]
    conv_inputs = ["x", "w"]
    if bias:
        inits.append(
            numpy_helper.from_array(
                rng.uniform(-0.5, 0.5, [out_c]).astype(np.float16), "b"
            )
        )
        conv_inputs.append("b")
    conv_out = "y" if activation == "none" else "c"
    nodes = [
        helper.make_node(
            "Conv",
            conv_inputs,
            [conv_out],
            kernel_shape=[3, 3],
            strides=[1, 1],
            pads=[1, 1, 1, 1],
            dilations=[1, 1],
            group=1,
        )
    ]
    if activation == "leaky_relu":
        nodes.append(helper.make_node("LeakyRelu", ["c"], ["y"], alpha=0.2))
    elif activation == "relu":
        nodes.append(helper.make_node("Relu", ["c"], ["y"]))
    return make_model_from_nodes(nodes, [x], [y], initializers=inits)


class TestConvWinograd:
    @pytest.mark.parametrize(
        "n,in_c,out_c,h,w,bias,activation",
        [
            (1, 64, 64, 72, 84, True, "leaky_relu"),
            (1, 32, 48, 33, 45, False, "relu"),
            (1, 48, 48, 64, 64, True, "none"),
            (2, 32, 32, 40, 24, True, "leaky_relu"),
            (1, 24, 40, 17, 19, True, "leaky_relu"),
            (1, 112, 112, 96, 112, True, "leaky_relu"),
            # Few output tiles, where channel-split configurations compete.
            (1, 456, 456, 12, 21, True, "leaky_relu"),
            (1, 768, 128, 36, 36, True, "none"),
        ],
    )
    def test_winograd_conv(self, model_runner, n, in_c, out_c, h, w, bias, activation):
        model = _make_model(n, in_c, out_c, h, w, bias, activation)
        rng = np.random.default_rng(123)
        x = rng.uniform(-1.0, 1.0, [n, in_c, h, w]).astype(np.float16)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=2e-2, rtol=2e-2, cos_threshold=0.999)


def _make_pooled_model(n, in_c, out_c, h, w, pre, input_is_output=False, seed=11):
    """x -> Relu or Add(const) -> fp16 Conv 3x3 + bias, so the conv input is a
    pooled intermediate rather than a graph input. With input_is_output the
    Relu result is also a graph output."""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT16, [n, in_c, h, w])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT16, [n, out_c, h, w])
    rng = np.random.default_rng(seed)
    scale = 1.0 / np.sqrt(9.0 * in_c)
    inits = [
        numpy_helper.from_array(
            rng.uniform(-scale, scale, [out_c, in_c, 3, 3]).astype(np.float16), "w"
        ),
        numpy_helper.from_array(
            rng.uniform(-0.5, 0.5, [out_c]).astype(np.float16), "b"
        ),
    ]
    if pre == "relu":
        nodes = [helper.make_node("Relu", ["x"], ["p"])]
    else:
        inits.append(
            numpy_helper.from_array(
                rng.uniform(-0.5, 0.5, [1, in_c, 1, 1]).astype(np.float16), "a"
            )
        )
        nodes = [helper.make_node("Add", ["x", "a"], ["p"])]
    nodes.append(
        helper.make_node(
            "Conv",
            ["p", "w", "b"],
            ["y"],
            kernel_shape=[3, 3],
            strides=[1, 1],
            pads=[1, 1, 1, 1],
            dilations=[1, 1],
            group=1,
        )
    )
    outputs = [y]
    if input_is_output:
        outputs.append(
            helper.make_tensor_value_info("p", TensorProto.FLOAT16, [n, in_c, h, w])
        )
    return make_model_from_nodes(nodes, [x], outputs, initializers=inits)


# The compiled IR (HIPDNN_EP_IR_DUMP_PATH) shows each conv that runs as a
# Winograd kernel as one hip.winograd_conv with its configuration attributes
# (assignWinogradConfigs, lib/Compiler/WinogradKernel.cpp). Without this check
# a conv the gate rejected would run as an ordinary rocMLIR conv and the
# guard-byte cases would pass without exercising the guard path. The IR dump
# is a file the EP writes, unlike its stderr log, which pytest's capture does
# not see on Windows (the EP's static C runtime keeps its own stderr handle).
_WINOGRAD_OP = re.compile(r"hip\.winograd_conv\(.*?\{([^}]*)\}")
_RESIDUAL_OP = re.compile(r"hip\.winograd_conv\([^\n]*\bresidual\(")
_WINOGRAD_ATTRS = [
    ("nw", "waves", "0"),
    ("fe", "fold_at_end", "false"),
    ("ft", "full_transform", "false"),
]


def _winograd_config(attrs):
    """The configuration of one hip.winograd_conv, from its attribute dict
    (default-valued attributes are not printed), as "nw=.. fe=.. ft=..".
    """
    values = {}
    for item in attrs.split(","):
        name, _, value = item.partition("=")
        values[name.strip()] = value.split(":")[0].strip()
    parts = []
    for short, name, default in _WINOGRAD_ATTRS:
        value = values.get(name, default)
        if value in ("true", "false"):
            value = "1" if value == "true" else "0"
        parts.append(f"{short}={value}")
    return " ".join(parts)


def _run_expecting_one_winograd(
    model_runner, monkeypatch, tmp_path, model, x, attrs=None, reference="cache"
):
    """Run the sample with the compiled IR dumped, assert that exactly one
    conv was configured as a Winograd kernel and return its config. With
    `attrs` (a dict), also fill it with that op's raw attributes."""
    dump_dir = tmp_path / "ir"
    dump_dir.mkdir(exist_ok=True)
    for old in dump_dir.glob("*.mlir"):
        old.unlink()
    monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(dump_dir / "ir.mlir"))
    monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
    inputs = x if isinstance(x, list) else [x]
    actual, expected = model_runner.run_sample(model, inputs, reference=reference)
    dumps = sorted(dump_dir.glob("*.mlir"))
    assert dumps, "HIPDNN_EP_IR_DUMP_PATH produced no IR"
    ir = dumps[0].read_text(encoding="utf-8", errors="replace")
    # The dump repeats the module after each pass that changed it; count the
    # ops in the last one that still has them.
    sections = [s for s in ir.split("// IR Dump After") if "hip.winograd_conv(" in s]
    ir = sections[-1] if sections else ir
    configured = _WINOGRAD_OP.findall(ir)
    if not configured and not _winograd_required():
        pytest.skip(
            "no Winograd conv in the compiled IR: Winograd is on by default "
            "on gfx1151, gfx1200 and gfx1201 only (HIPDNN_EP_WINOGRAD=1 requires it)"
        )
    assert len(configured) == 1, (
        f"expected one Winograd conv, the compiled IR has {len(configured)}"
    )
    if attrs is not None:
        attrs["_residual"] = len(_RESIDUAL_OP.findall(ir))
        for item in configured[0].split(","):
            name, _, value = item.partition("=")
            attrs[name.strip()] = value.split(":")[0].strip()
    return actual, expected, _winograd_config(configured[0])


def _check_corner_tiles(actual, expected, n, h, w, atol=2e-2):
    """Per-element check of the top-left 2x2 tile of image 0 and the
    bottom-right tiles of image n-1: the outputs whose input rows start
    before or end after the input tensor."""
    a = np.asarray(actual, dtype=np.float32)
    e = np.asarray(expected, dtype=np.float32)
    corners = [
        (a[0, :, 0:2, 0:2], e[0, :, 0:2, 0:2]),
        (
            a[n - 1, :, max(h - 4, 0) :, max(w - 2, 0) :],
            e[n - 1, :, max(h - 4, 0) :, max(w - 2, 0) :],
        ),
    ]
    for got, want in corners:
        err = float(np.max(np.abs(got - want)))
        assert err <= atol, f"corner tile max abs error {err} > {atol}"


# A covering set rather than the full product:
# every batch size (the bad tiles are image 0's top-left and image n-1's
# bottom-right), odd/even/mixed and tiny spatial sizes (odd widths overrun the
# end by two elements, even widths by one), channel counts that are a multiple
# of 16, not one (partial last block), and large, and both producers.
_POOLED_CASES = [
    (1, 16, 16, 16, "relu"),
    (1, 24, 17, 19, "add"),
    (1, 112, 33, 45, "relu"),
    (2, 16, 12, 21, "add"),
    (2, 24, 2, 2, "relu"),
    (2, 112, 16, 16, "add"),
    (3, 16, 3, 3, "add"),
    (3, 24, 33, 45, "relu"),
    (3, 112, 17, 19, "add"),
    (3, 24, 12, 21, "relu"),
]


class TestConvWinogradPooledInput:
    @pytest.mark.parametrize("n,in_c,h,w,pre", _POOLED_CASES)
    def test_pooled_input(
        self, model_runner, monkeypatch, tmp_path, n, in_c, h, w, pre
    ):
        out_c = 32
        model = _make_pooled_model(n, in_c, out_c, h, w, pre)
        rng = np.random.default_rng(321)
        x = rng.uniform(-1.0, 1.0, [n, in_c, h, w]).astype(np.float16)
        actual, expected, _ = _run_expecting_one_winograd(
            model_runner, monkeypatch, tmp_path, model, x
        )
        compare_outputs(actual, expected, atol=2e-2, rtol=2e-2, cos_threshold=0.999)
        _check_corner_tiles(actual[0], expected[0], n, h, w)

    @pytest.mark.parametrize("n,in_c,h,w", [(1, 24, 17, 19), (2, 16, 16, 16)])
    def test_input_is_graph_output(
        self, model_runner, monkeypatch, tmp_path, n, in_c, h, w
    ):
        out_c = 32
        model = _make_pooled_model(n, in_c, out_c, h, w, "relu", input_is_output=True)
        rng = np.random.default_rng(654)
        x = rng.uniform(-1.0, 1.0, [n, in_c, h, w]).astype(np.float16)
        actual, expected, _ = _run_expecting_one_winograd(
            model_runner, monkeypatch, tmp_path, model, x
        )
        compare_outputs(actual, expected, atol=2e-2, rtol=2e-2, cos_threshold=0.999)
        _check_corner_tiles(actual[0], expected[0], n, h, w)


# No switch forces an instance: the shape picks it, and each case asserts the
# pick from the compiled IR. The rule (pickWinogradInstance,
# lib/Compiler/WinogradKernel.cpp) runs 4,1,0 (waves, fold_at_end,
# full_transform) below N * C * K = 1.5M and 8,1,0 from there on; the gate
# keeps C * K under 700000, so the 8-wave shapes have a batch. A residual conv
# runs 8,1,0 only for C a multiple of 16, else 4,1,0. At run time a shape in
# the class (bias, even H and W, K a multiple of 8) takes the shape-class
# instance of its configuration (with the C16 flag for C a multiple of 16; the
# only one 8,1,0 has), any other shape the general one.
def _assert_waves(config, waves):
    assert config == f"nw={waves} fe=1 ft=0", config


class TestConvWinogradInstances:
    # Odd sizes and C, K that are not multiples of 16 reach every edge path of
    # each instance; the pooled input also exercises the guard bytes.
    @pytest.mark.parametrize(
        "waves,n,in_c,out_c,h,w,pre",
        [
            (4, 1, 24, 40, 17, 19, "relu"),
            (4, 2, 64, 96, 20, 22, "add"),
            (8, 13, 120, 1000, 17, 19, "relu"),
            (8, 16, 200, 472, 20, 22, "add"),
        ],
    )
    def test_instance(
        self, model_runner, monkeypatch, tmp_path, waves, n, in_c, out_c, h, w, pre
    ):
        model = _make_pooled_model(n, in_c, out_c, h, w, pre)
        rng = np.random.default_rng(987)
        x = rng.uniform(-1.0, 1.0, [n, in_c, h, w]).astype(np.float16)
        actual, expected, used = _run_expecting_one_winograd(
            model_runner, monkeypatch, tmp_path, model, x
        )
        _assert_waves(used, waves)
        compare_outputs(actual, expected, atol=2e-2, rtol=2e-2, cos_threshold=0.999)
        _check_corner_tiles(actual[0], expected[0], n, h, w)


def _make_exact_model(c, k, h, w, activation, seed=17):
    """A 3x3 conv whose Winograd arithmetic is exact: integer inputs (passed
    in by the caller) and dyadic weights keep every fp16 transform and every
    fp32 product and sum exact, so the kernel's accumulator equals the true
    sum. The centre tap of channel 0 is 64 and the bias -256: outputs are
    small values next to an accumulator in [64, 512], where fp16 cannot hold
    the 1/8 steps the other taps add. Adding the bias in fp16 after rounding
    the accumulator loses them; adding it to the fp32 accumulator does not."""
    rng = np.random.default_rng(seed)
    wt = (0.125 * rng.integers(-1, 2, (k, c, 3, 3))).astype(np.float16)
    wt[:, 0, 1, 1] = 64.0
    nodes = [
        helper.make_node(
            "Conv",
            ["x", "w", "b"],
            ["c" if activation != "none" else "y"],
            kernel_shape=[3, 3],
            strides=[1, 1],
            pads=[1, 1, 1, 1],
        )
    ]
    if activation == "leaky_relu":
        nodes.append(helper.make_node("LeakyRelu", ["c"], ["y"], alpha=0.1))
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, c, h, w])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, k, h, w])],
        initializers=[
            numpy_helper.from_array(wt, "w"),
            numpy_helper.from_array(np.full((k,), -256.0, np.float16), "b"),
        ],
    )


class TestConvWinogradRounding:
    """The fused epilogue adds the bias to the fp32 accumulator and scales
    LeakyRelu by its fp32 alpha, rounding once, as the CPU EP does."""

    @pytest.mark.parametrize("activation", ["none", "leaky_relu"])
    def test_epilogue_rounds_once(
        self, model_runner, monkeypatch, tmp_path, activation
    ):
        c, k, h, w = 16, 32, 20, 24
        model = _make_exact_model(c, k, h, w, activation)
        x = np.random.default_rng(5).integers(1, 9, (1, c, h, w)).astype(np.float16)
        actual, expected, _ = _run_expecting_one_winograd(
            model_runner, monkeypatch, tmp_path, model, x
        )
        # Exact up to the final rounding. Rounding the accumulator first is
        # off by 1/8 on about half the outputs; alpha rounded to fp16 moves
        # about a third of the negative ones by an ulp.
        compare_outputs(actual, expected, atol=1e-3, rtol=1e-3, cos_threshold=0.999)
        mismatch = float(np.mean(actual[0].astype(np.float16) != expected[0]))
        assert mismatch < 0.01, f"{mismatch:.3f} of the outputs differ from the CPU EP"


def _make_class_model(c, k, h, w, activation, seed=13, n=1, bias_fill=None):
    """Relu -> fp16 Conv 3x3 + bias (+ activation): a pooled input and a shape
    in the class of the shape-class instances when K is a multiple of 8 and
    H, W even. `bias_fill` ({channel: value}) overrides bias entries."""
    rng = np.random.default_rng(seed)
    scale = 1.0 / np.sqrt(9.0 * c)
    bias = rng.uniform(-0.5, 0.5, [k]).astype(np.float16)
    for channel, value in (bias_fill or {}).items():
        bias[channel] = value
    nodes = [
        helper.make_node("Relu", ["x"], ["r"]),
        helper.make_node(
            "Conv",
            ["r", "w", "b"],
            ["c" if activation != "none" else "y"],
            kernel_shape=[3, 3],
            strides=[1, 1],
            pads=[1, 1, 1, 1],
        ),
    ]
    if activation == "leaky_relu":
        nodes.append(helper.make_node("LeakyRelu", ["c"], ["y"], alpha=0.1))
    elif activation == "relu":
        nodes.append(helper.make_node("Relu", ["c"], ["y"]))
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [n, c, h, w])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [n, k, h, w])],
        initializers=[
            numpy_helper.from_array(
                rng.uniform(-scale, scale, [k, c, 3, 3]).astype(np.float16), "w"
            ),
            numpy_helper.from_array(bias, "b"),
        ],
    )


def _run_class(model_runner, monkeypatch, tmp_path, waves, model, x):
    """Run `model`, whose conv is in the shape class, and check it against the
    CPU EP; the op must allow the shape-class instance of `waves`."""
    n, _, h, w = x.shape
    attrs = {}
    actual, expected, used = _run_expecting_one_winograd(
        model_runner, monkeypatch, tmp_path, model, x, attrs
    )
    _assert_waves(used, waves)
    assert attrs.get("shape_class") == "true", attrs
    compare_outputs(actual, expected, atol=2e-2, rtol=2e-2, cos_threshold=0.999)
    _check_corner_tiles(actual[0], expected[0], n, h, w)


class TestConvWinogradShapeClass:
    """A conv in the shape class (bias, even H and W, K a multiple of 8)
    runs the shape-class instance of its configuration: with the C16 flag for
    C a multiple of 16, without it for another C (4,1,0; 8,1,0 then runs its
    general instance)."""

    @pytest.mark.parametrize("activation", ["none", "relu", "leaky_relu"])
    @pytest.mark.parametrize(
        "waves,n,c,k,h,w",
        [
            (4, 1, 32, 48, 20, 24),
            (4, 1, 24, 48, 20, 24),
            (8, 16, 2000, 48, 8, 10),
            (8, 32, 1000, 48, 8, 10),
        ],
    )
    def test_class_instance(
        self, model_runner, monkeypatch, tmp_path, activation, waves, n, c, k, h, w
    ):
        model = _make_class_model(c, k, h, w, activation, n=n)
        x = np.random.default_rng(97).uniform(-1.0, 1.0, [n, c, h, w])
        _run_class(
            model_runner, monkeypatch, tmp_path, waves, model, x.astype(np.float16)
        )

    # A batch (tile groups that span images), K = 16 (a single K block) and
    # K % 16 == 8 (a half last K block), with C a multiple of 16 and not.
    @pytest.mark.parametrize(
        "waves,n,c,k,h,w",
        [
            (4, 2, 32, 48, 18, 22),
            (4, 2, 24, 32, 18, 22),
            (4, 1, 32, 16, 18, 22),
            (4, 3, 24, 16, 18, 22),
            (4, 1, 32, 24, 18, 22),
            (4, 2, 24, 40, 18, 22),
            (8, 47, 2000, 16, 8, 10),
            (8, 32, 2000, 24, 8, 10),
        ],
    )
    def test_class_instance_batch_and_k16(
        self, model_runner, monkeypatch, tmp_path, waves, n, c, k, h, w
    ):
        model = _make_class_model(c, k, h, w, "leaky_relu", n=n)
        x = np.random.default_rng(131).uniform(-1.0, 1.0, [n, c, h, w])
        _run_class(
            model_runner, monkeypatch, tmp_path, waves, model, x.astype(np.float16)
        )


class TestConvWinogradNonFinite:
    """The epilogue's activation follows ONNX on non-finite values: ReLU of
    +inf (here an infinite bias) is +inf, ReLU of -inf is 0 and a NaN stays
    NaN, in the shape-class instances (even H), the general ones (odd H) and
    the residual ones."""

    @pytest.mark.parametrize("waves,n,c", [(4, 1, 32), (8, 47, 2000)])
    @pytest.mark.parametrize("h", [8, 9])
    def test_relu_of_inf_and_nan(
        self, model_runner, monkeypatch, tmp_path, waves, n, c, h
    ):
        k, w = 16, 10
        model = _make_class_model(
            c, k, h, w, "relu", n=n, bias_fill={3: np.inf, 5: np.nan}
        )
        x = np.random.default_rng(71).uniform(-1.0, 1.0, [n, c, h, w])
        actual, expected, used = _run_expecting_one_winograd(
            model_runner, monkeypatch, tmp_path, model, x.astype(np.float16)
        )
        _assert_waves(used, waves)
        got = np.asarray(actual[0]).astype(np.float32)
        ref = np.asarray(expected[0]).astype(np.float32)
        assert np.all(np.isposinf(ref[:, 3])) and np.all(np.isposinf(got[:, 3]))
        assert np.all(np.isnan(ref[:, 5])) and np.all(np.isnan(got[:, 5]))
        rest = [i for i in range(k) if i not in (3, 5)]
        np.testing.assert_allclose(got[:, rest], ref[:, rest], atol=2e-2, rtol=2e-2)

    @pytest.mark.parametrize("waves,n,c", [(4, 1, 32), (8, 47, 2000)])
    @pytest.mark.parametrize("h", [8, 9])
    @pytest.mark.parametrize("activation", ["relu", "leaky_relu", "none"])
    def test_negative_inf(
        self, model_runner, monkeypatch, tmp_path, activation, waves, n, c, h
    ):
        """A -inf bias: ReLU gives 0 (max(0, x)), LeakyRelu and no activation
        give -inf, and the other channels are unchanged."""
        k, w = 16, 10
        model = _make_class_model(
            c, k, h, w, activation, n=n, bias_fill={3: -np.inf, 5: np.nan}
        )
        x = np.random.default_rng(71).uniform(-1.0, 1.0, [n, c, h, w])
        actual, expected, used = _run_expecting_one_winograd(
            model_runner, monkeypatch, tmp_path, model, x.astype(np.float16)
        )
        _assert_waves(used, waves)
        got = np.asarray(actual[0]).astype(np.float32)
        ref = np.asarray(expected[0]).astype(np.float32)
        if activation == "relu":
            assert np.all(ref[:, 3] == 0) and np.all(got[:, 3] == 0), got[:, 3]
        else:
            assert np.all(np.isneginf(ref[:, 3])) and np.all(np.isneginf(got[:, 3]))
        assert np.all(np.isnan(ref[:, 5])) and np.all(np.isnan(got[:, 5]))
        rest = [i for i in range(k) if i not in (3, 5)]
        np.testing.assert_allclose(got[:, rest], ref[:, rest], atol=2e-2, rtol=2e-2)

    @pytest.mark.parametrize("h", [6, 7])
    def test_relu_of_negative_inf_zero_conv(
        self, model_runner, monkeypatch, tmp_path, h
    ):
        """Zero input and weights with a -inf bias: neither transform is
        involved, and Conv -> Relu is 0 everywhere."""
        c = k = 16
        w = 6
        nodes = [
            helper.make_node(
                "Conv", ["x", "w", "b"], ["c"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
            ),
            helper.make_node("Relu", ["c"], ["y"]),
        ]
        model = make_model_from_nodes(
            nodes,
            [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, c, h, w])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, k, h, w])],
            initializers=[
                numpy_helper.from_array(np.zeros([k, c, 3, 3], np.float16), "w"),
                numpy_helper.from_array(np.full([k], -np.inf, np.float16), "b"),
            ],
        )
        actual, expected, _ = _run_expecting_one_winograd(
            model_runner,
            monkeypatch,
            tmp_path,
            model,
            np.zeros([1, c, h, w], np.float16),
        )
        got = np.asarray(actual[0]).astype(np.float32)
        assert np.all(np.asarray(expected[0]) == 0)
        assert np.all(got == 0), got

    @pytest.mark.parametrize(
        "waves,n,c,k,h,w", [(4, 2, 32, 48, 20, 24), (8, 16, 2000, 48, 8, 10)]
    )
    @pytest.mark.parametrize("tail", ["relu_add", "relu_add_relu", "add_leaky", "rrdb"])
    def test_residual_negative_inf(
        self, model_runner, monkeypatch, tmp_path, tail, waves, n, c, k, h, w
    ):
        """The residual epilogue with a -inf and a NaN bias: a ReLU before the
        add gives 0 + r, the other tails follow the CPU EP's infinities."""
        rng = np.random.default_rng(103)
        x = rng.uniform(-1.0, 1.0, [n, c, h, w]).astype(np.float16)
        r = rng.uniform(-1.0, 1.0, [n, k, h, w]).astype(np.float16)
        model = _make_residual_model(
            n, c, k, h, w, tail, bias_fill={3: -np.inf, 5: np.nan}
        )
        attrs = {}
        actual, expected, used = _run_expecting_one_winograd(
            model_runner, monkeypatch, tmp_path, model, [x, r], attrs
        )
        _assert_waves(used, waves)
        assert attrs["_residual"] == 1, "the residual add was not fused"
        got = np.asarray(actual[0]).astype(np.float32)
        ref = np.asarray(expected[0]).astype(np.float32)
        assert np.all(np.isnan(ref[:, 5])) and np.all(np.isnan(got[:, 5]))
        if tail.startswith("relu_add"):
            assert np.all(np.isfinite(ref[:, 3])) and np.all(np.isfinite(got[:, 3]))
        else:
            assert np.all(np.isneginf(ref[:, 3])) and np.all(np.isneginf(got[:, 3]))
        rest = [i for i in range(k) if i != 5]
        finite = np.isfinite(ref[:, rest])
        np.testing.assert_array_equal(np.isfinite(got[:, rest]), finite)
        np.testing.assert_allclose(
            got[:, rest][finite], ref[:, rest][finite], atol=2e-2, rtol=2e-2
        )


def _make_range_model(c, k, h, w, wts):
    """fp16 Conv 3x3 (no bias) with the given filter."""
    return make_model_from_nodes(
        [
            helper.make_node(
                "Conv", ["x", "w"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
            )
        ],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, c, h, w])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, k, h, w])],
        initializers=[numpy_helper.from_array(wts.astype(np.float16), "w")],
    )


class TestConvWinogradValueRange:
    """The Winograd conv is finite wherever the direct fp16 conv is: the
    kernel works on the input and the filter scaled by 1/4, so that neither
    fp16 transform (sums of four inputs, 2.25 times a weight) can overflow,
    and scales the fp32 accumulators back by 16."""

    def test_input_transform_sum_of_four(self, model_runner, monkeypatch, tmp_path):
        """The transformed input value 4 * 20000 = 80000 is above the fp16
        maximum; the conv output (32 at [0, 0, 2, 2]) is far inside it."""
        c = k = 16
        h = w = 6
        x = np.zeros([1, c, h, w], np.float16)
        v = np.array([1, 0, -1, 0], np.float32)
        x[0, :, 1:5, 1:5] = (20000.0 * np.outer(v, v)).astype(np.float16)
        wts = np.zeros([k, c, 3, 3], np.float16)
        wts[:, :, 0, 0] = np.float16(1e-4)
        actual, expected, _ = _run_expecting_one_winograd(
            model_runner, monkeypatch, tmp_path, _make_range_model(c, k, h, w, wts), x
        )
        got = np.asarray(actual[0]).astype(np.float64)
        ref = _conv_exact(x, wts)
        assert abs(ref[0, 0, 2, 2] - 32.0) < 0.1
        assert np.all(np.isfinite(got)), "the Winograd conv overflowed"
        np.testing.assert_allclose(got, ref, atol=2e-2, rtol=2e-3)
        np.testing.assert_allclose(
            got, np.asarray(expected[0]).astype(np.float64), atol=2e-2, rtol=2e-3
        )

    @pytest.mark.parametrize("c,k,h,w", [(16, 16, 6, 6), (40, 24, 9, 11)])
    @pytest.mark.parametrize("peak", [16400.0, 40000.0, 65504.0])
    def test_large_finite_inputs(
        self, model_runner, monkeypatch, tmp_path, peak, c, k, h, w
    ):
        """Inputs up to the fp16 maximum, in a checkerboard of signs (the
        pattern that maximises the transformed values), and small weights."""
        rng = np.random.default_rng(211)
        sign = np.where((np.indices([h, w]).sum(axis=0) % 2) == 0, 1.0, -1.0)
        x = (peak * sign * rng.uniform(0.5, 1.0, [1, c, h, w])).astype(np.float16)
        wts = rng.uniform(-1.0, 1.0, [k, c, 3, 3]) * (1e-2 / c)
        wts = wts.astype(np.float16)
        actual, _, _ = _run_expecting_one_winograd(
            model_runner, monkeypatch, tmp_path, _make_range_model(c, k, h, w, wts), x
        )
        got = np.asarray(actual[0]).astype(np.float64)
        ref = _conv_exact(x, wts)
        assert np.all(np.abs(ref) < 65504.0)
        assert np.all(np.isfinite(got)), "the Winograd conv overflowed"
        rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
        assert rel < 4e-3, f"rel_l2 {rel:.2e}"

    def test_small_inputs(self, model_runner, monkeypatch, tmp_path):
        """Inputs near the smallest normal fp16 values: the scaled input is
        subnormal, and the result stays within the fp16 rounding of the
        output."""
        c, k, h, w = 32, 32, 12, 14
        rng = np.random.default_rng(223)
        x = rng.uniform(-2e-4, 2e-4, [1, c, h, w]).astype(np.float16)
        wts = rng.uniform(-1.0, 1.0, [k, c, 3, 3]).astype(np.float16)
        actual, _, _ = _run_expecting_one_winograd(
            model_runner, monkeypatch, tmp_path, _make_range_model(c, k, h, w, wts), x
        )
        got = np.asarray(actual[0]).astype(np.float64)
        ref = _conv_exact(x, wts)
        rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
        assert rel < 4e-3, f"rel_l2 {rel:.2e}"

    @pytest.mark.parametrize("c,k,h,w", [(16, 16, 6, 6), (40, 24, 9, 11)])
    @pytest.mark.parametrize("peak", [14600.0, 30000.0, 65504.0])
    def test_large_finite_weights(
        self, model_runner, monkeypatch, tmp_path, peak, c, k, h, w
    ):
        """Weights up to the fp16 maximum with the signs that maximise the
        transformed filter (2.25 times a weight), and small inputs."""
        rng = np.random.default_rng(227)
        sign = np.where((np.indices([3, 3]).sum(axis=0) % 2) == 0, 1.0, -1.0)
        wts = (peak * sign * rng.uniform(0.5, 1.0, [k, c, 3, 3])).astype(np.float16)
        x = (rng.uniform(-1.0, 1.0, [1, c, h, w]) * (1e-2 / c)).astype(np.float16)
        actual, _, _ = _run_expecting_one_winograd(
            model_runner, monkeypatch, tmp_path, _make_range_model(c, k, h, w, wts), x
        )
        got = np.asarray(actual[0]).astype(np.float64)
        ref = _conv_exact(x, wts)
        assert np.all(np.abs(ref) < 65504.0)
        assert np.all(np.isfinite(got)), "the Winograd conv overflowed"
        rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
        assert rel < 4e-3, f"rel_l2 {rel:.2e}"

    def test_small_weights(self, model_runner, monkeypatch, tmp_path):
        """Weights near the smallest normal fp16 values: the scaled filter is
        subnormal, and the result stays within the fp16 rounding of the
        output."""
        c, k, h, w = 32, 32, 12, 14
        rng = np.random.default_rng(229)
        wts = rng.uniform(-2e-4, 2e-4, [k, c, 3, 3]).astype(np.float16)
        x = rng.uniform(-1.0, 1.0, [1, c, h, w]).astype(np.float16)
        actual, _, _ = _run_expecting_one_winograd(
            model_runner, monkeypatch, tmp_path, _make_range_model(c, k, h, w, wts), x
        )
        got = np.asarray(actual[0]).astype(np.float64)
        ref = _conv_exact(x, wts)
        rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
        assert rel < 4e-3, f"rel_l2 {rel:.2e}"


class TestConvWinogradGridZ:
    """Tile groups past the grid's y limit (65535) continue in z. A
    4096 x 4104 image has 2048 * 2052 tiles, 65664 groups of 64 (4 waves): two
    z slices, the second with surplus work groups that have no tiles."""

    def test_grid_z_continuation(self, model_runner, monkeypatch, tmp_path):
        n, c, k, h, w = 1, 8, 8, 4096, 4104
        model = _make_class_model(c, k, h, w, "leaky_relu", n=n)
        x = np.random.default_rng(211).uniform(-1.0, 1.0, [n, c, h, w])
        # The CPU reference is not cached: the tensors are 270 MB each.
        actual, expected, used = _run_expecting_one_winograd(
            model_runner,
            monkeypatch,
            tmp_path,
            model,
            x.astype(np.float16),
            reference="cpu",
        )
        _assert_waves(used, 4)
        compare_outputs(actual, expected, atol=2e-2, rtol=2e-2, cos_threshold=0.999)
        _check_corner_tiles(actual[0], expected[0], n, h, w)


# The residual tails that hip-winograd-conv takes into the op, as
# (activation before the add, scale, activation after the add).
_RESIDUAL_TAILS = {
    "add": (None, None, None),
    "relu_add": ("relu", None, None),
    "add_leaky": (None, None, "leaky_relu"),
    "rrdb": ("leaky_relu", 0.2, None),
    "relu_add_relu": ("relu", None, "relu"),
    "leaky_scale_add_leaky": ("leaky_relu", 0.5, "leaky_relu"),
}


def _act_node(kind, src, dst):
    if kind == "relu":
        return helper.make_node("Relu", [src], [dst])
    return helper.make_node("LeakyRelu", [src], [dst], alpha=0.1)


def _make_residual_model(
    n, c, k, h, w, tail, with_residual=True, seed=29, bias_fill=None
):
    """Relu -> fp16 Conv 3x3 + bias, then the tail: [act] -> [Mul scale] ->
    Add(r) -> [act], r a second input [n, k, h, w]. With_residual False stops
    after the first activation (the conv output y1 the add would read).
    `bias_fill` ({channel: value}) overrides bias entries."""
    pre, scale, post = _RESIDUAL_TAILS[tail]
    rng = np.random.default_rng(seed)
    wscale = 1.0 / np.sqrt(9.0 * c)
    bias = rng.uniform(-0.5, 0.5, [k]).astype(np.float16)
    for channel, value in (bias_fill or {}).items():
        bias[channel] = value
    inits = [
        numpy_helper.from_array(
            rng.uniform(-wscale, wscale, [k, c, 3, 3]).astype(np.float16), "w"
        ),
        numpy_helper.from_array(bias, "b"),
    ]
    nodes = [
        helper.make_node("Relu", ["x"], ["xr"]),
        helper.make_node(
            "Conv", ["xr", "w", "b"], ["c"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
        ),
    ]
    v = "c"
    if pre:
        nodes.append(_act_node(pre, v, "a1"))
        v = "a1"
    inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [n, c, h, w])]
    if with_residual:
        if scale is not None:
            inits.append(numpy_helper.from_array(np.array([scale], np.float16), "s"))
            nodes.append(helper.make_node("Mul", [v, "s"], ["m"]))
            v = "m"
        nodes.append(helper.make_node("Add", [v, "r"], ["s1"]))
        v = "s1"
        if post:
            nodes.append(_act_node(post, v, "a2"))
            v = "a2"
        inputs.append(
            helper.make_tensor_value_info("r", TensorProto.FLOAT16, [n, k, h, w])
        )
    nodes.append(helper.make_node("Identity", [v], ["y"]))
    return make_model_from_nodes(
        nodes,
        inputs,
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [n, k, h, w])],
        initializers=inits,
    )


def _ulp16(values):
    """The fp16 spacing at |values| (float64)."""
    return np.spacing(np.abs(values).astype(np.float16)).astype(np.float64)


class TestConvWinogradResidual:
    """conv + bias -> [act] -> [* scale] -> + r -> [act] runs as one residual
    instance: r = 0 without a scale or activations matches the unfused ops
    exactly, any r stays within the rounding of the unfused intermediate, and
    the result matches the CPU EP."""

    @pytest.mark.parametrize(
        "waves,n,c,k,h,w", [(4, 2, 32, 48, 20, 24), (8, 16, 2000, 48, 8, 10)]
    )
    @pytest.mark.parametrize("tail", sorted(_RESIDUAL_TAILS))
    def test_residual_instance(
        self, model_runner, monkeypatch, tmp_path, tail, waves, n, c, k, h, w
    ):
        self._check_residual(
            model_runner, monkeypatch, tmp_path, waves, tail, n, c, k, h, w
        )

    @pytest.mark.parametrize("n,c,k,h,w", [(1, 40, 32, 12, 14), (47, 1000, 32, 8, 10)])
    @pytest.mark.parametrize("tail", ["add", "add_leaky", "rrdb"])
    def test_residual_c_not_16(
        self, model_runner, monkeypatch, tmp_path, tail, n, c, k, h, w
    ):
        """C % 16 == 8 (like 216) runs the 4,1,0 residual instance without
        the C16 flag, also when the rule picks 8,1,0 (the second shape)."""
        self._check_residual(
            model_runner, monkeypatch, tmp_path, 4, tail, n, c, k, h, w
        )

    @pytest.mark.parametrize("tail", ["add_leaky", "rrdb"])
    def test_residual_odd_c(self, model_runner, monkeypatch, tmp_path, tail):
        """An odd C (a concat-fed conv) also fuses the residual add."""
        self._check_residual(
            model_runner, monkeypatch, tmp_path, 4, tail, 1, 49, 32, 12, 14
        )

    @pytest.mark.parametrize("tail", ["add", "add_leaky", "rrdb"])
    @pytest.mark.parametrize(
        "waves,n,c,k,h,w",
        [(4, 1, 32, 24, 12, 14), (4, 1, 40, 40, 12, 14), (8, 32, 2000, 24, 8, 10)],
    )
    def test_residual_k_not_16(
        self, model_runner, monkeypatch, tmp_path, tail, waves, n, c, k, h, w
    ):
        """K % 16 == 8 (like 216): the last K block is half, and the residual
        add still fuses."""
        self._check_residual(
            model_runner, monkeypatch, tmp_path, waves, tail, n, c, k, h, w
        )

    def _check_residual(
        self, model_runner, monkeypatch, tmp_path, waves, tail, n, c, k, h, w
    ):
        rng = np.random.default_rng(101)
        x = rng.uniform(-1.0, 1.0, [n, c, h, w]).astype(np.float16)
        r = rng.uniform(-1.0, 1.0, [n, k, h, w]).astype(np.float16)
        model = _make_residual_model(n, c, k, h, w, tail)
        attrs = {}
        fused, expected, config = _run_expecting_one_winograd(
            model_runner, monkeypatch, tmp_path, model, [x, r], attrs
        )
        _assert_waves(config, waves)
        assert attrs["_residual"] == 1, "the residual add was not fused"
        compare_outputs(fused, expected, atol=2e-2, rtol=2e-2, cos_threshold=0.999)

        # Against the unfused conv output y1 (the same instance's arithmetic,
        # rounded to half), finished in float64.
        pre, scale, post = _RESIDUAL_TAILS[tail]
        y1_model = _make_residual_model(n, c, k, h, w, tail, with_residual=False)
        y1, _, y1_config = _run_expecting_one_winograd(
            model_runner, monkeypatch, tmp_path, y1_model, [x]
        )
        if y1_config != config:
            # The rule's 8,1,0 has no residual instance for this C: the fused
            # op ran 4,1,0 and y1 8,1,0, so y1 is not its intermediate.
            return
        y1 = np.asarray(y1[0]).astype(np.float64)
        s = float(np.float16(scale)) if scale is not None else 1.0
        ref = y1 * s + r.astype(np.float64)
        slope = 1.0
        if post == "relu":
            ref = np.maximum(ref, 0.0)
        elif post == "leaky_relu":
            slope = float(np.float32(0.1))
            ref = np.maximum(ref, ref * slope)
        bound = 0.5 * _ulp16(y1) * abs(s) + 0.5 * _ulp16(ref) + 1e-6
        err = np.abs(np.asarray(fused[0]).astype(np.float64) - ref)
        worst = np.unravel_index(np.argmax(err - bound), err.shape)
        assert np.all(err <= bound), (
            f"fused output off by {err[worst]} at {worst} (bound {bound[worst]})"
        )

    @pytest.mark.parametrize("waves,n,c", [(4, 1, 16), (8, 47, 2000), (4, 1, 40)])
    def test_zero_residual_matches_unfused(
        self, model_runner, monkeypatch, tmp_path, waves, n, c
    ):
        """conv + bias + 0 fused equals the unfused conv + bias (== ignores
        the sign of zero, which the add of +0 changes)."""
        k, h, w = 16, 8, 10
        rng = np.random.default_rng(103)
        x = rng.uniform(-1.0, 1.0, [n, c, h, w]).astype(np.float16)
        r = np.zeros([n, k, h, w], np.float16)
        attrs = {}
        fused, _, config = _run_expecting_one_winograd(
            model_runner,
            monkeypatch,
            tmp_path,
            _make_residual_model(n, c, k, h, w, "add"),
            [x, r],
            attrs,
        )
        _assert_waves(config, waves)
        assert attrs["_residual"] == 1
        plain, _, config = _run_expecting_one_winograd(
            model_runner,
            monkeypatch,
            tmp_path,
            _make_residual_model(n, c, k, h, w, "add", with_residual=False),
            [x],
        )
        _assert_waves(config, waves)
        assert np.array_equal(
            np.asarray(fused[0]).astype(np.float32),
            np.asarray(plain[0]).astype(np.float32),
        ), "conv + bias + 0 differs from conv + bias"


def _conv_exact(x, wts):
    """3x3 stride-1 pad-1 conv in float64 (exact for small integers)."""
    n, _, h, w = x.shape
    xp = np.pad(x.astype(np.float64), ((0, 0), (0, 0), (1, 1), (1, 1)))
    out = np.zeros((n, wts.shape[0], h, w))
    for i in range(3):
        for j in range(3):
            out += np.einsum(
                "nchw,kc->nkhw",
                xp[:, :, i : i + h, j : j + w],
                wts[:, :, i, j].astype(np.float64),
            )
    return out


def _apply_tail(conv, bias, tail, r, round_each):
    """conv + bias, then the tail's steps on float64; round_each rounds to
    fp16 after the conv and every op (the unfused graph), else nothing is
    rounded (the fused epilogue rounds this once)."""
    f16 = (
        (lambda v: v.astype(np.float16).astype(np.float64))
        if round_each
        else (lambda v: v)
    )
    s = f16(f16(conv) + bias[None, :, None, None])
    for step in tail:
        if step[0] == "leaky":
            s = f16(np.where(s >= 0, s, s * step[1]))
        elif step[0] == "relu":
            s = f16(np.maximum(s, 0.0))
        elif step[0] == "mul":
            s = f16(s * step[1])
        else:
            s = f16(s + r)
    return s


def _make_tail_model(n, c, k, h, w, wts, bias, tail):
    """Conv 3x3 + bias, then the tail (leaky / relu / mul / add of the input
    r [n, k, h, w], r as the add's left operand for add_lhs)."""
    inits = [numpy_helper.from_array(wts, "w"), numpy_helper.from_array(bias, "b")]
    nodes = [
        helper.make_node(
            "Conv", ["x", "w", "b"], ["t0"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
        )
    ]
    inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [n, c, h, w])]
    for i, step in enumerate(tail):
        src, dst = f"t{i}", f"t{i + 1}"
        if step[0] == "leaky":
            nodes.append(helper.make_node("LeakyRelu", [src], [dst], alpha=step[1]))
        elif step[0] == "relu":
            nodes.append(helper.make_node("Relu", [src], [dst]))
        elif step[0] == "mul":
            inits.append(
                numpy_helper.from_array(np.array([step[1]], np.float16), f"s{i}")
            )
            nodes.append(helper.make_node("Mul", [src, f"s{i}"], [dst]))
        else:
            ops = [src, "r"] if step[0] == "add" else ["r", src]
            nodes.append(helper.make_node("Add", ops, [dst]))
    if any(step[0].startswith("add") for step in tail):
        inputs.append(
            helper.make_tensor_value_info("r", TensorProto.FLOAT16, [n, k, h, w])
        )
    nodes.append(helper.make_node("Identity", [f"t{len(tail)}"], ["y"]))
    return make_model_from_nodes(
        nodes,
        inputs,
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [n, k, h, w])],
        initializers=inits,
    )


class TestConvWinogradExactEpilogue:
    """With integer data the conv is exact up to the fp32 accumulation (the
    kernel's error stays below 1e-3 here), and the fp32 epilogue with dyadic
    slopes and scales adds nothing, so each output must be the exact result
    rounded to fp16 once: within [f16(v - eps), f16(v + eps)] of the exact v.
    Rounding after each op (the unfused graph) is off by a whole fp16 step on
    large values, and the case must tell the two apart."""

    @pytest.mark.parametrize(
        "tail",
        [
            [("leaky", 0.25)],
            [("add",), ("leaky", 0.5)],
            [("relu",), ("add_lhs",)],
            [("leaky", 0.5), ("mul", 0.5), ("add",), ("relu",)],
        ],
        ids=["leaky", "add_leaky", "relu_add_lhs", "all"],
    )
    @pytest.mark.parametrize(
        "waves,n,c,k,h,w",
        [(4, 1, 32, 32, 20, 22), (4, 1, 24, 32, 20, 22), (8, 163, 96, 96, 8, 10)],
    )
    def test_rounds_once(
        self, model_runner, monkeypatch, tmp_path, tail, waves, n, c, k, h, w
    ):
        rng = np.random.default_rng(79)
        x = rng.integers(0, 17, [n, c, h, w]).astype(np.float16)
        wts = rng.integers(-16, 17, [k, c, 3, 3]).astype(np.float16)
        bias = rng.integers(-50, 51, [k]).astype(np.float16)
        r = rng.integers(-4096, 4097, [n, k, h, w]).astype(np.float16)
        residual = any(step[0].startswith("add") for step in tail)
        attrs = {}
        actual, _, config = _run_expecting_one_winograd(
            model_runner,
            monkeypatch,
            tmp_path,
            _make_tail_model(n, c, k, h, w, wts, bias, tail),
            [x, r] if residual else [x],
            attrs,
        )
        _assert_waves(config, waves)
        assert attrs["_residual"] == int(residual)
        conv = _conv_exact(x, wts)
        b = bias.astype(np.float64)
        exact = _apply_tail(conv, b, tail, r.astype(np.float64), round_each=False)
        each = _apply_tail(conv, b, tail, r.astype(np.float64), round_each=True)
        eps = 1e-3 + 1e-6 * np.abs(conv)
        lo = (exact - eps).astype(np.float16).astype(np.float64)
        hi = (exact + eps).astype(np.float16).astype(np.float64)

        def outside(v):
            # Not (lo <= v <= hi), so a NaN is outside.
            return np.argwhere(~((v >= lo) & (v <= hi)))

        assert len(outside(each)), "the case does not tell one rounding from many"
        got = np.asarray(actual[0]).astype(np.float64)
        idx = outside(got)
        detail = [
            (tuple(int(j) for j in i), got[tuple(i)], exact[tuple(i)]) for i in idx[:6]
        ]
        assert len(idx) == 0, (
            f"{len(idx)} of {got.size} outputs are not the exact result rounded "
            f"once: (index, got, exact) {detail}"
        )

    @pytest.mark.parametrize(
        "tail,fused_residual",
        [([("leaky", 2.0)], 0), ([("add",), ("leaky", 2.0)], 1)],
        ids=["conv_act", "post_act"],
    )
    def test_steep_leaky_stays_separate(
        self, model_runner, monkeypatch, tmp_path, tail, fused_residual
    ):
        """max(s, s * alpha) is LeakyRelu only for alpha <= 1: a steeper one
        stays its own op (the residual add still fuses)."""
        n, c, k, h, w = 1, 32, 32, 16, 18
        rng = np.random.default_rng(83)
        x = rng.uniform(-1.0, 1.0, [n, c, h, w]).astype(np.float16)
        wts = rng.uniform(-0.06, 0.06, [k, c, 3, 3]).astype(np.float16)
        bias = rng.uniform(-0.5, 0.5, [k]).astype(np.float16)
        r = rng.uniform(-1.0, 1.0, [n, k, h, w]).astype(np.float16)
        attrs = {}
        actual, expected, _ = _run_expecting_one_winograd(
            model_runner,
            monkeypatch,
            tmp_path,
            _make_tail_model(n, c, k, h, w, wts, bias, tail),
            [x, r] if fused_residual else [x],
            attrs,
        )
        assert attrs["_residual"] == fused_residual
        assert "leaky_relu" not in attrs.get("activation", "")
        assert "leaky_relu" not in attrs.get("post_activation", "")
        compare_outputs(actual, expected, atol=2e-2, rtol=2e-2, cos_threshold=0.999)


def _make_odd_c_model(n, c, k, h, w, wts, bias, activation):
    """Relu -> fp16 Conv 3x3 (+ bias) (+ activation) with the given weights:
    a pooled conv input."""
    conv_inputs = ["r", "w"] + (["b"] if bias is not None else [])
    nodes = [
        helper.make_node("Relu", ["x"], ["r"]),
        helper.make_node(
            "Conv",
            conv_inputs,
            ["c" if activation != "none" else "y"],
            kernel_shape=[3, 3],
            strides=[1, 1],
            pads=[1, 1, 1, 1],
        ),
    ]
    if activation == "leaky_relu":
        nodes.append(helper.make_node("LeakyRelu", ["c"], ["y"], alpha=0.1))
    elif activation == "relu":
        nodes.append(helper.make_node("Relu", ["c"], ["y"]))
    inits = [numpy_helper.from_array(wts, "w")]
    if bias is not None:
        inits.append(numpy_helper.from_array(bias, "b"))
    return make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [n, c, h, w])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [n, k, h, w])],
        initializers=inits,
    )


class TestConvWinogradOddC:
    """An odd input channel count (concat-fed convs): the filter store
    [rows, 3, K, C] is then only 2-byte aligned per (plane, k), and its last
    element (last plane, k = K - 1, c = C - 1) ends 2 bytes into a 32-bit
    word that crosses the end of the store. Each channel's last input
    channel gets a large weight, so a lost or misread weight shows up as one
    output channel far above the fp16 floor. Checked per output channel
    against a float64 reference, for both configurations."""

    @pytest.mark.parametrize(
        "waves,n,c,k,h,w,bias,activation",
        [
            (4, 1, 49, 32, 16, 18, True, "leaky_relu"),
            (4, 1, 9, 16, 17, 19, False, "none"),
            (4, 1, 659, 256, 12, 14, True, "leaky_relu"),
            (4, 1, 17, 24, 12, 14, True, "relu"),
            (4, 1, 63, 48, 20, 22, False, "none"),
            (8, 9, 659, 256, 12, 14, True, "leaky_relu"),
            (8, 47, 999, 32, 8, 10, True, "relu"),
            (8, 500, 63, 48, 6, 8, False, "none"),
        ],
    )
    def test_odd_c(
        self,
        model_runner,
        monkeypatch,
        tmp_path,
        waves,
        n,
        c,
        k,
        h,
        w,
        bias,
        activation,
    ):
        rng = np.random.default_rng(c * 1000 + k)
        scale = 1.0 / np.sqrt(9.0 * c)
        wts = rng.uniform(-scale, scale, [k, c, 3, 3]).astype(np.float16)
        wts[:, c - 1] = rng.uniform(0.25, 0.5, [k, 3, 3]).astype(np.float16)
        b = rng.uniform(-0.5, 0.5, [k]).astype(np.float16) if bias else None
        x = rng.uniform(-1.0, 1.0, [n, c, h, w]).astype(np.float16)
        actual, _, used = _run_expecting_one_winograd(
            model_runner,
            monkeypatch,
            tmp_path,
            _make_odd_c_model(n, c, k, h, w, wts, b, activation),
            x,
        )
        _assert_waves(used, waves)
        ref = _conv_exact(np.maximum(x, 0), wts)
        if bias:
            ref += b.astype(np.float64)[None, :, None, None]
        if activation == "leaky_relu":
            ref = np.where(ref >= 0, ref, 0.1 * ref)
        elif activation == "relu":
            ref = np.maximum(ref, 0)
        got = np.asarray(actual[0], dtype=np.float64)
        err = np.linalg.norm((got - ref).swapaxes(0, 1).reshape(k, -1), axis=1)
        rel = err / np.linalg.norm(ref.swapaxes(0, 1).reshape(k, -1), axis=1)
        print(
            f"odd-C n={n} c={c} k={k} nw={waves}: per-channel rel_l2 max {rel.max():.2e} "
            f"(channel {int(rel.argmax())}), median {np.median(rel):.2e}"
        )
        # fp16 rounding of the transforms and the output: about 1e-3.
        assert rel.max() < 4e-3, (
            f"channel {int(rel.argmax())} rel_l2 {rel.max():.2e}, "
            f"median {np.median(rel):.2e}"
        )


def _d2s2(x):
    """DepthToSpace, blocksize 2, DCR."""
    n, c4, h, w = x.shape
    c = c4 // 4
    return np.ascontiguousarray(
        x.reshape(n, 2, 2, c, h, w)
        .transpose(0, 3, 4, 1, 5, 2)
        .reshape(n, c, 2 * h, 2 * w)
    )


def _up2(x):
    """Nearest 2x upsample: out[y, x] = in[y // 2, x // 2]."""
    return np.ascontiguousarray(x.repeat(2, axis=2).repeat(2, axis=3))


def _make_view_model(kind, c, k, hs, ws, leaky, stored, n=1, seed=29):
    """[view of x ->] [LeakyRelu ->] Conv 3x3 (c -> k, bias) -> LeakyRelu.

    `kind` is "d2s" (DepthToSpace, blocksize 2) or "up2" (nearest Resize by 2). With `stored` the graph input is the
    view itself, [n, c, 2 hs, 2 ws] (computed by the caller), and the model has no view op: the same conv on the
    stored view.
    """
    rng = np.random.default_rng(seed)
    wts = (rng.standard_normal((k, c, 3, 3)) / np.sqrt(c * 9)).astype(np.float16)
    inits = [
        numpy_helper.from_array(wts, "w"),
        numpy_helper.from_array(rng.uniform(-0.5, 0.5, (k,)).astype(np.float16), "b"),
    ]
    src_c = 4 * c if kind == "d2s" else c
    nodes, cur = [], "x"
    if not stored:
        if kind == "d2s":
            nodes.append(helper.make_node("DepthToSpace", [cur], ["v"], blocksize=2))
        else:
            inits.append(
                numpy_helper.from_array(
                    np.array([1, 1, 2, 2], dtype=np.float32), "scales"
                )
            )
            nodes.append(
                helper.make_node(
                    "Resize",
                    [cur, "", "scales"],
                    ["v"],
                    mode="nearest",
                    coordinate_transformation_mode="asymmetric",
                    nearest_mode="floor",
                )
            )
        cur = "v"
    if leaky:
        nodes.append(helper.make_node("LeakyRelu", [cur], ["a"], alpha=0.2))
        cur = "a"
    nodes.append(
        helper.make_node(
            "Conv", [cur, "w", "b"], ["c0"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
        )
    )
    nodes.append(helper.make_node("LeakyRelu", ["c0"], ["y"], alpha=0.1))
    in_shape = [n, c, 2 * hs, 2 * ws] if stored else [n, src_c, hs, ws]
    model = make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, in_shape)],
        [
            helper.make_tensor_value_info(
                "y", TensorProto.FLOAT16, [n, k, 2 * hs, 2 * ws]
            )
        ],
        initializers=inits,
    )
    x = rng.uniform(-1, 1, (n, src_c, hs, ws)).astype(np.float16)
    return model, x


class TestConvWinogradViewRead:
    """With the channels-last layout on, a Winograd conv behind a nearest 2x upsample reads the upsample's source in
    place. The kernel forms the same operands as on the stored view, so the output must be bitwise equal to the same
    conv run on the stored view (computed here with numpy and fed as the input, layout off). (A DepthToSpace is read
    in place only from a source stored channels-last: TestConvWinogradViewReadNhwcSource.)"""

    @pytest.mark.parametrize("kind", ["up2"])
    @pytest.mark.parametrize(
        "c,k,hs,ws,leaky,n",
        [
            (64, 64, 36, 42, False, 1),  # C a multiple of 16
            (
                80,
                80,
                36,
                42,
                True,
                1,
            ),  # any-C instance, C % 16 != 0, a LeakyRelu between the view and the conv
            (40, 72, 36, 42, False, 1),  # a half channel block and a half K block
            (
                20,
                24,
                7,
                9,
                True,
                1,
            ),  # C % 8 != 0, odd source sides: edge tiles on a small image
            (
                20,
                16,
                1,
                1,
                False,
                1,
            ),  # one tile: every border at once (C % 8 != 0: no tile bound in the gate)
            (32, 32, 12, 10, False, 2),  # a batch of two
            (128, 1000, 8, 10, False, 12),  # N * C * K >= 1.5M: the 8-wave instances
        ],
    )
    def test_view_read_matches_stored_view(
        self, model_runner, monkeypatch, tmp_path, kind, c, k, hs, ws, leaky, n
    ):
        params = layout_set(model_runner, monkeypatch, tmp_path)
        model, x = _make_view_model(kind, c, k, hs, ws, leaky, stored=False, n=n)
        if params is not None and not has_view_reads(params):
            # The parameter set of the arch lists no view read: the values only, and no conv reads the view.
            actual, expected, ops = _run_dumped_sample(
                model_runner,
                monkeypatch,
                tmp_path,
                model,
                x,
                f"view_{kind}_{c}_{k}_{hs}x{ws}_{n}",
                "1",
            )
            _check_corner_tiles(actual[0], expected[0], n, 2 * hs, 2 * ws)
            assert not any("input_view" in op for op in ops), ops
            return
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", "1")
        attrs = {}
        actual, expected, _ = _run_expecting_one_winograd(
            model_runner, monkeypatch, tmp_path, model, x, attrs
        )
        assert attrs.get("input_view") == f'"{kind}"', (
            f"the conv did not read the view in place: {attrs}"
        )
        compare_outputs(actual, expected, atol=2e-2, rtol=2e-2, cos_threshold=0.999)
        _check_corner_tiles(actual[0], expected[0], n, 2 * hs, 2 * ws)

        # The same conv on the stored view, layout off: the channels-first instance.
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", "0")
        stored_model, _ = _make_view_model(kind, c, k, hs, ws, leaky, stored=True, n=n)
        view = _d2s2(x) if kind == "d2s" else _up2(x)
        stored_attrs = {}
        stored, _, _ = _run_expecting_one_winograd(
            model_runner, monkeypatch, tmp_path, stored_model, view, stored_attrs
        )
        assert "input_view" not in stored_attrs, stored_attrs
        assert bitwise_equal(actual[0], stored[0]), (
            f"view read differs from the conv on the stored view: max abs "
            f"{np.abs(actual[0].astype(np.float64) - stored[0].astype(np.float64)).max():.3e}"
        )

    @pytest.mark.parametrize("kind", ["d2s", "up2"])
    def test_no_view_read_with_the_layout_off(
        self, model_runner, monkeypatch, tmp_path, kind
    ):
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", "0")
        model, x = _make_view_model(kind, 64, 64, 36, 42, False, stored=False)
        dump_dir = tmp_path / "ir"
        dump_dir.mkdir(exist_ok=True)
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(dump_dir / "ir.mlir"))
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=2e-2, rtol=2e-2, cos_threshold=0.999)
        ir = "".join(
            p.read_text(encoding="utf-8", errors="replace")
            for p in dump_dir.glob("*.mlir")
        )
        assert "hip.winograd_conv(" not in ir, (
            "a conv behind a view became a Winograd conv with the layout off"
        )


def _make_d2s_chain_model(cin, c, k, hs, ws, leaky_after_view, n=1, seed=31):
    """Conv 3x3 (cin -> 4 c, bias) -> LeakyRelu -> DepthToSpace(2) -> Conv 3x3 (c -> k, bias) -> LeakyRelu, or with
    `leaky_after_view` the LeakyRelu behind the DepthToSpace (both orders occur in models)."""
    rng = np.random.default_rng(seed)
    inits = [
        numpy_helper.from_array(
            (rng.standard_normal((4 * c, cin, 3, 3)) / np.sqrt(cin * 9)).astype(
                np.float16
            ),
            "w0",
        ),
        numpy_helper.from_array(
            rng.uniform(-0.5, 0.5, (4 * c,)).astype(np.float16), "b0"
        ),
        numpy_helper.from_array(
            (rng.standard_normal((k, c, 3, 3)) / np.sqrt(c * 9)).astype(np.float16),
            "w1",
        ),
        numpy_helper.from_array(rng.uniform(-0.5, 0.5, (k,)).astype(np.float16), "b1"),
    ]
    nodes = [
        helper.make_node(
            "Conv", ["x", "w0", "b0"], ["c0"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
        )
    ]
    if leaky_after_view:
        nodes += [
            helper.make_node("DepthToSpace", ["c0"], ["v"], blocksize=2),
            helper.make_node("LeakyRelu", ["v"], ["a"], alpha=0.2),
        ]
    else:
        nodes += [
            helper.make_node("LeakyRelu", ["c0"], ["s"], alpha=0.2),
            helper.make_node("DepthToSpace", ["s"], ["a"], blocksize=2),
        ]
    nodes += [
        helper.make_node(
            "Conv", ["a", "w1", "b1"], ["c1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
        ),
        helper.make_node("LeakyRelu", ["c1"], ["y"], alpha=0.1),
    ]
    model = make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [n, cin, hs, ws])],
        [
            helper.make_tensor_value_info(
                "y", TensorProto.FLOAT16, [n, k, 2 * hs, 2 * ws]
            )
        ],
        initializers=inits,
    )
    return model, rng.uniform(-1, 1, (n, cin, hs, ws)).astype(np.float16)


_WINOGRAD_LINE = re.compile(r"hip\.winograd_conv\([^\n]*")


def _run_dumped(model_runner, monkeypatch, tmp_path, model, x, name, switch):
    """One run with HIPDNN_EP_ROCMLIR_CHANNELS_LAST=`switch`, checked against the CPU EP. Returns the output and the
    hip.winograd_conv lines of the compiled IR, in block order."""
    actual, _, lines = _run_dumped_sample(
        model_runner, monkeypatch, tmp_path, model, x, name, switch
    )
    return actual[0], lines


def _run_dumped_sample(model_runner, monkeypatch, tmp_path, model, x, name, switch):
    """_run_dumped, returning the outputs, the CPU EP outputs and the hip.winograd_conv lines."""
    dump_dir = tmp_path / f"ir_{name}"
    dump_dir.mkdir(exist_ok=True)
    monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", switch)
    monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(dump_dir / "ir.mlir"))
    monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
    actual, expected = model_runner.run_sample(model, [x], name=name)
    compare_outputs(actual, expected, atol=2e-2, rtol=2e-2, cos_threshold=0.999)
    ir = "".join(
        p.read_text(encoding="utf-8", errors="replace")
        for p in sorted(dump_dir.glob("*.mlir"))
    )
    sections = [s for s in ir.split("// IR Dump After") if "hip.winograd_conv(" in s]
    return actual, expected, _WINOGRAD_LINE.findall(sections[-1]) if sections else []


class TestConvWinogradViewReadNhwcSource:
    """The channels-last layout: the Winograd conv behind a DepthToSpace reads the source in place, stored
    [N, H, W, 4 C] by its producer (a Winograd conv or a conv kernel), one vector load per tile position.
    The layout off rounds differently (its conv behind the view is a rocMLIR conv, or its LeakyRelu runs on fp16
    values instead of in the first conv's epilogue), so the result is close to it, not equal."""

    @pytest.mark.parametrize("leaky_after_view", [False, True])
    @pytest.mark.parametrize(
        "cin,c,k,hs,ws",
        [
            (16, 64, 64, 36, 42),  # C a multiple of 16
            (16, 80, 80, 36, 42),  # C % 16 == 8: the any-C instance
            (
                16,
                40,
                72,
                6,
                10,
            ),  # a small image (60 tiles behind the view), half channel and K blocks
            (
                16,
                128,
                1000,
                8,
                10,
            ),  # with a batch of 12, N * C * K >= 1.5M: the 8-wave instance
        ],
    )
    def test_nhwc_source_matches_plain(
        self, model_runner, monkeypatch, tmp_path, leaky_after_view, cin, c, k, hs, ws
    ):
        params = layout_set(model_runner, monkeypatch, tmp_path)
        # Every shape here passes the Winograd gate; the batch of the last one reaches the 8-wave instance.
        model, x = _make_d2s_chain_model(
            cin, c, k, hs, ws, leaky_after_view, n=12 if k == 1000 else 1
        )
        tag = f"{c}_{k}_{hs}x{ws}_{int(leaky_after_view)}"
        plain = _run_dumped(
            model_runner, monkeypatch, tmp_path, model, x, f"d2s_chain_off_{tag}", "0"
        )
        nhwc = _run_dumped(
            model_runner,
            monkeypatch,
            tmp_path,
            model,
            x,
            f"d2s_chain_on_{tag}",
            "force:4",
        )
        no_view_read = params is not None and not has_view_reads(params)
        # The layout off can be without a Winograd conv (a rocMLIR producer, and a reader behind a view).
        if (
            not plain[1]
            and not nhwc[1]
            and not no_view_read
            and not _winograd_required()
        ):
            pytest.skip("no Winograd conv in the compiled IR")
        assert not any("input_view" in op for op in plain[1]), plain[1]
        if no_view_read:
            # The parameter set of the arch lists no view read: the values only, and no conv reads the view.
            assert not any("input_view" in op for op in nhwc[1]), nhwc[1]
        else:
            assert (
                sum(
                    'input_view = "d2s"' in op and "input_nhwc = true" in op
                    for op in nhwc[1]
                )
                == 1
            ), nhwc[1]
            # The producer is a Winograd conv with the channels-last store, or a conv kernel that stores
            # channels-last.
            producers = [op for op in nhwc[1] if "input_view" not in op]
            assert len(producers) <= 1 and all(
                "output_nhwc = true" in op for op in producers
            ), nhwc[1]
        ref = plain[0].astype(np.float64)
        rel = float(
            np.linalg.norm(nhwc[0].astype(np.float64) - ref)
            / max(np.linalg.norm(ref), 1e-30)
        )
        print(
            f"d2s view read (channels-last source) against the layout off: rel_l2 {rel:.3e}"
        )
        assert rel <= 3e-3, f"rel_l2 {rel:.3e}"

    def test_graph_input_source_is_not_read_in_place(
        self, model_runner, monkeypatch, tmp_path
    ):
        """A DepthToSpace of a tensor no conv produced cannot be stored channels-last: the conv behind it stays as
        it is (from a packed source the view read costs twice the loads)."""
        model, x = _make_view_model("d2s", 64, 64, 36, 42, False, stored=False)
        _, ops = _run_dumped(
            model_runner, monkeypatch, tmp_path, model, x, "d2s_graph_input", "force:4"
        )
        assert not any("input_view" in op for op in ops), (
            "a DepthToSpace of a graph input was read in place"
        )


def _make_up2_chain_model(cin, c, k, hs, ws, seed=37):
    """Conv 3x3 (cin -> c, bias) -> LeakyRelu -> nearest Resize by 2 -> Conv 3x3 (c -> k, bias) -> LeakyRelu."""
    rng = np.random.default_rng(seed)
    inits = [
        numpy_helper.from_array(
            (rng.standard_normal((c, cin, 3, 3)) / np.sqrt(cin * 9)).astype(np.float16),
            "w0",
        ),
        numpy_helper.from_array(rng.uniform(-0.5, 0.5, (c,)).astype(np.float16), "b0"),
        numpy_helper.from_array(
            (rng.standard_normal((k, c, 3, 3)) / np.sqrt(c * 9)).astype(np.float16),
            "w1",
        ),
        numpy_helper.from_array(rng.uniform(-0.5, 0.5, (k,)).astype(np.float16), "b1"),
        numpy_helper.from_array(np.array([1, 1, 2, 2], dtype=np.float32), "scales"),
    ]
    nodes = [
        helper.make_node(
            "Conv", ["x", "w0", "b0"], ["c0"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
        ),
        helper.make_node("LeakyRelu", ["c0"], ["s"], alpha=0.2),
        helper.make_node(
            "Resize",
            ["s", "", "scales"],
            ["u"],
            mode="nearest",
            coordinate_transformation_mode="asymmetric",
            nearest_mode="floor",
        ),
        helper.make_node(
            "Conv", ["u", "w1", "b1"], ["c1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
        ),
        helper.make_node("LeakyRelu", ["c1"], ["y"], alpha=0.1),
    ]
    model = make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, cin, hs, ws])],
        [
            helper.make_tensor_value_info(
                "y", TensorProto.FLOAT16, [1, k, 2 * hs, 2 * ws]
            )
        ],
        initializers=inits,
    )
    return model, rng.uniform(-1, 1, (1, cin, hs, ws)).astype(np.float16)


class TestConvWinogradViewReadChain:
    """The view's source is the result of another conv (the form of real models; a conv rewritten before the view
    read replaces the value the view was matched on)."""

    @pytest.mark.parametrize(
        "cin,c,k,hs,ws", [(16, 64, 32, 36, 42), (16, 40, 24, 7, 9)]
    )
    def test_up2_behind_conv(
        self, model_runner, monkeypatch, tmp_path, cin, c, k, hs, ws
    ):
        params = layout_set(model_runner, monkeypatch, tmp_path)
        no_view_read = params is not None and not has_view_reads(params)
        model, x = _make_up2_chain_model(cin, c, k, hs, ws)
        tag = f"{c}_{k}_{hs}x{ws}"
        off = _run_dumped(
            model_runner, monkeypatch, tmp_path, model, x, f"up2_chain_off_{tag}", "0"
        )
        on = _run_dumped(
            model_runner,
            monkeypatch,
            tmp_path,
            model,
            x,
            f"up2_chain_on_{tag}",
            "force:4",
        )
        if not on[1] and not no_view_read and not _winograd_required():
            pytest.skip("no Winograd conv in the compiled IR")
        assert not any("input_view" in op for op in off[1]), off[1]
        # Where the parameter set of the arch lists no view read: the values only, and no conv reads the view.
        assert sum('input_view = "up2"' in op for op in on[1]) == (
            0 if no_view_read else 1
        ), on[1]
        # Off, the conv behind the upsample is a rocMLIR conv on the view: close, not equal.
        got = on[0].astype(np.float64)
        ref = off[0].astype(np.float64)
        rel = float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-30))
        print(
            f"up2 view read behind a conv: rel_l2 {rel:.3e} against the conv on the view"
        )
        assert rel <= 3e-3, f"rel_l2 {rel:.3e}"


def _make_sibling_model(c, ka, kb, h, w, seed=41):
    """relu(x) -> two sibling convs 3x3 (c -> ka and c -> kb, bias, LeakyRelu), which the compiler merges into one
    conv and two channel slices; a conv 3x3 reads each of them: ka -> ka with a LeakyRelu, kb -> 3 with a Tanh."""
    rng = np.random.default_rng(seed)
    inits, nodes = [], [helper.make_node("Relu", ["x"], ["r"])]

    def conv(tag, src, cin, cout, act, **attrs):
        weights = rng.standard_normal((cout, cin, 3, 3)) / np.sqrt(cin * 9)
        bias = rng.uniform(-0.5, 0.5, (cout,))
        inits.append(numpy_helper.from_array(weights.astype(np.float16), f"w{tag}"))
        inits.append(numpy_helper.from_array(bias.astype(np.float16), f"b{tag}"))
        nodes.append(
            helper.make_node(
                "Conv",
                [src, f"w{tag}", f"b{tag}"],
                [f"c{tag}"],
                kernel_shape=[3, 3],
                pads=[1, 1, 1, 1],
            )
        )
        nodes.append(helper.make_node(act, [f"c{tag}"], [tag], **attrs))

    conv("s0", "r", c, ka, "LeakyRelu", alpha=0.1)
    conv("s1", "r", c, kb, "LeakyRelu", alpha=0.1)
    conv("y0", "s0", ka, ka, "LeakyRelu", alpha=0.1)
    conv("y1", "s1", kb, 3, "Tanh")
    model = make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, c, h, w])],
        [
            helper.make_tensor_value_info("y0", TensorProto.FLOAT16, [1, ka, h, w]),
            helper.make_tensor_value_info("y1", TensorProto.FLOAT16, [1, 3, h, w]),
        ],
        initializers=inits,
    )
    return model, rng.uniform(-1, 1, (1, c, h, w)).astype(np.float16)


class TestConvWinogradChannelSlice:
    """A merged sibling conv and a conv that reads one of its channel slices both run as Winograd convs; the slice is
    read in place, also one that does not start at channel 0 (`kb` -> 3 channels)."""

    @pytest.mark.parametrize("switch", ["0", "force:4"])
    @pytest.mark.parametrize(
        "c,ka,kb,h,w",
        [
            (32, 32, 24, 64, 64),
            (96, 72, 48, 48, 60),  # the channels of a real model
            (32, 40, 24, 35, 37),  # odd H and W
        ],
    )
    def test_merged_siblings(
        self, model_runner, monkeypatch, tmp_path, c, ka, kb, h, w, switch
    ):
        model, x = _make_sibling_model(c, ka, kb, h, w)
        tag = f"siblings_{c}_{ka}_{kb}_{h}x{w}_{switch[:5]}"
        _, lines = _run_dumped(
            model_runner, monkeypatch, tmp_path, model, x, tag, switch
        )
        if not lines and not _winograd_required():
            pytest.skip("no Winograd conv in the compiled IR")
        for filters in (f"{ka + kb}x{c}", f"{ka}x{ka}", f"3x{kb}"):
            assert sum(f"<{filters}x3x3xf16>" in op for op in lines) == 1, lines


def _layout_chain_model(n, cin, ca, cb, cout, h, w, tail=None, seed=43, scale=1.0):
    """Four 3x3 convs that all run as Winograd convs: conv0 (cin -> ca, LeakyRelu) = a; conv1 (ca -> cb, Relu) = b;
    conv2 (cb -> ca) with the residual tail `tail` adding a (None: a LeakyRelu, no residual) = r; conv3 (ca -> cout,
    LeakyRelu) = y, the graph output. a, b and r are the tensors between Winograd convs. `scale` multiplies the
    input and the biases, so every tensor of the chain."""
    rng = np.random.default_rng(seed)

    def weights(co, ci):
        return (rng.standard_normal((co, ci, 3, 3)) / np.sqrt(ci * 9)).astype(
            np.float16
        )

    def bias(co):
        return (rng.uniform(-0.5, 0.5, (co,)) * scale).astype(np.float16)

    inits = []
    for i, (co, ci) in enumerate([(ca, cin), (cb, ca), (ca, cb), (cout, ca)]):
        inits += [
            numpy_helper.from_array(weights(co, ci), f"w{i}"),
            numpy_helper.from_array(bias(co), f"b{i}"),
        ]

    def conv(i, src, dst):
        return helper.make_node(
            "Conv",
            [src, f"w{i}", f"b{i}"],
            [dst],
            kernel_shape=[3, 3],
            pads=[1, 1, 1, 1],
        )

    nodes = [
        conv(0, "x", "c0"),
        helper.make_node("LeakyRelu", ["c0"], ["a"], alpha=0.2),
        conv(1, "a", "c1"),
        helper.make_node("Relu", ["c1"], ["b"]),
        conv(2, "b", "c2"),
    ]
    if tail is None:
        nodes.append(helper.make_node("LeakyRelu", ["c2"], ["r"], alpha=0.1))
    else:
        pre, tail_scale, post = _RESIDUAL_TAILS[tail]
        v = "c2"
        if pre:
            nodes.append(_act_node(pre, v, "p"))
            v = "p"
        if tail_scale is not None:
            inits.append(
                numpy_helper.from_array(np.array([tail_scale], np.float16), "s")
            )
            nodes.append(helper.make_node("Mul", [v, "s"], ["m"]))
            v = "m"
        nodes.append(helper.make_node("Add", [v, "a"], ["r" if not post else "q"]))
        if post:
            nodes.append(_act_node(post, "q", "r"))
    nodes += [
        conv(3, "r", "c3"),
        helper.make_node("LeakyRelu", ["c3"], ["y"], alpha=0.1),
    ]
    model = make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [n, cin, h, w])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [n, cout, h, w])],
        initializers=inits,
    )
    return model, (rng.uniform(-1, 1, (n, cin, h, w)) * scale).astype(np.float16)


def _run_layout_arm(model_runner, monkeypatch, tmp_path, model, x, name, switch):
    """One run of a model of Winograd convs with HIPDNN_EP_ROCMLIR_CHANNELS_LAST=`switch` ("0": every tensor
    channels-first, the instances of the channels-first path; "force:4": the layout on every edge of at least 4
    pixels, the forms chosen by the rules of the arch). Returns the output and, per Winograd conv in block order,
    the flags (residual, input_nhwc, output_nhwc, odd_class, waves)."""
    out, lines = _run_dumped(
        model_runner, monkeypatch, tmp_path, model, x, name, switch
    )
    forms = []
    for line in lines:
        waves = re.search(r"waves = (\d+)", line)
        forms.append(
            (
                "residual(" in line,
                "input_nhwc = true" in line,
                "output_nhwc = true" in line,
                "odd_class = true" in line,
                int(waves.group(1)) if waves else 0,
            )
        )
    return out, forms


def _keeps_instance(n, c, k):
    """Whether a layout form leaves an [N, C, H, W] -> K conv on the instance of its channels-first form (the
    compiler's winogradFormKeepsInstance): the 8-wave instance (N * C * K from 1.5M up, the eightWaveWork of every
    parameter set) has a channels-last twin only for C a multiple of 16. A conv for which this is false stays
    channels-first, and so do the tensors it reads and writes."""
    return n * c * k < 1500000 or c % 16 == 0


def _assert_bitwise(got, ref, what):
    assert bitwise_equal(got, ref), (
        f"{what}: not bitwise equal, max abs "
        f"{np.abs(got.astype(np.float64) - ref.astype(np.float64)).max():.3e}"
    )


def _chain_forms_off(params):
    """Whether the parameter set of the arch leaves out the forms a chain of Winograd convs is written against: it
    takes no channels-last load behind a Winograd conv (loadBehindWinograd), and its gate runs some convs of these
    chains as direct convs. A case then checks the values (_assert_layout_values) and that the compiler
    picked none of the left-out forms, not the forms of the case."""
    return params is not None and not loads_behind_winograd(params)


def _assert_no_load_behind_winograd(forms, ref_forms, n_convs):
    """The forms check of a chain of `n_convs` convs whose set takes no load behind a Winograd conv: where every conv
    is a Winograd conv, no conv loads channels-last (each reads the graph input or a Winograd conv's result) and so
    none stores so for its reader; a conv that keeps its Winograd form keeps its instance."""
    if len(forms) == n_convs:
        assert not any(f[1] or f[2] for f in forms), forms
    if len(forms) == len(ref_forms):
        assert [f[4] for f in forms] == [f[4] for f in ref_forms], (forms, ref_forms)


def _assert_layout_values(got, ref, forms, ref_forms, what):
    """The values of a case whose set leaves out its forms, against the layout off (each arm is checked against the
    CPU EP in _run_dumped). Bitwise where both layouts run the same Winograd convs; where the gate of the set runs a
    conv as a direct conv in one layout and as a Winograd conv in the other, the two compute differently: close, not
    equal."""
    if len(forms) == len(ref_forms):
        _assert_bitwise(got, ref, what)
        return
    d = got.astype(np.float64) - ref.astype(np.float64)
    rel = float(np.linalg.norm(d) / max(np.linalg.norm(ref.astype(np.float64)), 1e-30))
    print(
        f"{what}: {len(forms)} Winograd convs against {len(ref_forms)}, rel_l2 {rel:.3e}"
    )
    assert rel <= 3e-3, f"{what}: rel_l2 {rel:.3e}"


class TestConvWinogradResidualNhwc:
    """A Winograd conv with a fused residual in a channels-last chain: it stores [N, H, W, K] and reads the residual
    [N, H, W, K] (always the output's layout), and loads its input [N, H, W, C] where the load rule admits it. Each
    instance computes every output value from the operands of the channels-first instance, so the model output is
    bitwise equal to the run with the layout off (every tensor channels-first)."""

    # (n, cin, ca, cb, cout, h, w, waves, form): the form of conv2, the residual conv (C = cb, K = ca), is
    # (input_nhwc, output_nhwc). The load rule decides it: a conv with more than 48 input channels loads
    # channels-first on an image above 52 x 52 pixels or with C * K >= 2^18, and its input tensor then stays
    # channels-first; the residual a follows the layout of conv2's result r, which conv3 reads.
    _CASES = [
        (1, 16, 64, 64, 32, 20, 24, 4, (True, True)),  # C16, whole K blocks
        (
            1,
            16,
            40,
            72,
            32,
            20,
            24,
            4,
            (True, True),
        ),  # any C (72), a half K block (K = 40)
        (
            2,
            16,
            32,
            64,
            32,
            56,
            56,
            4,
            (False, True),
        ),  # store and residual only: conv2 reads 64 channels at 56x56
        (1, 16, 40, 24, 32, 12, 14, 4, (True, True)),  # C % 16 == 8, small image
        (
            1,
            16,
            64,
            32,
            32,
            56,
            56,
            4,
            (True, False),
        ),  # load only: conv3 refuses r, residual and output stay NCHW
        (1, 16, 72, 40, 32, 56, 56, 4, (True, False)),  # load only, any C
        (
            12,
            16,
            1000,
            128,
            16,
            12,
            12,
            8,
            (False, False),
        ),  # N * C * K >= 1.5M: 8 waves. conv1 (C = 1000, not a multiple of 16) has no channels-last twin of its
        # instance and stays channels-first, so a, b and r (which needs the residual a) do too
        (
            12,
            16,
            1008,
            128,
            264,
            12,
            12,
            8,
            (True, False),
        ),  # 8 waves, load only: conv3 has C * K >= 2^18; C % 16 == 0, so conv1 keeps 8 waves when it stores channels-last
    ]

    @pytest.mark.parametrize("tail", ["add", "relu_add_relu", "leaky_scale_add_leaky"])
    @pytest.mark.parametrize("n,cin,ca,cb,cout,h,w,waves,form", _CASES)
    def test_residual_nhwc_matches_nchw(
        self,
        model_runner,
        monkeypatch,
        tmp_path,
        tail,
        n,
        cin,
        ca,
        cb,
        cout,
        h,
        w,
        waves,
        form,
    ):
        if waves == 8 and tail != "leaky_scale_add_leaky":
            pytest.skip("the 8-wave shapes run one tail")
        params = layout_set(model_runner, monkeypatch, tmp_path)
        # The cases are written against the load rule: check them here, not only on the GPU.
        r_nhwc = loads_nhwc(ca, cout, h, w)
        expect = (loads_nhwc(cb, ca, h, w), r_nhwc)
        if not _keeps_instance(n, ca, cb):
            # conv1 stays channels-first: it refuses a (so the residual conv cannot store r) and does not store b.
            expect = (False, False)
        assert form == expect, "case and load rule disagree"
        model, x = _layout_chain_model(n, cin, ca, cb, cout, h, w, tail)
        tag = f"{tail}_{n}_{ca}_{cb}_{cout}_{h}x{w}"
        ref, ref_forms = _run_layout_arm(
            model_runner, monkeypatch, tmp_path, model, x, f"resnchw_{tag}", "0"
        )
        got, forms = _run_layout_arm(
            model_runner, monkeypatch, tmp_path, model, x, f"resnhwc_{tag}", "force:4"
        )
        if len(forms) != 4 or (any(form) and not any(f[1] or f[2] for f in forms)):
            if _chain_forms_off(params):
                _assert_no_load_behind_winograd(forms, ref_forms, 4)
                _assert_layout_values(
                    got,
                    ref,
                    forms,
                    ref_forms,
                    "residual chain, forms of the arch's set",
                )
                return
            if not _winograd_required():
                pytest.skip(
                    "the convs are not Winograd convs with channels-last forms in the compiled IR"
                )
        assert len(forms) == 4 and len(ref_forms) == 4, (forms, ref_forms)
        assert not any(f[1] or f[2] for f in ref_forms), ref_forms
        residual = [f for f in forms if f[0]]
        assert len(residual) == 1, forms
        assert residual[0][1:3] == form and residual[0][4] == waves, forms
        # The layout never changes the instance of a conv.
        assert [f[4] for f in forms] == [f[4] for f in ref_forms], (forms, ref_forms)
        if form[1]:
            # The residual a is channels-last: its producer conv0 stores it so.
            assert forms[0][2], forms
        _assert_bitwise(got, ref, f"residual conv {form}")

    @pytest.mark.parametrize(
        "n,cin,ca,cb,cout,h,w,waves",
        [
            (1, 16, 40, 72, 32, 20, 24, 4),  # 4 waves, any C (72 and 40)
            (12, 16, 1008, 128, 264, 12, 12, 8),  # 8 waves, C % 16 == 0
            (
                12,
                16,
                1000,
                128,
                16,
                12,
                12,
                8,
            ),  # 8 waves, C % 16 != 0: conv1 stays channels-first
        ],
    )
    def test_subnormal_inputs_nhwc_matches_nchw(
        self, model_runner, monkeypatch, tmp_path, n, cin, ca, cb, cout, h, w, waves
    ):
        """The same chains with every tensor scaled below 2^-12: the input transform's scaled values are then
        subnormal and inexact, where an instance that scales the inputs first rounds differently from one that
        fuses the scale. The two layouts are bitwise equal only when every conv runs the same instance in both, so
        this fails on any arch, whatever the data, if a layout form moves a conv to another instance."""
        params = layout_set(model_runner, monkeypatch, tmp_path)
        scale = 2.0**-13
        model, x = _layout_chain_model(
            n, cin, ca, cb, cout, h, w, "leaky_scale_add_leaky", scale=scale
        )
        assert np.abs(x.astype(np.float64)).max() <= scale
        assert np.count_nonzero(x) > x.size // 2
        tag = f"{n}_{ca}_{cb}_{cout}_{h}x{w}"
        ref, ref_forms = _run_layout_arm(
            model_runner, monkeypatch, tmp_path, model, x, f"subnchw_{tag}", "0"
        )
        got, forms = _run_layout_arm(
            model_runner, monkeypatch, tmp_path, model, x, f"subnhwc_{tag}", "force:4"
        )
        if len(forms) != 4:
            if _chain_forms_off(params):
                _assert_no_load_behind_winograd(forms, ref_forms, 4)
                _assert_layout_values(
                    got, ref, forms, ref_forms, f"subnormal chain {waves} waves"
                )
                return
            if not _winograd_required():
                pytest.skip("the convs are not Winograd convs in the compiled IR")
        assert len(forms) == 4 and len(ref_forms) == 4, (forms, ref_forms)
        assert not any(f[1] or f[2] for f in ref_forms), ref_forms
        # A conv takes a channels-last form only when that keeps its instance, and no conv changes its instance.
        convs = [(cin, ca), (ca, cb), (cb, ca), (ca, cout)]
        for f, (c, k) in zip(forms, convs):
            assert not (f[1] or f[2]) or f[0] or _keeps_instance(n, c, k), forms
        assert [f[4] for f in forms] == [f[4] for f in ref_forms], (forms, ref_forms)
        assert max(f[4] for f in forms) == waves, forms
        if (
            _keeps_instance(n, ca, cb)
            and _winograd_required()
            and has_layout_forms(params)
        ):
            assert any(f[1] or f[2] for f in forms), forms
        assert np.count_nonzero(ref) > ref.size // 2, "the chain's output is zero"
        _assert_bitwise(got, ref, "chain with subnormal scaled inputs")


class TestConvWinogradOddNhwc:
    """A Winograd conv with an odd H or W in a channels-last chain runs an odd-class instance (the shape class with
    partial tiles in the last row or column): channels-last store, load or both, bitwise equal to the run with the
    layout off (every tensor channels-first, the general instance). A conv whose input and output stay
    channels-first runs the odd class too, with the same values."""

    # (n, cin, ca, cb, cout, h, w, waves). Every conv behind a conv has more than 32 output tiles (the gate of the
    # layout); which convs load channels-last follows from the load rule (loads_nhwc; the case comments are those
    # of the gfx1151 set).
    _CASES = [
        (1, 16, 64, 64, 32, 35, 41, 4),  # both odd, C16; every edge channels-last
        (1, 16, 40, 72, 32, 21, 12, 4),  # odd H only, any C, half K block
        (1, 16, 72, 40, 32, 12, 21, 4),  # odd W only
        (2, 16, 64, 32, 24, 9, 15, 4),  # small image (40 tiles), batch
        (1, 16, 32, 64, 32, 7, 19, 4),  # 40 tiles, the last row partial
        (
            1,
            16,
            64,
            32,
            24,
            57,
            57,
            4,
        ),  # conv1 and conv3 load channels-first: store only (conv1), load only (conv2)
        (1, 16, 32, 64, 32, 55, 59, 4),  # conv2 loads channels-first
        (
            12,
            16,
            1000,
            128,
            16,
            13,
            13,
            8,
        ),  # N * C * K >= 1.5M: 8 waves. conv1 (C = 1000) stays channels-first, conv2 stores for conv3
        (
            12,
            16,
            544,
            496,
            16,
            13,
            13,
            8,
        ),  # 8 waves: channels-first odd class (conv1), store only (conv2)
        (
            12,
            16,
            1000,
            128,
            264,
            13,
            13,
            8,
        ),  # 8 waves: conv1 (C = 1000) stays channels-first and conv3 loads so: every tensor channels-first
    ]

    @pytest.mark.parametrize("n,cin,ca,cb,cout,h,w,waves", _CASES)
    def test_odd_nhwc_matches_nchw(
        self, model_runner, monkeypatch, tmp_path, n, cin, ca, cb, cout, h, w, waves
    ):
        params = layout_set(model_runner, monkeypatch, tmp_path)
        model, x = _layout_chain_model(n, cin, ca, cb, cout, h, w)
        tag = f"{n}_{ca}_{cb}_{cout}_{h}x{w}"
        ref, ref_forms = _run_layout_arm(
            model_runner, monkeypatch, tmp_path, model, x, f"oddnchw_{tag}", "0"
        )
        got, forms = _run_layout_arm(
            model_runner, monkeypatch, tmp_path, model, x, f"oddnhwc_{tag}", "force:4"
        )
        if len(forms) != 4 or not any(f[1] or f[2] or f[3] for f in forms):
            if _chain_forms_off(params):
                _assert_no_load_behind_winograd(forms, ref_forms, 4)
                _assert_layout_values(
                    got,
                    ref,
                    forms,
                    ref_forms,
                    "odd-side chain, forms of the arch's set",
                )
                return
            if not _winograd_required():
                pytest.skip(
                    "the convs are not Winograd convs with the forms of the layout in the compiled IR"
                )
        assert len(forms) == 4 and len(ref_forms) == 4, (forms, ref_forms)
        assert not any(f[1] or f[2] or f[3] for f in ref_forms), ref_forms
        # conv1 .. conv3 load channels-last where the load rule of the arch's parameter set admits them behind a
        # Winograd conv (conv0 reads the graph input) and the form keeps the instance of the conv and of its
        # producer; a conv stores channels-last when its reader loads so (conv3 stores the graph output).
        convs = [(cin, ca), (ca, cb), (cb, ca), (ca, cout)]
        expect_load = [False] + [
            loads_behind_winograd(params)
            and loads_nhwc(c, k, h, w, params)
            and _keeps_instance(n, c, k)
            and _keeps_instance(n, *convs[i])
            for i, (c, k) in enumerate(convs[1:])
        ]
        expect_store = expect_load[1:] + [False]
        assert [f[1] for f in forms] == expect_load and [
            f[2] for f in forms
        ] == expect_store, forms
        # A conv with both tensors channels-first runs the odd class of the channels-first layout.
        assert all(f[3] for f in forms if not f[1] and not f[2]), forms
        assert max(f[4] for f in forms) == waves, forms
        _assert_bitwise(got, ref, "odd-side channels-last chain")

    @pytest.mark.parametrize(
        "n,c,k,h,w,waves",
        [
            (1, 64, 64, 35, 41, 4),  # both odd, C16
            (1, 40, 72, 21, 12, 4),  # odd H only, any C, half K block
            (1, 72, 40, 12, 21, 4),  # odd W only
            (2, 64, 32, 9, 9, 4),  # small image, batch
            (1, 24, 24, 3, 3, 4),  # four tiles, all partial
            (1, 16, 16, 5, 3, 4),
            (12, 128, 1000, 13, 13, 8),  # N * C * K >= 1.5M: the 8-wave instance
        ],
    )
    def test_odd_class_matches_general(
        self, model_runner, monkeypatch, tmp_path, n, c, k, h, w, waves
    ):
        """One conv on the graph input: it stays channels-first, where the gate has no tile bound, and with the
        layout on it runs the odd class."""
        model = _make_model(n, c, k, h, w, True, "leaky_relu")
        x = (
            np.random.default_rng(47)
            .uniform(-1.0, 1.0, [n, c, h, w])
            .astype(np.float16)
        )
        params = layout_set(model_runner, monkeypatch, tmp_path)
        tag = f"{n}_{c}_{k}_{h}x{w}"
        ref, ref_forms = _run_layout_arm(
            model_runner, monkeypatch, tmp_path, model, x, f"oddgen_{tag}", "0"
        )
        got, forms = _run_layout_arm(
            model_runner, monkeypatch, tmp_path, model, x, f"oddcls_{tag}", "1"
        )
        if len(forms) != 1 or not forms[0][3]:
            if not has_layout_forms(params):
                # The set lists no odd class: the conv stays on the general instance.
                assert len(forms) == 1 and forms == ref_forms, (forms, ref_forms)
                assert not any(forms[0][1:4]), forms
                _assert_bitwise(got, ref, "general instance, layout on against off")
                return
            if _chain_forms_off(params):
                # The gate of the arch's set runs the conv as a direct conv with the layout on: the values only.
                assert not forms, forms
                _assert_layout_values(
                    got,
                    ref,
                    forms,
                    ref_forms,
                    "the conv with the layout on against the layout off",
                )
                return
            if not _winograd_required():
                pytest.skip("no odd-class Winograd conv in the compiled IR")
        assert len(forms) == 1 and len(ref_forms) == 1, (forms, ref_forms)
        assert not ref_forms[0][3], ref_forms
        assert (
            forms[0][3] and not forms[0][1] and not forms[0][2] and forms[0][4] == waves
        ), forms
        _assert_bitwise(got, ref, "odd-class instance against the general instance")


def _make_f32_model(in_c, out_c, h, w, bias, tail, seed=17):
    """x -> fp32 Conv 3x3 -> tail: "none", "leaky", "relu" or "residual" (Relu, * 0.5, + r, Relu)."""
    shape = [1, out_c, h, w]
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, in_c, h, w])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)
    inputs = [x]
    rng = np.random.default_rng(seed)
    scale = 1.0 / np.sqrt(9.0 * in_c)
    inits = [
        numpy_helper.from_array(
            rng.uniform(-scale, scale, [out_c, in_c, 3, 3]).astype(np.float32), "w"
        )
    ]
    if bias:
        inits.append(
            numpy_helper.from_array(
                rng.uniform(-0.5, 0.5, [out_c]).astype(np.float32), "b"
            )
        )
    nodes = [
        helper.make_node(
            "Conv",
            ["x", "w", "b"] if bias else ["x", "w"],
            ["y" if tail == "none" else "c"],
            kernel_shape=[3, 3],
            strides=[1, 1],
            pads=[1, 1, 1, 1],
            dilations=[1, 1],
            group=1,
        )
    ]
    if tail == "leaky":
        nodes.append(helper.make_node("LeakyRelu", ["c"], ["y"], alpha=0.2))
    elif tail == "relu":
        nodes.append(helper.make_node("Relu", ["c"], ["y"]))
    elif tail == "residual":
        inputs.append(helper.make_tensor_value_info("r", TensorProto.FLOAT, shape))
        inits.append(numpy_helper.from_array(np.array(0.5, np.float32), "s"))
        nodes += [
            helper.make_node("Relu", ["c"], ["a"]),
            helper.make_node("Mul", ["a", "s"], ["m"]),
            helper.make_node("Add", ["m", "r"], ["t"]),
            helper.make_node("Relu", ["t"], ["y"]),
        ]
    return make_model_from_nodes(nodes, inputs, [y], initializers=inits)


# The archs with the fp32 kernel (winogradF32KernelSupportsArch).
_F32_ARCHS = (
    "gfx1150",
    "gfx1151",
    "gfx1152",
    "gfx1153",
    "gfx1170",
    "gfx1171",
    "gfx1172",
    "gfx1200",
    "gfx1201",
)
_F32_TARGET = []


def _f32_target(model_runner, monkeypatch, tmp_path):
    """The arch the compiler resolved (ROCK_ARCH, else the GPU), or None when it built no rocMLIR kernel. Read once per
    run from the code object of a direct conv: it does not depend on any Winograd choice. Winograd is off for the
    call only."""
    if not _F32_TARGET:
        dump_dir = tmp_path / "ir_target"
        dump_dir.mkdir()
        with monkeypatch.context() as env:
            env.setenv("HIPDNN_EP_WINOGRAD", "0")
            env.setenv("HIPDNN_EP_IR_DUMP_PATH", str(dump_dir / "ir.mlir"))
            env.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
            model = _make_f32_model(64, 64, 72, 84, True, "none")
            x = np.zeros([1, 64, 72, 84], np.float32)
            model_runner.run_sample(model, [x], name="probe_target")
        dumps = sorted(dump_dir.glob("*.mlir"))
        assert dumps, "HIPDNN_EP_IR_DUMP_PATH produced no IR"
        text = "".join(p.read_text(encoding="utf-8", errors="replace") for p in dumps)
        # The target triple in the embedded code object, as in "-amd-amdhsa-unknown-gfx1151".
        arch = re.search(r"-amdhsa-[a-z]*-(gfx[0-9a-f]+)", text)
        assert arch or "@wrap_rocmlir" not in text, "no target in the rocMLIR kernel"
        _F32_TARGET.append(arch.group(1) if arch else None)
    return _F32_TARGET[0]


class TestConvWinogradF32:
    """fp32 convs, on with HIPDNN_EP_WINOGRAD=1 on gfx115x, gfx117x and gfx120x, by default on gfx1151, gfx1200 and gfx1201 (docs/design/winograd-conv.md, "fp32 kernel")."""

    @pytest.fixture(autouse=True)
    def _opt_in(self, monkeypatch):
        monkeypatch.setenv("HIPDNN_EP_WINOGRAD", "1")

    @staticmethod
    def _run(model_runner, monkeypatch, tmp_path, model, xs, expect=1):
        """Run with the compiled IR dumped and check the number of fp32 Winograd convs in it. A case that expects one
        skips only on a target without the kernel."""
        target = _f32_target(model_runner, monkeypatch, tmp_path)
        if expect and target not in _F32_ARCHS:
            pytest.skip(
                f"no fp32 Winograd kernel for {target}: it exists on gfx115x, gfx117x and gfx120x only"
            )
        dump_dir = tmp_path / "ir"
        dump_dir.mkdir(exist_ok=True)
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(dump_dir / "ir.mlir"))
        monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
        actual, expected = model_runner.run_sample(model, xs)
        dumps = sorted(dump_dir.glob("*.mlir"))
        assert dumps, "HIPDNN_EP_IR_DUMP_PATH produced no IR"
        text = dumps[0].read_text(encoding="utf-8", errors="replace")
        found = max(
            len(re.findall(r"hip\.winograd_conv\([^\n]*xf32", s))
            for s in text.split("// IR Dump After")
        )
        assert found == expect, (
            f"expected {expect} fp32 Winograd conv(s), the compiled IR has {found}"
        )
        return actual, expected

    @pytest.mark.parametrize(
        "in_c,out_c,h,w,bias,tail",
        [
            (64, 64, 72, 84, True, "leaky"),
            (32, 48, 50, 46, False, "relu"),  # partial blocks in K and in the image
            (40, 80, 64, 64, True, "none"),  # C % 16 == 8, blocks of 80 K rows
            (32, 96, 40, 52, True, "leaky"),  # blocks of 32 K rows
            (64, 60, 48, 128, False, "residual"),  # no bias, K not a multiple of 8
            (64, 64, 72, 84, True, "residual"),
            (256, 512, 12, 12, True, "relu"),  # few tiles
        ],
    )
    def test_winograd_conv_f32(
        self, model_runner, monkeypatch, tmp_path, in_c, out_c, h, w, bias, tail
    ):
        model = _make_f32_model(in_c, out_c, h, w, bias, tail)
        rng = np.random.default_rng(123)
        xs = [rng.uniform(-1.0, 1.0, [1, in_c, h, w]).astype(np.float32)]
        if tail == "residual":
            xs.append(rng.uniform(-1.0, 1.0, [1, out_c, h, w]).astype(np.float32))
        actual, expected = self._run(model_runner, monkeypatch, tmp_path, model, xs)
        compare_outputs(actual, expected, atol=2e-5, rtol=2e-5, cos_threshold=0.99999)

    def test_layout_on(self, model_runner, monkeypatch, tmp_path):
        """The channels-last layout leaves an fp32 Winograd conv as it is."""
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", "1")
        model = _make_f32_model(64, 64, 72, 84, True, "leaky")
        x = (
            np.random.default_rng(5)
            .uniform(-1.0, 1.0, [1, 64, 72, 84])
            .astype(np.float32)
        )
        actual, expected = self._run(model_runner, monkeypatch, tmp_path, model, [x])
        compare_outputs(actual, expected, atol=2e-5, rtol=2e-5, cos_threshold=0.99999)

    def test_default(self, model_runner, monkeypatch, tmp_path):
        """With the variable unset, fp32 Winograd is on where whole models were measured."""
        target = _f32_target(model_runner, monkeypatch, tmp_path)
        monkeypatch.delenv("HIPDNN_EP_WINOGRAD")
        model = _make_f32_model(64, 64, 72, 84, True, "leaky")
        x = (
            np.random.default_rng(7)
            .uniform(-1.0, 1.0, [1, 64, 72, 84])
            .astype(np.float32)
        )
        actual, expected = self._run(
            model_runner,
            monkeypatch,
            tmp_path,
            model,
            [x],
            expect=int(target in ("gfx1151", "gfx1200", "gfx1201")),
        )
        compare_outputs(actual, expected, atol=2e-5, rtol=2e-5, cos_threshold=0.99999)

    def test_gate_refuses(self, model_runner, monkeypatch, tmp_path):
        """An odd H is not a shape of the kernel: the conv stays direct."""
        model = _make_f32_model(64, 64, 73, 84, True, "leaky")
        x = (
            np.random.default_rng(6)
            .uniform(-1.0, 1.0, [1, 64, 73, 84])
            .astype(np.float32)
        )
        actual, expected = self._run(
            model_runner, monkeypatch, tmp_path, model, [x], expect=0
        )
        compare_outputs(actual, expected, atol=2e-5, rtol=2e-5, cos_threshold=0.99999)

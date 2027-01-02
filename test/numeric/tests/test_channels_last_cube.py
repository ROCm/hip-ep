#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""The channels-last layout of the rocMLIR path against the layout off.

hip-rocmlir-channels-last stores the tensor between two rocMLIR conv kernels
NHWC and has the reader transpose it back. For a 1xCxCxC tensor the NHWC type
equals the NCHW one; the pass used to take that as "reader already rewritten"
and skip it, so the reader read the NHWC data as NCHW. The edges are forced
NHWC (HIPDNN_EP_ROCMLIR_CHANNELS_LAST=<min-spatial>); the cube
case and a non-cube control must both match the CPU EP.

HIPDNN_EP_ROCMLIR_CHANNELS_LAST is the one switch: with the layout on, every
part of it is on (KYXC filters, the carriers, the concat split, the conv
merges and, with Winograd, the channels-last store and load, the view reads
and the odd class). Each class below builds a graph in which one part does
its work and compares the layout on with the layout off
(HIPDNN_EP_ROCMLIR_CHANNELS_LAST=0): the values must agree, and the fusion
report shows the edge.
"""

import json
import os

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import bitwise_equal, compare_outputs
from framework.conv_layout_params import (
    has_layout_forms,
    has_view_reads,
    layout_set,
    loads_nhwc,
)
from framework.onnx_utils import make_model_from_nodes
from framework.rocmlir import rocmlir_path_active


def _chain_model(cin, mid, cout, h, w):
    rng = np.random.default_rng(23)

    def weights(co, ci):
        return (rng.standard_normal((co, ci, 3, 3)) / np.sqrt(ci * 9)).astype(
            np.float16
        )

    inits = [
        numpy_helper.from_array(weights(mid, cin), "w0"),
        numpy_helper.from_array(
            rng.uniform(-0.1, 0.1, (mid,)).astype(np.float16), "b0"
        ),
        numpy_helper.from_array(weights(cout, mid), "w1"),
        numpy_helper.from_array(
            rng.uniform(-0.1, 0.1, (cout,)).astype(np.float16), "b1"
        ),
    ]
    pads = [1, 1, 1, 1]
    nodes = [
        helper.make_node(
            "Conv", ["x", "w0", "b0"], ["c0"], kernel_shape=[3, 3], pads=pads
        ),
        helper.make_node("LeakyRelu", ["c0"], ["a"], alpha=0.1),
        helper.make_node(
            "Conv", ["a", "w1", "b1"], ["y"], kernel_shape=[3, 3], pads=pads
        ),
    ]
    model = make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, cin, h, w])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, cout, h, w])],
        initializers=inits,
    )
    feeds = [rng.uniform(-1, 1, (1, cin, h, w)).astype(np.float16)]
    return model, feeds


def _kernel_transposes(report):
    # A report may repeat a kernel's line; count each kernel once.
    per_kernel = {}
    for line in report.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if entry.get("kind") == "kernel":
            per_kernel[entry["name"]] = entry.get("ops", {}).get("hip.transpose", 0)
    return sum(per_kernel.values())


def _conv_kernels(report):
    """The rocMLIR kernels of a fusion report that run a convolution."""
    names = set()
    for line in report.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if entry.get("kind") == "kernel" and entry.get("anchor") == "hip.conv":
            names.add(entry["name"])
    return len(names)


def _rel_l2(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def _run_off_on(model_runner, monkeypatch, tmp_path, model, feeds, name, on):
    """The model with the layout off and with HIPDNN_EP_ROCMLIR_CHANNELS_LAST=`on`, each against the CPU EP.
    Returns (off, on), each (output, fusion report path or None)."""
    outputs = []
    for arm, switch in (("off", "0"), ("on", on)):
        report = tmp_path / f"fusion_{arm}.jsonl"
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", switch)
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR_FUSION_REPORT", str(report))
        actual, expected = model_runner.run_sample(model, feeds, name=f"{name}_{arm}")
        compare_outputs(actual, expected, atol=2e-2, rtol=2e-2)
        outputs.append((actual[0], report if report.exists() else None))
    return outputs[0], outputs[1]


class TestChannelsLastCube:
    @pytest.mark.parametrize(
        "cin,mid,cout,h,w",
        [
            (8, 32, 16, 32, 32),  # the 1x32x32x32 edge: NHWC type == NCHW type
            (8, 32, 16, 32, 48),  # control: 1x32x32x48
        ],
    )
    def test_nhwc_edge_matches_nchw(
        self, model_runner, monkeypatch, tmp_path, cin, mid, cout, h, w
    ):
        model, feeds = _chain_model(cin, mid, cout, h, w)
        # Both convs must be rocMLIR kernels: a Winograd conv has no kernel in the report.
        monkeypatch.setenv("HIPDNN_EP_WINOGRAD", "0")
        off, on = _run_off_on(
            model_runner,
            monkeypatch,
            tmp_path,
            model,
            feeds,
            f"cl_cube_{mid}_{h}x{w}",
            "256",
        )
        if on[1] is not None and off[1] is not None:
            assert _kernel_transposes(off[1]) == 0, (
                "the layout is not off with the switch at 0"
            )
            # Producer transposes to NHWC, reader back to NCHW, and the reader takes its filter KYXC (OHWI) and
            # views it back: rocMLIR walks an NHWC input's GEMM K in (y, x, c) order either way.
            assert _kernel_transposes(on[1]) == 3, (
                "the conv -> conv edge is not stored NHWC with a KYXC reader"
            )
        rel = _rel_l2(on[0], off[0])
        print(
            f"channels-last vs NCHW: rel_l2 {rel:.3e}, bitwise {bitwise_equal(on[0], off[0])}"
        )
        assert rel <= 1e-3, (
            f"the layout moved the output beyond split-K jitter: rel_l2 {rel:.3e}"
        )


def _int8_chain_model(channels, h, w, between):
    """Three QDQ convs -> `between` -> three QDQ convs with int8 activations and weights; `between` is None, "Resize"
    (nearest 2x) or "MaxPool" (2 x 2)."""
    rng = np.random.default_rng(31)

    def scalar(name, value, dtype):
        return numpy_helper.from_array(np.array(value, dtype=dtype), name)

    inits = [
        # Powers of two: the requantize is exact, so a tie rounds the same way on every EP. With other scales a
        # float error decides a tie, and the convs behind it amplify the difference.
        scalar("s", 2.0**-6, np.float32),
        scalar("ws", 2.0**-8, np.float32),
        scalar("bs", 2.0**-14, np.float32),
        scalar("z", 0, np.int8),
        scalar("bz", 0, np.int32),
        numpy_helper.from_array(np.array([1, 1, 2, 2], dtype=np.float32), "scales"),
    ]
    nodes = []

    def conv(x, i):
        inits.extend(
            [
                numpy_helper.from_array(
                    rng.integers(-127, 128, (channels, channels, 3, 3), dtype=np.int8),
                    f"w{i}",
                ),
                numpy_helper.from_array(
                    rng.integers(-2000, 2000, (channels,), dtype=np.int32), f"b{i}"
                ),
            ]
        )
        nodes.extend(
            [
                helper.make_node("DequantizeLinear", [x, "s", "z"], [f"xf{i}"]),
                helper.make_node("DequantizeLinear", [f"w{i}", "ws", "z"], [f"wf{i}"]),
                helper.make_node("DequantizeLinear", [f"b{i}", "bs", "bz"], [f"bf{i}"]),
                helper.make_node(
                    "Conv",
                    [f"xf{i}", f"wf{i}", f"bf{i}"],
                    [f"c{i}"],
                    kernel_shape=[3, 3],
                    pads=[1, 1, 1, 1],
                ),
                helper.make_node("Relu", [f"c{i}"], [f"r{i}"]),
                helper.make_node("QuantizeLinear", [f"r{i}", "s", "z"], [f"q{i}"]),
            ]
        )
        return f"q{i}"

    t, oh, ow = conv(conv(conv("x", 0), 1), 2), h, w
    if between:
        nodes.append(helper.make_node("DequantizeLinear", [t, "s", "z"], ["mf"]))
        if between == "Resize":
            nodes.append(
                helper.make_node(
                    "Resize",
                    ["mf", "", "scales"],
                    ["m"],
                    mode="nearest",
                    coordinate_transformation_mode="asymmetric",
                    nearest_mode="floor",
                )
            )
            oh, ow = 2 * h, 2 * w
        else:
            nodes.append(
                helper.make_node(
                    between, ["mf"], ["m"], kernel_shape=[2, 2], strides=[2, 2]
                )
            )
            oh, ow = h // 2, w // 2
        nodes.append(helper.make_node("QuantizeLinear", ["m", "s", "z"], ["mq"]))
        t = "mq"
    out = conv(conv(conv(t, 3), 4), 5)
    model = make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.INT8, [1, channels, h, w])],
        [helper.make_tensor_value_info(out, TensorProto.INT8, [1, channels, oh, ow])],
        initializers=inits,
        opset=13,
    )
    feeds = [rng.integers(-128, 128, (1, channels, h, w), dtype=np.int8)]
    return model, feeds


class TestChannelsLastInt8:
    """The i8 tensors between quantized convs. Integer sums have no rounding order, so the layout may not change a
    single value."""

    @pytest.mark.parametrize("between", [None, "Resize", "MaxPool"])
    @pytest.mark.parametrize(
        "channels,h,w",
        [
            (32, 32, 32),  # NHWC type == NCHW type
            (32, 32, 48),
            (48, 24, 40),
            (24, 32, 48),  # not whole vector loads: stays NCHW
        ],
    )
    def test_int8_edge_is_bitwise_equal(
        self, model_runner, monkeypatch, tmp_path, channels, h, w, between
    ):
        model, feeds = _int8_chain_model(channels, h, w, between)
        name = f"cl_int8_{between}_{channels}_{h}x{w}"
        off, on = _run_off_on(
            model_runner, monkeypatch, tmp_path, model, feeds, name, "16"
        )
        assert len(np.unique(off[0])) > 8, "the output is nearly constant"
        if on[1] is not None and off[1] is not None:
            print(
                f"kernel transposes: off {_kernel_transposes(off[1])}, on {_kernel_transposes(on[1])}"
            )
            assert _kernel_transposes(off[1]) == 0, (
                "the layout is not off with the switch at 0"
            )
            if channels == 24:
                assert _kernel_transposes(on[1]) == 0
            elif between is None:
                # Five edges, each with the store view, the load view and the KYXC filter view.
                assert _kernel_transposes(on[1]) == 15
            else:
                assert _kernel_transposes(on[1]) > 0, "no int8 edge is stored NHWC"
        assert bitwise_equal(on[0], off[0]), "the layout changed an int8 result"


def _model_transpose_model(cin, cout, h, w, kernel, stride, int8):
    """Transpose (NHWC -> NCHW) -> Conv of a channels-last graph input, as a model with channels-last activations has
    it. With `int8` the conv is in QDQ form, with exact power-of-two scales."""
    rng = np.random.default_rng(37)
    pad = kernel // 2
    conv = {
        "kernel_shape": [kernel, kernel],
        "pads": [pad] * 4,
        "strides": [stride, stride],
    }
    nodes = [helper.make_node("Transpose", ["x"], ["t"], perm=[0, 3, 1, 2])]
    shape = (cout, cin, kernel, kernel)
    if int8:
        inits = [
            numpy_helper.from_array(np.array(2.0**-6, dtype=np.float32), "s"),
            numpy_helper.from_array(np.array(2.0**-8, dtype=np.float32), "ws"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), "z"),
            numpy_helper.from_array(
                rng.integers(-127, 128, shape, dtype=np.int8), "w0"
            ),
        ]
        nodes += [
            helper.make_node("DequantizeLinear", ["t", "s", "z"], ["tf"]),
            helper.make_node("DequantizeLinear", ["w0", "ws", "z"], ["wf"]),
            helper.make_node("Conv", ["tf", "wf"], ["c"], **conv),
            helper.make_node("QuantizeLinear", ["c", "s", "z"], ["y"]),
        ]
        element = TensorProto.INT8
        feed = rng.integers(-128, 128, (1, h, w, cin), dtype=np.int8)
    else:
        weights = rng.standard_normal(shape) / np.sqrt(cin * kernel * kernel)
        inits = [
            numpy_helper.from_array(weights.astype(np.float16), "w0"),
            numpy_helper.from_array(
                rng.uniform(-0.1, 0.1, (cout,)).astype(np.float16), "b0"
            ),
        ]
        nodes += [
            helper.make_node("Conv", ["t", "w0", "b0"], ["c"], **conv),
            helper.make_node("Relu", ["c"], ["y"]),
        ]
        element = TensorProto.FLOAT16
        feed = rng.uniform(-1, 1, (1, h, w, cin)).astype(np.float16)
    oh, ow = ((side + 2 * pad - kernel) // stride + 1 for side in (h, w))
    model = make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", element, [1, h, w, cin])],
        [helper.make_tensor_value_info("y", element, [1, cout, oh, ow])],
        initializers=inits,
        opset=13,
    )
    return model, [feed]


class TestChannelsLastModelTranspose:
    """A conv behind a Transpose of the model reads a channels-last tensor, so its filter goes KYXC; the values must
    not change."""

    @pytest.mark.parametrize("int8", [False, True], ids=["fp16", "int8"])
    @pytest.mark.parametrize(
        "cin,cout,h,w,kernel,stride",
        [
            (32, 32, 32, 32, 3, 1),  # NHWC type == NCHW type
            (64, 48, 16, 24, 3, 1),
            (64, 96, 33, 40, 3, 2),
            (32, 3, 24, 40, 5, 1),
            (48, 64, 24, 40, 1, 1),  # 1x1: the same bytes in both orders, stays OIHW
            (12, 32, 24, 40, 3, 1),  # not whole vector loads: the filter stays OIHW
        ],
    )
    def test_filter_order_keeps_the_values(
        self,
        request,
        model_runner,
        monkeypatch,
        tmp_path,
        cin,
        cout,
        h,
        w,
        kernel,
        stride,
        int8,
    ):
        model, feeds = _model_transpose_model(cin, cout, h, w, kernel, stride, int8)
        # The conv must be a rocMLIR kernel: a Winograd conv has no kernel in the report.
        monkeypatch.setenv("HIPDNN_EP_WINOGRAD", "0")
        name = f"cl_model_{'i8' if int8 else 'f16'}_{cin}_{cout}_{h}x{w}_k{kernel}s{stride}"
        off, on = _run_off_on(
            model_runner, monkeypatch, tmp_path, model, feeds, name, "16"
        )
        assert len(np.unique(off[0])) > 8, "the output is nearly constant"
        if rocmlir_path_active(
            request.config.getoption("--ep-dll"),
            request.config.getoption("--ep-option"),
        ):
            assert on[1] is not None and off[1] is not None, "no fusion report"
            turned = _kernel_transposes(on[1]) - _kernel_transposes(off[1])
            assert turned == (0 if cin == 12 or kernel == 1 else 1), (
                f"{turned} filters are stored KYXC"
            )
        if int8:
            assert bitwise_equal(on[0], off[0]), "the filter order changed a value"
        else:
            rel = _rel_l2(on[0], off[0])
            print(f"KYXC filter vs OIHW: rel_l2 {rel:.3e}")
            assert rel <= 1e-3, f"the filter order moved the output: rel_l2 {rel:.3e}"


def _winograd_chain_model(cin, mid, cout, h, w):
    """A 3x3 conv the Winograd gate takes (with LeakyRelu), read by a 1x1 conv that stays on rocMLIR."""
    rng = np.random.default_rng(29)
    inits = [
        numpy_helper.from_array(
            (rng.standard_normal((mid, cin, 3, 3)) / np.sqrt(cin * 9)).astype(
                np.float16
            ),
            "w0",
        ),
        numpy_helper.from_array(
            rng.uniform(-0.1, 0.1, (mid,)).astype(np.float16), "b0"
        ),
        numpy_helper.from_array(
            (rng.standard_normal((cout, mid, 1, 1)) / np.sqrt(mid)).astype(np.float16),
            "w1",
        ),
        numpy_helper.from_array(
            rng.uniform(-0.1, 0.1, (cout,)).astype(np.float16), "b1"
        ),
    ]
    nodes = [
        helper.make_node(
            "Conv", ["x", "w0", "b0"], ["c0"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
        ),
        helper.make_node("LeakyRelu", ["c0"], ["a"], alpha=0.1),
        helper.make_node("Conv", ["a", "w1", "b1"], ["y"], kernel_shape=[1, 1]),
    ]
    model = make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, cin, h, w])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, cout, h, w])],
        initializers=inits,
    )
    feeds = [rng.uniform(-1, 1, (1, cin, h, w)).astype(np.float16)]
    return model, feeds


class TestWinogradNhwcStore:
    @pytest.mark.parametrize(
        "cin,mid,cout,h,w",
        [
            (64, 64, 32, 72, 84),  # C a multiple of 16, a whole K block
            (40, 72, 32, 72, 84),  # any-C instance, a half K block (K % 16 == 8)
            (64, 64, 32, 64, 64),  # 1x64x64x64: the NHWC type equals the NCHW type
            (
                64,
                64,
                32,
                71,
                83,
            ),  # odd H and W: the odd-class instance, partial tiles in the last row and column
            (40, 72, 32, 45, 84),  # odd H only, any C, a half K block
        ],
    )
    def test_winograd_nhwc_store_matches_nchw(
        self, model_runner, monkeypatch, tmp_path, cin, mid, cout, h, w
    ):
        # The 3x3 conv reads the graph input, so it is a Winograd conv with the layout on and off; with the layout
        # on it stores channels-last for the 1x1 reader (an odd side: the odd-class instance), unless the parameter
        # set of the arch lists no form of the layout.
        params = layout_set(model_runner, monkeypatch, tmp_path)
        model, feeds = _winograd_chain_model(cin, mid, cout, h, w)
        name = f"wnhwc_{cin}_{mid}_{h}x{w}"
        off, on = _run_off_on(
            model_runner, monkeypatch, tmp_path, model, feeds, name, "256"
        )
        if on[1] is not None and off[1] is not None:
            print(
                f"reader transposes: off {_kernel_transposes(off[1])}, on {_kernel_transposes(on[1])}"
            )
            assert _kernel_transposes(off[1]) == 0, (
                "the layout is not off with the switch at 0"
            )
            if has_layout_forms(params):
                assert _kernel_transposes(on[1]) >= 1, (
                    "the 1x1 reader does not view a channels-last input back"
                )
            else:
                assert _kernel_transposes(on[1]) == 0, (
                    "a Winograd conv stores channels-last without the form"
                )
        rel = _rel_l2(on[0], off[0])
        print(
            f"Winograd NHWC store vs NCHW: rel_l2 {rel:.3e}, bitwise {bitwise_equal(on[0], off[0])}"
        )
        assert rel <= 1e-3, f"the NHWC store moved the output: rel_l2 {rel:.3e}"


def _pad_chain_model(cin, mid, cout, h, w, mode):
    """conv -> LeakyRelu -> Pad(1 on H and W) -> conv without pads: the pad sits between two rocMLIR convs."""
    rng = np.random.default_rng(31)

    def weights(co, ci):
        return (rng.standard_normal((co, ci, 3, 3)) / np.sqrt(ci * 9)).astype(
            np.float16
        )

    inits = [
        numpy_helper.from_array(weights(mid, cin), "w0"),
        numpy_helper.from_array(
            rng.uniform(-0.1, 0.1, (mid,)).astype(np.float16), "b0"
        ),
        numpy_helper.from_array(weights(cout, mid), "w1"),
        numpy_helper.from_array(
            rng.uniform(-0.1, 0.1, (cout,)).astype(np.float16), "b1"
        ),
        numpy_helper.from_array(
            np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64), "pads"
        ),
    ]
    nodes = [
        helper.make_node(
            "Conv", ["x", "w0", "b0"], ["c0"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
        ),
        helper.make_node("LeakyRelu", ["c0"], ["a"], alpha=0.1),
        helper.make_node("Pad", ["a", "pads"], ["p"], mode=mode),
        helper.make_node("Conv", ["p", "w1", "b1"], ["y"], kernel_shape=[3, 3]),
    ]
    model = make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, cin, h, w])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, cout, h, w])],
        initializers=inits,
    )
    feeds = [rng.uniform(-1, 1, (1, cin, h, w)).astype(np.float16)]
    return model, feeds


class TestChannelsLastPadCarrier:
    @pytest.mark.parametrize("mode", ["reflect", "edge", "constant"])
    @pytest.mark.parametrize(
        "cin,mid,cout,h,w", [(8, 32, 16, 32, 48), (8, 32, 16, 30, 30)]
    )
    def test_pad_carrier_matches_nchw(
        self, model_runner, monkeypatch, tmp_path, mode, cin, mid, cout, h, w
    ):
        model, feeds = _pad_chain_model(cin, mid, cout, h, w, mode)
        monkeypatch.setenv("HIPDNN_EP_WINOGRAD", "0")
        off, on = _run_off_on(
            model_runner,
            monkeypatch,
            tmp_path,
            model,
            feeds,
            f"cl_pad_{mode}_{h}x{w}",
            "256",
        )
        if on[1] is not None and off[1] is not None:
            print(
                f"kernel transposes: off {_kernel_transposes(off[1])}, on {_kernel_transposes(on[1])}"
            )
            assert _kernel_transposes(off[1]) == 0, (
                "the layout is not off with the switch at 0"
            )
            # Producer store view + reader load view; the reader's KYXC filter view adds one.
            assert _kernel_transposes(on[1]) >= 2, "the pad did not carry the chain"
        bitwise = bitwise_equal(on[0], off[0])
        assert bitwise or _rel_l2(on[0], off[0]) <= 1e-3
        print(f"pad carrier vs NCHW: bitwise {bitwise}")


def _resize_chain_model(cin, mid, cout, h, w, mode, pad):
    """conv -> LeakyRelu -> Resize 2x on H and W [-> reflect Pad] -> conv.

    A nearest resize straight in front of a conv is absorbed into the conv kernel as a repeat view; with a pad
    between, or a linear resize, hip.resize stays a kernel of its own between the two convs.
    """
    rng = np.random.default_rng(37)

    def weights(co, ci):
        return (rng.standard_normal((co, ci, 3, 3)) / np.sqrt(ci * 9)).astype(
            np.float16
        )

    inits = [
        numpy_helper.from_array(weights(mid, cin), "w0"),
        numpy_helper.from_array(
            rng.uniform(-0.1, 0.1, (mid,)).astype(np.float16), "b0"
        ),
        numpy_helper.from_array(weights(cout, mid), "w1"),
        numpy_helper.from_array(
            rng.uniform(-0.1, 0.1, (cout,)).astype(np.float16), "b1"
        ),
        numpy_helper.from_array(np.array([1, 1, 2, 2], dtype=np.float32), "scales"),
        numpy_helper.from_array(
            np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64), "pads"
        ),
    ]
    resize = (
        {
            "mode": "nearest",
            "coordinate_transformation_mode": "asymmetric",
            "nearest_mode": "floor",
        }
        if mode == "nearest"
        else {"mode": "linear", "coordinate_transformation_mode": "half_pixel"}
    )
    nodes = [
        helper.make_node(
            "Conv", ["x", "w0", "b0"], ["c0"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
        ),
        helper.make_node("LeakyRelu", ["c0"], ["a"], alpha=0.1),
        helper.make_node("Resize", ["a", "", "scales"], ["u"], **resize),
    ]
    if pad:
        nodes.append(helper.make_node("Pad", ["u", "pads"], ["p"], mode="reflect"))
        nodes.append(
            helper.make_node("Conv", ["p", "w1", "b1"], ["y"], kernel_shape=[3, 3])
        )
    else:
        nodes.append(
            helper.make_node(
                "Conv", ["u", "w1", "b1"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
            )
        )
    model = make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, cin, h, w])],
        [
            helper.make_tensor_value_info(
                "y", TensorProto.FLOAT16, [1, cout, 2 * h, 2 * w]
            )
        ],
        initializers=inits,
    )
    feeds = [rng.uniform(-1, 1, (1, cin, h, w)).astype(np.float16)]
    return model, feeds


class TestChannelsLastNearestView:
    """A conv that absorbed a nearest 2x upsample of an NHWC edge: the repeat view is built on the NHWC argument
    and the filter goes KYXC; the values must not change."""

    @pytest.mark.parametrize(
        "cin,mid,cout,h,w",
        [(8, 32, 16, 16, 24), (8, 16, 16, 16, 16), (16, 64, 8, 18, 30)],
    )
    def test_view_matches_nchw(
        self, model_runner, monkeypatch, tmp_path, cin, mid, cout, h, w
    ):
        model, feeds = _resize_chain_model(cin, mid, cout, h, w, "nearest", pad=False)
        monkeypatch.setenv("HIPDNN_EP_WINOGRAD", "0")
        off, on = _run_off_on(
            model_runner,
            monkeypatch,
            tmp_path,
            model,
            feeds,
            f"cl_view_{mid}_{h}x{w}",
            "256",
        )
        if on[1] is not None and off[1] is not None:
            print(
                f"kernel transposes: off {_kernel_transposes(off[1])}, on {_kernel_transposes(on[1])}"
            )
            assert _kernel_transposes(off[1]) == 0, (
                "the layout is not off with the switch at 0"
            )
            # Producer store + reader load; with the view commuted the reader's filter is KYXC too.
            assert _kernel_transposes(on[1]) == 3, (
                "the reader behind the view did not take a KYXC filter"
            )
        rel = _rel_l2(on[0], off[0])
        print(
            f"channels-last through the view vs NCHW: rel_l2 {rel:.3e}, bitwise {bitwise_equal(on[0], off[0])}"
        )
        assert rel <= 1e-3, (
            f"the layout through the view moved the output: rel_l2 {rel:.3e}"
        )


class TestChannelsLastResizeCarrier:
    """A standalone hip.resize between two convs carries the NHWC tensor (retype only)."""

    @pytest.mark.parametrize(
        "mode,pad", [("nearest", True), ("linear", False), ("linear", True)]
    )
    @pytest.mark.parametrize(
        "cin,mid,cout,h,w",
        [(8, 32, 16, 16, 24), (8, 16, 16, 16, 16), (8, 24, 16, 12, 24)],
    )
    def test_resize_carrier_matches_nchw(
        self, model_runner, monkeypatch, tmp_path, mode, pad, cin, mid, cout, h, w
    ):
        model, feeds = _resize_chain_model(cin, mid, cout, h, w, mode, pad)
        monkeypatch.setenv("HIPDNN_EP_WINOGRAD", "0")
        name = f"cl_resize_{mode}_{int(pad)}_{mid}_{h}x{w}"
        off, on = _run_off_on(
            model_runner, monkeypatch, tmp_path, model, feeds, name, "256"
        )
        if on[1] is not None and off[1] is not None:
            print(
                f"kernel transposes: off {_kernel_transposes(off[1])}, on {_kernel_transposes(on[1])}"
            )
            assert _kernel_transposes(off[1]) == 0, (
                "the layout is not off with the switch at 0"
            )
            # Producer store view + reader load view; the reader's KYXC filter view adds one.
            assert _kernel_transposes(on[1]) >= 2, "the resize did not carry the chain"
        rel = _rel_l2(on[0], off[0])
        print(
            f"resize carrier vs NCHW ({mode}): rel_l2 {rel:.3e}, bitwise {bitwise_equal(on[0], off[0])}"
        )
        assert rel <= 1e-3, f"the resize carrier moved the output: rel_l2 {rel:.3e}"


def _winograd_load_model(kind, cin, mid, cout, h, w, n=1):
    """A Winograd conv that reads a conv result: `direct` = 1x1 conv (rocMLIR kernel) -> LeakyRelu -> 3x3 conv;
    `wino` = 3x3 conv -> LeakyRelu -> 3x3 conv (Winograd to Winograd). The last conv is the graph output; `n` is the batch."""
    rng = np.random.default_rng(41)
    k0 = 1 if kind == "direct" else 3
    inits = [
        numpy_helper.from_array(
            (rng.standard_normal((mid, cin, k0, k0)) / np.sqrt(cin * k0 * k0)).astype(
                np.float16
            ),
            "w0",
        ),
        numpy_helper.from_array(
            rng.uniform(-0.1, 0.1, (mid,)).astype(np.float16), "b0"
        ),
        numpy_helper.from_array(
            (rng.standard_normal((cout, mid, 3, 3)) / np.sqrt(mid * 9)).astype(
                np.float16
            ),
            "w1",
        ),
        numpy_helper.from_array(
            rng.uniform(-0.1, 0.1, (cout,)).astype(np.float16), "b1"
        ),
    ]
    p0 = [k0 // 2] * 4
    nodes = [
        helper.make_node(
            "Conv", ["x", "w0", "b0"], ["c0"], kernel_shape=[k0, k0], pads=p0
        ),
        helper.make_node("LeakyRelu", ["c0"], ["a"], alpha=0.1),
        helper.make_node(
            "Conv", ["a", "w1", "b1"], ["c1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
        ),
        helper.make_node("LeakyRelu", ["c1"], ["y"], alpha=0.1),
    ]
    model = make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [n, cin, h, w])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [n, cout, h, w])],
        initializers=inits,
    )
    feeds = [rng.uniform(-1, 1, (n, cin, h, w)).astype(np.float16)]
    return model, feeds


def _pool_chain_model(cin, mid, cout, h, w, pool, k):
    """conv -> LeakyRelu -> k x k stride-k AveragePool / MaxPool -> conv (an encoder step)."""
    rng = np.random.default_rng(41)

    def weights(co, ci):
        return (rng.standard_normal((co, ci, 3, 3)) / np.sqrt(ci * 9)).astype(
            np.float16
        )

    inits = [
        numpy_helper.from_array(weights(mid, cin), "w0"),
        numpy_helper.from_array(
            rng.uniform(-0.1, 0.1, (mid,)).astype(np.float16), "b0"
        ),
        numpy_helper.from_array(weights(cout, mid), "w1"),
        numpy_helper.from_array(
            rng.uniform(-0.1, 0.1, (cout,)).astype(np.float16), "b1"
        ),
    ]
    nodes = [
        helper.make_node(
            "Conv", ["x", "w0", "b0"], ["c0"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
        ),
        helper.make_node("LeakyRelu", ["c0"], ["a"], alpha=0.1),
        helper.make_node(pool, ["a"], ["p"], kernel_shape=[k, k], strides=[k, k]),
        helper.make_node(
            "Conv", ["p", "w1", "b1"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
        ),
    ]
    model = make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, cin, h, w])],
        [
            helper.make_tensor_value_info(
                "y", TensorProto.FLOAT16, [1, cout, h // k, w // k]
            )
        ],
        initializers=inits,
    )
    feeds = [rng.uniform(-1, 1, (1, cin, h, w)).astype(np.float16)]
    return model, feeds


class TestChannelsLastPoolCarrier:
    """A K x K stride-K average or max hip.pool between two convs carries the NHWC tensor (channels_last = 1): the
    NHWC kernel reduces the same elements in the same order as the NCHW one."""

    @pytest.mark.parametrize(
        "pool,k",
        [("AveragePool", 2), ("MaxPool", 2), ("AveragePool", 4), ("MaxPool", 4)],
    )
    @pytest.mark.parametrize(
        "cin,mid,cout,h,w",
        [
            (8, 32, 16, 32, 48),
            (
                8,
                16,
                16,
                32,
                32,
            ),  # K = 2: the pooled 1x16x16x16 tensor has equal NHWC and NCHW types
            (8, 24, 16, 24, 40),  # C % 16 == 8
        ],
    )
    def test_pool_carrier_matches_nchw(
        self, model_runner, monkeypatch, tmp_path, pool, k, cin, mid, cout, h, w
    ):
        model, feeds = _pool_chain_model(cin, mid, cout, h, w, pool, k)
        monkeypatch.setenv("HIPDNN_EP_WINOGRAD", "0")
        name = f"cl_pool_{pool}_{k}_{mid}_{h}x{w}"
        off, on = _run_off_on(
            model_runner, monkeypatch, tmp_path, model, feeds, name, "16"
        )
        if on[1] is not None and off[1] is not None:
            print(
                f"kernel transposes: off {_kernel_transposes(off[1])}, on {_kernel_transposes(on[1])}"
            )
            assert _kernel_transposes(off[1]) == 0, (
                "the layout is not off with the switch at 0"
            )
            # Producer store view + reader load view; the reader's KYXC filter view adds one.
            assert _kernel_transposes(on[1]) >= 2, "the pool did not carry the chain"
        rel = _rel_l2(on[0], off[0])
        print(
            f"pool carrier vs NCHW ({pool} {k}): rel_l2 {rel:.3e}, bitwise {bitwise_equal(on[0], off[0])}"
        )
        assert rel <= 1e-3, f"the pool carrier moved the output: rel_l2 {rel:.3e}"


class TestWinogradNhwcLoad:
    """A Winograd conv loads an NHWC edge with one vector load per tile position, where the load rule of the arch
    admits its shape (up to 48 input channels, or a small image with a small filter). Per channel the operands
    are those of the NCHW load, so the Winograd conv itself is bitwise equal."""

    @pytest.mark.parametrize(
        "kind,cin,mid,cout,h,w,n",
        [
            ("direct", 8, 32, 64, 72, 84, 1),  # C a multiple of 16
            (
                "direct",
                8,
                40,
                72,
                72,
                84,
                1,
            ),  # any-C instance: a half channel block, a half K block
            (
                "direct",
                8,
                48,
                64,
                48,
                48,
                1,
            ),  # 1x48x48x48: the NHWC type equals the NCHW type
            (
                "direct",
                8,
                24,
                32,
                30,
                46,
                1,
            ),  # edge tiles on a small image, C % 16 == 8
            (
                "direct",
                8,
                64,
                64,
                40,
                52,
                1,
            ),  # above 48 channels: a small image with a small filter
            (
                "wino",
                64,
                48,
                64,
                72,
                84,
                1,
            ),  # Winograd -> Winograd: NHWC store and NHWC load
            ("wino", 40, 40, 72, 72, 84, 1),
            (
                "wino",
                448,
                448,
                448,
                12,
                12,
                8,
            ),  # N * C * K >= 1.5M: the 8-wave instances
            (
                "direct",
                8,
                48,
                64,
                71,
                83,
                1,
            ),  # odd H and W: the odd-class load instance behind a conv kernel
            ("direct", 8, 40, 72, 84, 45, 1),  # odd W only, C % 16 == 8
            ("wino", 64, 48, 64, 45, 83, 1),  # odd sides, Winograd -> Winograd
        ],
    )
    def test_winograd_nhwc_load_matches_nchw(
        self, model_runner, monkeypatch, tmp_path, kind, cin, mid, cout, h, w, n
    ):
        params = layout_set(model_runner, monkeypatch, tmp_path)
        model, feeds = _winograd_load_model(kind, cin, mid, cout, h, w, n)
        name = f"wload_{kind}_{mid}_{cout}_{h}x{w}"
        off, on = _run_off_on(
            model_runner, monkeypatch, tmp_path, model, feeds, name, "256"
        )
        if kind == "direct" and on[1] is not None and off[1] is not None:
            print(
                f"producer transposes: off {_kernel_transposes(off[1])}, on {_kernel_transposes(on[1])}"
            )
            assert _kernel_transposes(off[1]) == 0, (
                "the layout is not off with the switch at 0"
            )
            # The 1x1 kernel stores NHWC for the 3x3 conv behind it, where the load rule of the arch's parameter
            # set admits that conv.
            if loads_nhwc(mid, cout, h, w, params):
                assert _kernel_transposes(on[1]) >= 1, (
                    "the 1x1 conv does not store channels-last"
                )
        rel = _rel_l2(on[0], off[0])
        bitwise = bitwise_equal(on[0], off[0])
        print(
            f"Winograd NHWC load vs NCHW ({kind}): rel_l2 {rel:.3e}, bitwise {bitwise}"
        )
        assert rel <= 1e-3, f"the NHWC load moved the output: rel_l2 {rel:.3e}"
        both_winograd = (
            kind == "wino"
            and on[1] is not None
            and off[1] is not None
            and _conv_kernels(on[1]) == 0
            and _conv_kernels(off[1]) == 0
        )
        if both_winograd:
            # No rocMLIR kernel in either module: both Winograd convs compute the same values.
            assert bitwise, "Winograd NHWC store + load is not bitwise equal to NCHW"


def _host_ops(report):
    """The op counts of main_graph in a fusion report."""
    for line in report.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if entry.get("kind") == "host" and entry.get("name") == "main_graph":
            return entry.get("ops", {})
    return {}


def _unet_step_model(cin, ca, cb, cout, h, w):
    """One U-Net level: a = act(conv(x)) is the skip; d = act(conv(AveragePool(a))); the decoder conv reads
    concat(nearest2x(d), a)."""
    rng = np.random.default_rng(59)

    def weights(co, ci):
        return (rng.standard_normal((co, ci, 3, 3)) / np.sqrt(ci * 9)).astype(
            np.float16
        )

    def bias(co):
        return rng.uniform(-0.1, 0.1, (co,)).astype(np.float16)

    inits = [
        numpy_helper.from_array(weights(ca, cin), "wa"),
        numpy_helper.from_array(bias(ca), "ba"),
        numpy_helper.from_array(weights(cb, ca), "wd"),
        numpy_helper.from_array(bias(cb), "bd"),
        numpy_helper.from_array(weights(cout, ca + cb), "w"),
        numpy_helper.from_array(bias(cout), "b"),
        numpy_helper.from_array(np.array([1, 1, 2, 2], dtype=np.float32), "scales"),
    ]
    pads = [1, 1, 1, 1]
    nodes = [
        helper.make_node(
            "Conv", ["x", "wa", "ba"], ["ca"], kernel_shape=[3, 3], pads=pads
        ),
        helper.make_node("LeakyRelu", ["ca"], ["a"], alpha=0.1),
        helper.make_node(
            "AveragePool", ["a"], ["p"], kernel_shape=[2, 2], strides=[2, 2]
        ),
        helper.make_node(
            "Conv", ["p", "wd", "bd"], ["cd"], kernel_shape=[3, 3], pads=pads
        ),
        helper.make_node("LeakyRelu", ["cd"], ["d"], alpha=0.1),
        helper.make_node(
            "Resize",
            ["d", "", "scales"],
            ["u"],
            mode="nearest",
            coordinate_transformation_mode="asymmetric",
            nearest_mode="floor",
        ),
        helper.make_node("Concat", ["u", "a"], ["cat"], axis=1),
        helper.make_node(
            "Conv", ["cat", "w", "b"], ["c"], kernel_shape=[3, 3], pads=pads
        ),
        helper.make_node("LeakyRelu", ["c"], ["y"], alpha=0.1),
    ]
    model = make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, cin, h, w])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, cout, h, w])],
        initializers=inits,
    )
    feeds = [rng.uniform(-1, 1, (1, cin, h, w)).astype(np.float16)]
    return model, feeds


class TestChannelsLastSwitch:
    """HIPDNN_EP_ROCMLIR_CHANNELS_LAST=1 turns on the layout and every part of it: KYXC filters, the Winograd
    store / load / view reads, the carriers and the concat split, here on one U-Net level."""

    @pytest.mark.parametrize("winograd", ["0", None])
    @pytest.mark.parametrize(
        "cin,ca,cb,cout,h,w", [(16, 32, 48, 32, 32, 48), (16, 48, 80, 48, 64, 64)]
    )
    def test_one_switch(
        self, model_runner, monkeypatch, tmp_path, winograd, cin, ca, cb, cout, h, w
    ):
        params = layout_set(model_runner, monkeypatch, tmp_path)
        model, feeds = _unet_step_model(cin, ca, cb, cout, h, w)
        if winograd is not None:
            monkeypatch.setenv("HIPDNN_EP_WINOGRAD", winograd)
        outputs = {}
        for switch in ("0", "1"):
            report = tmp_path / f"fusion_switch_{switch}.jsonl"
            dump_dir = tmp_path / f"ir_{switch}"
            dump_dir.mkdir(exist_ok=True)
            monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", switch)
            monkeypatch.setenv("HIPDNN_EP_ROCMLIR_FUSION_REPORT", str(report))
            monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(dump_dir / "ir.mlir"))
            monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
            name = f"cl_switch_{switch}_{winograd}_{ca}_{cb}_{h}x{w}"
            actual, expected = model_runner.run_sample(model, feeds, name=name)
            compare_outputs(actual, expected, atol=2e-2, rtol=2e-2)
            ir = "".join(
                p.read_text(encoding="utf-8", errors="replace")
                for p in sorted(dump_dir.glob("*.mlir"))
            )
            outputs[switch] = (
                actual[0],
                _host_ops(report) if report.exists() else None,
                _kernel_transposes(report) if report.exists() else None,
                ir,
            )
        off, on = outputs["0"], outputs["1"]
        assert "channels_last = 1" not in off[3] and "input_view" not in off[3], (
            "off is not today's module"
        )
        if on[1] is not None:
            concat = on[1].get("hip.concat", 0) + on[1].get("tensor.insert_slice", 0)
            print(
                f"switch on: concat ops {concat}, kernel transposes {off[2]} -> {on[2]}"
            )
            if winograd is None and params is not None and not has_view_reads(params):
                # The decoder conv is a Winograd conv, and its upsampled half would not be one on an arch whose
                # parameter set lists no view reads: the conv stays whole.
                assert concat > 0, (
                    "the decoder conv was split although a half loses Winograd"
                )
            else:
                assert concat == 0, "the decoder conv was not split over its concat"
        if os.environ.get("HIPDNN_EP_ROCMLIR") != "1":
            pass  # the layout is a rocMLIR-path feature: only the result is compared on the default path
        elif winograd == "0":
            # Every conv is a rocMLIR kernel: the skip, the pool and both halves of the split form chains.
            assert "channels_last = 1" in on[3], "the pool did not carry the chain"
            if on[2] is not None:
                assert on[2] > off[2], "no channels-last edge"
        elif "hip.winograd_conv(" in on[3] and has_view_reads(params):
            # The upsampled half of the split is a Winograd conv that reads the upsample's source in place, on an
            # arch whose parameter set lists the view reads.
            assert 'input_view = "up2"' in on[3], (
                "the upsampled half does not read its source in place"
            )
        elif params is not None:
            # The parameter set of the arch lists no view read: no conv reads the upsample's source in place.
            assert "input_view" not in on[3], "a conv reads a view in place"
        rel = _rel_l2(on[0], off[0])
        print(f"one switch on vs off (winograd {winograd}): rel_l2 {rel:.3e}")
        assert rel <= 3e-3, f"the layout moved the output: rel_l2 {rel:.3e}"

#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""conv(concat(a, b)) split into conv(a) + conv(b), a part of the channels-last layout.

A conv is linear in its input channels, so a conv that alone reads the channel
concat of two tensors can run as one conv per tensor, the second taking the
first's result as a residual. The concat tensor is then never stored, and the
two tensors can be stored channels-last on their own. The partial sum is
rounded to fp16 once more than in the single conv, so the result is close to
the single conv's, not equal to it; both must match the CPU EP.

The split runs with the layout on (HIPDNN_EP_ROCMLIR_CHANNELS_LAST); the
single conv is the module with the layout off (0). A half the Winograd gate
admits gets a zero bias so that both halves keep the shape-class Winograd
instances.
"""

import json
import os

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.conv_layout_params import has_view_reads, layout_set
from framework.onnx_utils import make_model_from_nodes

pytestmark = pytest.mark.skipif(
    os.environ.get("HIPDNN_EP_ROCMLIR") != "1",
    reason="the concat split is a rocMLIR fusion pass (HIPDNN_EP_ROCMLIR=1)",
)


def _rel_l2(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def _report_entries(report):
    return [
        json.loads(line) for line in report.read_text(encoding="utf-8").splitlines()
    ]


def _host_ops(report):
    """The op counts of main_graph in a fusion report."""
    for entry in _report_entries(report):
        if entry.get("kind") == "host" and entry.get("name") == "main_graph":
            return entry.get("ops", {})
    return {}


def _kernel_transposes(report):
    # A report may repeat a kernel's line; count each kernel once.
    per_kernel = {}
    for entry in _report_entries(report):
        if entry.get("kind") == "kernel":
            per_kernel[entry["name"]] = entry.get("ops", {}).get("hip.transpose", 0)
    return sum(per_kernel.values())


def _concat_ops(ops):
    return ops.get("hip.concat", 0) + ops.get("tensor.insert_slice", 0)


def _concat_conv_model(cin, ca, cb, cout, h, w, kernel, upsample):
    """A decoder step: conv(concat(B', A)) with A = act(conv(x)) (the skip) and B' = act(conv(x)) or, with `upsample`,
    the nearest 2x upsample of act(conv(AveragePool(x)))."""
    rng = np.random.default_rng(53)

    def weights(co, ci, k=3):
        return (rng.standard_normal((co, ci, k, k)) / np.sqrt(ci * k * k)).astype(
            np.float16
        )

    pad = kernel // 2
    inits = [
        numpy_helper.from_array(weights(ca, cin), "wa"),
        numpy_helper.from_array(rng.uniform(-0.1, 0.1, (ca,)).astype(np.float16), "ba"),
        numpy_helper.from_array(weights(cb, cin), "wb"),
        numpy_helper.from_array(rng.uniform(-0.1, 0.1, (cb,)).astype(np.float16), "bb"),
        numpy_helper.from_array(weights(cout, ca + cb, kernel), "w"),
        numpy_helper.from_array(
            rng.uniform(-0.1, 0.1, (cout,)).astype(np.float16), "b"
        ),
        numpy_helper.from_array(np.array([1, 1, 2, 2], dtype=np.float32), "scales"),
    ]
    nodes = [
        helper.make_node(
            "Conv", ["x", "wa", "ba"], ["ca"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
        ),
        helper.make_node("LeakyRelu", ["ca"], ["a"], alpha=0.1),
    ]
    if upsample:
        nodes += [
            helper.make_node(
                "AveragePool", ["x"], ["xp"], kernel_shape=[2, 2], strides=[2, 2]
            ),
            helper.make_node(
                "Conv",
                ["xp", "wb", "bb"],
                ["cb"],
                kernel_shape=[3, 3],
                pads=[1, 1, 1, 1],
            ),
            helper.make_node("LeakyRelu", ["cb"], ["d"], alpha=0.1),
            helper.make_node(
                "Resize",
                ["d", "", "scales"],
                ["bu"],
                mode="nearest",
                coordinate_transformation_mode="asymmetric",
                nearest_mode="floor",
            ),
        ]
    else:
        nodes += [
            helper.make_node(
                "Conv",
                ["x", "wb", "bb"],
                ["cb"],
                kernel_shape=[3, 3],
                pads=[1, 1, 1, 1],
            ),
            helper.make_node("LeakyRelu", ["cb"], ["bu"], alpha=0.1),
        ]
    nodes += [
        helper.make_node("Concat", ["bu", "a"], ["cat"], axis=1),
        helper.make_node(
            "Conv",
            ["cat", "w", "b"],
            ["c"],
            kernel_shape=[kernel, kernel],
            pads=[pad] * 4,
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


def _whole_conv_is_winograd(params, c, k, h, w):
    """Whether a 3x3 conv of c -> k channels at h x w that could read channels-last runs as a Winograd conv with
    the layout on and Winograd unset: the gate of the GPU's parameter set (framework.conv_layout_params), for
    the shapes of this file. None: no set, so no Winograd by default."""
    if params is None:
        return False
    if params == "gfx120x":
        tiles = ((h + 1) // 2) * ((w + 1) // 2)
        return not (tiles <= 64 and c * k <= (1 << 18))
    return True


class TestConcatSplit:
    """The concat split: conv(concat(a, b)) runs as conv(a) + conv(b), the second conv taking the first as a
    residual. The partial sum is rounded to fp16 once more, so the result is close to, not equal to, the single
    conv's. The split is structural: every two-piece concat whose pieces fill whole vector loads, in front of a
    direct or a Winograd-form conv. It is a part of the channels-last layout: the single conv is the layout off."""

    @pytest.mark.parametrize("winograd", ["0", None])  # None: Winograd on (the default)
    @pytest.mark.parametrize(
        "cin,ca,cb,cout,h,w,kernel,upsample",
        [
            (8, 32, 48, 32, 32, 48, 3, False),
            (
                8,
                16,
                16,
                16,
                16,
                16,
                3,
                False,
            ),  # 1x16x16x16 pieces: NHWC type == NCHW type
            (8, 24, 40, 24, 24, 40, 3, True),  # decoder: upsampled piece + skip
            (8, 80, 48, 48, 64, 64, 3, True),  # a Winograd-form conv
            (8, 96, 96, 64, 24, 40, 1, False),  # 1x1 conv over the concat
            (
                8,
                16,
                16,
                16,
                24,
                40,
                1,
                False,
            ),  # 1x1 conv over few channels: split too, no size decides
        ],
    )
    def test_split_matches_single_conv(
        self,
        model_runner,
        monkeypatch,
        tmp_path,
        winograd,
        cin,
        ca,
        cb,
        cout,
        h,
        w,
        kernel,
        upsample,
    ):
        model, feeds = _concat_conv_model(cin, ca, cb, cout, h, w, kernel, upsample)
        params = None
        if winograd is not None:
            monkeypatch.setenv("HIPDNN_EP_WINOGRAD", winograd)
        else:
            # Winograd unset: whether the whole conv is a Winograd conv is the verdict of the GPU's parameter
            # set. The probes set the IR dump variables; this test does not use them.
            params = layout_set(model_runner, monkeypatch, tmp_path)
            monkeypatch.delenv("HIPDNN_EP_IR_DUMP_PATH", raising=False)
            monkeypatch.delenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", raising=False)
        outputs = {}
        for switch in ("0", "1"):
            report = tmp_path / f"fusion_split_{switch}.jsonl"
            monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", switch)
            monkeypatch.setenv("HIPDNN_EP_ROCMLIR_FUSION_REPORT", str(report))
            name = f"csplit_{switch}_{ca}_{cb}_{cout}_{h}x{w}_k{kernel}_{int(upsample)}"
            actual, expected = model_runner.run_sample(model, feeds, name=name)
            compare_outputs(actual, expected, atol=2e-2, rtol=2e-2)
            outputs[switch] = (
                actual[0],
                _host_ops(report) if report.exists() else None,
            )
        off, on = outputs["0"], outputs["1"]
        if on[1] and off[1]:
            print(
                f"concat ops in main_graph: layout off {_concat_ops(off[1])}, on {_concat_ops(on[1])}"
            )
            if (
                kernel == 3
                and _whole_conv_is_winograd(params, ca + cb, cout, h, w)
                and (not upsample or not has_view_reads(params))
            ):
                # The whole conv is a Winograd conv on this GPU, and split, a
                # half would not be one: without the upsample both pieces read
                # channel slices of one merged sibling conv, which a Winograd
                # conv does not read; with it, the upsampled piece is a view,
                # which a Winograd conv reads only where the set lists the
                # view reads. So it stays whole as a Winograd conv. Where the
                # set's gate runs the whole conv direct (or the GPU has no
                # Winograd by default), it is split.
                assert _concat_ops(on[1]) > 0, (
                    "the conv was split although a piece loses Winograd"
                )
                assert on[1].get("hip.winograd_conv", 0) >= 1, (
                    "the conv is not a Winograd conv"
                )
            else:
                assert _concat_ops(on[1]) == 0, "the conv was not split over its concat"
        rel = _rel_l2(on[0], off[0])
        print(f"concat split vs single conv: rel_l2 {rel:.3e}")
        assert rel <= 3e-3, f"the split moved the output: rel_l2 {rel:.3e}"

    def test_split_with_channels_last_chain(self, model_runner, monkeypatch, tmp_path):
        """The reason for the split: with it the skip, the pool and the pieces form channels-last chains."""
        model, feeds = _concat_conv_model(8, 32, 48, 32, 32, 48, 3, True)
        monkeypatch.setenv("HIPDNN_EP_WINOGRAD", "0")
        outputs = {}
        for arm, switch in (("off", "0"), ("on", "16")):
            report = tmp_path / f"fusion_split_cl_{arm}.jsonl"
            monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", switch)
            monkeypatch.setenv("HIPDNN_EP_ROCMLIR_FUSION_REPORT", str(report))
            actual, expected = model_runner.run_sample(
                model, feeds, name=f"csplit_cl_{arm}"
            )
            compare_outputs(actual, expected, atol=2e-2, rtol=2e-2)
            outputs[arm] = (
                actual[0],
                _kernel_transposes(report) if report.exists() else None,
                _host_ops(report) if report.exists() else None,
            )
        off, on = outputs["off"], outputs["on"]
        if on[1] is not None and off[1] is not None:
            print(f"kernel transposes: layout off {off[1]}, on {on[1]}")
            assert off[1] == 0, "the layout is not off with the switch at 0"
            assert _concat_ops(on[2]) == 0, "the conv was not split over its concat"
            assert on[1] > 0, "the split added no channels-last edge"
        rel = _rel_l2(on[0], off[0])
        print(f"concat split + channels-last vs concat: rel_l2 {rel:.3e}")
        assert rel <= 3e-3, f"the split moved the output: rel_l2 {rel:.3e}"

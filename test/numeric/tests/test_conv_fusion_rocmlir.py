#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""The conv merges around an add and a channel concat.

A conv is linear in its input channels and has one filter row per output channel:

* add: conv(h, Wm) + conv(x, Ws) runs as one conv over concat(h, x) with the filters side by side; a 1x1 shortcut
  conv of stride 2 reads x sampled at its stride.
* sibling: convs on one input run as one conv with the filters stacked, also when a concat or several kernels read
  one of them (the slice is then copied).

Each rewrite must match the CPU EP and the unfused module. The merges are structural (every site of the form is
rewritten) and part of the channels-last layout switch of the rocMLIR path; HIPDNN_EP_ROCMLIR_CONV_FUSION=0, a
debug override, gives the unfused module. The add merge is the inverse of the concat split: with both on, a merged
conv must stay merged.

On the default path the passes do not run: there the tests check that the switch and the override leave the
outputs equal to the CPU EP and to each other.
"""

import json
import os

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes

ROCMLIR = os.environ.get("HIPDNN_EP_ROCMLIR") == "1"


def _rel_l2(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def _conv_kernels(report):
    """The kernels of a fusion report whose anchor is a conv, each counted once."""
    names = set()
    for line in report.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if entry.get("kind") == "kernel" and entry.get("anchor") == "hip.conv":
            names.add(entry["name"])
    return len(names)


def _host_ops(report):
    for line in report.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if entry.get("kind") == "host" and entry.get("name") == "main_graph":
            return entry.get("ops", {})
    return {}


class _Graph:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.nodes, self.inits, self.count = [], [], 0

    def conv(self, x, cin, cout, kh=1, kw=1, stride=1, relu=True):
        self.count += 1
        n = self.count
        w = (
            self.rng.standard_normal((cout, cin, kh, kw)) / np.sqrt(cin * kh * kw)
        ).astype(np.float16)
        b = self.rng.uniform(-0.1, 0.1, (cout,)).astype(np.float16)
        self.inits += [
            numpy_helper.from_array(w, f"w{n}"),
            numpy_helper.from_array(b, f"b{n}"),
        ]
        out = f"c{n}"
        self.nodes.append(
            helper.make_node(
                "Conv",
                [x, f"w{n}", f"b{n}"],
                [out],
                kernel_shape=[kh, kw],
                strides=[stride, stride],
                pads=[kh // 2, kw // 2, kh // 2, kw // 2],
            )
        )
        if relu:
            self.nodes.append(helper.make_node("Relu", [out], [out + "r"]))
            out += "r"
        return out

    def op(self, kind, inputs, **attrs):
        self.count += 1
        out = f"t{self.count}"
        self.nodes.append(helper.make_node(kind, inputs, [out], **attrs))
        return out

    def model(self, out, cin, hw, cout, hw_out):
        model = make_model_from_nodes(
            self.nodes,
            [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, cin, hw, hw])],
            [
                helper.make_tensor_value_info(
                    out, TensorProto.FLOAT16, [1, cout, hw_out, hw_out]
                )
            ],
            initializers=self.inits,
        )
        return model, [self.rng.uniform(-1, 1, (1, cin, hw, hw)).astype(np.float16)]


def _projection_block(cin, mid, hw, stride):
    """The first block of a residual stage: y = Relu(conv1x1(h) + conv1x1_stride(x)), with h behind a 1x1 conv of
    that stride and a 3x3 conv; then an identity block, so that y is read by a conv and by an add."""
    g = _Graph(71)
    x = g.conv("x", cin, cin)
    h = g.conv(g.conv(x, cin, mid, stride=stride), mid, mid, 3, 3)
    main = g.conv(h, mid, 4 * mid, relu=False)
    shortcut = g.conv(x, cin, 4 * mid, stride=stride, relu=False)
    y = g.op("Relu", [g.op("Add", [main, shortcut])])
    t = g.conv(g.conv(y, 4 * mid, mid), mid, 4 * mid, relu=False)
    out = g.op("Relu", [g.op("Add", [t, y])])
    return g.model(out, cin, hw, 4 * mid, hw // stride)


def _branch_module(cin, hw, concat_bound, two_readers):
    """An Inception-style module on x: 1x1 convs that feed a concat (`concat_bound` channels, or none), a 1x1 conv
    read by two convs (`two_readers`) and 1x1 convs read by one conv each; then a 1x1 conv over the concat."""
    g = _Graph(73)
    x = g.conv("x", cin // 4, cin)
    pieces = []
    if concat_bound:
        pieces.append((g.conv(x, cin, concat_bound), concat_bound))
    if two_readers:
        a = g.conv(x, cin, 48)
        pieces += [(g.conv(a, 48, 32, 1, 3), 32), (g.conv(a, 48, 32, 3, 1), 32)]
    pieces.append((g.conv(g.conv(x, cin, 32), 32, 48, 1, 7), 48))
    pieces.append((g.conv(g.conv(x, cin, 32), 32, 48, 7, 1), 48))
    cat = g.op("Concat", [name for name, _ in pieces], axis=1)
    out = g.conv(cat, sum(c for _, c in pieces), 64)
    return g.model(out, cin // 4, hw, 64, hw)


def _run(model_runner, monkeypatch, tmp_path, model, feeds, name, fusion, split=None):
    """`fusion`: True = as the switch sets it, False = the debug override that turns the merges off."""
    monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", "1")
    if fusion:
        monkeypatch.delenv("HIPDNN_EP_ROCMLIR_CONV_FUSION", raising=False)
    else:
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CONV_FUSION", "0")
    if split is not None:
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CONCAT_SPLIT", split)
    tag = "fused" if fusion else "unfused"
    report = tmp_path / f"{name}_{tag}.jsonl"
    monkeypatch.setenv("HIPDNN_EP_ROCMLIR_FUSION_REPORT", str(report))
    actual, expected = model_runner.run_sample(model, feeds, name=f"{name}_{tag}")
    compare_outputs(actual, expected, atol=2e-2, rtol=2e-2)
    return actual[0], report if report.exists() else None


class TestConvFusion:
    @pytest.mark.parametrize(
        "cin,mid,hw,stride",
        [
            (64, 64, 56, 1),  # both inputs written in place
            (64, 32, 56, 2),  # the shortcut input sampled at stride 2
            (128, 64, 28, 2),
            (256, 128, 15, 2),  # odd side: the sampled input is 8x8
        ],
    )
    @pytest.mark.parametrize("split", ["0", "1"])
    def test_add_of_convs_as_one_conv(
        self, model_runner, monkeypatch, tmp_path, cin, mid, hw, stride, split
    ):
        """With the concat split on as well, the merged conv must not be split again."""
        model, feeds = _projection_block(cin, mid, hw, stride)
        name = f"cfuse_add_{cin}_{mid}_{hw}_s{stride}_split{split}"
        off, off_report = _run(
            model_runner, monkeypatch, tmp_path, model, feeds, name, False, split
        )
        on, on_report = _run(
            model_runner, monkeypatch, tmp_path, model, feeds, name, True, split
        )
        if ROCMLIR and off_report and on_report:
            before, after = _conv_kernels(off_report), _conv_kernels(on_report)
            print(f"conv kernels: fusion off {before}, on {after}")
            assert after == before - 1, (
                "the two convs of the add do not run as one kernel"
            )
            assert _host_ops(on_report).get("tensor.insert_slice", 0) == 2, (
                "the merged conv does not read a concat"
            )
        rel = _rel_l2(on, off)
        print(f"add merge vs two convs: rel_l2 {rel:.3e}")
        assert rel <= 3e-3, f"the merge moved the output: rel_l2 {rel:.3e}"

    @pytest.mark.parametrize(
        "cin,hw,concat_bound,two_readers,saved",
        [
            (
                256,
                17,
                96,
                False,
                1,
            ),  # a concat-bound conv joins the two kernel-read ones
            (256, 8, 0, True, 1),  # a conv read by two convs joins
            (384, 8, 64, True, 2),  # both
            (256, 9, 80, True, 2),  # odd side
        ],
    )
    def test_siblings_with_shared_readers(
        self,
        model_runner,
        monkeypatch,
        tmp_path,
        cin,
        hw,
        concat_bound,
        two_readers,
        saved,
    ):
        model, feeds = _branch_module(cin, hw, concat_bound, two_readers)
        name = f"cfuse_sib_{cin}_{hw}_{concat_bound}_{int(two_readers)}"
        off, off_report = _run(
            model_runner, monkeypatch, tmp_path, model, feeds, name, False
        )
        on, on_report = _run(
            model_runner, monkeypatch, tmp_path, model, feeds, name, True
        )
        if ROCMLIR and off_report and on_report:
            before, after = _conv_kernels(off_report), _conv_kernels(on_report)
            print(f"conv kernels: fusion off {before}, on {after}")
            assert after == before - saved, (
                "the convs on one input do not run as one kernel"
            )
        # The same filters and the same sums: only the kernel that computes them differs.
        rel = _rel_l2(on, off)
        print(f"sibling merge vs separate convs: rel_l2 {rel:.3e}")
        assert rel <= 3e-3, f"the merge moved the output: rel_l2 {rel:.3e}"

    def test_default_follows_the_switch(self, model_runner, monkeypatch, tmp_path):
        """Without the layout switch nothing is merged, whatever the override says."""
        model, feeds = _projection_block(64, 64, 56, 1)
        monkeypatch.delenv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", raising=False)
        counts = []
        for fusion in ("0", "1"):
            report = tmp_path / f"cfuse_off_{fusion}.jsonl"
            monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CONV_FUSION", fusion)
            monkeypatch.setenv("HIPDNN_EP_ROCMLIR_FUSION_REPORT", str(report))
            actual, expected = model_runner.run_sample(
                model, feeds, name=f"cfuse_switch_off_{fusion}"
            )
            compare_outputs(actual, expected, atol=2e-2, rtol=2e-2)
            if report.exists():
                counts.append(_conv_kernels(report))
        if len(counts) == 2:
            assert counts[0] == counts[1], (
                "the conv fusion ran without the layout switch"
            )

    def test_copied_input_is_not_merged(self, model_runner, monkeypatch, tmp_path):
        """A sum of two convs of which one reads the graph input: no producer writes that input into a concat, so
        it would be copied whole, and the site is kept."""
        g = _Graph(79)
        h = g.conv("x", 32, 32)
        main = g.conv(h, 32, 64, relu=False)
        shortcut = g.conv("x", 32, 64, relu=False)
        out = g.op("Relu", [g.op("Add", [main, shortcut])])
        model, feeds = g.model(out, 32, 24, 64, 24)
        off, off_report = _run(
            model_runner, monkeypatch, tmp_path, model, feeds, "cfuse_arg", False
        )
        on, on_report = _run(
            model_runner, monkeypatch, tmp_path, model, feeds, "cfuse_arg", True
        )
        if ROCMLIR and off_report and on_report:
            assert _conv_kernels(on_report) == _conv_kernels(off_report), (
                "a site that needs a whole copy was merged"
            )
            assert _host_ops(on_report).get("tensor.insert_slice", 0) == 0
        assert _rel_l2(on, off) <= 3e-3

    def test_odd_channel_input_is_not_merged(self, model_runner, monkeypatch, tmp_path):
        """A sum of two convs of which one reads 9 channels: the concat could not be stored channels-last and would
        take the 48-channel input out of that layout, so the site is kept."""
        g = _Graph(83)
        wide = g.conv("x", 8, 48, 3, 3)
        narrow = g.conv("x", 8, 9, 3, 3)
        main = g.conv(wide, 48, 16, 3, 3, relu=False)
        shortcut = g.conv(narrow, 9, 16, 3, 3, relu=False)
        out = g.op("Relu", [g.op("Add", [main, shortcut])])
        model, feeds = g.model(out, 8, 32, 16, 32)
        off, off_report = _run(
            model_runner, monkeypatch, tmp_path, model, feeds, "cfuse_odd", False
        )
        on, on_report = _run(
            model_runner, monkeypatch, tmp_path, model, feeds, "cfuse_odd", True
        )
        if ROCMLIR and off_report and on_report:
            assert _conv_kernels(on_report) == _conv_kernels(off_report), (
                "a site with an odd channel count was merged"
            )
            assert _host_ops(on_report).get("tensor.insert_slice", 0) == 0
        assert _rel_l2(on, off) <= 3e-3

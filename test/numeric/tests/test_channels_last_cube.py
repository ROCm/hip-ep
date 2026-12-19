#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Channels-last edge whose NHWC and NCHW shapes are equal (C == H == W).

hip-rocmlir-channels-last stores the tensor between two rocMLIR conv kernels
NHWC and has the reader transpose it back. For a 1xCxCxC tensor the NHWC type
equals the NCHW one; the pass used to take that as "reader already rewritten"
and skip it, so the reader read the NHWC data as NCHW. The edges are forced
NHWC (HIPDNN_EP_ROCMLIR_CHANNELS_LAST=<min-spatial>, no row gate); the cube
case and a non-cube control must both match the CPU EP.

With HIPDNN_EP_ROCMLIR_KYXC=1 the reader also takes its filter OHWI (KYXC) and
views it back: one more transpose, the same values. rocMLIR already walks an
NHWC input's GEMM K in (y, x, c) order, so the reduction order is unchanged and
the output must match KYXC=0 to split-K jitter (bit-identical when both pick
the same tile).
"""

import json
import os

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes


# With the layout on, its parts are on (KYXC filters, Winograd store and load, carriers, view reads, the concat
# split). The classes below each test one part against the layout without it, so every part starts off and a test
# names what it turns on. TestChannelsLastSwitch tests the switch itself.
_PART_SWITCHES = (
    "HIPDNN_EP_ROCMLIR_KYXC",
    "HIPDNN_EP_WINOGRAD_NHWC",
    "HIPDNN_EP_WINOGRAD_NHWC_LOAD",
    "HIPDNN_EP_ROCMLIR_CL_CARRIERS",
    "HIPDNN_EP_WINOGRAD_VIEW",
    "HIPDNN_EP_ROCMLIR_CONCAT_SPLIT",
)


@pytest.fixture(autouse=True)
def _parts_off(request, monkeypatch):
    switch_test = request.cls is not None and request.cls.__name__ == "TestChannelsLastSwitch"
    for name in _PART_SWITCHES:
        if switch_test:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, "0")


def _chain_model(cin, mid, cout, h, w):
    rng = np.random.default_rng(23)

    def weights(co, ci):
        return (rng.standard_normal((co, ci, 3, 3)) / np.sqrt(ci * 9)).astype(np.float16)

    inits = [
        numpy_helper.from_array(weights(mid, cin), "w0"),
        numpy_helper.from_array(rng.uniform(-0.1, 0.1, (mid,)).astype(np.float16), "b0"),
        numpy_helper.from_array(weights(cout, mid), "w1"),
        numpy_helper.from_array(rng.uniform(-0.1, 0.1, (cout,)).astype(np.float16), "b1"),
    ]
    pads = [1, 1, 1, 1]
    nodes = [
        helper.make_node("Conv", ["x", "w0", "b0"], ["c0"], kernel_shape=[3, 3], pads=pads),
        helper.make_node("LeakyRelu", ["c0"], ["a"], alpha=0.1),
        helper.make_node("Conv", ["a", "w1", "b1"], ["y"], kernel_shape=[3, 3], pads=pads),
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


class TestChannelsLastCube:
    @pytest.mark.parametrize(
        "cin,mid,cout,h,w",
        [
            (8, 32, 16, 32, 32),  # the 1x32x32x32 edge: NHWC type == NCHW type
            (8, 32, 16, 32, 48),  # control: 1x32x32x48
        ],
    )
    def test_nhwc_edge_matches_cpu(self, model_runner, monkeypatch, tmp_path, cin, mid, cout, h, w):
        model, feeds = _chain_model(cin, mid, cout, h, w)
        report = tmp_path / "fusion.jsonl"
        # Both convs must be rocMLIR kernels: a Winograd conv would end the chain.
        monkeypatch.setenv("HIPDNN_EP_WINOGRAD", "0")
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", "256")
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR_FUSION_REPORT", str(report))
        actual, expected = model_runner.run_sample(model, feeds, name=f"cl_cube_{mid}_{h}x{w}")
        if report.exists():
            # Producer transposes to NHWC, reader back to NCHW.
            assert _kernel_transposes(report) == 2, "the conv -> conv edge is not stored NHWC with a reader view"
        compare_outputs(actual, expected, atol=2e-2, rtol=2e-2)


def _rel_l2(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


class TestChannelsLastKyxc:
    @pytest.mark.parametrize(
        "cin,mid,cout,h,w",
        [
            (8, 32, 16, 32, 32),  # the cube edge
            (8, 32, 16, 32, 48),
        ],
    )
    def test_kyxc_filter_matches_oihw(self, model_runner, monkeypatch, tmp_path, cin, mid, cout, h, w):
        model, feeds = _chain_model(cin, mid, cout, h, w)
        monkeypatch.setenv("HIPDNN_EP_WINOGRAD", "0")
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", "256")
        outputs = {}
        for kyxc in ("0", "1"):
            report = tmp_path / f"fusion_kyxc{kyxc}.jsonl"
            monkeypatch.setenv("HIPDNN_EP_ROCMLIR_KYXC", kyxc)
            monkeypatch.setenv("HIPDNN_EP_ROCMLIR_FUSION_REPORT", str(report))
            actual, expected = model_runner.run_sample(model, feeds, name=f"cl_kyxc{kyxc}_{mid}_{h}x{w}")
            if report.exists():
                # KYXC adds the reader's filter view to the edge's two transposes.
                want = 3 if kyxc == "1" else 2
                assert _kernel_transposes(report) == want, f"KYXC={kyxc}: {want} kernel transposes expected"
            compare_outputs(actual, expected, atol=2e-2, rtol=2e-2)
            outputs[kyxc] = actual[0]
        rel = _rel_l2(outputs["1"], outputs["0"])
        print(f"KYXC vs OIHW: rel_l2 {rel:.3e}, bitwise {np.array_equal(outputs['1'], outputs['0'])}")
        assert rel <= 1e-3, f"KYXC moved the output beyond split-K jitter: rel_l2 {rel:.3e}"


def _winograd_chain_model(cin, mid, cout, h, w):
    """A 3x3 conv the Winograd gate takes (with LeakyRelu), read by a 1x1 conv that stays on rocMLIR."""
    rng = np.random.default_rng(29)
    inits = [
        numpy_helper.from_array((rng.standard_normal((mid, cin, 3, 3)) / np.sqrt(cin * 9)).astype(np.float16), "w0"),
        numpy_helper.from_array(rng.uniform(-0.1, 0.1, (mid,)).astype(np.float16), "b0"),
        numpy_helper.from_array((rng.standard_normal((cout, mid, 1, 1)) / np.sqrt(mid)).astype(np.float16), "w1"),
        numpy_helper.from_array(rng.uniform(-0.1, 0.1, (cout,)).astype(np.float16), "b1"),
    ]
    nodes = [
        helper.make_node("Conv", ["x", "w0", "b0"], ["c0"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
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
            (64, 64, 32, 71, 83),  # odd H and W: the odd-class instance, partial tiles in the last row and column
            (40, 72, 32, 45, 84),  # odd H only, any C, a half K block
        ],
    )
    def test_winograd_nhwc_store_matches_nchw(self, model_runner, monkeypatch, tmp_path, cin, mid, cout, h, w):
        model, feeds = _winograd_chain_model(cin, mid, cout, h, w)
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", "256")
        outputs = {}
        for nhwc in ("0", "1"):
            report = tmp_path / f"fusion_wnhwc{nhwc}.jsonl"
            monkeypatch.setenv("HIPDNN_EP_WINOGRAD_NHWC", nhwc)
            monkeypatch.setenv("HIPDNN_EP_ROCMLIR_FUSION_REPORT", str(report))
            actual, expected = model_runner.run_sample(model, feeds, name=f"wnhwc{nhwc}_{cin}_{mid}_{h}x{w}")
            compare_outputs(actual, expected, atol=2e-2, rtol=2e-2)
            outputs[nhwc] = (actual[0], _kernel_transposes(report) if report.exists() else None)
        if outputs["1"][1] is not None and outputs["0"][1] is not None:
            # Only when the 3x3 conv ran as Winograd is there an edge: the reader then views its input back.
            print(f"reader transposes: off {outputs['0'][1]}, on {outputs['1'][1]}")
            assert outputs["0"][1] == 0, "without HIPDNN_EP_WINOGRAD_NHWC the Winograd conv ends the chain"
        rel = _rel_l2(outputs["1"][0], outputs["0"][0])
        print(f"Winograd NHWC store vs NCHW: rel_l2 {rel:.3e}, bitwise {np.array_equal(outputs['1'][0], outputs['0'][0])}")
        assert rel <= 1e-3, f"the NHWC store moved the output: rel_l2 {rel:.3e}"


def _pad_chain_model(cin, mid, cout, h, w, mode):
    """conv -> LeakyRelu -> Pad(1 on H and W) -> conv without pads: the pad sits between two rocMLIR convs."""
    rng = np.random.default_rng(31)

    def weights(co, ci):
        return (rng.standard_normal((co, ci, 3, 3)) / np.sqrt(ci * 9)).astype(np.float16)

    inits = [
        numpy_helper.from_array(weights(mid, cin), "w0"),
        numpy_helper.from_array(rng.uniform(-0.1, 0.1, (mid,)).astype(np.float16), "b0"),
        numpy_helper.from_array(weights(cout, mid), "w1"),
        numpy_helper.from_array(rng.uniform(-0.1, 0.1, (cout,)).astype(np.float16), "b1"),
        numpy_helper.from_array(np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64), "pads"),
    ]
    nodes = [
        helper.make_node("Conv", ["x", "w0", "b0"], ["c0"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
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
    @pytest.mark.parametrize("cin,mid,cout,h,w", [(8, 32, 16, 32, 48), (8, 32, 16, 30, 30)])
    def test_pad_carrier_matches_nchw(self, model_runner, monkeypatch, tmp_path, mode, cin, mid, cout, h, w):
        model, feeds = _pad_chain_model(cin, mid, cout, h, w, mode)
        monkeypatch.setenv("HIPDNN_EP_WINOGRAD", "0")
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", "256")
        outputs = {}
        for carriers in ("0", "pad"):
            report = tmp_path / f"fusion_carriers_{carriers}.jsonl"
            monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CL_CARRIERS", carriers)
            monkeypatch.setenv("HIPDNN_EP_ROCMLIR_FUSION_REPORT", str(report))
            actual, expected = model_runner.run_sample(model, feeds, name=f"cl_pad_{mode}_{carriers}_{h}x{w}")
            compare_outputs(actual, expected, atol=2e-2, rtol=2e-2)
            outputs[carriers] = (actual[0], _kernel_transposes(report) if report.exists() else None)
        if outputs["pad"][1] is not None:
            print(f"kernel transposes: carriers off {outputs['0'][1]}, pad {outputs['pad'][1]}")
            # On: producer store view + reader load view. Off: the pad reads the producer's NCHW result, no
            # edge -- except a zero constant pad, which the compiler folds into the conv's pads (no hip.pad).
            assert outputs["pad"][1] == 2, "the pad did not carry the chain"
            assert outputs["0"][1] == (2 if mode == "constant" else 0)
        assert np.array_equal(outputs["pad"][0], outputs["0"][0]) or _rel_l2(outputs["pad"][0], outputs["0"][0]) <= 1e-3
        print(f"pad carrier vs NCHW: bitwise {np.array_equal(outputs['pad'][0], outputs['0'][0])}")


def _resize_chain_model(cin, mid, cout, h, w, mode, pad):
    """conv -> LeakyRelu -> Resize 2x on H and W [-> reflect Pad] -> conv.

    A nearest resize straight in front of a conv is absorbed into the conv kernel as a repeat view; with a pad
    between, or a linear resize, hip.resize stays a kernel of its own between the two convs.
    """
    rng = np.random.default_rng(37)

    def weights(co, ci):
        return (rng.standard_normal((co, ci, 3, 3)) / np.sqrt(ci * 9)).astype(np.float16)

    inits = [
        numpy_helper.from_array(weights(mid, cin), "w0"),
        numpy_helper.from_array(rng.uniform(-0.1, 0.1, (mid,)).astype(np.float16), "b0"),
        numpy_helper.from_array(weights(cout, mid), "w1"),
        numpy_helper.from_array(rng.uniform(-0.1, 0.1, (cout,)).astype(np.float16), "b1"),
        numpy_helper.from_array(np.array([1, 1, 2, 2], dtype=np.float32), "scales"),
        numpy_helper.from_array(np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64), "pads"),
    ]
    resize = (
        {"mode": "nearest", "coordinate_transformation_mode": "asymmetric", "nearest_mode": "floor"}
        if mode == "nearest"
        else {"mode": "linear", "coordinate_transformation_mode": "half_pixel"}
    )
    nodes = [
        helper.make_node("Conv", ["x", "w0", "b0"], ["c0"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("LeakyRelu", ["c0"], ["a"], alpha=0.1),
        helper.make_node("Resize", ["a", "", "scales"], ["u"], **resize),
    ]
    if pad:
        nodes.append(helper.make_node("Pad", ["u", "pads"], ["p"], mode="reflect"))
        nodes.append(helper.make_node("Conv", ["p", "w1", "b1"], ["y"], kernel_shape=[3, 3]))
    else:
        nodes.append(helper.make_node("Conv", ["u", "w1", "b1"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
    model = make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, cin, h, w])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, cout, 2 * h, 2 * w])],
        initializers=inits,
    )
    feeds = [rng.uniform(-1, 1, (1, cin, h, w)).astype(np.float16)]
    return model, feeds


class TestChannelsLastNearestView:
    """A conv that absorbed a nearest 2x upsample of an NHWC edge: with the `view` kind the repeat view is built
    on the NHWC argument and the filter goes KYXC; the values must not change."""

    @pytest.mark.parametrize("cin,mid,cout,h,w", [(8, 32, 16, 16, 24), (8, 16, 16, 16, 16), (16, 64, 8, 18, 30)])
    def test_view_matches_transpose_first(self, model_runner, monkeypatch, tmp_path, cin, mid, cout, h, w):
        model, feeds = _resize_chain_model(cin, mid, cout, h, w, "nearest", pad=False)
        monkeypatch.setenv("HIPDNN_EP_WINOGRAD", "0")
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", "256")
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR_KYXC", "1")
        outputs = {}
        for carriers in ("0", "view"):
            report = tmp_path / f"fusion_view_{carriers}.jsonl"
            monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CL_CARRIERS", carriers)
            monkeypatch.setenv("HIPDNN_EP_ROCMLIR_FUSION_REPORT", str(report))
            actual, expected = model_runner.run_sample(model, feeds, name=f"cl_view_{carriers}_{mid}_{h}x{w}")
            compare_outputs(actual, expected, atol=2e-2, rtol=2e-2)
            outputs[carriers] = (actual[0], _kernel_transposes(report) if report.exists() else None)
        if outputs["view"][1] is not None:
            print(f"kernel transposes: view off {outputs['0'][1]}, on {outputs['view'][1]}")
            # Producer store + reader load; with the view commuted the reader's filter is KYXC too.
            assert outputs["0"][1] == 2, "the edge through the absorbed upsample is not channels-last"
            assert outputs["view"][1] == 3, "the reader behind the view did not take a KYXC filter"
        rel = _rel_l2(outputs["view"][0], outputs["0"][0])
        print(f"view commuted vs transpose first: rel_l2 {rel:.3e}, bitwise {np.array_equal(*[o[0] for o in outputs.values()])}")
        assert rel <= 1e-3, f"commuting the view moved the output: rel_l2 {rel:.3e}"


class TestChannelsLastResizeCarrier:
    """A standalone hip.resize between two convs carries the NHWC tensor (retype only)."""

    @pytest.mark.parametrize("mode,pad", [("nearest", True), ("linear", False), ("linear", True)])
    @pytest.mark.parametrize("cin,mid,cout,h,w", [(8, 32, 16, 16, 24), (8, 16, 16, 16, 16), (8, 24, 16, 12, 24)])
    def test_resize_carrier_matches_nchw(self, model_runner, monkeypatch, tmp_path, mode, pad, cin, mid, cout, h, w):
        model, feeds = _resize_chain_model(cin, mid, cout, h, w, mode, pad)
        monkeypatch.setenv("HIPDNN_EP_WINOGRAD", "0")
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", "256")
        outputs = {}
        for carriers in ("pad", "pad,resize"):
            report = tmp_path / f"fusion_resize_{carriers.replace(',', '_')}.jsonl"
            monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CL_CARRIERS", carriers)
            monkeypatch.setenv("HIPDNN_EP_ROCMLIR_FUSION_REPORT", str(report))
            name = f"cl_resize_{mode}_{int(pad)}_{carriers.replace(',', '_')}_{mid}_{h}x{w}"
            actual, expected = model_runner.run_sample(model, feeds, name=name)
            compare_outputs(actual, expected, atol=2e-2, rtol=2e-2)
            outputs[carriers] = (actual[0], _kernel_transposes(report) if report.exists() else None)
        on, off = outputs["pad,resize"], outputs["pad"]
        if on[1] is not None:
            print(f"kernel transposes: resize carrier off {off[1]}, on {on[1]}")
            # On: producer store view + reader load view. Off: the resize reads the producer's NCHW result.
            assert off[1] == 0, "a resize carried the chain without the resize kind"
            assert on[1] == 2, "the resize did not carry the chain"
        rel = _rel_l2(on[0], off[0])
        print(f"resize carrier vs NCHW ({mode}): rel_l2 {rel:.3e}, bitwise {np.array_equal(on[0], off[0])}")
        assert rel <= 1e-3, f"the resize carrier moved the output: rel_l2 {rel:.3e}"


def _winograd_load_model(kind, cin, mid, cout, h, w):
    """A Winograd conv that reads a conv result: `direct` = 1x1 conv (rocMLIR kernel) -> LeakyRelu -> 3x3 conv;
    `wino` = 3x3 conv -> LeakyRelu -> 3x3 conv (Winograd to Winograd). The last conv is the graph output."""
    rng = np.random.default_rng(41)
    k0 = 1 if kind == "direct" else 3
    inits = [
        numpy_helper.from_array(
            (rng.standard_normal((mid, cin, k0, k0)) / np.sqrt(cin * k0 * k0)).astype(np.float16), "w0"
        ),
        numpy_helper.from_array(rng.uniform(-0.1, 0.1, (mid,)).astype(np.float16), "b0"),
        numpy_helper.from_array((rng.standard_normal((cout, mid, 3, 3)) / np.sqrt(mid * 9)).astype(np.float16), "w1"),
        numpy_helper.from_array(rng.uniform(-0.1, 0.1, (cout,)).astype(np.float16), "b1"),
    ]
    p0 = [k0 // 2] * 4
    nodes = [
        helper.make_node("Conv", ["x", "w0", "b0"], ["c0"], kernel_shape=[k0, k0], pads=p0),
        helper.make_node("LeakyRelu", ["c0"], ["a"], alpha=0.1),
        helper.make_node("Conv", ["a", "w1", "b1"], ["c1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("LeakyRelu", ["c1"], ["y"], alpha=0.1),
    ]
    model = make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, cin, h, w])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, cout, h, w])],
        initializers=inits,
    )
    feeds = [rng.uniform(-1, 1, (1, cin, h, w)).astype(np.float16)]
    return model, feeds


def _pool_chain_model(cin, mid, cout, h, w, pool, k):
    """conv -> LeakyRelu -> k x k stride-k AveragePool / MaxPool -> conv (an encoder step)."""
    rng = np.random.default_rng(41)

    def weights(co, ci):
        return (rng.standard_normal((co, ci, 3, 3)) / np.sqrt(ci * 9)).astype(np.float16)

    inits = [
        numpy_helper.from_array(weights(mid, cin), "w0"),
        numpy_helper.from_array(rng.uniform(-0.1, 0.1, (mid,)).astype(np.float16), "b0"),
        numpy_helper.from_array(weights(cout, mid), "w1"),
        numpy_helper.from_array(rng.uniform(-0.1, 0.1, (cout,)).astype(np.float16), "b1"),
    ]
    nodes = [
        helper.make_node("Conv", ["x", "w0", "b0"], ["c0"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("LeakyRelu", ["c0"], ["a"], alpha=0.1),
        helper.make_node(pool, ["a"], ["p"], kernel_shape=[k, k], strides=[k, k]),
        helper.make_node("Conv", ["p", "w1", "b1"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
    ]
    model = make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, cin, h, w])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, cout, h // k, w // k])],
        initializers=inits,
    )
    feeds = [rng.uniform(-1, 1, (1, cin, h, w)).astype(np.float16)]
    return model, feeds


class TestChannelsLastPoolCarrier:
    """A K x K stride-K average or max hip.pool between two convs carries the NHWC tensor (channels_last = 1): the
    NHWC kernel reduces the same elements in the same order as the NCHW one."""

    @pytest.mark.parametrize("pool,k", [("AveragePool", 2), ("MaxPool", 2), ("AveragePool", 4), ("MaxPool", 4)])
    @pytest.mark.parametrize(
        "cin,mid,cout,h,w",
        [
            (8, 32, 16, 32, 48),
            (8, 16, 16, 32, 32),  # K = 2: the pooled 1x16x16x16 tensor has equal NHWC and NCHW types
            (8, 24, 16, 24, 40),  # C % 16 == 8
        ],
    )
    def test_pool_carrier_matches_nchw(self, model_runner, monkeypatch, tmp_path, pool, k, cin, mid, cout, h, w):
        model, feeds = _pool_chain_model(cin, mid, cout, h, w, pool, k)
        monkeypatch.setenv("HIPDNN_EP_WINOGRAD", "0")
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", "16")
        outputs = {}
        for carriers in ("pad", "pad,pool"):
            report = tmp_path / f"fusion_pool_{carriers.replace(',', '_')}.jsonl"
            monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CL_CARRIERS", carriers)
            monkeypatch.setenv("HIPDNN_EP_ROCMLIR_FUSION_REPORT", str(report))
            name = f"cl_pool_{pool}_{k}_{carriers.replace(',', '_')}_{mid}_{h}x{w}"
            actual, expected = model_runner.run_sample(model, feeds, name=name)
            compare_outputs(actual, expected, atol=2e-2, rtol=2e-2)
            outputs[carriers] = (actual[0], _kernel_transposes(report) if report.exists() else None)
        on, off = outputs["pad,pool"], outputs["pad"]
        if on[1] is not None:
            print(f"kernel transposes: pool carrier off {off[1]}, on {on[1]}")
            # On: producer store view + reader load view. Off: the pool reads the producer's NCHW result.
            assert off[1] == 0, "a pool carried the chain without the pool kind"
            assert on[1] == 2, "the pool did not carry the chain"
        rel = _rel_l2(on[0], off[0])
        print(f"pool carrier vs NCHW ({pool} {k}): rel_l2 {rel:.3e}, bitwise {np.array_equal(on[0], off[0])}")
        assert rel <= 1e-3, f"the pool carrier moved the output: rel_l2 {rel:.3e}"


class TestWinogradNhwcLoad:
    """HIPDNN_EP_WINOGRAD_NHWC_LOAD: a Winograd conv loads an NHWC edge with one vector load per tile position.
    Per channel the operands are those of the NCHW load, so the Winograd conv itself is bitwise equal."""

    @pytest.mark.parametrize(
        "kind,cin,mid,cout,h,w",
        [
            ("direct", 8, 64, 64, 72, 84),  # C a multiple of 16
            ("direct", 8, 40, 72, 72, 84),  # any-C instance: a half channel block, a half K block
            ("direct", 8, 64, 64, 64, 64),  # 1x64x64x64: the NHWC type equals the NCHW type
            ("direct", 8, 24, 32, 30, 46),  # edge tiles on a small image, C % 16 == 8
            ("wino", 64, 64, 64, 72, 84),  # Winograd -> Winograd: NHWC store and NHWC load
            ("wino", 40, 40, 72, 72, 84),
            ("wino", 32, 1024, 1536, 16, 16),  # N * C * K >= 1.5M: the 8-wave instances
            ("direct", 8, 64, 64, 71, 83),  # odd H and W: the odd-class load instance behind a conv kernel
            ("direct", 8, 40, 72, 84, 45),  # odd W only, C % 16 == 8
            ("wino", 64, 64, 64, 45, 83),  # odd sides, Winograd -> Winograd
        ],
    )
    def test_winograd_nhwc_load_matches_nchw(self, model_runner, monkeypatch, tmp_path, kind, cin, mid, cout, h, w):
        model, feeds = _winograd_load_model(kind, cin, mid, cout, h, w)
        monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", "256")
        monkeypatch.setenv("HIPDNN_EP_WINOGRAD_NHWC", "1")
        outputs = {}
        for load in ("0", "4096"):
            report = tmp_path / f"fusion_wload{load}.jsonl"
            # The load is offered behind a non-Winograd producer; ":all" also takes the Winograd -> Winograd edge.
            monkeypatch.setenv("HIPDNN_EP_WINOGRAD_NHWC_LOAD", load + (":all" if kind == "wino" and load != "0" else ""))
            monkeypatch.setenv("HIPDNN_EP_ROCMLIR_FUSION_REPORT", str(report))
            actual, expected = model_runner.run_sample(model, feeds, name=f"wload{load}_{kind}_{mid}_{cout}_{h}x{w}")
            compare_outputs(actual, expected, atol=2e-2, rtol=2e-2)
            outputs[load] = (actual[0], _kernel_transposes(report) if report.exists() else None)
        off, on = outputs["0"], outputs["4096"]
        if kind == "direct" and on[1] is not None and off[1] is not None:
            # Only when the 3x3 conv ran as Winograd is there an edge: the 1x1 kernel then stores NHWC.
            print(f"producer transposes: load off {off[1]}, on {on[1]}")
            assert off[1] == 0, "without HIPDNN_EP_WINOGRAD_NHWC_LOAD the Winograd conv ends the chain"
        rel = _rel_l2(on[0], off[0])
        bitwise = np.array_equal(on[0], off[0])
        print(f"Winograd NHWC load vs NCHW ({kind}): rel_l2 {rel:.3e}, bitwise {bitwise}")
        assert rel <= 1e-3, f"the NHWC load moved the output: rel_l2 {rel:.3e}"
        if kind == "wino":
            # No rocMLIR kernel changes: both Winograd convs compute the same values.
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
        return (rng.standard_normal((co, ci, 3, 3)) / np.sqrt(ci * 9)).astype(np.float16)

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
        helper.make_node("Conv", ["x", "wa", "ba"], ["ca"], kernel_shape=[3, 3], pads=pads),
        helper.make_node("LeakyRelu", ["ca"], ["a"], alpha=0.1),
        helper.make_node("AveragePool", ["a"], ["p"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("Conv", ["p", "wd", "bd"], ["cd"], kernel_shape=[3, 3], pads=pads),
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
        helper.make_node("Conv", ["cat", "w", "b"], ["c"], kernel_shape=[3, 3], pads=pads),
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
    """HIPDNN_EP_ROCMLIR_CHANNELS_LAST=1 alone turns on the layout and every part of it: KYXC filters, the Winograd
    store / load / view reads, the carriers and the concat split. No part variable is set here."""

    @pytest.mark.parametrize("winograd", ["0", None])
    @pytest.mark.parametrize("cin,ca,cb,cout,h,w", [(16, 32, 48, 32, 32, 48), (16, 48, 80, 48, 64, 64)])
    def test_one_switch(self, model_runner, monkeypatch, tmp_path, winograd, cin, ca, cb, cout, h, w):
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
            ir = "".join(p.read_text(encoding="utf-8", errors="replace") for p in sorted(dump_dir.glob("*.mlir")))
            outputs[switch] = (
                actual[0],
                _host_ops(report) if report.exists() else None,
                _kernel_transposes(report) if report.exists() else None,
                ir,
            )
        off, on = outputs["0"], outputs["1"]
        assert "channels_last = 1" not in off[3] and "input_view" not in off[3], "off is not today's module"
        if on[1] is not None:
            concat = on[1].get("hip.concat", 0) + on[1].get("tensor.insert_slice", 0)
            print(f"switch on: concat ops {concat}, kernel transposes {off[2]} -> {on[2]}")
            assert concat == 0, "the decoder conv was not split over its concat"
        if os.environ.get("HIPDNN_EP_ROCMLIR") != "1":
            pass  # the layout is a rocMLIR-path feature: only the result is compared on the default path
        elif winograd == "0":
            # Every conv is a rocMLIR kernel: the skip, the pool and both halves of the split form chains.
            assert "channels_last = 1" in on[3], "the pool did not carry the chain"
            if on[2] is not None:
                assert on[2] > off[2], "no channels-last edge"
        elif "hip.winograd_conv(" in on[3]:
            # The upsampled half of the split is a Winograd conv that reads the upsample's source in place.
            assert 'input_view = "up2"' in on[3], "the upsampled half does not read its source in place"
        rel = _rel_l2(on[0], off[0])
        print(f"one switch on vs off (winograd {winograd}): rel_l2 {rel:.3e}")
        assert rel <= 3e-3, f"the layout moved the output: rel_l2 {rel:.3e}"

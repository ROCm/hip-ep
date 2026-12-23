#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""The conv parameter set of the GPU under test, for cases whose expected forms are those of a set.

Which convs run as Winograd convs with the channels-last layout on, and which of them load or store channels-last
or read a view in place, is data of the arch's parameter set (lib/Dialect/Hip/Transforms/ConvLayoutParams.cpp).
The tests do not know the GPU, so `layout_set` reads the set from two single convs compiled with the layout on;
the other functions are the rules of a set, written out.
"""

import os
import re

import numpy as np
from onnx import TensorProto, helper, numpy_helper

from framework.onnx_utils import make_model_from_nodes

_WINOGRAD_LINE = re.compile(r"hip\.winograd_conv\([^\n]*")
_SET = []


def _probe(model_runner, monkeypatch, tmp_path, c, k, h, w, name):
    """The hip.winograd_conv lines of a 3x3 conv + LeakyRelu on the graph input, compiled with the layout on."""
    rng = np.random.default_rng(53)
    scale = 1.0 / np.sqrt(9.0 * c)
    inits = [
        numpy_helper.from_array(
            rng.uniform(-scale, scale, [k, c, 3, 3]).astype(np.float16), "w"
        ),
        numpy_helper.from_array(rng.uniform(-0.5, 0.5, [k]).astype(np.float16), "b"),
    ]
    nodes = [
        helper.make_node(
            "Conv", ["x", "w", "b"], ["c"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]
        ),
        helper.make_node("LeakyRelu", ["c"], ["y"], alpha=0.2),
    ]
    model = make_model_from_nodes(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, c, h, w])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, k, h, w])],
        initializers=inits,
    )
    dump_dir = tmp_path / f"ir_{name}"
    dump_dir.mkdir(exist_ok=True)
    monkeypatch.setenv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", "1")
    monkeypatch.setenv("HIPDNN_EP_IR_DUMP_PATH", str(dump_dir / "ir.mlir"))
    monkeypatch.setenv("HIPDNN_EP_IR_DUMP_AFTER_ONLY", "1")
    x = rng.uniform(-1.0, 1.0, [1, c, h, w]).astype(np.float16)
    model_runner.run_sample(model, [x], name=name)
    ir = "".join(
        p.read_text(encoding="utf-8", errors="replace")
        for p in sorted(dump_dir.glob("*.mlir"))
    )
    sections = [s for s in ir.split("// IR Dump After") if "hip.winograd_conv(" in s]
    return _WINOGRAD_LINE.findall(sections[-1]) if sections else []


def layout_set(model_runner, monkeypatch, tmp_path):
    """ "gfx1151", "gfx120x", "no-forms" (Winograd convs, but a set that lists none of the layout and view forms:
    gfx117x and gfx125x with HIPDNN_EP_WINOGRAD=1), or None (no Winograd convs, or not the rocMLIR path). Read once
    per run: an odd-sided conv runs the odd class only with a set that lists it, and a 256 -> 256 conv at 16x16 (64
    output tiles) is a Winograd conv with the gfx1151 set and a direct conv with the gfx120x set. The probes change
    the layout switch and the IR dump path of the calling test: set them again after the call."""
    if not _SET:
        params = None
        if os.environ.get("HIPDNN_EP_ROCMLIR") == "1":
            odd = _probe(
                model_runner, monkeypatch, tmp_path, 64, 64, 35, 41, "probe_odd"
            )
            if len(odd) == 1 and "odd_class = true" in odd[0]:
                small = _probe(
                    model_runner, monkeypatch, tmp_path, 256, 256, 16, 16, "probe_tiles"
                )
                params = "gfx1151" if small else "gfx120x"
            elif odd:
                params = "no-forms"
        _SET.append(params)
    return _SET[0]


def loads_nhwc(c, k, h, w, params="gfx1151"):
    """The Winograd load rule of a set (its wLoad list). gfx1151, and the cases written without a set: up to 48
    input channels, or a small image with a small filter. gfx120x: up to 48 input channels, or up to 28x28. A set
    without forms: never."""
    if params == "no-forms":
        return False
    if params == "gfx120x":
        return c <= 48 or h * w <= 28 * 28
    return c <= 48 or (h * w <= 52 * 52 and c * k < (1 << 18))


def loads_behind_winograd(params):
    """Whether a Winograd conv takes the channels-last load behind another Winograd conv (loadBehindWinograd);
    behind a conv kernel the load rule alone decides."""
    return params not in ("gfx120x", "no-forms")


def has_view_reads(params):
    """Whether the set lists the view reads (d2s, up2) among its Winograd forms."""
    return params not in ("gfx120x", "no-forms")


def has_layout_forms(params):
    """Whether the set lists any form of the channels-last layout (store, load, odd class). Without one every
    Winograd conv runs the general channels-first instance, with the layout on or off."""
    return params != "no-forms"

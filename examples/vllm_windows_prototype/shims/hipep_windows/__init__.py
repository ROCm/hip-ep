#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""vLLM platform for Windows: hip-ep's compiler and attention, no Triton worker.

Prototype only; see ../../README.md. ``vllm.platform_plugins`` names
``register_platform`` in the sibling dist-info directory.
"""

import os

from pytorch_hip.vllm import FORCED_ENVIRONMENT


def register_platform():
    names = os.environ.get("VLLM_PLUGINS", "").split(",")
    if "hipep_windows" not in names:
        return None
    os.environ.update(FORCED_ENVIRONMENT)
    _install_stub_ops()
    return "hipep_windows.platform.WindowsPlatform"


# ---- stub torch.ops._C ops -------------------------------------------------------------
# vLLM looks up native ops (torch.ops._C.rotary_embedding, silu_and_mul, ...) at import time or
# in layer __init__ even when it never calls them (vllm._C does not exist on Windows).  Make
# exactly these names resolvable; calling any of them raises, so nothing silently runs through
# a missing kernel.  The names are an explicit list on purpose: hasattr(torch.ops._C, X) checks
# elsewhere in vLLM must stay honest for every other op.
_STUB_OPS = {
    "_C": """dynamic_per_token_scaled_fp8_quant dynamic_scaled_fp8_quant fused_add_rms_norm
        fused_add_rms_norm_static_fp8_quant fused_qk_norm_rope rms_norm
        rms_norm_dynamic_per_token_quant rms_norm_static_fp8_quant
        rotary_embedding silu_and_mul
        silu_and_mul_per_block_quant silu_and_mul_quant static_scaled_fp8_quant""".split(),
}


class _StubOverload:
    def __init__(self, qual):
        self._qual = qual

    def __call__(self, *a, **k):
        raise NotImplementedError(f"native op {self._qual} is not built on this platform (stub)")


class _StubPacket(_StubOverload):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _StubOverload(f"{self._qual}.{name}")  # .default / .out / ...


def _install_stub_ops():
    from torch._ops import _OpNamespace

    if getattr(_OpNamespace, "_hipep_patched", False):
        return
    orig = _OpNamespace.__getattr__

    def __getattr__(self, op_name):
        try:
            return orig(self, op_name)
        except AttributeError:
            if op_name in _STUB_OPS.get(self.name, ()):
                return _StubPacket(f"torch.ops.{self.name}.{op_name}")
            raise

    _OpNamespace.__getattr__ = __getattr__
    _OpNamespace._hipep_patched = True



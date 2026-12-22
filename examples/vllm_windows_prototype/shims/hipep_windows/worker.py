#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""A worker without Triton: vLLM's standalone CPU runner around a GPU model.

vLLM's GPU worker needs Triton, which has no Windows ROCm build. Its standalone
runner does the same work in torch and numpy but keeps its state in host
tensors. So scheduling state, sampling and logits stay on the host, and each
model call copies its inputs to the GPU and its results back.
"""

import contextlib
import inspect
import types

import torch
from vllm.v1.worker.cpu.standalone_model_runner import StandaloneCPUModelRunner
from vllm.v1.worker.gpu_worker import Worker
from vllm.v1.worker.worker_base import CompilationTimes

GPU = torch.device("cuda:0")


def _to_gpu(x):
    if isinstance(x, torch.Tensor):
        return x.to(GPU) if x.device.type == "cpu" else x
    if isinstance(x, dict):
        return {k: _to_gpu(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_to_gpu(v) for v in x)
    return x


class _GpuBridge:
    """Wraps the GPU-resident model so host tensors go in and host tensors come out."""

    def __init__(self, model):
        object.__setattr__(self, "_m", model)

    def __getattr__(self, name):
        return getattr(self._m, name)

    def __call__(self, *a, **k):
        out = self._m(*_to_gpu(a), **_to_gpu(k))
        return out.cpu() if isinstance(out, torch.Tensor) else out

    def compute_logits(self, hidden_states):
        return self._m.compute_logits(_to_gpu(hidden_states)).cpu()


class WindowsRunner(StandaloneCPUModelRunner):
    # The GPU worker's warm-up suppresses expert-load recording through this.
    eplb = types.SimpleNamespace(suppress=contextlib.nullcontext)

    def load_model(self, *a, **k):
        super().load_model(*a, **k)
        self.model = _GpuBridge(self.model)

    def _dummy_run(self, *a, **k):
        # The GPU worker passes options this runner does not have.
        known = inspect.signature(StandaloneCPUModelRunner._dummy_run).parameters
        return super()._dummy_run(*a, **{n: v for n, v in k.items() if n in known})


class WindowsWorker(Worker):
    def _validate_triton(self) -> None:
        pass

    def _make_model_runner(self):
        return WindowsRunner(self.vllm_config, torch.device("cpu"))

    def compile_or_warm_up_model(self):
        # vLLM's dummy batches map every page to cache block 0, which the paged
        # kernel rejects; see "Warm-up" in docs/pytorch_vllm.md.
        return CompilationTimes(language_model=0.0, encoder=0.0)

<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# vLLM on Windows (prototype)

Runs Qwen3-0.6B in unmodified vLLM 0.35.0 on Windows, with hip-ep compiling the
model and hip-ep's kernel doing the attention. vLLM does not support Windows, so
the files in `shims/` replace what is missing. This is a demonstration of the
plugin in [docs/pytorch_vllm.md](../../docs/pytorch_vllm.md), not a supported
way to serve models, and its speed says nothing about hip-ep or vLLM.

## Run

Needed, all local:

| Variable | Content |
| --- | --- |
| `PYTHON` | Python 3.12 with ROCm PyTorch and torch-mlir |
| `VLLM_SOURCE` | Checkout of vLLM `v0.35.0`; it is not built or installed |
| `VLLM_SITE` | vLLM's Python dependencies without torch (`pip install --target`) |
| `MODEL` | Local copy of `Qwen/Qwen3-0.6B` |
| `PYTORCH_HIP_LIBRARY` | `hipep_pytorch.dll` of an unpacked `pytorch-hip` wheel, with `custom_kernels_*.dll` beside it |

Set them and run `bash run.sh` in Git Bash. The script generates 16 tokens for
three prompts, compares them with the greedy output of Hugging Face
Transformers, and fails on a difference or on a subgraph hip-ep did not compile.

`nonet.py` blocks sockets other than loopback before vLLM is imported, so
Windows shows no firewall prompt.

## Workarounds

| Workaround | Reason | Where | Goes away when |
| --- | --- | --- | --- |
| `index_select(0, i)` becomes `embedding(i, table)` | The library used predates the dynamic `index_select` lowering | `compiler.py` | the library is built from this branch |
| Paged attention is called in the kernel DLL through ctypes | The library used does not export `hipep_pytorch_paged_attention` | `kernel_library.py` | the library is built from this branch |
| Python from this source tree with a wheel's library | Skips the wheel's check that its HIP version equals PyTorch's | `run.sh` | the wheel matches the installed PyTorch |
| Warm-up is skipped | vLLM's dummy batches make the attention kernel fail; see [Warm-up](../../docs/pytorch_vllm.md#warm-up) | `worker.py` | the plugin handles dummy batches |
| Worker built on vLLM's standalone CPU runner | vLLM's GPU worker needs Triton. Scheduling state and sampling are on the host, and each step copies inputs and logits | `worker.py`, `attention.py` | Triton works on Windows ROCm |
| The KV cache is allocated by the attention backend | The CPU runner allocates it on the host | `attention.py` | as above |
| Python versions of vLLM's CPU ops, and stubs for `vllm._C` | The extensions are not built on Windows | `cpu_ops.py`, `__init__.py` | vLLM builds on Windows |
| vLLM's `fuse_*` passes are off | They look up ops of `vllm._C` | `platform.py` | as above |
| Own platform class, no amdsmi | vLLM's ROCm platform needs amdsmi | `platform.py` | amdsmi works on Windows |
| Fake `uvloop`, `fcntl`, `os.register_at_fork`, `CDLL(None)`, package metadata | POSIX only, or vLLM is not installed | `sitecustomize.py`, `uvloop.py`, `fcntl.py`, `*.dist-info` | vLLM supports Windows |
| No process group, so one GPU only | Gloo and TCPStore open network ports | `nonet.py` | network use is acceptable |
| `seed=0` in the sampling parameters | vLLM's default overflows NumPy's 32-bit default integer on Windows | `run_qwen.py` | fixed in vLLM |
| `ignore_eos` in place of `min_tokens`; no logit bias | They need a compiled op of vLLM | `run_qwen.py` | vLLM builds on Windows |

`cpu_ops.py` ports loops from vLLM's `csrc/cpu`, which is Apache-2.0.

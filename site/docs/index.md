---
title: Overview
description: This page introduces HIP EP, explains how it executes an ONNX graph on an AMD GPU, and points you to the next steps.
---

HIP EP is an **ONNX Runtime Execution Provider (EP)** for AMD GPUs. It runs as
part of ONNX Runtime rather than as a standalone inference server or API. Once
registered, ONNX Runtime delegates supported parts of the graph to HIP EP for
GPU execution.

This overview documents **{{ site.hip_ep_version }}**. Release-specific links on
this page point to the **{{ site.hip_ep_version }}** tag rather than `main`, so
the documentation remains tied to that release.

If your application already uses ONNX Runtime, no code changes are required
beyond registering HIP EP. The same application can then run the supported graph
operations on the GPU.

## How a graph gets executed

HIP EP is an LLM inference backend rather than a standalone operator library.
When ONNX Runtime assigns a subgraph to HIP EP, the subgraph goes through an
MLIR-based compilation pipeline:

1. **ONNX → HIP dialect.** ONNX operations are converted to a custom MLIR
   `hip` dialect that explicitly represents GPU memory, kernels, and library calls.
2. **HIP dialect → LLVM IR.** Shape inference, memory planning and buffer
   pooling are performed before the dialect is lowered to LLVM IR.
3. **Execution.** The compiled result schedules the workload, using
   [hipBLASLt](https://github.com/ROCm/hipBLASLt) for matrix operations and
   custom HIP kernels for other operations.

The compiler output drives GPU execution but does not contain the GPU kernels
themselves. The kernels are built ahead of time and shipped in the package as
`custom_kernels_*`. As a result, a single package can support multiple
architectures without requiring a GPU compiler on the target machine.

By default, the per-model artifact is **OS-portable LLVM bitcode**. HIP EP
JIT-loads this bitcode in-process together with the embedded runtime bitcode.
Native `.dll`/`.so` model artifacts are also available as an opt-in mode.

The first inference is slower because the model is compiled at runtime. This
compilation happens once per process. Benchmarks should therefore include a
warm-up phase; otherwise, the results include compilation overhead.

## Supported hardware

The Windows binary package includes kernels for the following RDNA 3.5 GPUs.
The model benchmarks on this site were measured on Strix Halo (`gfx1151`).

| GPU | Architecture |
|---|---|
| Ryzen AI Max ("Strix Halo") | `gfx1151` |
| Ryzen AI ("Strix Point") | `gfx1150` |
| Ryzen AI ("Krackan Point") | `gfx1152` |

The Windows binary archive also includes `gfx12` kernels. See the
[release notes]({{ site.repo_url }}/releases/tag/{{ site.hip_ep_version }})
for platform details and the [Windows build guide]({{ site.repo_url }}/blob/{{ site.hip_ep_version }}/docs/quick_start.md)
for selecting a target when building from source.

## Version pinning

HIP EP uses specific versions of its upstream dependencies. Using a different
ONNX Runtime version is not supported because the EP is loaded as a plugin
against a specific ABI.

| Component | Version |
|---|---|
| HIP EP | `{{ site.hip_ep_version }}` |
| ONNX Runtime | `1.31.0` |
| ONNX Runtime GenAI (OGA) | `0.20.0` with release patches |

The full dependency set — including LLVM/MLIR/LLD, protobuf, flatbuffers, ONNX Runtime,
TheRock ROCm — is pinned in
[`cmake/deps.txt`]({{ site.repo_url }}/blob/{{ site.hip_ep_version }}/cmake/deps.txt).
The release notes list the GenAI integration changes included in this release.

## Official sources

| Source | What to use it for |
|---|---|
| [{{ site.hip_ep_version }} release]({{ site.repo_url }}/releases/tag/{{ site.hip_ep_version }}) | Download the release and Python packages documented on this site |
| [`cmake/deps.txt`]({{ site.repo_url }}/blob/{{ site.hip_ep_version }}/cmake/deps.txt) | Check pinned dependency versions |
| [ONNX Runtime GenAI](https://github.com/microsoft/onnxruntime-genai) | Learn about the tokenizer, KV-cache and decode loop used for LLM inference |
| [Supported operations]({{ site.repo_url }}/blob/{{ site.hip_ep_version }}/docs/supported-operations.md) | See which ONNX operations are supported by the compile pipeline |

## Where to go next

<div class="card-grid" markdown="0">
  <a class="card card--link" href="{{ '/docs/get-started/binary-package/' | relative_url }}">
    <p class="card__title">Run a model</p>
    <p class="card__body">Extract the Windows archive and run a model benchmark with the bundled tools.</p>
  </a>
  <a class="card card--link" href="{{ '/docs/get-started/python-package/' | relative_url }}">
    <p class="card__title">Use the Python package</p>
    <p class="card__body">Install the Windows wheels and run a text or vision-language benchmark from Python.</p>
  </a>
</div>

The
[model matrix]({{ '/docs/models/' | relative_url }}) lists models validated with HIP EP, while the
[benchmarks]({{ '/docs/benchmarks/' | relative_url }}) page explains how to interpret the results. For implementation details, see
the [design documentation]({{ site.repo_url }}/tree/{{ site.hip_ep_version }}/docs/design)
which covers pass ordering, the compiler/runtime ABI and memory planning.

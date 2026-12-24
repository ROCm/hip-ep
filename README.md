<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# ROCm hip-ep

**hip-ep** is an ONNX Runtime Execution Provider for AMD GPUs. It compiles ONNX graphs through an MLIR pipeline—from ONNX dialect operations to a custom HIP dialect and LLVM IR—and executes them with hipBLASLt and custom HIP kernels.

The provider integrates with ONNX Runtime through the MorphiZen pass framework. By default, compiled models are emitted as OS-portable LLVM bitcode and JIT-loaded in-process when a session is created. Native per-model libraries remain available as an opt-in artifact format.

See the [HIP EP website](https://rocm.github.io/hip-ep/) for documentation and benchmarks. Browse [Hugging Face models](docs/models.md) for public AMD ONNX downloads.

## What's new

### 2026-12-22
- **[v0.5.7](https://github.com/ROCm/hip-ep/releases/tag/v0.5.7) released** — discrete GPU support for Radeon RX 9070 series and Radeon AI PRO R9700 (gfx1201), OGA 0.20.0, and QMoE expert offloading with a GPU slot cache.
  - Discrete GPU performance on Radeon AI PRO R9700 (Ubuntu 24.04):
    - Qwen4-35B-A3B: TTFT: 3.9 s (32K-token input) | Decode: 231 TPS with [speculative decoding](https://huggingface.co/amd/Qwen4-35B-A3B-DFlash2-MTP-Router-Quark-hip-ep)
    - Qwen3.8-Flash-Next: TTFT: 13.2 s (32K-token input) | Decode: 92.5 TPS with [speculative decoding](https://huggingface.co/amd/Qwen3.8-Flash-Next-DFlash2-Quark-trained-hip-ep)
- **Faster speculative decoding** — Qwen4-35B-A3B reaches 155 TPS on Strix Halo (Windows), up from 109 TPS at initial support: a 42% improvement from faster plain inference and [speculative decoding](https://huggingface.co/amd/Qwen4-35B-A3B-DFlash2-MTP-Router-Quark-hip-ep).
- **Faster at 16K** since the previous update — Step-3.5-Flash TTFT drops from 225.8 s to 20.3 s, Mistral-Small-4-119B decode is 2.5× faster, and Gemma 4 26B-A4B decode is 35% faster.
- **New model support** — Muse-Glimmer-1.5-30B, Hy-Memory-30B-A3B, GLM-4.7-Flash, Ornith-1.5-122B, NVIDIA Nemotron-Labs-Dory1.0-4B, and Microsoft Aion-1.0-Instruct-2.3B.

<details>
<summary><b>Earlier updates</b></summary>

### 2026-12-04
- **Qwen4-35B-A3B Support:** Added support for the newly released [Qwen4-35B-A3B](https://huggingface.co/amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32) model in HIP-EP, available on `main` as of commit [`85c9103`](https://github.com/ROCm/hip-ep/commit/85c9103). Performance on Strix Halo:
  - Text-only (16K tokens): TTFT: 7.13 s | Decode: 62.34 TPS
  - Multimodal (16K text tokens + 1.8K image tokens): TTFT: 9.20 s | Decode: 59.47 TPS

### 2026-11-30
- **[FastFlow now runs on AMD GPUs](https://www.amd.com/en/developer/resources/technical-articles/2026/fastflow-now-runs-on-amd-gpus.html)** — FastFlow v1.0.13 introduces the first Early Access integration with HIP EP v0.5.3 through the new `oga-hipep` backend.
- **Faster long-context prefill** — up to 1.9× faster TTFT at 16K context compared with the previous HIP EP update.
- **Speculative decoding** — up to 2.78× higher decode throughput in tested configurations, with support for EAGLE-3, EAGLE-4, MTP, DFlash2, and DSpark drafter types.
- **New SD and Flux model support** — SD1.5, SDXL-Base series, SD3.0, SD3.0-ControlNet, SD3.5, SD3.5-ControlNet, Flux.1-schnell, and Flux.2-klein-4B image generation and editing models.
- **New model support** — Microsoft [OptiMind-RL](https://huggingface.co/microsoft/OptiMind-RL) is now supported out of the box by HIP EP.

### 2026-11-12
- **[v0.5.3](https://github.com/ROCm/hip-ep/releases/tag/v0.5.3) released** — ONNX Runtime 1.31 and OGA 0.19.0, faster gpt-oss and Gemma 4 decode, and faster MoE prefill.
- **Large-model speedups at 16K** since October: Laguna-S-2.1 1.91× TTFT and 2.76× decode, Nemotron-3-Super-120B 1.76× TTFT, Qwen3.8-Flash-Next 1.31× TTFT and 1.54× decode.
- **New model support:** Step-3.5-Flash.

### 2026-10-31
- **Faster** — 1.85× prefill and 1.13× decode at 16K context vs v0.3, averaged across the 15 models we track.
- **Speculative decoding** — EAGLE4, DFLASH2, and MTP, delivering up to 2.3× the decode TPS on Qwen3.8-27B.
- **Broad model support**
  - **New models:** Qwen3.8-Flash-Next, Qwen3.8-27B, Qwen3.5-122B-A10B, Nemotron-3-Super-120B, Mistral-Small-4-119B, Laguna-S-2.1, Gemma 4.
  - Agile PyTorch-to-OGA flow brings up a new model in under a day.
  - Released models are listed in [models.json](docs/models.json).

</details>

## Performance

As of 2026-12-21: v0.5.7 ([`9232d3e`](https://github.com/ROCm/hip-ep/commit/9232d3e)) on Strix Halo, without speculative decoding. See the [benchmarks page](https://rocm.github.io/hip-ep/docs/benchmarks/) for more models and prompt lengths.

| Model | Input (tokens) | TTFT (s) | Decode TPS |
|---|---|--:|--:|
| Qwen4-35B-A3B (new) | 16K text + 1.8K image | 8.45 | 65.32 |
| Qwen3.8-Flash-Next | 16K text + 1.8K image | 13.31 | 40.20 |
| Qwen3.8-27B | 16K text + 1.8K image | 38.14 | 14.21 |
| Qwen3.5-122B-A10B | 16K text + 1.8K image | 20.89 | 29.89 |
| Nemotron-3-Super-120B-A12B | 16K text | 24.07 | 23.51 |
| Nemotron-3.5-Lightning-30B-A3B | 16K text | 6.19 | 70.17 |
| Nemotron-Labs-Dory1.0-4B (new) | 16K text | 11.97 | 38.10 |
| Laguna-S-2.1 (118B) | 16K text | 12.26 | 32.80 |
| Laguna-XS-2.1 | 16K text | 5.51 | 61.67 |
| Mistral-Small-4-119B-2603 | 16K text + 2.4K image | 14.31 | 33.02 |
| Gemma 4 26B-A4B | 16K text + 0.25K image | 9.17 | 57.38 |
| Step-3.5-Flash | 16K text | 20.35 | 30.36 |
| Ornith-1.5-122B (new) | 16K text + 1.8K image | 17.31 | 28.41 |
| Muse-Glimmer-1.5-30B (new) | 16K text + 2.4K image | 43.72 | 12.78 |
| Hy-Memory-30B-A3B (new) | 2K text | 0.71 | 68.04 |
| GLM-4.7-Flash (new) | 16K text | 14.20 | 10.74 |
| Aion-1.0-Instruct-2.3B (new) | 16K text | 3.56 | 86.61 |

## Key features

- **MLIR compiler pipeline** — lowers ONNX graphs to HIP and LLVM IR.
- **ROCm execution backends** — dispatches to hipBLASLt and custom HIP kernels.
- **Dynamic shapes** — supports runtime batch/sequence dimensions, shape refinement, and runtime-sized outputs.
- **GPU memory planning** — packs transient allocations into one or more grow-on-demand pool domains and keeps host-written shape scalars in separate host-mapped scratch.
- **In-graph output allocation** — allocates graph outputs through the Execution Provider callback once their runtime shapes are known.
- **Externalized constants** — stores large model weights in a sidecar constants file instead of embedding them in the model artifact.
- **Two artifact formats** — LLVM bitcode with in-process JIT by default, or a native `.dll`/`.so` when explicitly requested.
- **Extensible compiler pipeline** — supports registered plugin slots and out-of-tree dialect/pass plugins.

## Get started

| Goal | Guide |
|---|---|
| Build and run on Windows | [Windows quick start](docs/quick_start.md) |
| Build on Linux, use Docker, or download a prebuilt package | [Linux quick start](docs/quick_start_linux.md) |
| Run on AMD Instinct MI350X (gfx950, CDNA4) | [MI350X quick start](docs/quick_start_mi350.md) |
| Understand artifact formats | [LLVM IR vs native artifacts](docs/native-vs-ir-comparison.md) |
| Extend the pipeline with a plugin | [Plugin authoring guide](docs/plugin_authoring.md) |
| Contribute to the project | [Contributing guide](CONTRIBUTING.md) |

### GenAI model memory budget

With matching GenAI and AMDGPU builds, set `model.device_memory_budget_bytes`
before loading a supported Qwen text model. Select the HIP profile explicitly
on one device. An allowance of 14 GiB is `15032385536` bytes. The budget is
optional. The decoder session opens the budget, and the other graph sessions
share it. Other models have independent budgets. Driver overhead and other
processes also consume device memory.

HIP charges weights and full-context state to the model. It sizes retained
graph pools from compiled shape expressions and uses the kernels' workspace
layouts to size scratch for the configured prefill limit. The remaining space
holds routed experts. One Generator at a time can use the model. When a
required allocation fails, HIP can release an idle expert pool from the same
model and device and retry that allocation. If it still cannot fit, HIP
returns the retryable allocation error (`-100`) at the configured chunk size.

Recompile older model artifacts that lack the workspace calculation. Do not
combine the GenAI allowance with `prefill_workspace_reserve_mb` or
`qmoe_expert_gpu_budget_mb`. Those direct ORT controls remain available for
sessions without a model budget.

## How it works

```text
ONNX model
    │
    ▼
ONNX Runtime + MorphiZen EP integration
    │
    ▼
ONNX MLIR
    │  ONNX-to-HIP lowering
    ▼
HIP MLIR
    │  shape refinement, bufferization, and memory planning
    ▼
LLVM dialect
    │  HIP-to-LLVM lowering + generated model interface
    ▼
Per-model artifact + constants file
    ├── LLVM bitcode (default) ──► in-process ORC JIT
    └── native .dll/.so (opt-in) ─► OS dynamic loader
    │
    ▼
hipBLASLt / custom HIP kernels
    │
    ▼
AMD GPU
```

The generated model interface initializes per-session runtime state, executes the compiled graph, and releases resources. Graph outputs are allocated in-graph through the provider's output-allocation callback; transient buffers use lifetime-aware GPU pool planning.

For the exact registered pass names and ordering, see the [pipeline pass menu](docs/pipeline_pass_menu.md). For compiler/runtime ABI details, see the [compiler-runtime contract](docs/design/compiler-runtime-contract.md).

## Supported operations

hip-ep supports common operation families used by transformer, vision, convolutional, quantized, and multimodal models:

- convolution, transposed convolution, and pooling;
- MatMul, Gemm, quantized MatMul, and mixture-of-experts operations;
- attention, grouped-query attention, rotary embeddings, and KV-cache updates;
- normalization and activation functions;
- elementwise, reduction, gather/scatter, padding, resize, and indexing operations;
- tensor shape/view operations and selected ONNX control flow.

See [Supported operations](docs/supported-operations.md) for per-operation domains, lowering paths, runtime backends, data types, dynamic-shape behavior, and known limitations.

## Developer tools

| Tool | Purpose |
|---|---|
| `hip-mlir-opt` | Run and inspect registered HIP/MLIR passes and pipelines. |
| `hip-compiler` | Compile ONNX MLIR into LLVM-bitcode or native model artifacts. |
| `hip-onnx-runner` | Run ONNX models through the installed Execution Provider. |
| `hip-inspect` | Inspect metadata embedded in a compiled model artifact. |
| `hip-test` | Load and execute compiled artifacts through the same runtime path used by the EP. |

Tool availability depends on the build configuration; see the platform quick-start guide for the corresponding CMake options and install layout.

## Documentation

### Architecture and compiler

- [Source tree and ownership](docs/source-tree.md)
- [Pipeline pass menu](docs/pipeline_pass_menu.md)
- [Compiler-runtime contract](docs/design/compiler-runtime-contract.md)
- [Shape inference design](docs/design/hip-shape-inference.md)
- [GPU memory planning](docs/design/pool-allocs-memory-planning.md)
- [Output allocator design](docs/design/output-allocator-design.md)
- [Constant handling](docs/design/constant-handling-design.md)
- [Compilation options](docs/design/compilation-options.md)
- [LLVM IR vs native artifacts](docs/native-vs-ir-comparison.md)

### Extending and operating

- [Plugin authoring](docs/plugin_authoring.md)
- [Plugin interface design](docs/design/plugin-interface.md)
- [Custom kernel design](docs/design/custom_kernel_design.md)
- [Per-operation profiling](docs/design/per-op-profiling.md)
- [Remote development workflow](docs/remote-dev-workflow.md)
- [Experimental TurboQuant KV: setup and validation](tools/turboquant/README.md)

## Developer entry points

- ONNX frontend: `lib/Conversion/OnnxToHip/`
- HIP dialect: `include/hip/Dialect/Hip/` and `lib/Dialect/Hip/`
- Compiler C API: `include/hip-c/` and `lib/CAPI/`
- HIP-to-LLVM lowering: `lib/Conversion/HipToLLVM/`
- Compiler driver: `lib/Compiler/`
- Runtime and custom kernels: `lib/Runtime/`
- MorphiZen/ONNX Runtime integration: `backend-mlir-compiler/` and `morphizen/`
- Command-line tools: `tools/`
- Tests: `test/lit/`, `test/numeric/`, `test/python/`, and `test/e2e/`

## Issues and feedback

Report bugs and request features through [GitHub Issues](https://github.com/ROCm/hip-ep/issues).

## Contributing

This project follows LLVM's [incremental development](https://llvm.org/docs/DeveloperPolicy.html#incremental-development) and [AI tool use](https://llvm.org/docs/AIToolPolicy.html) policies. See [CONTRIBUTING.md](CONTRIBUTING.md) for project-specific requirements.

## License

Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

Licensed under the MIT License. See [LICENSE](LICENSE).

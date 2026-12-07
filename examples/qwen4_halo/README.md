<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Qwen4 prefill on Radeon RX 9070 XT and decode on Ryzen AI Max+ 395

This Windows experiment runs one text-only Qwen4-35B-A3B request across two physical adapters using AMDGPU's HIP profile. The Ryzen CPU schedules both workers. The 9070 XT computes the prompt's token and engram embeddings and runs all decoder layers. It returns the first token, exports all 92 decoder tensors and the engram graph's two-token history in one host-staged transfer, and releases that request. The 8060S resumes at the next token. Single-adapter controls run all three graphs on the selected GPU.

The host coordinator runs ONNX Runtime sessions directly and uses a Windows shared-memory mapping for the handoff. The native ONNX Runtime GenAI control uses the packaged `model_mm.exe` processor with a text-only prompt and verifies that it generated tokens. The second turn uses a fixed CPU temperature conversion so each device receives identical tool output. The test measures continuation after a tool result.

## Runtime and model

Use the Windows HIP EP build instructions, with this checkout's QMoE expert-offload integration and its companion AMDGPU umbrella change for per-adapter allocators. Configure CMake with `-DHIP_ARCHITECTURES="gfx1151;gfx1201"` and build `hipgpu.dll`, `custom_kernels_gfx1151` and `custom_kernels_gfx1201`. Stage the plugin, both custom kernel DLLs, their matching import libraries, the AMDGPU umbrella, the ROCm runtime, its hipBLASLt data, ONNX Runtime and the GenAI benchmark in a private copy of the Windows package. Keep DLLs in `bin` and import libraries in the sibling `lib` directory. [Windows build instructions](../../docs/quick_start.md)

Use AMD's ONNX export at revision `ddd740721c058a6cb261f39b37251c7f224fc874`. Its decoder and experts use INT4 group-32 weights. The engram table uses FP8. The native control reads the original vision graph during model construction even for text prompts. Keep all external data files beside their ONNX graphs. [Pinned checkpoint](https://huggingface.co/amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32/tree/ddd740721c058a6cb261f39b37251c7f224fc874)

## Run on the test machine

The per-architecture custom kernel DLL and the hipBLASLt device library are separate dependencies. Keep the matching `gfx1201` Tensile data and code objects under `bin/hipblaslt/library/gfx1201`. On this machine a release package with only APU data passed a one-token FP16 projection and returned incorrect results on the same projection at 32 tokens. The matrix checks both shapes using a real Qwen4 weight before collecting timings. [AMD Windows gfx1201 package index](https://stable.repo.amd.com/rocm/core/whl-next/rocm-sdk-device-gfx1201/)

From the repository root in PowerShell, set the paths to a prepared environment using the Windows 0.5.4 package's ONNX Runtime 1.31.0 and GenAI 0.19.0, with the patched EP libraries, NumPy, ONNX and Tokenizers.

```powershell
$example = (Resolve-Path ./examples/qwen4_halo).Path
$python = (Resolve-Path qwen4-halo-run/venv-official/Scripts/python.exe).Path
$bin = (Resolve-Path qwen4-halo-run/runtime-official/bin).Path
$model = (Resolve-Path models/Qwen4-35B-A3B-hip).Path
$env:THEROCK_DIST = Split-Path $bin
$env:HIP_CUSTOM_KERNELS_DIR = Join-Path $env:THEROCK_DIST lib
& $python "$example/probe.py" --bin $bin --adapter '9070 XT' --output qwen4-halo-run/probe-discrete
& $python "$example/probe.py" --bin $bin --adapter '8060S' --output qwen4-halo-run/probe-integrated
& $python "$example/check_ngram.py" --bin $bin --model $model --engram-data "$model/engram.onnx.data" --output qwen4-halo-run/ngram-verified
& $python "$example/matrix.py" --bin $bin --model $model --output qwen4-halo-run/matrix
```

The measured results and per-run values are recorded in [results.md](results.md) and [results.json](results.json).

The matrix runs native model loading and generation on each GPU, then APU-only, eGPU-only and hybrid measurements. A short run with 128 prompt tokens and eight output tokens exercises isolated and overlapping requests on each placement first. The 8,192- and 32,768-token runs generate 256 tokens even if EOS occurs and use three repetitions per condition. Each timing run first checks a short shared prompt. The two candidate modes compare every greedy token ID, boundary logits and the first token after the tool result with the APU reference. Windows workers verify their physical PCI address before session creation and disable ORT CPU fallback.

## Read the measurements

`comparison.md` summarizes completed timing runs by placement and context length. A short greedy check marked **differs** makes the performance row diagnostic. The harness also feeds up to 32 APU reference tokens back into that candidate to measure its next-token agreement at the same positions. Timed requests still use each placement's own greedy selections. Pass `--require-identical` to a standalone `bench.py` invocation to stop before timing when the short greedy check fails. `errors.json` identifies failed controls and dependent runs.

- `check.json` records token IDs, the first divergence, the boundary logit difference and the resumed turn. `boundary.npy` holds the first decode step's logits.
- `timings.json` records wall-clock time to first token, the gap before token two, subsequent inter-token times, prefill time across all three graphs, state-transfer bytes and total elapsed time. The first token is available before the handoff. The transfer includes synchronization, CPU staging, destination allocation and acknowledgment.
- In overlap mode both requests arrive together. The coordinator dispatches B after A's prefill and any handoff. B's `arrival_to_first_token_s` includes its queue time. Its `ttft_s` starts at dispatch. `makespan_s` covers the shared arrival through the last output of either request. `decode_a_prefill_b_overlap_s` sums intersections of worker execution intervals. These are host-observed synchronous operations. A GPU profiler is needed for kernel-level overlap.
- `worker-*/timeline.jsonl` records the selected GPU, request and operation. Device memory is sampled every 50 ms and includes other processes on that adapter. A null value means the runtime did not return a usable sample. For a diagnostic run, add `--trace` to `bench.py` for ORT node profiles and QMoE expert and routing-index copy sizes. Use the unprofiled matrix for performance comparisons. Copy sizes are software payload bytes.
- `check_transfer.py --bin ... --model ... --length 8192 --output ...` checks the transport independently using deterministic test values shaped from the export. It verifies a checksum on the receiving GPU's state after copying it back for comparison.

Compare the hybrid and eGPU-only two-request makespans and request B's first-token latency alongside A's inter-token latency. All three placements use the same token-at-a-time decoding loop, copy the last-position logits to the host for greedy selection, and serialize calls to each GPU worker. A serving engine with continuous batching or speculative decoding has a different performance baseline. The eGPU enclosure and the 16 GB expert cache affect these measurements. An R9700 result requires that card and its actual interconnect.

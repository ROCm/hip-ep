<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Revision-specific native OGA integration audit

This packet preserves the first qualified Qwen Eight OGA implementation before
the user's correction to current HIP-EP main. It is not validation or performance
evidence for the forthcoming current-main build. The [current integration status](../../design/qwen-qsa-native-oga.md)
tracks that work. Native OGA quality has not started, and the preceding performance
matrix is incomplete. Existing rows and loaded installations remain preserved.

The queue has now stopped at a clean worker boundary. `superseded-stop.json`
records supervisor PID 8220 and worker PID 40428; no unrelated process stopped.
`preceding-performance.json` retains all 14 measured requests and six warmups.
Only 16K and 32K completed three pairs; 65,408 has one measured pair and no
completed-shape median. No quality ran. The [current-main progress packet](../qwen-oga-current-main/README.md)
tracks the replacement build and its fresh controls.

The pinned AMD release is `amd/Qwen3.8-27B_gpuep_1.0_gpu_128` at
`9b37cf56a001720ba7ce98ff80ea651b02e5931b`. `export.json` binds all 15 original
files, unchanged learned backbone/ordinary IO/non-selected nodes, and all 32
byte-exact BF16 selector tensors. Eight attention middles and native auxiliary
cache IO are the only graph changes. No training or requantization occurred.

| Check | Preceding-build evidence | Current-main requirement |
|---|---|---|
| Code baseline | QSA source based on `953c0194afb9d0fc979e85854fdaee513d9acb7e`, exact dirty-source/build hashes retained | Integrate fetched main `fb920e3822f7782c630ab45ebf8ff6ca53f528f5`; rebuild separately |
| ORT / OGA | ORT 1.31.0; Microsoft GenAI 0.19.0 plus standard dependency update, matching core/Python package | Use main's ORT 1.31.0 and `pschlan-amd/onnxruntime-genai` branch `v0.19.0`, with its empty additional PR list |
| LLVM / HIP | Older pinned LLVM and HIP 7.15.26333 | Main LLVM `f035b2b9a54225f61da18fd5abc4489df189dc57` and pinned ROCm 7.16 Windows distribution |
| Generation ownership | Actual OGA Model/Generator in both arms; native per-Generator IndexerCache, no QSA GenAI patch | Requalify this ABI on main's package |
| Provider options | Same AMDGPU HIP profile, strict text GPU offload, shared native KV, identical search limits | Preserve paired options and record main runtime defaults |
| Cache ABI | BF16 `[1,C,128]` selector history; native host past length; multi-token append/reset/EOS and two interleaved Generators passed | Re-run on the rebuilt implementation |
| Numerical / dispatch controls | 68 append controls, eight projection and eight causal-ranking controls; exact fresh Original/Eight full-support logits; active pruning | Repeat necessary controls on main; old controls are not substitutes |
| Compiler / driver checks | 783 lit passed, nine unsupported; eight CPU driver tests passed | Rebuild and check main-derived code |
| Timing / memory | Independent synchronized CPU phases; 128 emissions, 127 logical decode forwards; explicit tracked-allocation scope | Fresh Original/Eight controls; no old timing reused as current-main Original |

Only Qwen Eight is qualified through native OGA in this packet. OLMo, Llama and
Qwen Four retain their explicitly separate historical direct-ORT/custom-RTN
implementations and measurements.

TurboQuant is a methodology reference. Historical [PR #1402](https://github.com/ROCm/hip-ep/pull/1402)
is closed at `af3b8c27b8cbf6a694632cf93e35db163d0ba9a6`; its remote branch is
no longer available. The exercised TurboQuant report instead pins
`d8006b9f25c8b585f74f2be4ca8aa816e6bf223a`. Neither is the required code baseline.
The preceding QSA build and that exercised build have different generic GEMM,
recurrent and GQA sources; `reference-source-comparison.json` records the actual
files and digests. The saved cross-version Original logits differ, while the
fresh same-build Original/Eight full-support controls are bit-exact. No matched
QSA-versus-TurboQuant performance or semantic accuracy comparison has run.

`graph-capture-policy.json` clarifies the native API constraint: Original makes
one recurrent-state capture-fixup decoder Run per fresh Generator with decode;
Eight's host-length indexer skips that request. All overhead remains timed.
HIP-EP has no graph-replay implementation for those requests. The raw field
`decode_model_forwards` counts logical advancing steps. FP16 describes graph
IO/KV; the preceding runtime's default DP4A may internally pack eligible GEMVs
to INT8. The immutable CPU build proof predates GPU qualification; its phase
label is intentionally preserved, with later GPU receipts stored separately.

`manifest.json` contains SHA256 for every included artifact. Models, raw prompts,
generations and logit arrays remain local. Build commands and exact source,
binary, package and tensor identities are portable scalar evidence, rather than
redistributed weights. Current-main installation/reproduction instructions will
follow main's build configuration, not transplant the older TurboQuant kernels.
